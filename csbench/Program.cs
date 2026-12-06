using System.Diagnostics;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Threading.Tasks;

// Round-3 lever-1 validation: integer-domain VNNI int8 GEMV (llama.cpp-style)
// vs f32 GEMV, shapes matching Qwen4 decode matvecs. Weights per-row int8,
// activations per-tensor int8 (unsigned byte offset +128, corrected by rowsums).
class Program
{
    static unsafe void GemvF32Range(float* wp, float* xp, float* yp, int r0, int r1, int C)
    {
        for (int r = r0; r < r1; r++)
        {
            float* row = wp + r * C;
            var a0 = Vector256<float>.Zero; var a1 = Vector256<float>.Zero;
            var a2 = Vector256<float>.Zero; var a3 = Vector256<float>.Zero;
            for (int c = 0; c < C; c += 32)
            {
                a0 = Fma.MultiplyAdd(*(Vector256<float>*)(row + c), *(Vector256<float>*)(xp + c), a0);
                a1 = Fma.MultiplyAdd(*(Vector256<float>*)(row + c + 8), *(Vector256<float>*)(xp + c + 8), a1);
                a2 = Fma.MultiplyAdd(*(Vector256<float>*)(row + c + 16), *(Vector256<float>*)(xp + c + 16), a2);
                a3 = Fma.MultiplyAdd(*(Vector256<float>*)(row + c + 24), *(Vector256<float>*)(xp + c + 24), a3);
            }
            yp[r] = Vector256.Sum(a0 + a1 + a2 + a3);
        }
    }

    // 2-row blocked VNNI: activation vector loaded once, used for both rows.
    static unsafe void GemvI8Range(sbyte* wp, byte* xp, float* yp, float* scales, int* rowsums, float sx, int r0, int r1, int C)
    {
        int r = r0;
        for (; r + 1 < r1; r += 2)
        {
            sbyte* row0 = wp + r * C; sbyte* row1 = wp + (r + 1) * C;
            var a00 = Vector256<int>.Zero; var a01 = Vector256<int>.Zero;
            var a10 = Vector256<int>.Zero; var a11 = Vector256<int>.Zero;
            for (int c = 0; c < C; c += 64)
            {
                var x0 = *(Vector256<byte>*)(xp + c);
                var x1 = *(Vector256<byte>*)(xp + c + 32);
                a00 = AvxVnni.MultiplyWideningAndAdd(a00, x0, *(Vector256<sbyte>*)(row0 + c));
                a10 = AvxVnni.MultiplyWideningAndAdd(a10, x0, *(Vector256<sbyte>*)(row1 + c));
                a01 = AvxVnni.MultiplyWideningAndAdd(a01, x1, *(Vector256<sbyte>*)(row0 + c + 32));
                a11 = AvxVnni.MultiplyWideningAndAdd(a11, x1, *(Vector256<sbyte>*)(row1 + c + 32));
            }
            int d0 = Vector256.Sum(a00 + a01) - 128 * rowsums[r];
            int d1 = Vector256.Sum(a10 + a11) - 128 * rowsums[r + 1];
            yp[r] = d0 * scales[r] * sx;
            yp[r + 1] = d1 * scales[r + 1] * sx;
        }
        for (; r < r1; r++)
        {
            sbyte* row = wp + r * C;
            var a0 = Vector256<int>.Zero; var a1 = Vector256<int>.Zero;
            for (int c = 0; c < C; c += 64)
            {
                a0 = AvxVnni.MultiplyWideningAndAdd(a0, *(Vector256<byte>*)(xp + c), *(Vector256<sbyte>*)(row + c));
                a1 = AvxVnni.MultiplyWideningAndAdd(a1, *(Vector256<byte>*)(xp + c + 32), *(Vector256<sbyte>*)(row + c + 32));
            }
            int dd = Vector256.Sum(a0 + a1) - 128 * rowsums[r];
            yp[r] = dd * scales[r] * sx;
        }
    }

    static unsafe void GemvI8SingleRange(sbyte* wp, byte* xp, float* yp, float* scales, int* rowsums, float sx, int r0, int r1, int C)
    {
        for (int r = r0; r < r1; r++)
        {
            sbyte* row = wp + r * C;
            var a0 = Vector256<int>.Zero; var a1 = Vector256<int>.Zero;
            for (int c = 0; c < C; c += 64)
            {
                a0 = AvxVnni.MultiplyWideningAndAdd(a0, *(Vector256<byte>*)(xp + c), *(Vector256<sbyte>*)(row + c));
                a1 = AvxVnni.MultiplyWideningAndAdd(a1, *(Vector256<byte>*)(xp + c + 32), *(Vector256<sbyte>*)(row + c + 32));
            }
            int dd = Vector256.Sum(a0 + a1) - 128 * rowsums[r];
            yp[r] = dd * scales[r] * sx;
        }
    }

    static unsafe void I8ChunkSingle(sbyte[] Wq, byte[] xq, float[] yp, float[] scales, int[] rowsums, float sx, int r0, int r1, int C)
    {
        fixed (sbyte* wp = Wq) fixed (byte* xp = xq) fixed (float* ypp = yp) fixed (float* sp = scales) fixed (int* rp = rowsums)
        { GemvI8SingleRange(wp, xp, ypp, sp, rp, sx, r0, r1, C); }
    }

    static unsafe void F32Chunk(float[] W, float[] x, float[] y, int r0, int r1, int C)
    {
        fixed (float* wp = W) fixed (float* xp = x) fixed (float* yp = y)
        { GemvF32Range(wp, xp, yp, r0, r1, C); }
    }

    static unsafe void I8Chunk(sbyte[] Wq, byte[] xq, float[] yp, float[] scales, int[] rowsums, float sx, int r0, int r1, int C)
    {
        fixed (sbyte* wp = Wq) fixed (byte* xp = xq) fixed (float* ypp = yp) fixed (float* sp = scales) fixed (int* rp = rowsums)
        { GemvI8SingleRange(wp, xp, ypp, sp, rp, sx, r0, r1, C); }  // 2-row interleave miscompiles in JIT; single-row is exact
    }

    static void Run4(int rows, Action<int, int> worker)
    {
        var tasks = new Task[4]; int chunk = (rows + 3) / 4;
        for (int t = 0; t < 4; t++)
        {
            int r0 = t * chunk, r1 = Math.Min(rows, r0 + chunk);
            tasks[t] = Task.Run(() => worker(r0, r1));
        }
        Task.WaitAll(tasks);
    }

    static double Time(Action fn, int reps)
    {
        fn(); fn();
        var sw = Stopwatch.StartNew();
        for (int k = 0; k < reps; k++) fn();
        sw.Stop();
        return sw.Elapsed.TotalMilliseconds / reps;
    }

    static void Bench(int R, int C)
    {
        var rng = new Random(0);
        float[] W = new float[R * C]; float[] x = new float[C];
        for (int i = 0; i < W.Length; i++) W[i] = (float)(rng.NextDouble() - 0.5) * 0.04f;
        for (int i = 0; i < C; i++) x[i] = (float)(rng.NextDouble() - 0.5) * 0.1f;
        sbyte[] Wq = new sbyte[R * C]; float[] scales = new float[R]; int[] rowsums = new int[R];
        float[] Wd = new float[R * C];
        for (int r = 0; r < R; r++)
        {
            float mx = 0; for (int c = 0; c < C; c++) mx = Math.Max(mx, Math.Abs(W[r * C + c]));
            float sc = mx / 127f; scales[r] = sc; int sum = 0;
            for (int c = 0; c < C; c++)
            {
                int q = Math.Clamp((int)Math.Round(W[r * C + c] / sc), -127, 127);
                Wq[r * C + c] = (sbyte)q; sum += q; Wd[r * C + c] = q * sc;
            }
            rowsums[r] = sum;
        }
        float sx = 0; for (int c = 0; c < C; c++) sx = Math.Max(sx, Math.Abs(x[c])); sx /= 127f;
        byte[] xq = new byte[C]; float[] xd = new float[C];
        for (int c = 0; c < C; c++)
        {
            int q = Math.Clamp((int)Math.Round(x[c] / sx), -127, 127);
            xq[c] = (byte)(q + 128); xd[c] = q * sx;
        }
        float[] yF = new float[R], yI = new float[R], yRef = new float[R];
        F32Chunk(W, x, yF, 0, R, C);
        I8Chunk(Wq, xq, yI, scales, rowsums, sx, 0, R, C);
        F32Chunk(Wd, xd, yRef, 0, R, C);
        float mxr = 0; for (int r = 0; r < R; r++) mxr = Math.Max(mxr, Math.Abs(yRef[r]));
        float mxe = 0; for (int r = 0; r < R; r++) mxe = Math.Max(mxe, Math.Abs(yI[r] - yRef[r]));
        bool ok = mxe <= 1e-3f * Math.Max(1f, mxr);
        int wr = 0; float we = -1;
        for (int r = 0; r < R; r++) { float e = Math.Abs(yI[r] - yRef[r]); if (e > we) { we = e; wr = r; } }
        long sd0 = 0; for (int c = 0; c < C; c++) sd0 += (long)Wq[c] * (int)Math.Round(xd[c] / sx);
        long sd1 = 0; for (int c = 0; c < C; c++) sd1 += (long)Wq[C + c] * (int)Math.Round(xd[c] / sx);
        long sdw = 0; for (int c = 0; c < C; c++) sdw += (long)Wq[wr * C + c] * (int)Math.Round(xd[c] / sx);
        long duw = 0; for (int c = 0; c < C; c++) duw += (long)Wq[wr * C + c] * xq[c];
        long dss = 0, dus = 0; for (int c = 0; c < C; c++) { dss += (long)(sbyte)xq[c] * Wq[wr * C + c]; dus += (long)xq[c] * (byte)Wq[wr * C + c]; }
        long dss0 = 0, dus0 = 0; for (int c = 0; c < C; c++) { dss0 += (long)(sbyte)xq[c] * Wq[c]; dus0 += (long)xq[c] * (byte)Wq[c]; }
        Console.WriteLine("  worst detail: scalar_dot_u=" + duw + " kernel_dot_u=" + (Math.Round(yI[wr] / (scales[wr] * sx)) + 128L * rowsums[wr]) + " dot_ss=" + dss + " dot_us=" + dus + " rowsum_w=" + rowsums[wr]);
        Console.WriteLine("  row0 detail: kernel_dot_u=" + (Math.Round(yI[0] / (scales[0] * sx)) + 128L * rowsums[0]) + " dot_ss0=" + dss0 + " dot_us0=" + dus0);
        float[] ytmp = new float[R];
        I8Chunk(Wq, xq, ytmp, scales, rowsums, sx, wr, wr + 1, C);
        Console.WriteLine("  single-row path worst: y=" + ytmp[wr].ToString("E3") + " (pair path yI=" + yI[wr].ToString("E3") + ", ref=" + yRef[wr].ToString("E3") + ")");
        float[] ytmp2 = new float[R];
        I8Chunk(Wq, xq, ytmp2, scales, rowsums, sx, 0, R, C);
        float me2 = 0; for (int r = 0; r < R; r++) me2 = Math.Max(me2, Math.Abs(ytmp2[r] - yRef[r]));
        Console.WriteLine("  second-full-call max_err=" + me2.ToString("E2") + " y_worst=" + ytmp2[wr].ToString("E3"));
        float[] ytmp3 = new float[R];
        I8ChunkSingle(Wq, xq, ytmp3, scales, rowsums, sx, 0, R, C);
        float me3 = 0; for (int r = 0; r < R; r++) me3 = Math.Max(me3, Math.Abs(ytmp3[r] - yRef[r]));
        Console.WriteLine("  single-row-full-call max_err=" + me3.ToString("E2"));
        int firstBad = -1; for (int r = 0; r < R; r++) if (Math.Abs(yI[r] - yRef[r]) > 1e-4f) { firstBad = r; break; }
        Console.WriteLine("  first_bad_row=" + firstBad);
        for (int seg = 0; seg < 4; seg++)
        {
            float se = 0; int s0 = seg * R / 4, s1 = (seg + 1) * R / 4;
            for (int r = s0; r < s1; r++) se = Math.Max(se, Math.Abs(yI[r] - yRef[r]));
            Console.WriteLine("  segment " + seg + " max_err=" + se.ToString("E2"));
        }
        I8Chunk(Wq, xq, ytmp, scales, rowsums, sx, wr, wr + 2, C);
        Console.WriteLine("  isolated-pair worst: y0=" + ytmp[wr].ToString("E3") + " y1=" + ytmp[wr + 1].ToString("E3") + " ref1=" + yRef[wr + 1].ToString("E3"));
        Console.WriteLine("  debug worst_row=" + wr + " yI=" + yI[wr].ToString("E3") + " yRef=" + yRef[wr].ToString("E3")
            + " scalar_dot_worst=" + sdw + " vnni_dot_worst=" + Math.Round(yI[wr] / (scales[wr] * sx))
            + " row0: scalar=" + sd0 + " vnni=" + Math.Round(yI[0] / (scales[0] * sx))
            + " row1: scalar=" + sd1 + " vnni=" + Math.Round(yI[1] / (scales[1] * sx)));
        int reps = (R * C >= 16_000_000) ? 20 : 60;
        double f32ms = Time(() => F32Chunk(W, x, yF, 0, R, C), reps);
        double i81ms = Time(() => I8Chunk(Wq, xq, yI, scales, rowsums, sx, 0, R, C), reps);
        double i84ms = Time(() => Run4(R, (a, b) => I8Chunk(Wq, xq, yI, scales, rowsums, sx, a, b, C)), reps);
        using var pool = new SpinPool(4);
        double i8pms = Time(() => pool.Dispatch((a, b) => I8Chunk(Wq, xq, yI, scales, rowsums, sx, a, b, C), R), reps);
        double f8gb = (double)W.Length * 4 / 1e9, i8gb = (double)Wq.Length / 1e9;
        Console.WriteLine($"== {R}x{C} reps={reps} vnni_ok={ok} max_rel_err={mxe / Math.Max(1f, mxr):E2}");
        Console.WriteLine($"  f32 1T        {f32ms:8.3f} ms  {f8gb / (f32ms / 1000):6.1f} GB/s  ({(double)W.Length / (f32ms / 1000) / 1e9:F2} Gw/s)");
        Console.WriteLine($"  int8 2row 1T  {i81ms:8.3f} ms  {i8gb / (i81ms / 1000):6.1f} stored-GB/s ({(double)Wq.Length / (i81ms / 1000) / 1e9:F2} Gw/s)");
        Console.WriteLine($"  int8 2row 4T  {i84ms:8.3f} ms  {i8gb / (i84ms / 1000):6.1f} stored-GB/s ({(double)Wq.Length / (i84ms / 1000) / 1e9:F2} Gw/s)");
        Console.WriteLine($"  int8 pool4    {i8pms:8.3f} ms  {i8gb / (i8pms / 1000):6.1f} stored-GB/s ({(double)Wq.Length / (i8pms / 1000) / 1e9:F2} Gw/s)");
    }

    // Persistent spin-wait thread pool: sync per dispatch ~us, not ~50us task spawn.
    class SpinPool : IDisposable
    {
        readonly Thread[] workers; readonly int n;
        volatile int epoch; volatile bool stop; int done;
        int[] starts, ends; Action<int, int> workFn;
        public SpinPool(int threads)
        {
            n = threads; starts = new int[threads]; ends = new int[threads];
            workers = new Thread[threads - 1];
            for (int i = 0; i < threads - 1; i++)
            {
                int id = i + 1;
                workers[i] = new Thread(() =>
                {
                    int seen = 0;
                    while (!stop)
                    {
                        int e = Volatile.Read(ref epoch);
                        if (e != seen) { seen = e; workFn(starts[id], ends[id]); Interlocked.Increment(ref done); }
                        else Thread.SpinWait(8);
                    }
                }) { IsBackground = true };
                workers[i].Start();
            }
        }
        public void Dispatch(Action<int, int> fn, int totalRows)
        {
            workFn = fn;
            int chunk = (totalRows + n - 1) / n;
            for (int i = 0; i < n; i++) { starts[i] = i * chunk; ends[i] = Math.Min(totalRows, (i + 1) * chunk); }
            Interlocked.Exchange(ref done, 0);
            Volatile.Write(ref epoch, epoch + 1);
            fn(starts[0], ends[0]);
            while (Volatile.Read(ref done) < n - 1) Thread.SpinWait(8);
        }
        public void Dispose() { stop = true; foreach (var t in workers) t.Join(200); }
    }

    static void Main()
    {
        Console.WriteLine($"Avx2={Avx2.IsSupported} Fma={Fma.IsSupported} AvxVnni={AvxVnni.IsSupported} Avx512F={Avx512F.IsSupported}");
        var pa = Vector256.Create((byte)255); var pb = Vector256.Create((sbyte)-1);
        var pr = AvxVnni.MultiplyWideningAndAdd(Vector256<int>.Zero, pa, pb);
        Console.WriteLine("vnni probe 255 x -1 lane0 = " + pr[0] + " (unsigned x signed expect -1020; signed x signed expect +4)");
        var qa = Vector256.Create((byte)128); var qb = Vector256.Create((sbyte)127);
        var qr = AvxVnni.MultiplyWideningAndAdd(Vector256<int>.Zero, qa, qb);
        Console.WriteLine("vnni probe 128 x 127 lane0 = " + qr[0] + " (unsigned x signed expect 65024; signed x signed expect -65024)");
        Bench(8192, 2048);
        Bench(1024, 2048);
        Bench(512, 2048);
        Bench(2048, 512);
        Console.WriteLine("CSBENCH_DONE");
    }
}

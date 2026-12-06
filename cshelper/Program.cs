using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Threading.Tasks;

// C# int8-VNNI inference helper v2 (round-3 lever 1).
// Weights file (little-endian):
//   i32 nDense, then nDense x (i32 rows, i32 cols)     <- shape header, uid = index
//   dense tensors in uid order: i8[rows*cols], f32 scales[rows]   (lm_head is last)
//   per layer experts: gu_i8[E*2I*H], gu_sc[E*2I], down_i8[E*H*I], down_sc[E*H]
// Protocol (stdin binary): i32 op
//   op=0 MoE : i32 layer, i32 k, f32 x[hidden], i32 ids[k], f32 ws[k] -> f32 out[hidden]
//   op=1 GEMV: i32 uid, i32 cols, f32 x[cols] -> f32 y[rows(uid)]
// Kernel: single-row VNNI GEMV (2-row interleave miscompiles under JIT - csbench).
class Helper
{
    static unsafe void GemvI8(sbyte* wp, byte* xp, float* yp, float* scales, int* rowsums, float sx, int r0, int r1, int C)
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

    static unsafe void GemvIChunk(sbyte[] W, byte[] xq, float[] y, float[] scales, int[] sums, float sx, int a, int b, int cols)
    {
        fixed (sbyte* wp = W) fixed (byte* xp = xq) fixed (float* yp = y) fixed (float* sp = scales) fixed (int* rp = sums)
        { GemvI8(wp, xp, yp, sp, rp, sx, a, b, cols); }
    }

    // Expert slice: W/scales/sums are full stacked arrays; e selects the expert.
    static unsafe void GemvIChunkExp(sbyte[] W, byte[] xq, float[] y, float[] scalesAll, int[] sumsAll, float sx,
                                     int e, int rowsPerExpert, int a, int b, int cols)
    {
        fixed (sbyte* wp = W) fixed (byte* xp = xq) fixed (float* yp = y) fixed (float* sp = scalesAll) fixed (int* rp = sumsAll)
        {
            GemvI8(wp + e * rowsPerExpert * cols, xp, yp, sp + e * rowsPerExpert, rp + e * rowsPerExpert, sx, a, b, cols);
        }
    }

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
            if (n <= 1) { fn(0, totalRows); return; }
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

    static int ReadExact(Stream s, byte[] buf, int off, int len)
    {
        int got = 0;
        while (got < len) { int n = s.Read(buf, off + got, len - got); if (n <= 0) return got; got += n; }
        return got;
    }

    static int[] RowSums(sbyte[] w, int rows, int cols)
    {
        var s = new int[rows];
        for (int r = 0; r < rows; r++) { int t = 0; for (int c = 0; c < cols; c++) t += w[r * cols + c]; s[r] = t; }
        return s;
    }

    static byte[] PackX(float[] x, int n, byte[] buf, out float sx)
    {
        float mx = 0; for (int i = 0; i < n; i++) mx = Math.Max(mx, Math.Abs(x[i]));
        sx = mx > 0 ? mx / 127f : 1f;
        for (int i = 0; i < n; i++) buf[i] = (byte)(Math.Clamp((int)Math.Round(x[i] / sx), -127, 127) + 128);
        return buf;
    }

    record Tensor(sbyte[] W, float[] Sc, int[] Sums, int Rows, int Cols);

    static void Main(string[] args)
    {
        string path = args[0];
        int layers = int.Parse(args[1]), experts = int.Parse(args[2]), hidden = int.Parse(args[3]), inter = int.Parse(args[4]);
        int poolThreads = int.Parse(args[5]);
        var fs = File.OpenRead(path); var br = new BinaryReader(fs);
        int nDense = br.ReadInt32();
        var shapes = new (int rows, int cols)[nDense];
        int maxRows = 0, maxCols = 0;
        for (int i = 0; i < nDense; i++) { shapes[i] = (br.ReadInt32(), br.ReadInt32()); maxRows = Math.Max(maxRows, shapes[i].rows); maxCols = Math.Max(maxCols, shapes[i].cols); }
        var dense = new Tensor[nDense];
        for (int i = 0; i < nDense; i++)
        {
            var (rows, cols) = shapes[i];
            var w = new sbyte[rows * cols];
            for (int j = 0; j < w.Length; j++) w[j] = br.ReadSByte();
            var sc = new float[rows]; for (int j = 0; j < rows; j++) sc[j] = br.ReadSingle();
            dense[i] = new Tensor(w, sc, RowSums(w, rows, cols), rows, cols);
        }
        var guI8 = new sbyte[layers][]; var guSc = new float[layers][]; var dnI8 = new sbyte[layers][]; var dnSc = new float[layers][];
        var guSum = new int[layers][]; var dnSum = new int[layers][];
        for (int l = 0; l < layers; l++)
        {
            int guRows = experts * 2 * inter, dnRows = experts * hidden;
            guI8[l] = new sbyte[guRows * hidden]; dnI8[l] = new sbyte[dnRows * inter];
            for (int i = 0; i < guI8[l].Length; i++) guI8[l][i] = br.ReadSByte();
            guSc[l] = new float[guRows]; for (int i = 0; i < guRows; i++) guSc[l][i] = br.ReadSingle();
            for (int i = 0; i < dnI8[l].Length; i++) dnI8[l][i] = br.ReadSByte();
            dnSc[l] = new float[dnRows]; for (int i = 0; i < dnRows; i++) dnSc[l][i] = br.ReadSingle();
            guSum[l] = RowSums(guI8[l], guRows, hidden); dnSum[l] = RowSums(dnI8[l], dnRows, inter);
        }
        fs.Dispose();
        var inp = Console.OpenStandardInput(); var outp = Console.OpenStandardOutput();
        using var pool = new SpinPool(poolThreads);
        byte[] xq = new byte[Math.Max(hidden, maxCols)]; float[] xf = new float[Math.Max(hidden, maxCols)];
        float[] gu = new float[2 * inter]; float[] act = new float[inter]; byte[] actq = new byte[inter];
        float[] eo = new float[hidden]; float[] acc = new float[hidden]; float[] ybuf = new float[maxRows];
        byte[] hdr = new byte[4];
        while (true)
        {
            if (ReadExact(inp, hdr, 0, 4) < 4) break;
            int op = BitConverter.ToInt32(hdr, 0);
            if (op == 1)
            {
                byte[] h2 = new byte[8]; if (ReadExact(inp, h2, 0, 8) < 8) break;
                int uid = BitConverter.ToInt32(h2, 0); int cols = BitConverter.ToInt32(h2, 4);
                byte[] xb = new byte[cols * 4]; if (ReadExact(inp, xb, 0, xb.Length) < xb.Length) break;
                var t = dense[uid];
                for (int i = 0; i < cols; i++) xf[i] = BitConverter.ToSingle(xb, i * 4);
                PackX(xf, cols, xq, out float sx);
                pool.Dispatch((a, b) => GemvIChunk(t.W, xq, ybuf, t.Sc, t.Sums, sx, a, b, t.Cols), t.Rows);
                byte[] ob = new byte[t.Rows * 4];
                Buffer.BlockCopy(ybuf, 0, ob, 0, ob.Length);
                outp.Write(ob, 0, ob.Length); outp.Flush();
            }
            else // op == 0: MoE
            {
                byte[] h2 = new byte[4]; if (ReadExact(inp, h2, 0, 4) < 4) break;
                int layer = BitConverter.ToInt32(hdr, 0) == 0 ? BitConverter.ToInt32(h2, 0) : 0;
                // NOTE: hdr held op; layer is in h2 for op==0 protocol v2 (op, layer, k)
                byte[] h3 = new byte[4]; if (ReadExact(inp, h3, 0, 4) < 4) break;
                int k = BitConverter.ToInt32(h3, 0);
                byte[] xb = new byte[hidden * 4]; if (ReadExact(inp, xb, 0, xb.Length) < xb.Length) break;
                for (int i = 0; i < hidden; i++) xf[i] = BitConverter.ToSingle(xb, i * 4);
                byte[] ib = new byte[k * 4]; if (ReadExact(inp, ib, 0, ib.Length) < ib.Length) break;
                byte[] wb = new byte[k * 4]; if (ReadExact(inp, wb, 0, wb.Length) < wb.Length) break;
                Array.Clear(acc);
                PackX(xf, hidden, xq, out float sx);
                for (int slot = 0; slot < k; slot++)
                {
                    int e = BitConverter.ToInt32(ib, slot * 4); float w = BitConverter.ToSingle(wb, slot * 4);
                    pool.Dispatch((a, b) => GemvIChunkExp(guI8[layer], xq, gu, guSc[layer], guSum[layer], sx, e, 2 * inter, a, b, hidden), 2 * inter);
                    for (int i = 0; i < inter; i++)
                    {
                        float g = gu[i]; float s = 1f / (1f + MathF.Exp(-g));
                        act[i] = g * s * gu[inter + i];
                    }
                    PackX(act, inter, actq, out float sxa);
                    pool.Dispatch((a, b) => GemvIChunkExp(dnI8[layer], actq, eo, dnSc[layer], dnSum[layer], sxa, e, hidden, a, b, inter), hidden);
                    for (int i = 0; i < hidden; i++) acc[i] += w * eo[i];
                }
                byte[] ob = new byte[hidden * 4];
                Buffer.BlockCopy(acc, 0, ob, 0, ob.Length);
                outp.Write(ob, 0, ob.Length); outp.Flush();
            }
        }
    }
}

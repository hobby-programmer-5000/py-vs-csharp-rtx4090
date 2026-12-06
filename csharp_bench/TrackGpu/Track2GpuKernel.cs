using System.Globalization;
using System.Numerics.Tensors;
using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using TorchSharp;

namespace TrackGpu;

public static class Track2GpuKernel
{
    private static float NormCdf(float x)
    {
        float ax = XMath.Abs(x) * 0.7071067811865475f;
        float t = 1.0f / (1.0f + 0.3275911f * ax);
        float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
        float erfcAx = poly * XMath.Exp(-ax * ax);
        return x >= 0.0f ? (1.0f - 0.5f * erfcAx) : (0.5f * erfcAx);
    }

    private static void BlackScholesKernel(
        Index1D i,
        ArrayView<float> s,
        ArrayView<float> k,
        ArrayView<float> t,
        ArrayView<float> r,
        ArrayView<float> v,
        ArrayView<float> output)
    {
        float si = s[i];
        float ki = k[i];
        float ti = t[i];
        float ri = r[i];
        float vi = v[i];

        float sqrtT = XMath.Sqrt(ti);
        float d1 = (XMath.Log(si / ki) + (ri + 0.5f * vi * vi) * ti) / (vi * sqrtT);
        float d2 = d1 - vi * sqrtT;
        output[i] = si * NormCdf(d1) - ki * XMath.Exp(-ri * ti) * NormCdf(d2);
    }

    private static void Conv5x5Kernel(
        Index2D idx,
        ArrayView<float> input,
        ArrayView<float> output,
        int height,
        int width)
    {
        int y = idx.X;
        int x = idx.Y;
        if (y < 2 || y >= height - 2 || x < 2 || x >= width - 2) return;

        float acc = 0.0f;
        for (int dy = -2; dy <= 2; dy++)
        {
            float wy = (dy == -2 || dy == 2) ? 1.0f : ((dy == -1 || dy == 1) ? 4.0f : 6.0f);
            int rowOff = (y + dy) * width;
            for (int dx = -2; dx <= 2; dx++)
            {
                float wx = (dx == -2 || dx == 2) ? 1.0f : ((dx == -1 || dx == 1) ? 4.0f : 6.0f);
                acc += input[rowOff + (x + dx)] * (wy * wx * (1.0f / 256.0f));
            }
        }
        output[y * width + x] = acc;
    }

    // Explicitly grouped 16x16 shared-memory tiled 5x5 convolution (20x20 SRAM halo tile -> ~16x fewer global reads)
    private static void Conv5x5SharedKernel(
        ArrayView<float> input,
        ArrayView<float> output,
        int height,
        int width)
    {
        var tile = SharedMemory.Allocate1D<float>(20 * 20);
        int ly = Group.IdxX;
        int lx = Group.IdxY;
        int baseY = Grid.IdxX * 16 - 2;
        int baseX = Grid.IdxY * 16 - 2;
        int tid = ly * 16 + lx;

        for (int idx = tid; idx < 400; idx += 256)
        {
            int ty = idx / 20;
            int tx = idx - ty * 20;
            int gy = baseY + ty;
            int gx = baseX + tx;
            tile[idx] = (gy >= 0 && gy < height && gx >= 0 && gx < width) ? input[gy * width + gx] : 0.0f;
        }
        Group.Barrier();

        int outY = Grid.IdxX * 16 + ly;
        int outX = Grid.IdxY * 16 + lx;
        if (outY < 2 || outY >= height - 2 || outX < 2 || outX >= width - 2) return;

        float acc = 0.0f;
        int cy = ly + 2;
        int cx = lx + 2;
        for (int dy = -2; dy <= 2; dy++)
        {
            float wy = (dy == -2 || dy == 2) ? 1.0f : ((dy == -1 || dy == 1) ? 4.0f : 6.0f);
            int rowOff = (cy + dy) * 20;
            for (int dx = -2; dx <= 2; dx++)
            {
                float wx = (dx == -2 || dx == 2) ? 1.0f : ((dx == -1 || dx == 1) ? 4.0f : 6.0f);
                acc += tile[rowOff + (cx + dx)] * (wy * wx * (1.0f / 256.0f));
            }
        }
        output[outY * width + outX] = acc;
    }

    private static void CosineBatchKernel(
        Index2D idx,
        ArrayView<float> corpus,
        ArrayView<float> queries,
        ArrayView<float> scores,
        int nCorpus,
        int dim)
    {
        int n = idx.X;
        int q = idx.Y;
        int cOff = n * dim;
        int qOff = q * dim;
        float acc = 0.0f;
        for (int d = 0; d < dim; d++)
            acc += corpus[cOff + d] * queries[qOff + d];
        scores[q * nCorpus + n] = acc;
    }

    // Explicitly grouped (256, 1) kernel caching 64-float query tiles in on-chip SharedMemory
    private static void CosineSharedKernel(
        ArrayView<float> corpus,
        ArrayView<float> queries,
        ArrayView<float> scores,
        int nCorpus,
        int dim)
    {
        var qTile = SharedMemory.Allocate1D<float>(64);
        int tid = Group.IdxX;
        int n = Grid.IdxX * 256 + tid;
        int q = Grid.IdxY;
        int qBase = q * dim;
        int cBase = n * dim;
        float acc = 0.0f;

        for (int kBase = 0; kBase < dim; kBase += 64)
        {
            if (tid < 64 && (kBase + tid) < dim)
                qTile[tid] = queries[qBase + kBase + tid];
            Group.Barrier();

            if (n < nCorpus)
            {
                int limit = (kBase + 64 <= dim) ? 64 : (dim - kBase);
                int cOff = cBase + kBase;
                for (int j = 0; j < limit; j++)
                    acc += corpus[cOff + j] * qTile[j];
            }
            Group.Barrier();
        }

        if (n < nCorpus)
            scores[q * nCorpus + n] = acc;
    }

    private static void NormalizeRowsInPlace(float[] mat, int rows, int cols)
    {
        Parallel.For(0, rows, i =>
        {
            var row = mat.AsSpan(i * cols, cols);
            float norm = TensorPrimitives.Norm(row);
            if (norm < 1e-12f) norm = 1e-12f;
            TensorPrimitives.Divide(row, norm, row);
        });
    }

    public static void Run(string dataDir, string outPath, int repeats)
    {
        using var context = Context.Create(builder => builder
            .Cuda()
            .EnableAlgorithms()
            .Optimize(OptimizationLevel.O2)
            .Math(MathMode.Fast));
        using var accelerator = context.CreateCudaAccelerator(0);
        Console.WriteLine($"=== [C#] Track 2: Custom GPU Kernels via ILGPU (O2+FastMath+256MB L2 flush) on {accelerator.Name} ===");

        var records = new List<BenchRecord>();

        // 256 MB GPU L2 cache flush buffer (exceeds RTX 4090 72 MB L2 cache)
        using var l2FlushBuf = accelerator.Allocate1D<int>(64 * 1024 * 1024);
        void FlushL2()
        {
            l2FlushBuf.MemSetToZero();
            accelerator.Synchronize();
        }

        // --- 2A. Black-Scholes (10M options) ---
        var (sArr, kArr, tArr, rArr, vArr) = BenchUtils.LoadBlackScholes(Path.Combine(dataDir, "bs_inputs.bin"));
        int nOpt = sArr.Length;

        using (var dS = accelerator.Allocate1D(sArr))
        using (var dK = accelerator.Allocate1D(kArr))
        using (var dT = accelerator.Allocate1D(tArr))
        using (var dR = accelerator.Allocate1D(rArr))
        using (var dV = accelerator.Allocate1D(vArr))
        using (var dOut = accelerator.Allocate1D<float>(nOpt))
        {
            var bsKernel = accelerator.LoadAutoGroupedStreamKernel<
                Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>,
                ArrayView<float>, ArrayView<float>, ArrayView<float>>(BlackScholesKernel);

            bsKernel(nOpt, dS.View, dK.View, dT.View, dR.View, dV.View, dOut.View);
            accelerator.Synchronize();
            float[] hostOut = dOut.GetAsArray1D();
            double bsMean = 0;
            for (int i = 0; i < hostOut.Length; i++) bsMean += hostOut[i];
            bsMean /= hostOut.Length;
            string bsChk = string.Create(CultureInfo.InvariantCulture, $"mean={bsMean:F5}");

            records.Add(BenchUtils.RunBench(
                "Track2_GPU_Kernel",
                "2A_black_scholes_10M",
                "C# ILGPU (O2+FastMath PTX)",
                () =>
                {
                    bsKernel(nOpt, dS.View, dK.View, dT.View, dR.View, dV.View, dOut.View);
                    return bsChk;
                },
                accelerator.Synchronize,
                warmups: 5, repeats: repeats,
                throughputItems: nOpt, throughputUnit: "opts/s",
                notes: "ILGPU O2 + MathMode.Fast + 256MB L2 flush",
                preIterFn: FlushL2));
        }

        // --- 2B. 2D 5x5 Gaussian Convolution (4096 x 4096) ---
        var (imgArr, h, w) = BenchUtils.LoadF32Matrix(Path.Combine(dataDir, "image_2d.bin"));
        long pixels = (long)(h - 4) * (w - 4);

        using (var dImg = accelerator.Allocate1D(imgArr))
        using (var dOutImg = accelerator.Allocate1D<float>(imgArr.Length))
        {
            var convKernel = accelerator.LoadAutoGroupedStreamKernel<
                Index2D, ArrayView<float>, ArrayView<float>, int, int>(Conv5x5Kernel);

            var grid2D = new Index2D(h, w);
            convKernel(grid2D, dImg.View, dOutImg.View, h, w);
            accelerator.Synchronize();

            float[] hostImg = dOutImg.GetAsArray1D();
            double sum = 0;
            for (int y = 2; y < h - 2; y++)
            {
                int rowOff = y * w;
                for (int x = 2; x < w - 2; x++)
                    sum += hostImg[rowOff + x];
            }
            string convChk = string.Create(CultureInfo.InvariantCulture, $"mean={sum / pixels:F5}");

            records.Add(BenchUtils.RunBench(
                "Track2_GPU_Kernel",
                "2B_conv2d_5x5_4k",
                "C# ILGPU Naive (O2+FastMath)",
                () =>
                {
                    convKernel(grid2D, dImg.View, dOutImg.View, h, w);
                    return convChk;
                },
                accelerator.Synchronize,
                warmups: 5, repeats: repeats,
                throughputItems: pixels, throughputUnit: "pix/s",
                preIterFn: FlushL2));

            // Shared-memory 20x20 halo tiled kernel
            dOutImg.MemSetToZero();
            var convShared = accelerator.LoadStreamKernel<ArrayView<float>, ArrayView<float>, int, int>(Conv5x5SharedKernel);
            var cfg = new KernelConfig(new Index2D((h + 15) / 16, (w + 15) / 16), new Index2D(16, 16));
            convShared(cfg, dImg.View, dOutImg.View, h, w);
            accelerator.Synchronize();

            float[] hostShared = dOutImg.GetAsArray1D();
            double sumSh = 0;
            for (int y = 2; y < h - 2; y++)
            {
                int rowOff = y * w;
                for (int x = 2; x < w - 2; x++)
                    sumSh += hostShared[rowOff + x];
            }
            string convShChk = string.Create(CultureInfo.InvariantCulture, $"mean={sumSh / pixels:F5}");

            records.Add(BenchUtils.RunBench(
                "Track2_GPU_Kernel",
                "2B_conv2d_5x5_4k",
                "C# ILGPU SharedMem Tiled",
                () =>
                {
                    convShared(cfg, dImg.View, dOutImg.View, h, w);
                    return convShChk;
                },
                accelerator.Synchronize,
                warmups: 5, repeats: repeats,
                throughputItems: pixels, throughputUnit: "pix/s",
                notes: "16x16 block loading 20x20 SRAM halo tile + Group.Barrier()",
                preIterFn: FlushL2));
        }

        // --- 2C. Batch Cosine Similarity on GPU (32 x 200k x 768) ---
        var (corpusArr, nCorpus, dim) = BenchUtils.LoadF32Matrix(Path.Combine(dataDir, "rag_corpus.bin"));
        var (queriesArr, qCnt, _) = BenchUtils.LoadF32Matrix(Path.Combine(dataDir, "rag_queries.bin"));
        NormalizeRowsInPlace(corpusArr, nCorpus, dim);
        NormalizeRowsInPlace(queriesArr, qCnt, dim);

        using (var dCorpus = accelerator.Allocate1D(corpusArr))
        using (var dQueries = accelerator.Allocate1D(queriesArr))
        using (var dScores = accelerator.Allocate1D<float>((long)qCnt * nCorpus))
        {
            var cosKernel = accelerator.LoadAutoGroupedStreamKernel<
                Index2D, ArrayView<float>, ArrayView<float>, ArrayView<float>, int, int>(CosineBatchKernel);

            var cosGrid = new Index2D(nCorpus, qCnt);
            cosKernel(cosGrid, dCorpus.View, dQueries.View, dScores.View, nCorpus, dim);
            accelerator.Synchronize();

            string EvalTop1Checksum(float[] hostScores)
            {
                long top1IdxSum = 0;
                double top1ValSum = 0;
                for (int q = 0; q < qCnt; q++)
                {
                    int bestI = 0;
                    float bestV = float.NegativeInfinity;
                    int baseOff = q * nCorpus;
                    for (int n = 0; n < nCorpus; n++)
                    {
                        float v = hostScores[baseOff + n];
                        if (v > bestV) { bestV = v; bestI = n; }
                    }
                    top1IdxSum += bestI;
                    top1ValSum += bestV;
                }
                return string.Create(CultureInfo.InvariantCulture, $"top1_idx={top1IdxSum},top1_sum={top1ValSum:F4}");
            }

            string cosChk = EvalTop1Checksum(dScores.GetAsArray1D());

            records.Add(BenchUtils.RunBench(
                "Track2_GPU_Kernel",
                "2C_gpu_rag_cosine_200kx768",
                "C# ILGPU Naive (O2+FastMath)",
                () =>
                {
                    cosKernel(cosGrid, dCorpus.View, dQueries.View, dScores.View, nCorpus, dim);
                    return cosChk;
                },
                accelerator.Synchronize,
                warmups: 5, repeats: repeats,
                throughputItems: (double)nCorpus * qCnt, throughputUnit: "dots/s",
                preIterFn: FlushL2));

            dScores.MemSetToZero();
            var cosShared = accelerator.LoadStreamKernel<ArrayView<float>, ArrayView<float>, ArrayView<float>, int, int>(CosineSharedKernel);
            var cosCfg = new KernelConfig(new Index2D((nCorpus + 255) / 256, qCnt), new Index2D(256, 1));
            cosShared(cosCfg, dCorpus.View, dQueries.View, dScores.View, nCorpus, dim);
            accelerator.Synchronize();
            string cosShChk = EvalTop1Checksum(dScores.GetAsArray1D());

            records.Add(BenchUtils.RunBench(
                "Track2_GPU_Kernel",
                "2C_gpu_rag_cosine_200kx768",
                "C# ILGPU SharedMem QueryTile",
                () =>
                {
                    cosShared(cosCfg, dCorpus.View, dQueries.View, dScores.View, nCorpus, dim);
                    return cosShChk;
                },
                accelerator.Synchronize,
                warmups: 5, repeats: repeats,
                throughputItems: (double)nCorpus * qCnt, throughputUnit: "dots/s",
                notes: "64-float query SRAM tile shared across 256 threads + 256MB L2 flush",
                preIterFn: FlushL2));
        }

        if (torch.cuda.is_available())
        {
            using var scope = torch.NewDisposeScope();
            var dev = torch.CUDA;
            var cT = torch.tensor(corpusArr, new long[] { nCorpus, dim }, device: dev);
            var qT = torch.tensor(queriesArr, new long[] { qCnt, dim }, device: dev);
            var cTTrans = cT.transpose(0, 1);

            using var refScores = torch.mm(qT, cTTrans);
            long idxSum = refScores.argmax(1).sum().ToInt64();
            double valSum = refScores.max(1).values.sum().ToDouble();
            torch.cuda.synchronize();
            string gemmChk = string.Create(CultureInfo.InvariantCulture, $"top1_idx={idxSum},top1_sum={valSum:F4}");

            records.Add(BenchUtils.RunBench(
                "Track2_GPU_Kernel",
                "2C_gpu_rag_cosine_200kx768",
                "C# TorchSharp cuBLAS GEMM",
                () =>
                {
                    using var outT = torch.mm(qT, cTTrans);
                    return gemmChk;
                },
                () => torch.cuda.synchronize(),
                warmups: 5, repeats: repeats,
                throughputItems: (double)nCorpus * qCnt, throughputUnit: "dots/s",
                preIterFn: FlushL2));
        }

        BenchUtils.SaveResults(outPath, records, new Dictionary<string, object>
        {
            ["gpu"] = accelerator.Name,
            ["bs_options"] = nOpt,
            ["conv_shape"] = new[] { h, w },
            ["rag_shape"] = new[] { nCorpus, dim },
            ["l2_flush_mb"] = 256,
        });
    }
}

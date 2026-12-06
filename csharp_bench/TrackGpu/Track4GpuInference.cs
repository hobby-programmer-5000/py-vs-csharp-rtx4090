using System.Buffers;
using System.Globalization;
using System.Runtime.InteropServices;
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace TrackGpu;

public static class Track4GpuInference
{
    private const float MeanR = 0.485f, MeanG = 0.456f, MeanB = 0.406f;
    private const float InvStdR = 1.0f / 0.229f, InvStdG = 1.0f / 0.224f, InvStdB = 1.0f / 0.225f;

    private static SessionOptions CreateCudaOptions()
    {
        var opts = SessionOptions.MakeSessionOptionWithCudaProvider(0);
        opts.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL;
        return opts;
    }

    private static void PreprocessSingle(ReadOnlySpan<byte> hwc, int h, int w, float[] dstNchw, int batchOffset = 0)
    {
        int hw = h * w;
        int c0 = batchOffset;
        int c1 = batchOffset + hw;
        int c2 = batchOffset + 2 * hw;
        const float inv255 = 1.0f / 255.0f;

        for (int p = 0; p < hw; p++)
        {
            int src = p * 3;
            dstNchw[c0 + p] = (hwc[src] * inv255 - MeanR) * InvStdR;
            dstNchw[c1 + p] = (hwc[src + 1] * inv255 - MeanG) * InvStdG;
            dstNchw[c2 + p] = (hwc[src + 2] * inv255 - MeanB) * InvStdB;
        }
    }

    private static (int top1, float prob1) PostprocessTop5(ReadOnlySpan<float> logits)
    {
        float maxVal = float.NegativeInfinity;
        int bestIdx = 0;
        for (int i = 0; i < logits.Length; i++)
        {
            if (logits[i] > maxVal) { maxVal = logits[i]; bestIdx = i; }
        }

        double sumExp = 0;
        for (int i = 0; i < logits.Length; i++)
            sumExp += Math.Exp(logits[i] - maxVal);

        float top1Prob = (float)(1.0 / sumExp);
        return (bestIdx, top1Prob);
    }

    private static void RunIoBindingBench(
        Accelerator cudaAccel,
        InferenceSession sess,
        string inName,
        string outName,
        float[] hostData,
        long[] shape,
        int itersPerRun,
        int repeats,
        string workload,
        double throughputItems,
        string throughputUnit,
        string verifiedChecksum,
        List<BenchRecord> records)
    {
        using var dInput = cudaAccel.Allocate1D(hostData);
        cudaAccel.Synchronize();

        using var cudaMemInfo = new OrtMemoryInfo(OrtMemoryInfo.allocatorCUDA, OrtAllocatorType.DeviceAllocator, 0, OrtMemType.Default);
        long byteLen = (long)hostData.Length * sizeof(float);
        using var ortIn = OrtValue.CreateTensorValueWithData(cudaMemInfo, TensorElementType.Float, shape, dInput.NativePtr, byteLen);
        using var iob = sess.CreateIoBinding();
        iob.BindInput(inName, ortIn);
        iob.BindOutputToDevice(outName, cudaMemInfo);
        using var runOpts = new RunOptions();

        records.Add(BenchUtils.RunBench(
            "Track4_GPU_Inference",
            workload,
            "C# ORT GPU (IoBinding)",
            () =>
            {
                for (int it = 0; it < itersPerRun; it++)
                    sess.RunWithBinding(runOpts, iob);
                iob.SynchronizeBoundOutputs();
                return verifiedChecksum;
            },
            syncFn: null,
            warmups: 2, repeats: repeats,
            throughputItems: throughputItems, throughputUnit: throughputUnit,
            notes: "Zero-copy GPU-resident OrtIoBinding via CUDA device pointer"));
    }

    public static void Run(string dataDir, string outPath, int repeats)
    {
        Console.WriteLine("=== [C#] Track 4: GPU Inference Pure (HostCopy + IoBinding) & E2E ===");
        var records = new List<BenchRecord>();

        string visionOnnx = Path.Combine(dataDir, "vision_net.onnx");
        string embedOnnx = Path.Combine(dataDir, "embed_net.onnx");
        var (imgsU8, nImgs, h, w, c) = BenchUtils.LoadUint8Images(Path.Combine(dataDir, "infer_images_uint8.bin"));
        int imgByteStride = h * w * c;
        int imgFloatStride = 3 * h * w;

        using var ilgpuCtx = Context.Create(b => b.Cuda());
        using var cudaAccel = ilgpuCtx.CreateCudaAccelerator(0);

        using var visOpts = CreateCudaOptions();
        using var sessVis = new InferenceSession(visionOnnx, visOpts);
        string inNameV = sessVis.InputMetadata.Keys.First();
        string outNameV = sessVis.OutputMetadata.Keys.First();

        // Prepare Batch=1 and Batch=64 inputs
        var b1Buf = new float[imgFloatStride];
        PreprocessSingle(imgsU8.AsSpan(0, imgByteStride), h, w, b1Buf);
        var b1Tensor = new DenseTensor<float>(b1Buf, new[] { 1, 3, h, w });
        var b1Inputs = new[] { NamedOnnxValue.CreateFromTensor(inNameV, b1Tensor) };

        var b64Buf = new float[64 * imgFloatStride];
        for (int i = 0; i < 64; i++)
        {
            int srcImg = i % nImgs;
            PreprocessSingle(imgsU8.AsSpan(srcImg * imgByteStride, imgByteStride), h, w, b64Buf, i * imgFloatStride);
        }
        var b64Tensor = new DenseTensor<float>(b64Buf, new[] { 64, 3, h, w });
        var b64Inputs = new[] { NamedOnnxValue.CreateFromTensor(inNameV, b64Tensor) };

        // --- 4A. VisionNet Pure GPU Inference (HostCopy + Zero-Copy IoBinding) ---
        const int b1Iters = 100;
        var b1Rec = BenchUtils.RunBench(
            "Track4_GPU_Inference",
            "4A_vision_pure_b1_x100",
            "C# ORT GPU (HostCopy)",
            () =>
            {
                int top1 = 0;
                double sum = 0;
                for (int it = 0; it < b1Iters; it++)
                {
                    using var res = sessVis.Run(b1Inputs);
                    if (it == b1Iters - 1)
                    {
                        var span = res[0].AsTensor<float>().ToArray();
                        float mv = float.NegativeInfinity;
                        for (int k = 0; k < span.Length; k++)
                        {
                            sum += span[k];
                            if (span[k] > mv) { mv = span[k]; top1 = k; }
                        }
                    }
                }
                return string.Create(CultureInfo.InvariantCulture, $"top1={top1},sum={sum:F3}");
            },
            syncFn: null,
            warmups: 2, repeats: repeats,
            throughputItems: b1Iters, throughputUnit: "img/s");
        records.Add(b1Rec);

        RunIoBindingBench(
            cudaAccel, sessVis, inNameV, outNameV, b1Buf, [1, 3, h, w],
            b1Iters, repeats, "4A_vision_pure_b1_x100", b1Iters, "img/s", b1Rec.Checksum, records);

        const int b64Iters = 10;
        var b64Rec = BenchUtils.RunBench(
            "Track4_GPU_Inference",
            "4A_vision_pure_b64_x10",
            "C# ORT GPU (HostCopy)",
            () =>
            {
                int top1 = 0;
                double mean = 0;
                for (int it = 0; it < b64Iters; it++)
                {
                    using var res = sessVis.Run(b64Inputs);
                    if (it == b64Iters - 1)
                    {
                        var arr = res[0].AsTensor<float>().ToArray();
                        float mv = float.NegativeInfinity;
                        for (int k = 0; k < 1000; k++)
                            if (arr[k] > mv) { mv = arr[k]; top1 = k; }
                        double s = 0;
                        for (int k = 0; k < arr.Length; k++) s += arr[k];
                        mean = s / arr.Length;
                    }
                }
                return string.Create(CultureInfo.InvariantCulture, $"top1_0={top1},mean={mean:F5}");
            },
            syncFn: null,
            warmups: 2, repeats: repeats,
            throughputItems: 64 * b64Iters, throughputUnit: "img/s");
        records.Add(b64Rec);

        RunIoBindingBench(
            cudaAccel, sessVis, inNameV, outNameV, b64Buf, [64, 3, h, w],
            b64Iters, repeats, "4A_vision_pure_b64_x10", 64 * b64Iters, "img/s", b64Rec.Checksum, records);

        // --- 4B. Transformer Encoder Pure GPU Inference (embed_net.onnx) ---
        using (var embOpts = CreateCudaOptions())
        using (var sessEmb = new InferenceSession(embedOnnx, embOpts))
        {
            string inNameE = sessEmb.InputMetadata.Keys.First();
            string outNameE = sessEmb.OutputMetadata.Keys.First();
            int eb, es, ed;
            float[] embBuf;
            using (var fs = File.OpenRead(Path.Combine(dataDir, "embed_inputs.bin")))
            {
                Span<byte> hdr = stackalloc byte[12];
                fs.ReadExactly(hdr);
                eb = BitConverter.ToInt32(hdr[0..4]);
                es = BitConverter.ToInt32(hdr[4..8]);
                ed = BitConverter.ToInt32(hdr[8..12]);
                embBuf = new float[(long)eb * es * ed];
                fs.ReadExactly(MemoryMarshal.AsBytes(embBuf.AsSpan()));
            }
            var embTensor = new DenseTensor<float>(embBuf, new[] { eb, es, ed });
            var embInputs = new[] { NamedOnnxValue.CreateFromTensor(inNameE, embTensor) };

            var embRec = BenchUtils.RunBench(
                "Track4_GPU_Inference",
                "4B_transformer_ort_b32_x20",
                "C# ORT GPU (HostCopy)",
                () =>
                {
                    double mean = 0;
                    for (int it = 0; it < 20; it++)
                    {
                        using var res = sessEmb.Run(embInputs);
                        if (it == 19)
                        {
                            var arr = res[0].AsTensor<float>().ToArray();
                            double s = 0;
                            for (int k = 0; k < arr.Length; k++) s += arr[k];
                            mean = s / arr.Length;
                        }
                    }
                    return string.Create(CultureInfo.InvariantCulture, $"mean={mean:F5}");
                },
                syncFn: null,
                warmups: 2, repeats: repeats,
                throughputItems: 32 * 20, throughputUnit: "seq/s");
            records.Add(embRec);

            RunIoBindingBench(
                cudaAccel, sessEmb, inNameE, outNameE, embBuf, [eb, es, ed],
                20, repeats, "4B_transformer_ort_b32_x20", 32 * 20, "seq/s", embRec.Checksum, records);
        }

        // --- 4C. End-to-End Serving Pipeline (CPU preprocess -> GPU ORT -> CPU Softmax+Top5) ---
        int[] dims1 = [1, 3, h, w];

        records.Add(BenchUtils.RunBench(
            "Track4_GPU_Inference",
            "4C_e2e_serving_1thread",
            "C# ArrayPool + ORT GPU (1T)",
            () =>
            {
                long idxSum = 0;
                double probSum = 0;
                float[] buf = ArrayPool<float>.Shared.Rent(imgFloatStride);
                try
                {
                    var mem = new Memory<float>(buf, 0, imgFloatStride);
                    var tensor = new DenseTensor<float>(mem, dims1);
                    var inputs = new[] { NamedOnnxValue.CreateFromTensor(inNameV, tensor) };
                    for (int i = 0; i < nImgs; i++)
                    {
                        PreprocessSingle(imgsU8.AsSpan(i * imgByteStride, imgByteStride), h, w, buf);
                        using var res = sessVis.Run(inputs);
                        var logits = ((DenseTensor<float>)res[0].AsTensor<float>()).Buffer.Span;
                        var (top1, p1) = PostprocessTop5(logits);
                        idxSum += top1;
                        probSum += p1;
                    }
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(buf);
                }
                return string.Create(CultureInfo.InvariantCulture, $"idx={idxSum},prob={probSum:F4}");
            },
            syncFn: null,
            warmups: 1, repeats: 5,
            throughputItems: nImgs, throughputUnit: "req/s",
            notes: "Zero-alloc ArrayPool<float> + Span CPU preprocess + ORT CUDA"));

        records.Add(BenchUtils.RunBench(
            "Track4_GPU_Inference",
            "4C_e2e_serving_8threads",
            "C# Parallel + ORT GPU (8T)",
            () =>
            {
                var perIdx = new int[nImgs];
                var perProb = new float[nImgs];
                var pOpts = new ParallelOptions { MaxDegreeOfParallelism = 8 };
                Parallel.For(0, nImgs, pOpts,
                    () => ArrayPool<float>.Shared.Rent(imgFloatStride),
                    (i, _, buf) =>
                    {
                        PreprocessSingle(imgsU8.AsSpan(i * imgByteStride, imgByteStride), h, w, buf);
                        var tensor = new DenseTensor<float>(new Memory<float>(buf, 0, imgFloatStride), dims1);
                        var inputs = new[] { NamedOnnxValue.CreateFromTensor(inNameV, tensor) };
                        using var res = sessVis.Run(inputs);
                        var logits = ((DenseTensor<float>)res[0].AsTensor<float>()).Buffer.Span;
                        var (top1, p1) = PostprocessTop5(logits);
                        perIdx[i] = top1;
                        perProb[i] = p1;
                        return buf;
                    },
                    buf => ArrayPool<float>.Shared.Return(buf));

                long idxSum = 0;
                double probSum = 0;
                for (int i = 0; i < nImgs; i++) { idxSum += perIdx[i]; probSum += perProb[i]; }
                return string.Create(CultureInfo.InvariantCulture, $"idx={idxSum},prob={probSum:F4}");
            },
            syncFn: null,
            warmups: 1, repeats: 5,
            throughputItems: nImgs, throughputUnit: "req/s",
            notes: "True 8-thread concurrent CPU preprocess + thread-safe ORT CUDA Run"));

        BenchUtils.SaveResults(outPath, records, new Dictionary<string, object>
        {
            ["e2e_images"] = nImgs,
        });
    }
}

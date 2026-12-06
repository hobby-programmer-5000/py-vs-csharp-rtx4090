using System.Globalization;
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using TorchSharp;

namespace TrackGpu;

public static class Track3GpuDispatch
{
    private const int TinyN = 1024;
    private const int Steps = 10_000;
    private const float Alpha = 0.9999f;
    private const float Beta = 0.0001f;

    private static void TinyStepKernel(Index1D i, ArrayView<float> x, ArrayView<float> y, float a, float b)
    {
        y[i] = x[i] * a + b;
    }

    public static void Run(string outPath, int repeats)
    {
        Console.WriteLine($"=== [C#] Track 3: Tiny GPU Kernel Dispatch ({Steps:N0} launches, N={TinyN}) ===");
        var records = new List<BenchRecord>();

        var initArr = new float[TinyN];
        for (int i = 0; i < TinyN; i++)
            initArr[i] = 2.0f * i / (TinyN - 1);

        string gpuName = "Unknown";

        // 1) C# ILGPU CUDA (10,000 individual kernel launches, O2 + FastMath)
        using (var context = Context.Create(builder => builder.Cuda().Optimize(OptimizationLevel.O2).Math(MathMode.Fast)))
        using (var accelerator = context.CreateCudaAccelerator(0))
        {
            gpuName = accelerator.Name;
            var kernel = accelerator.LoadAutoGroupedStreamKernel<
                Index1D, ArrayView<float>, ArrayView<float>, float, float>(TinyStepKernel);

            using var dInit = accelerator.Allocate1D(initArr);
            using var dA = accelerator.Allocate1D<float>(TinyN);
            using var dB = accelerator.Allocate1D<float>(TinyN);

            records.Add(BenchUtils.RunBench(
                "Track3_GPU_Dispatch",
                "3A_tiny_launch_10k_steps",
                "C# ILGPU CUDA (10k launches)",
                () =>
                {
                    dA.View.CopyFrom(dInit.View);
                    var cur = dA.View;
                    var nxt = dB.View;
                    for (int s = 0; s < Steps; s++)
                    {
                        kernel(TinyN, cur, nxt, Alpha, Beta);
                        (cur, nxt) = (nxt, cur);
                    }
                    accelerator.Synchronize();
                    float[] host = dA.GetAsArray1D(); // Steps is even -> result in dA
                    double mean = 0;
                    for (int i = 0; i < host.Length; i++) mean += host[i];
                    return string.Create(CultureInfo.InvariantCulture, $"mean={mean / host.Length:F5}");
                },
                accelerator.Synchronize,
                warmups: 2, repeats: repeats,
                throughputItems: Steps, throughputUnit: "steps/s",
                notes: "10k individual C# -> CUDA PTX kernel launches"));
        }

        // 2) C# TorchSharp CUDA Eager (10,000 steps = 20,000 tiny libtorch dispatches)
        if (torch.cuda.is_available())
        {
            using var outerScope = torch.NewDisposeScope();
            var initGpu = torch.tensor(initArr, device: torch.CUDA);

            records.Add(BenchUtils.RunBench(
                "Track3_GPU_Dispatch",
                "3A_tiny_launch_10k_steps",
                "C# TorchSharp Eager (20k ops)",
                () =>
                {
                    using var runScope = torch.NewDisposeScope();
                    var buf = initGpu.clone();
                    for (int s = 0; s < Steps; s++)
                    {
                        buf = buf.mul_(Alpha);
                        buf = buf.add_(Beta);
                        if ((s & 255) == 255)
                        {
                            buf.MoveToOuterDisposeScope();
                            runScope.DisposeEverythingBut(buf);
                        }
                    }
                    double mean = buf.mean().ToDouble();
                    return string.Create(CultureInfo.InvariantCulture, $"mean={mean:F5}");
                },
                () => torch.cuda.synchronize(),
                warmups: 2, repeats: repeats,
                throughputItems: Steps, throughputUnit: "steps/s",
                notes: "10k steps of buf.mul_(0.9999).add_(0.0001) with explicit Dispose"));
        }

        BenchUtils.SaveResults(outPath, records, new Dictionary<string, object>
        {
            ["gpu"] = gpuName,
            ["steps"] = Steps,
            ["vector_n"] = TinyN,
        });
    }
}

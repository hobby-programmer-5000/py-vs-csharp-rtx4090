using System.Globalization;

namespace TrackGpu;

internal static class Program
{
    public static void Main(string[] args)
    {
        int track = 2;
        string dataDir = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "data"));
        string outPath = "";
        int repeats = -1;

        for (int i = 0; i < args.Length; i++)
        {
            if (args[i] == "--track" && i + 1 < args.Length) track = int.Parse(args[++i], CultureInfo.InvariantCulture);
            else if (args[i] == "--data-dir" && i + 1 < args.Length) dataDir = args[++i];
            else if (args[i] == "--out" && i + 1 < args.Length) outPath = args[++i];
            else if (args[i] == "--repeats" && i + 1 < args.Length) repeats = int.Parse(args[++i], CultureInfo.InvariantCulture);
        }

        string resultsDir = Path.GetFullPath(Path.Combine(dataDir, "..", "results"));

        switch (track)
        {
            case 2:
                Track2GpuKernel.Run(
                    dataDir,
                    string.IsNullOrEmpty(outPath) ? Path.Combine(resultsDir, "cs_track2_gpu_kernel.json") : outPath,
                    repeats > 0 ? repeats : 15);
                break;
            case 3:
                Track3GpuDispatch.Run(
                    string.IsNullOrEmpty(outPath) ? Path.Combine(resultsDir, "cs_track3_gpu_dispatch.json") : outPath,
                    repeats > 0 ? repeats : 7);
                break;
            case 4:
                Track4GpuInference.Run(
                    dataDir,
                    string.IsNullOrEmpty(outPath) ? Path.Combine(resultsDir, "cs_track4_gpu_inference.json") : outPath,
                    repeats > 0 ? repeats : 10);
                break;
            case 5:
                Track5GpuTraining.Run(
                    dataDir,
                    string.IsNullOrEmpty(outPath) ? Path.Combine(resultsDir, "cs_track5_gpu_training.json") : outPath,
                    repeats > 0 ? repeats : 5);
                break;
            default:
                throw new ArgumentException($"Unsupported --track {track}. Expected 2, 3, 4, or 5.");
        }
    }
}

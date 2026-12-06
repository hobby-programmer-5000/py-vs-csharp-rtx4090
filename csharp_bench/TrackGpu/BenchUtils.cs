using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace TrackGpu;

public sealed record BenchRecord(
    [property: JsonPropertyName("track")] string Track,
    [property: JsonPropertyName("workload")] string Workload,
    [property: JsonPropertyName("language")] string Language,
    [property: JsonPropertyName("implementation")] string Implementation,
    [property: JsonPropertyName("median_ms")] double MedianMs,
    [property: JsonPropertyName("mean_ms")] double MeanMs,
    [property: JsonPropertyName("p95_ms")] double P95Ms,
    [property: JsonPropertyName("min_ms")] double MinMs,
    [property: JsonPropertyName("cold_start_ms")] double ColdStartMs,
    [property: JsonPropertyName("throughput_value")] double ThroughputValue,
    [property: JsonPropertyName("throughput_unit")] string ThroughputUnit,
    [property: JsonPropertyName("peak_ram_mb")] double PeakRamMb,
    [property: JsonPropertyName("peak_vram_mb")] double PeakVramMb,
    [property: JsonPropertyName("checksum")] string Checksum,
    [property: JsonPropertyName("notes")] string Notes);

public static class BenchUtils
{
    public static double GetPeakRamMb()
    {
        if (OperatingSystem.IsLinux() && File.Exists("/proc/self/status"))
        {
            foreach (var line in File.ReadLines("/proc/self/status"))
            {
                if (line.StartsWith("VmHWM:", StringComparison.Ordinal))
                {
                    var parts = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
                    if (parts.Length >= 2 && double.TryParse(parts[1], CultureInfo.InvariantCulture, out double kb))
                        return kb / 1024.0;
                }
            }
        }
        return Process.GetCurrentProcess().PeakWorkingSet64 / (1024.0 * 1024.0);
    }

    public static double QueryNvidiaSmiProcessVramMb()
    {
        try
        {
            int pid = Environment.ProcessId;
            var psi = new ProcessStartInfo("nvidia-smi", "--query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits")
            {
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false
            };
            using var p = Process.Start(psi);
            if (p is null) return 0.0;
            string output = p.StandardOutput.ReadToEnd();
            p.WaitForExit(2000);
            foreach (var line in output.Split('\n', StringSplitOptions.RemoveEmptyEntries))
            {
                var parts = line.Split(',');
                if (parts.Length >= 2
                    && int.TryParse(parts[0].Trim(), out int rowPid) && rowPid == pid
                    && double.TryParse(parts[1].Trim(), CultureInfo.InvariantCulture, out double mb))
                {
                    return mb;
                }
            }
        }
        catch
        {
            // Ignore when nvidia-smi is unavailable
        }
        return 0.0;
    }

    public static BenchRecord RunBench(
        string track,
        string workload,
        string implementation,
        Func<string> fn,
        Action? syncFn,
        int warmups,
        int repeats,
        double throughputItems,
        string throughputUnit,
        string notes = "",
        Action? preIterFn = null)
    {
        syncFn?.Invoke();
        var sw = Stopwatch.StartNew();
        string res = fn();
        syncFn?.Invoke();
        sw.Stop();
        double coldMs = sw.Elapsed.TotalMilliseconds;

        var warmSw = Stopwatch.StartNew();
        int warmCount = 1;
        while (warmCount < warmups || (warmSw.ElapsedMilliseconds < 400 && warmCount < 35))
        {
            preIterFn?.Invoke();
            res = fn();
            syncFn?.Invoke();
            warmCount++;
        }

        double peakVram = QueryNvidiaSmiProcessVramMb();
        var times = new double[repeats];
        for (int r = 0; r < repeats; r++)
        {
            preIterFn?.Invoke();
            syncFn?.Invoke();
            sw.Restart();
            res = fn();
            syncFn?.Invoke();
            sw.Stop();
            times[r] = sw.Elapsed.TotalMilliseconds;
        }

        peakVram = Math.Max(peakVram, QueryNvidiaSmiProcessVramMb());

        Array.Sort(times);
        double med = repeats % 2 == 1 ? times[repeats / 2] : 0.5 * (times[repeats / 2 - 1] + times[repeats / 2]);
        double mean = times.Average();
        int p95Idx = Math.Min(repeats - 1, (int)Math.Round(0.95 * (repeats - 1)));
        double p95 = times[p95Idx];
        double min = times[0];
        double tput = (throughputItems > 0 && med > 0) ? throughputItems / (med / 1000.0) : 0;
        double ram = GetPeakRamMb();

        var rec = new BenchRecord(
            track, workload, "C#", implementation,
            Math.Round(med, 3), Math.Round(mean, 3), Math.Round(p95, 3), Math.Round(min, 3),
            Math.Round(coldMs, 3), Math.Round(tput, 2), throughputUnit,
            Math.Round(ram, 1), Math.Round(peakVram, 1), res, notes);

        Console.WriteLine(
            $"  [{track}] {workload,-34} | {implementation,-28} | med={med,8:F2} ms | cold={coldMs,8:F1} ms | tput={tput,10:F1} {throughputUnit} | vram={peakVram,6:F0}MB | chk={res}");
        return rec;
    }

    public static void SaveResults(string outPath, List<BenchRecord> records, Dictionary<string, object> extraMeta)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(outPath)!);
        var meta = new Dictionary<string, object>
        {
            ["dotnet_version"] = Environment.Version.ToString(),
            ["os"] = RuntimeInformation.OSDescription,
            ["cpu_count"] = Environment.ProcessorCount,
        };
        foreach (var kv in extraMeta) meta[kv.Key] = kv.Value;

        var payload = new Dictionary<string, object>
        {
            ["meta"] = meta,
            ["records"] = records,
        };
        var opts = new JsonSerializerOptions { WriteIndented = true };
        File.WriteAllText(outPath, JsonSerializer.Serialize(payload, opts));
        Console.WriteLine($"Saved {records.Count} records -> {outPath}");
    }

    public static (float[] data, int rows, int cols) LoadF32Matrix(string path)
    {
        using var fs = File.OpenRead(path);
        Span<byte> hdr = stackalloc byte[8];
        fs.ReadExactly(hdr);
        int rows = BitConverter.ToInt32(hdr[0..4]);
        int cols = BitConverter.ToInt32(hdr[4..8]);
        var data = new float[(long)rows * cols];
        fs.ReadExactly(MemoryMarshal.AsBytes(data.AsSpan()));
        return (data, rows, cols);
    }

    public static (float[] S, float[] K, float[] T, float[] r, float[] v) LoadBlackScholes(string path)
    {
        using var fs = File.OpenRead(path);
        Span<byte> hdr = stackalloc byte[4];
        fs.ReadExactly(hdr);
        int n = BitConverter.ToInt32(hdr);
        var S = new float[n];
        var K = new float[n];
        var T = new float[n];
        var r = new float[n];
        var v = new float[n];
        fs.ReadExactly(MemoryMarshal.AsBytes(S.AsSpan()));
        fs.ReadExactly(MemoryMarshal.AsBytes(K.AsSpan()));
        fs.ReadExactly(MemoryMarshal.AsBytes(T.AsSpan()));
        fs.ReadExactly(MemoryMarshal.AsBytes(r.AsSpan()));
        fs.ReadExactly(MemoryMarshal.AsBytes(v.AsSpan()));
        return (S, K, T, r, v);
    }

    public static (byte[] data, int n, int h, int w, int c) LoadUint8Images(string path)
    {
        using var fs = File.OpenRead(path);
        Span<byte> hdr = stackalloc byte[16];
        fs.ReadExactly(hdr);
        int n = BitConverter.ToInt32(hdr[0..4]);
        int h = BitConverter.ToInt32(hdr[4..8]);
        int w = BitConverter.ToInt32(hdr[8..12]);
        int c = BitConverter.ToInt32(hdr[12..16]);
        var data = new byte[(long)n * h * w * c];
        fs.ReadExactly(data);
        return (data, n, h, w, c);
    }
}

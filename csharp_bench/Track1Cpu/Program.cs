using System.Buffers;
using System.Diagnostics;
using System.Globalization;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.RegularExpressions;
using System.Threading.Channels;

namespace Track1Cpu;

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

public sealed record BenchMeta(
    [property: JsonPropertyName("dotnet_version")] string DotnetVersion,
    [property: JsonPropertyName("runtime_mode")] string RuntimeMode,
    [property: JsonPropertyName("os")] string Os,
    [property: JsonPropertyName("cpu_count")] int CpuCount,
    [property: JsonPropertyName("ndjson_lines")] int NdjsonLines,
    [property: JsonPropertyName("rag_corpus")] int RagCorpus,
    [property: JsonPropertyName("rag_dim")] int RagDim,
    [property: JsonPropertyName("rag_queries")] int RagQueries,
    [property: JsonPropertyName("graph_nodes")] int GraphNodes,
    [property: JsonPropertyName("graph_edges")] int GraphEdges,
    [property: JsonPropertyName("pipe_chunks")] int PipeChunks);

public sealed record OutputPayload(
    [property: JsonPropertyName("meta")] BenchMeta Meta,
    [property: JsonPropertyName("records")] List<BenchRecord> Records);

public sealed class LogEvent
{
    [JsonPropertyName("id")] public int Id { get; set; }
    [JsonPropertyName("ts")] public long Ts { get; set; }
    [JsonPropertyName("service")] public string Service { get; set; } = "";
    [JsonPropertyName("level")] public string Level { get; set; } = "";
    [JsonPropertyName("latency_ms")] public double LatencyMs { get; set; }
    [JsonPropertyName("bytes")] public long Bytes { get; set; }
    [JsonPropertyName("user_id")] public int UserId { get; set; }
    [JsonPropertyName("region")] public string Region { get; set; } = "";
    [JsonPropertyName("ok")] public bool Ok { get; set; }
}

[JsonSourceGenerationOptions(WriteIndented = true)]
[JsonSerializable(typeof(OutputPayload))]
[JsonSerializable(typeof(BenchRecord))]
[JsonSerializable(typeof(BenchMeta))]
[JsonSerializable(typeof(LogEvent))]
internal partial class BenchJsonCtx : JsonSerializerContext;

internal static partial class LogPatterns
{
    [GeneratedRegex("\"service\":\"([a-z]+)\",\"level\":\"(WARN|ERROR)\",\"latency_ms\":([0-9]+\\.[0-9]+),\"bytes\":([0-9]+),\"user_id\":([0-9]+)", RegexOptions.CultureInvariant)]
    public static partial Regex WarnErrorRegex();
}

internal struct ServiceAgg
{
    public int Count;
    public double LatSum;
    public double LatMax;
    public long ByteSum;
}

internal struct MinHeapDijkstra
{
    private double[] _dist;
    private int[] _node;
    public int Count;

    public MinHeapDijkstra(int initialCapacity)
    {
        _dist = new double[initialCapacity];
        _node = new int[initialCapacity];
        Count = 0;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void Push(double d, int n)
    {
        if (Count == _dist.Length)
        {
            int next = _dist.Length * 2;
            Array.Resize(ref _dist, next);
            Array.Resize(ref _node, next);
        }
        int pos = Count++;
        while (pos > 0)
        {
            int parent = (pos - 1) >> 1;
            if (d >= _dist[parent]) break;
            _dist[pos] = _dist[parent];
            _node[pos] = _node[parent];
            pos = parent;
        }
        _dist[pos] = d;
        _node[pos] = n;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public (double d, int n) Pop()
    {
        double resD = _dist[0];
        int resN = _node[0];
        int last = --Count;
        if (last > 0)
        {
            double ld = _dist[last];
            int ln = _node[last];
            int pos = 0;
            while (true)
            {
                int left = (pos << 1) + 1;
                if (left >= last) break;
                int right = left + 1;
                int best = (right < last && _dist[right] < _dist[left]) ? right : left;
                if (ld <= _dist[best]) break;
                _dist[pos] = _dist[best];
                _node[pos] = _node[best];
                pos = best;
            }
            _dist[pos] = ld;
            _node[pos] = ln;
        }
        return (resD, resN);
    }
}

internal static class Program
{
    private static readonly string[] Services = ["auth", "billing", "search", "recommend", "gateway", "media", "ingest", "notify"];
    private static readonly byte[] PropService = "service"u8.ToArray();
    private static readonly byte[] PropLevel = "level"u8.ToArray();
    private static readonly byte[] PropLatency = "latency_ms"u8.ToArray();
    private static readonly byte[] PropBytes = "bytes"u8.ToArray();
    private static readonly byte[] ValWarn = "WARN"u8.ToArray();
    private static readonly byte[] ValError = "ERROR"u8.ToArray();

    // SIMD-accelerated SearchValues<char> for 1D Custom Tokenizer (matches Python DELIM_TABLE exactly)
    private static readonly char[] TokenDelimChars = "{}\":,\n\r \t.".ToCharArray();
    private static readonly SearchValues<char> TokenDelims = SearchValues.Create(TokenDelimChars);

    private static int MapServiceUtf8(ReadOnlySpan<byte> s) => s.Length switch
    {
        4 when s[0] == (byte)'a' => 0,
        7 when s[0] == (byte)'b' => 1,
        6 when s[0] == (byte)'s' => 2,
        9 when s[0] == (byte)'r' => 3,
        7 when s[0] == (byte)'g' => 4,
        5 when s[0] == (byte)'m' => 5,
        6 when s[0] == (byte)'i' => 6,
        6 when s[0] == (byte)'n' => 7,
        _ => 0
    };

    // --- 1A: NDJSON Parse & Aggregate ---
    private static string BenchNdjsonSourceGen(byte[] rawBytes)
    {
        var agg = new Dictionary<string, ServiceAgg>(16, StringComparer.Ordinal);
        ReadOnlySpan<byte> span = rawBytes;
        int pos = 0;

        while (pos < span.Length)
        {
            int nl = span[pos..].IndexOf((byte)'\n');
            ReadOnlySpan<byte> line = nl >= 0 ? span.Slice(pos, nl) : span[pos..];
            pos = nl >= 0 ? pos + nl + 1 : span.Length;
            if (line.Length > 0 && line[^1] == (byte)'\r') line = line[..^1];
            if (line.IsEmpty) continue;

            var ev = JsonSerializer.Deserialize(line, BenchJsonCtx.Default.LogEvent)!;
            if (ev.Level is "WARN" or "ERROR" || ev.LatencyMs > 250.0)
            {
                ref var entry = ref CollectionsMarshal.GetValueRefOrAddDefault(agg, ev.Service, out _);
                entry.Count++;
                entry.LatSum += ev.LatencyMs;
                if (ev.LatencyMs > entry.LatMax) entry.LatMax = ev.LatencyMs;
                entry.ByteSum += ev.Bytes;
            }
        }

        int totCnt = 0;
        long totBytes = 0;
        double totLat = 0;
        foreach (var kv in agg)
        {
            totCnt += kv.Value.Count;
            totBytes += kv.Value.ByteSum;
            totLat += kv.Value.LatSum;
        }
        return string.Create(CultureInfo.InvariantCulture, $"cnt={totCnt},bytes={totBytes},lat={totLat:F2}");
    }

    private static string BenchNdjsonZeroAlloc(byte[] rawBytes)
    {
        Span<ServiceAgg> agg = stackalloc ServiceAgg[Services.Length];
        ReadOnlySpan<byte> span = rawBytes;
        int pos = 0;

        while (pos < span.Length)
        {
            int nl = span[pos..].IndexOf((byte)'\n');
            ReadOnlySpan<byte> line = nl >= 0 ? span.Slice(pos, nl) : span[pos..];
            pos = nl >= 0 ? pos + nl + 1 : span.Length;
            if (line.Length > 0 && line[^1] == (byte)'\r') line = line[..^1];
            if (line.IsEmpty) continue;

            var reader = new Utf8JsonReader(line);
            int svcIdx = 0;
            bool isWarnOrErr = false;
            double lat = 0;
            long bytes = 0;

            while (reader.Read())
            {
                if (reader.TokenType != JsonTokenType.PropertyName) continue;
                ReadOnlySpan<byte> prop = reader.ValueSpan;
                if (!reader.Read()) break;

                if (prop.SequenceEqual(PropService))
                    svcIdx = MapServiceUtf8(reader.ValueSpan);
                else if (prop.SequenceEqual(PropLevel))
                    isWarnOrErr = reader.ValueSpan.SequenceEqual(ValWarn) || reader.ValueSpan.SequenceEqual(ValError);
                else if (prop.SequenceEqual(PropLatency))
                    lat = reader.GetDouble();
                else if (prop.SequenceEqual(PropBytes))
                    bytes = reader.GetInt64();
            }

            if (isWarnOrErr || lat > 250.0)
            {
                ref var entry = ref agg[svcIdx];
                entry.Count++;
                entry.LatSum += lat;
                if (lat > entry.LatMax) entry.LatMax = lat;
                entry.ByteSum += bytes;
            }
        }

        int totCnt = 0;
        long totBytes = 0;
        double totLat = 0;
        for (int i = 0; i < agg.Length; i++)
        {
            totCnt += agg[i].Count;
            totBytes += agg[i].ByteSum;
            totLat += agg[i].LatSum;
        }
        return string.Create(CultureInfo.InvariantCulture, $"cnt={totCnt},bytes={totBytes},lat={totLat:F2}");
    }

    // --- 1B: Regex Log Extract ---
    private static string BenchRegexScan(string text)
    {
        var rx = LogPatterns.WarnErrorRegex();
        int matched = 0;
        long byteSum = 0;
        long uidXor = 0;
        foreach (Match m in rx.Matches(text))
        {
            matched++;
            byteSum += long.Parse(m.Groups[4].ValueSpan, CultureInfo.InvariantCulture);
            uidXor ^= long.Parse(m.Groups[5].ValueSpan, CultureInfo.InvariantCulture);
        }
        return string.Create(CultureInfo.InvariantCulture, $"cnt={matched},bytes={byteSum},xor={uidXor}");
    }

    private static string BenchRegexScanZeroAlloc(string text)
    {
        var rx = LogPatterns.WarnErrorRegex();
        ReadOnlySpan<char> span = text.AsSpan();
        int matched = 0;
        long byteSum = 0;
        long uidXor = 0;

        ReadOnlySpan<char> bytesKey = "\"bytes\":";
        ReadOnlySpan<char> uidKey = "\"user_id\":";

        foreach (ValueMatch vm in rx.EnumerateMatches(span))
        {
            matched++;
            ReadOnlySpan<char> slice = span.Slice(vm.Index, vm.Length);
            int bPos = slice.IndexOf(bytesKey) + bytesKey.Length;
            int bEnd = slice[bPos..].IndexOf(',');
            byteSum += long.Parse(slice.Slice(bPos, bEnd), CultureInfo.InvariantCulture);

            int uPos = slice.IndexOf(uidKey) + uidKey.Length;
            uidXor ^= long.Parse(slice[uPos..], CultureInfo.InvariantCulture);
        }
        return string.Create(CultureInfo.InvariantCulture, $"cnt={matched},bytes={byteSum},xor={uidXor}");
    }

    // --- 1C: RAG Cosine Top-10 ---
    private static (float[] data, int rows, int cols) LoadF32Matrix(string path)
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

    private static string BenchRagTensorPrimitives(float[] corpus, int n, float[] queries, int qCount, int d, int k)
    {
        var qIdxSums = new long[qCount];
        var qScoreSums = new double[qCount];

        Parallel.For(0, qCount, q =>
        {
            Span<float> topV = stackalloc float[k];
            Span<int> topI = stackalloc int[k];
            topV.Fill(-1e30f);
            topI.Fill(-1);
            int minPos = 0;
            float minVal = -1e30f;

            ReadOnlySpan<float> qVec = queries.AsSpan(q * d, d);
            for (int i = 0; i < n; i++)
            {
                float dot = TensorPrimitives.Dot(corpus.AsSpan(i * d, d), qVec);
                if (dot > minVal)
                {
                    topV[minPos] = dot;
                    topI[minPos] = i;
                    int mp = 0;
                    float mv = topV[0];
                    for (int m = 1; m < k; m++)
                    {
                        if (topV[m] < mv) { mv = topV[m]; mp = m; }
                    }
                    minPos = mp;
                    minVal = mv;
                }
            }

            long isum = 0;
            double ssum = 0;
            for (int m = 0; m < k; m++) { isum += topI[m]; ssum += topV[m]; }
            qIdxSums[q] = isum;
            qScoreSums[q] = ssum;
        });

        long totalIdx = 0;
        double totalScore = 0;
        for (int q = 0; q < qCount; q++) { totalIdx += qIdxSums[q]; totalScore += qScoreSums[q]; }
        return string.Create(CultureInfo.InvariantCulture, $"idx={totalIdx},score={totalScore:F4}");
    }

    private static string BenchRagCacheBlocked(float[] corpus, int n, float[] queries, int qCount, int d, int k)
    {
        int workers = Math.Max(1, Environment.ProcessorCount);
        int chunkSize = (n + workers - 1) / workers;
        var partVals = new float[workers][];
        var partIdxs = new int[workers][];

        Parallel.For(0, workers, w =>
        {
            int start = w * chunkSize;
            int end = Math.Min(n, start + chunkSize);
            var localV = new float[qCount * k];
            var localI = new int[qCount * k];
            var minPos = new int[qCount];
            var minVal = new float[qCount];
            Array.Fill(localV, -1e30f);
            Array.Fill(localI, -1);
            Array.Fill(minVal, -1e30f);

            const int tileN = 256;
            for (int iBase = start; iBase < end; iBase += tileN)
            {
                int iLimit = Math.Min(end, iBase + tileN);
                for (int q = 0; q < qCount; q++)
                {
                    ReadOnlySpan<float> qVec = queries.AsSpan(q * d, d);
                    int qOff = q * k;
                    int mp = minPos[q];
                    float mv = minVal[q];

                    for (int i = iBase; i < iLimit; i++)
                    {
                        float dot = TensorPrimitives.Dot(corpus.AsSpan(i * d, d), qVec);
                        if (dot > mv)
                        {
                            localV[qOff + mp] = dot;
                            localI[qOff + mp] = i;
                            int nmp = 0;
                            float nmv = localV[qOff];
                            for (int m = 1; m < k; m++)
                            {
                                float cur = localV[qOff + m];
                                if (cur < nmv) { nmv = cur; nmp = m; }
                            }
                            mp = nmp;
                            mv = nmv;
                        }
                    }
                    minPos[q] = mp;
                    minVal[q] = mv;
                }
            }

            partVals[w] = localV;
            partIdxs[w] = localI;
        });

        long totalIdx = 0;
        double totalScore = 0;
        Span<float> topV = stackalloc float[k];
        Span<int> topI = stackalloc int[k];

        for (int q = 0; q < qCount; q++)
        {
            topV.Fill(-1e30f);
            topI.Fill(-1);
            int mp = 0;
            float mv = -1e30f;
            int qOff = q * k;

            for (int w = 0; w < workers; w++)
            {
                var lv = partVals[w];
                var li = partIdxs[w];
                for (int m = 0; m < k; m++)
                {
                    int candIdx = li[qOff + m];
                    if (candIdx < 0) continue;
                    float candV = lv[qOff + m];
                    if (candV > mv)
                    {
                        topV[mp] = candV;
                        topI[mp] = candIdx;
                        int nmp = 0;
                        float nmv = topV[0];
                        for (int j = 1; j < k; j++)
                            if (topV[j] < nmv) { nmv = topV[j]; nmp = j; }
                        mp = nmp;
                        mv = nmv;
                    }
                }
            }
            for (int m = 0; m < k; m++) { totalIdx += topI[m]; totalScore += topV[m]; }
        }
        return string.Create(CultureInfo.InvariantCulture, $"idx={totalIdx},score={totalScore:F4}");
    }

    // --- 1D (R3b): Custom Tokenizer & Vocab Frequency Counting ---
    private static string BenchTokenizerStandard(string text)
    {
        var counts = new Dictionary<string, int>(131072, StringComparer.Ordinal);
        string[] tokens = text.Split(TokenDelimChars, StringSplitOptions.RemoveEmptyEntries);
        foreach (string tok in tokens)
        {
            ref int c = ref CollectionsMarshal.GetValueRefOrAddDefault(counts, tok, out _);
            c++;
        }
        int topCnt = 0;
        foreach (var kv in counts)
            if (kv.Value > topCnt) topCnt = kv.Value;

        return string.Create(CultureInfo.InvariantCulture, $"toks={tokens.Length},vocab={counts.Count},top={topCnt}");
    }

    private static string BenchTokenizerSearchValues(string text)
    {
        var counts = new Dictionary<string, int>(131072, StringComparer.Ordinal);
        var lookup = counts.GetAlternateLookup<ReadOnlySpan<char>>();
        ReadOnlySpan<char> span = text.AsSpan();
        long totalToks = 0;

        while (!span.IsEmpty)
        {
            int start = span.IndexOfAnyExcept(TokenDelims);
            if (start < 0) break;
            span = span[start..];

            int end = span.IndexOfAny(TokenDelims);
            ReadOnlySpan<char> tok = end >= 0 ? span[..end] : span;
            span = end >= 0 ? span[(end + 1)..] : ReadOnlySpan<char>.Empty;

            ref int c = ref CollectionsMarshal.GetValueRefOrAddDefault(lookup, tok, out _);
            c++;
            totalToks++;
        }

        int topCnt = 0;
        foreach (var kv in counts)
            if (kv.Value > topCnt) topCnt = kv.Value;

        return string.Create(CultureInfo.InvariantCulture, $"toks={totalToks},vocab={counts.Count},top={topCnt}");
    }

    // --- 1E (R4): Large CSR Graph Dijkstra Shortest Paths ---
    private static (int[] indptr, int[] indices, float[] weights) LoadCsrGraph(string path)
    {
        using var fs = File.OpenRead(path);
        Span<byte> hdr = stackalloc byte[8];
        fs.ReadExactly(hdr);
        int nNodes = BitConverter.ToInt32(hdr[0..4]);
        int nEdges = BitConverter.ToInt32(hdr[4..8]);
        var indptr = new int[nNodes + 1];
        var indices = new int[nEdges];
        var weights = new float[nEdges];
        fs.ReadExactly(MemoryMarshal.AsBytes(indptr.AsSpan()));
        fs.ReadExactly(MemoryMarshal.AsBytes(indices.AsSpan()));
        fs.ReadExactly(MemoryMarshal.AsBytes(weights.AsSpan()));
        return (indptr, indices, weights);
    }

    private static string BenchDijkstraPriorityQueue(int[] indptr, int[] indices, float[] weights)
    {
        int n = indptr.Length - 1;
        var dist = new double[n];
        Array.Fill(dist, double.PositiveInfinity);
        dist[0] = 0.0;

        var pq = new PriorityQueue<int, double>(n);
        pq.Enqueue(0, 0.0);

        while (pq.TryDequeue(out int u, out double d))
        {
            if (d > dist[u]) continue;
            int start = indptr[u];
            int end = indptr[u + 1];
            for (int e = start; e < end; e++)
            {
                int v = indices[e];
                double nd = d + weights[e];
                if (nd < dist[v])
                {
                    dist[v] = nd;
                    pq.Enqueue(v, nd);
                }
            }
        }

        int reach = 0;
        double sum = 0;
        for (int i = 0; i < n; i++)
        {
            if (!double.IsPositiveInfinity(dist[i]))
            {
                reach++;
                sum += dist[i];
            }
        }
        return string.Create(CultureInfo.InvariantCulture, $"reach={reach},sum={sum:F2}");
    }

    private static string BenchDijkstraCustomHeap(int[] indptr, int[] indices, float[] weights)
    {
        int n = indptr.Length - 1;
        var dist = new double[n];
        Array.Fill(dist, double.PositiveInfinity);
        dist[0] = 0.0;

        var heap = new MinHeapDijkstra(n * 2);
        heap.Push(0.0, 0);

        while (heap.Count > 0)
        {
            var (d, u) = heap.Pop();
            if (d > dist[u]) continue;
            int start = indptr[u];
            int end = indptr[u + 1];
            for (int e = start; e < end; e++)
            {
                int v = indices[e];
                double nd = d + weights[e];
                if (nd < dist[v])
                {
                    dist[v] = nd;
                    heap.Push(nd, v);
                }
            }
        }

        int reach = 0;
        double sum = 0;
        for (int i = 0; i < n; i++)
        {
            if (!double.IsPositiveInfinity(dist[i]))
            {
                reach++;
                sum += dist[i];
            }
        }
        return string.Create(CultureInfo.InvariantCulture, $"reach={reach},sum={sum:F2}");
    }

    // --- 1F (R5): Multi-Core & Async Producer-Consumer Pipeline ---
    private static (byte[] raw, int nChunks, int chunkSize) LoadPipelineChunks(string path)
    {
        using var fs = File.OpenRead(path);
        Span<byte> hdr = stackalloc byte[8];
        fs.ReadExactly(hdr);
        int nChunks = BitConverter.ToInt32(hdr[0..4]);
        int chunkSize = BitConverter.ToInt32(hdr[4..8]);
        var raw = new byte[(long)nChunks * chunkSize];
        fs.ReadExactly(raw);
        return (raw, nChunks, chunkSize);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static ulong HashChunk(ReadOnlySpan<byte> chunk)
    {
        ulong h = 14695981039346656037UL;
        const ulong prime = 1099511628211UL;
        int len = chunk.Length;
        for (int i = 0; i < len; i += 4)
            h = (h ^ chunk[i]) * prime;
        for (int i = 1; i < len; i += 4)
            h = (h ^ chunk[i]) * prime;
        return h;
    }

    private static string BenchPipelineParallelFor(byte[] raw, int nChunks, int chunkSize, int workers)
    {
        var results = new ulong[nChunks];
        Parallel.For(0, nChunks, new ParallelOptions { MaxDegreeOfParallelism = workers }, i =>
        {
            results[i] = HashChunk(raw.AsSpan(i * chunkSize, chunkSize));
        });
        ulong xor = 0;
        for (int i = 0; i < nChunks; i++) xor ^= results[i];
        return string.Create(CultureInfo.InvariantCulture, $"cnt={nChunks},xor={xor:x16}");
    }

    private static string BenchPipelineChannelAsync(byte[] raw, int nChunks, int chunkSize, int workers)
    {
        var ch = Channel.CreateBounded<int>(new BoundedChannelOptions(256)
        {
            SingleWriter = true,
            SingleReader = false,
            FullMode = BoundedChannelFullMode.Wait,
        });

        var writer = ch.Writer;
        var reader = ch.Reader;

        var producer = Task.Run(async () =>
        {
            for (int i = 0; i < nChunks; i++)
                await writer.WriteAsync(i).ConfigureAwait(false);
            writer.Complete();
        });

        var consumers = new Task<ulong>[workers];
        for (int w = 0; w < workers; w++)
        {
            consumers[w] = Task.Run(async () =>
            {
                ulong localXor = 0;
                await foreach (int idx in reader.ReadAllAsync().ConfigureAwait(false))
                    localXor ^= HashChunk(raw.AsSpan(idx * chunkSize, chunkSize));
                return localXor;
            });
        }

        Task.WaitAll(consumers);
        producer.GetAwaiter().GetResult();

        ulong xor = 0;
        for (int w = 0; w < workers; w++) xor ^= consumers[w].Result;
        return string.Create(CultureInfo.InvariantCulture, $"cnt={nChunks},xor={xor:x16}");
    }

    private static double GetPeakRamMb()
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

    private static BenchRecord RunBench(
        string workload,
        string implementation,
        Func<string> fn,
        int warmups,
        int repeats,
        double throughputItems,
        string throughputUnit,
        string notes = "")
    {
        var sw = Stopwatch.StartNew();
        string res = fn();
        sw.Stop();
        double coldMs = sw.Elapsed.TotalMilliseconds;

        var warmSw = Stopwatch.StartNew();
        int warmCount = 1;
        while (warmCount < warmups || (warmSw.ElapsedMilliseconds < 500 && warmCount < 35))
        {
            res = fn();
            warmCount++;
        }

        var times = new double[repeats];
        for (int r = 0; r < repeats; r++)
        {
            sw.Restart();
            res = fn();
            sw.Stop();
            times[r] = sw.Elapsed.TotalMilliseconds;
        }

        Array.Sort(times);
        double med = repeats % 2 == 1 ? times[repeats / 2] : 0.5 * (times[repeats / 2 - 1] + times[repeats / 2]);
        double mean = times.Average();
        int p95Idx = Math.Min(repeats - 1, (int)Math.Round(0.95 * (repeats - 1)));
        double p95 = times[p95Idx];
        double min = times[0];
        double tput = (throughputItems > 0 && med > 0) ? throughputItems / (med / 1000.0) : 0;
        double ram = GetPeakRamMb();

        var rec = new BenchRecord(
            "Track1_CPU", workload, "C#", implementation,
            Math.Round(med, 3), Math.Round(mean, 3), Math.Round(p95, 3), Math.Round(min, 3),
            Math.Round(coldMs, 3), Math.Round(tput, 2), throughputUnit,
            Math.Round(ram, 1), 0.0, res, notes);

        Console.WriteLine(
            $"  [Track1_CPU] {workload,-34} | {implementation,-30} | med={med,8:F2} ms | cold={coldMs,8:F1} ms | tput={tput,10:F1} {throughputUnit} | chk={res}");
        return rec;
    }

    public static void Main(string[] args)
    {
        string dataDir = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "data"));
        string outPath = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "results", "cs_track1_cpu.json"));
        string tag = "JIT";
        int repeats = 5;

        for (int i = 0; i < args.Length; i++)
        {
            if (args[i] == "--data-dir" && i + 1 < args.Length) dataDir = args[++i];
            else if (args[i] == "--out" && i + 1 < args.Length) outPath = args[++i];
            else if (args[i] == "--tag" && i + 1 < args.Length) tag = args[++i];
            else if (args[i] == "--repeats" && i + 1 < args.Length) repeats = int.Parse(args[++i], CultureInfo.InvariantCulture);
        }

        int workers = Math.Min(Environment.ProcessorCount, 16);
        Console.WriteLine($"=== [C# {tag}] Track 1: Complete 5-Round CPU Suite (.NET {Environment.Version}, workers={workers}) ===");
        var records = new List<BenchRecord>();

        byte[] rawBytes = File.ReadAllBytes(Path.Combine(dataDir, "events.ndjson"));
        int nLines = rawBytes.Count(static b => b == (byte)'\n');
        string text = Encoding.UTF8.GetString(rawBytes);

        // 1A: NDJSON
        records.Add(RunBench("1A_ndjson_parse_agg", $"C# ({tag}) STJ SourceGen", () => BenchNdjsonSourceGen(rawBytes), 2, repeats, nLines, "lines/s"));
        records.Add(RunBench("1A_ndjson_parse_agg", $"C# ({tag}) Utf8JsonReader", () => BenchNdjsonZeroAlloc(rawBytes), 2, repeats, nLines, "lines/s", "Zero-alloc ReadOnlySpan<byte> UTF-8 reader"));

        // 1B: Regex
        records.Add(RunBench("1B_regex_log_extract", $"C# ({tag}) GeneratedRegex", () => BenchRegexScan(text), 2, repeats, nLines, "lines/s"));
        records.Add(RunBench("1B_regex_log_extract", $"C# ({tag}) GenRegex ZeroAlloc", () => BenchRegexScanZeroAlloc(text), 2, repeats, nLines, "lines/s", "ValueMatch EnumerateMatches(ReadOnlySpan<char>)"));

        // 1C: RAG Cosine Top-10
        var (corpus, nCorpus, dim) = LoadF32Matrix(Path.Combine(dataDir, "rag_corpus.bin"));
        var (queries, nQueries, _) = LoadF32Matrix(Path.Combine(dataDir, "rag_queries.bin"));
        NormalizeRowsInPlace(corpus, nCorpus, dim);
        NormalizeRowsInPlace(queries, nQueries, dim);

        records.Add(RunBench("1C_rag_cosine_topk10", $"C# ({tag}) TensorPrimitives", () => BenchRagTensorPrimitives(corpus, nCorpus, queries, nQueries, dim, 10), 2, repeats, (double)nCorpus * nQueries, "dots/s"));
        records.Add(RunBench("1C_rag_cosine_topk10", $"C# ({tag}) CacheBlocked SIMD", () => BenchRagCacheBlocked(corpus, nCorpus, queries, nQueries, dim, 10), 2, repeats, (double)nCorpus * nQueries, "dots/s", "256-vector L2 cache blocking across all queries"));

        // 1D: Custom Tokenizer (Standard Split+Dict vs SearchValues<char> + GetAlternateLookup<ReadOnlySpan<char>>)
        double textMb = rawBytes.Length / (1024.0 * 1024.0);
        records.Add(RunBench("1D_custom_tokenizer_vocab", $"C# ({tag}) Split+Dictionary", () => BenchTokenizerStandard(text), 2, repeats, textMb, "MB/s", "Standard idiomatic string.Split + Dictionary<string, int>"));
        records.Add(RunBench("1D_custom_tokenizer_vocab", $"C# ({tag}) SearchValues+Span", () => BenchTokenizerSearchValues(text), 2, repeats, textMb, "MB/s", "SIMD SearchValues<char> + Dictionary.GetAlternateLookup<ReadOnlySpan<char>>"));

        // 1E: Large CSR Graph Dijkstra
        var (indptr, indices, weights) = LoadCsrGraph(Path.Combine(dataDir, "graph_csr.bin"));
        int nNodes = indptr.Length - 1;
        int nEdges = indices.Length;
        records.Add(RunBench("1E_dijkstra_graph_csr", $"C# ({tag}) PriorityQueue", () => BenchDijkstraPriorityQueue(indptr, indices, weights), 2, repeats, nEdges, "edges/s", "Standard BCL PriorityQueue<int, double>"));
        records.Add(RunBench("1E_dijkstra_graph_csr", $"C# ({tag}) Custom StructHeap", () => BenchDijkstraCustomHeap(indptr, indices, weights), 2, repeats, nEdges, "edges/s", "Flat struct binary heap over CSR arrays"));

        // 1F: Multi-Core & Async Producer-Consumer Pipeline
        var (pipeRaw, nChunks, chunkSize) = LoadPipelineChunks(Path.Combine(dataDir, "pipeline_chunks.bin"));
        records.Add(RunBench("1F_concurrency_pipeline", $"C# ({tag}) Parallel.For ({workers}T)", () => BenchPipelineParallelFor(pipeRaw, nChunks, chunkSize, workers), 2, repeats, nChunks, "chunks/s"));
        records.Add(RunBench("1F_concurrency_pipeline", $"C# ({tag}) Channel+async ({workers}W)", () => BenchPipelineChannelAsync(pipeRaw, nChunks, chunkSize, workers), 2, repeats, nChunks, "chunks/s", "Bounded Channel<int> + multi-consumer async/await"));

        Directory.CreateDirectory(Path.GetDirectoryName(outPath)!);
        var payload = new OutputPayload(
            new BenchMeta(Environment.Version.ToString(), tag, RuntimeInformation.OSDescription, Environment.ProcessorCount, nLines, nCorpus, dim, nQueries, nNodes, nEdges, nChunks),
            records);
        File.WriteAllText(outPath, JsonSerializer.Serialize(payload, BenchJsonCtx.Default.OutputPayload));
        Console.WriteLine($"Saved {records.Count} records -> {outPath}");
    }
}

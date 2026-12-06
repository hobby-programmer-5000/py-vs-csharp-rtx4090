using System.Globalization;
using System.Runtime.InteropServices;
using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace TrackGpu;

internal sealed class TrainConvNet : Module<Tensor, Tensor>
{
    private readonly Sequential _net;

    public TrainConvNet(int numClasses = 10) : base(nameof(TrainConvNet))
    {
        _net = Sequential(
            Conv2d(3, 64, 3, padding: 1),
            BatchNorm2d(64),
            ReLU(inplace: true),
            MaxPool2d(2),
            Conv2d(64, 128, 3, padding: 1),
            BatchNorm2d(128),
            ReLU(inplace: true),
            MaxPool2d(2),
            Conv2d(128, 256, 3, padding: 1),
            BatchNorm2d(256),
            ReLU(inplace: true),
            Conv2d(256, 256, 3, padding: 1),
            BatchNorm2d(256),
            ReLU(inplace: true),
            AdaptiveAvgPool2d((1, 1)),
            Flatten(),
            Linear(256, numClasses)
        );
        RegisterComponents();
    }

    public override Tensor forward(Tensor x) => _net.forward(x);
}

internal sealed class CausalBlock : Module<Tensor, Tensor, Tensor>
{
    private readonly LayerNorm _ln1;
    private readonly Linear _qkv;
    private readonly Linear _proj;
    private readonly LayerNorm _ln2;
    private readonly Sequential _mlp;
    private readonly int _nHeads;
    private readonly int _headDim;
    private readonly double _scale;
    private readonly bool _useSdpa;

    public CausalBlock(int dModel, int nHeads, bool useSdpa = false) : base(nameof(CausalBlock))
    {
        _nHeads = nHeads;
        _headDim = dModel / nHeads;
        _scale = 1.0 / Math.Sqrt(_headDim);
        _useSdpa = useSdpa;
        _ln1 = LayerNorm(dModel);
        _qkv = Linear(dModel, dModel * 3);
        _proj = Linear(dModel, dModel);
        _ln2 = LayerNorm(dModel);
        _mlp = Sequential(
            Linear(dModel, dModel * 4),
            GELU(),
            Linear(dModel * 4, dModel)
        );
        RegisterComponents();
    }

    public override Tensor forward(Tensor x, Tensor causalMask)
    {
        using var scope = NewDisposeScope();
        long b = x.shape[0];
        long t = x.shape[1];
        long c = x.shape[2];

        var h = _ln1.forward(x);
        var qkv = _qkv.forward(h).view(b, t, 3, _nHeads, _headDim);
        var q = qkv.select(2, 0).transpose(1, 2); // (B, H, T, Dh)
        var k = qkv.select(2, 1).transpose(1, 2);
        var v = qkv.select(2, 2).transpose(1, 2);

        Tensor y;
        if (_useSdpa)
        {
            // Positional bool argument (TorchSharp 0.107.0 spells parameter 'is_casual')
            y = functional.scaled_dot_product_attention(q, k, v, null, 0.0, true);
        }
        else
        {
            var att = matmul(q, k.transpose(-2, -1)) * _scale;
            att = att + causalMask;
            att = functional.softmax(att, dim: -1);
            y = matmul(att, v);
        }
        y = y.transpose(1, 2).contiguous().view(b, t, c);
        y = _proj.forward(y);

        var x1 = x + y;
        var outT = x1 + _mlp.forward(_ln2.forward(x1));
        return outT.MoveToOuterDisposeScope();
    }
}

internal sealed class MiniGpt : Module<Tensor, Tensor>
{
    private readonly Embedding _tokEmb;
    private readonly Embedding _posEmb;
    private readonly ModuleList<CausalBlock> _blocks;
    private readonly LayerNorm _lnF;
    private readonly Linear _head;
    private readonly Tensor _posIds;
    private readonly Tensor _causalMask;

    public MiniGpt(int vocab, int dModel, int nLayers, int nHeads, int maxSeq, Device device, bool useSdpa = false) : base(nameof(MiniGpt))
    {
        _tokEmb = Embedding(vocab, dModel);
        _posEmb = Embedding(maxSeq, dModel);
        _blocks = new ModuleList<CausalBlock>();
        for (int i = 0; i < nLayers; i++)
            _blocks.Add(new CausalBlock(dModel, nHeads, useSdpa));
        _lnF = LayerNorm(dModel);
        _head = Linear(dModel, vocab, hasBias: false);
        _posIds = arange(0, maxSeq, ScalarType.Int64, device: device);
        _causalMask = triu(full(new long[] { maxSeq, maxSeq }, float.NegativeInfinity, ScalarType.Float32, device: device), diagonal: 1)
            .unsqueeze(0).unsqueeze(0);
        RegisterComponents();
    }

    public override Tensor forward(Tensor idx)
    {
        using var scope = NewDisposeScope();
        long t = idx.shape[1];
        var pos = _posIds.narrow(0, 0, t);
        var x = _tokEmb.forward(idx) + _posEmb.forward(pos);
        var mask = _causalMask.narrow(2, 0, t).narrow(3, 0, t).to(x.dtype);
        foreach (var blk in _blocks)
            x = blk.forward(x, mask);
        var logits = _head.forward(_lnF.forward(x));
        return logits.MoveToOuterDisposeScope();
    }

    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            _posIds.Dispose();
            _causalMask.Dispose();
        }
        base.Dispose(disposing);
    }
}

public static class Track5GpuTraining
{
    private static (byte[] imgs, long[] labels, int n, int h, int w, int c) LoadTrainImages(string path)
    {
        using var fs = File.OpenRead(path);
        Span<byte> hdr = stackalloc byte[16];
        fs.ReadExactly(hdr);
        int n = BitConverter.ToInt32(hdr[0..4]);
        int h = BitConverter.ToInt32(hdr[4..8]);
        int w = BitConverter.ToInt32(hdr[8..12]);
        int c = BitConverter.ToInt32(hdr[12..16]);
        var imgs = new byte[(long)n * h * w * c];
        var labels = new long[n];
        fs.ReadExactly(imgs);
        fs.ReadExactly(MemoryMarshal.AsBytes(labels.AsSpan()));
        return (imgs, labels, n, h, w, c);
    }

    private static (long[] tokens, int n, int seqP1, int vocab) LoadTrainTokens(string path)
    {
        using var fs = File.OpenRead(path);
        Span<byte> hdr = stackalloc byte[12];
        fs.ReadExactly(hdr);
        int n = BitConverter.ToInt32(hdr[0..4]);
        int seqP1 = BitConverter.ToInt32(hdr[4..8]);
        int vocab = BitConverter.ToInt32(hdr[8..12]);
        var toks = new long[(long)n * seqP1];
        fs.ReadExactly(MemoryMarshal.AsBytes(toks.AsSpan()));
        return (toks, n, seqP1, vocab);
    }

    private static void PrepareConvBatchParallel(
        byte[] imgsU8, int h, int w, int startIdx, int batchSize, float[] dstBatch)
    {
        int hw = h * w;
        int srcImgStride = hw * 3;
        int dstImgStride = hw * 3;
        const float scale = 2.0f / 255.0f;

        Parallel.For(0, batchSize, b =>
        {
            int idx = startIdx + b;
            bool flip = (idx & 1) == 1;
            int srcBase = idx * srcImgStride;
            int dstBase = b * dstImgStride;
            int c0 = dstBase;
            int c1 = dstBase + hw;
            int c2 = dstBase + 2 * hw;

            for (int y = 0; y < h; y++)
            {
                int rowOff = y * w;
                for (int x = 0; x < w; x++)
                {
                    int sx = flip ? (w - 1 - x) : x;
                    int sPos = srcBase + (rowOff + sx) * 3;
                    int dPos = rowOff + x;
                    dstBatch[c0 + dPos] = imgsU8[sPos] * scale - 1.0f;
                    dstBatch[c1 + dPos] = imgsU8[sPos + 1] * scale - 1.0f;
                    dstBatch[c2 + dPos] = imgsU8[sPos + 2] * scale - 1.0f;
                }
            }
        });
    }

    public static void Run(string dataDir, string outPath, int repeats)
    {
        if (!cuda.is_available())
            throw new InvalidOperationException("CUDA GPU required for Track 5.");

        Console.WriteLine("=== [C#] Track 5: GPU Deep Learning Training (TorchSharp CUDA + NewDisposeScope) ===");
        var records = new List<BenchRecord>();
        var device = CUDA;

        var (imgsU8, labels, nImgs, h, w, _) = LoadTrainImages(Path.Combine(dataDir, "train_images.bin"));
        var (tokens, nSeqs, seqP1, vocab) = LoadTrainTokens(Path.Combine(dataDir, "train_tokens.bin"));
        int seqLen = seqP1 - 1;

        // --- 5A: Strict FP32 Fair Eager Fight (TF32 explicitly OFF to match PyTorch 5A) ---
        backends.cuda.matmul.allow_tf32 = false;
        backends.cudnn.allow_tf32 = false;

        // --- 5A-1: ConvNet + Parallel CPU DataLoader (Strict FP32) ---
        const int convBs = 128;
        int convSteps = Math.Min(50, nImgs / convBs);
        var batchFloatBuf = new float[convBs * 3 * h * w];
        var batchLabelBuf = new long[convBs];

        random.manual_seed(42);
        using (var model = new TrainConvNet(10).to(device))
        using (var opt = optim.AdamW(model.parameters(), lr: 1e-3))
        {
            model.train();
            records.Add(BenchUtils.RunBench(
                "Track5_GPU_Training",
                "5A_convnet_dataloader_fp32",
                "C# TorchSharp Eager (FP32, Par)",
                () =>
                {
                    double lastLoss = 0;
                    for (int step = 0; step < convSteps; step++)
                    {
                        using var stepScope = NewDisposeScope();
                        int start = step * convBs;
                        PrepareConvBatchParallel(imgsU8, h, w, start, convBs, batchFloatBuf);
                        Array.Copy(labels, start, batchLabelBuf, 0, convBs);

                        var x = tensor(batchFloatBuf, new long[] { convBs, 3, h, w }, device: device);
                        var y = tensor(batchLabelBuf, new long[] { convBs }, device: device);

                        opt.zero_grad();
                        var logits = model.forward(x);
                        var loss = functional.cross_entropy(logits, y);
                        loss.backward();
                        opt.step();
                        lastLoss = loss.ToDouble();
                    }
                    return string.Create(CultureInfo.InvariantCulture, $"loss={lastLoss:F4}");
                },
                () => cuda.synchronize(),
                warmups: 1, repeats: repeats,
                throughputItems: convBs * convSteps, throughputUnit: "img/s",
                notes: "Strict FP32 (allow_tf32=false) + Parallel.For CPU DataLoader + NewDisposeScope"));
        }

        // --- 5A-2: Mini-GPT Causal Transformer Strict Eager FP32 (manual attention, TF32=false) ---
        const int gptBs = 32;
        int gptSteps = Math.Min(40, nSeqs / gptBs);
        var tokSlice = new long[(long)gptBs * gptSteps * seqP1];
        Array.Copy(tokens, 0, tokSlice, 0, tokSlice.Length);

        using var tokScope = NewDisposeScope();
        var toksGpu = tensor(tokSlice, new long[] { gptBs * gptSteps, seqP1 }, device: device);

        random.manual_seed(42);
        using (var gpt = new MiniGpt(vocab, dModel: 384, nLayers: 6, nHeads: 6, maxSeq: seqLen, device: device, useSdpa: false).to(device))
        using (var optGpt = optim.AdamW(gpt.parameters(), lr: 3e-4))
        {
            gpt.train();
            records.Add(BenchUtils.RunBench(
                "Track5_GPU_Training",
                "5A_minigpt_eager_fp32",
                "C# TorchSharp Eager (FP32)",
                () =>
                {
                    double lastLoss = 0;
                    for (int s = 0; s < gptSteps; s++)
                    {
                        using var stepScope = NewDisposeScope();
                        var batch = toksGpu.narrow(0, s * gptBs, gptBs);
                        var inp = batch.narrow(1, 0, seqLen);
                        var tgt = batch.narrow(1, 1, seqLen);

                        optGpt.zero_grad();
                        var logits = gpt.forward(inp);
                        var loss = functional.cross_entropy(logits.reshape(-1, vocab), tgt.reshape(-1));
                        loss.backward();
                        optGpt.step();
                        lastLoss = loss.ToDouble();
                    }
                    return string.Create(CultureInfo.InvariantCulture, $"loss={lastLoss:F4}");
                },
                () => cuda.synchronize(),
                warmups: 1, repeats: repeats,
                throughputItems: (double)gptBs * gptSteps * seqLen, throughputUnit: "tok/s",
                notes: "Strict FP32 (allow_tf32=false), manual attention, NewDisposeScope"));
        }

        // --- 5B: Best-Effort C# Full Power (TF32=true + SDPA FlashAttention + Pure BF16; no torch.compile/autocast in 0.107.0) ---
        backends.cuda.matmul.allow_tf32 = true;
        backends.cudnn.allow_tf32 = true;

        try
        {
            random.manual_seed(42);
            using var modelBf = new TrainConvNet(10).to(ScalarType.BFloat16).to(device);
            using var optBf = optim.AdamW(modelBf.parameters(), lr: 1e-3);
            modelBf.train();

            records.Add(BenchUtils.RunBench(
                "Track5_GPU_Training",
                "5B_convnet_fullpower",
                "C# TorchSharp (TF32+BF16)",
                () =>
                {
                    double lastLoss = 0;
                    for (int step = 0; step < convSteps; step++)
                    {
                        using var stepScope = NewDisposeScope();
                        int start = step * convBs;
                        PrepareConvBatchParallel(imgsU8, h, w, start, convBs, batchFloatBuf);
                        Array.Copy(labels, start, batchLabelBuf, 0, convBs);

                        var x = tensor(batchFloatBuf, new long[] { convBs, 3, h, w }, device: device).to(ScalarType.BFloat16);
                        var y = tensor(batchLabelBuf, new long[] { convBs }, device: device);

                        optBf.zero_grad();
                        var logits = modelBf.forward(x);
                        var loss = functional.cross_entropy(logits.to(ScalarType.Float32), y);
                        loss.backward();
                        optBf.step();
                        lastLoss = loss.ToDouble();
                    }
                    return string.Create(CultureInfo.InvariantCulture, $"loss={lastLoss:F4}");
                },
                () => cuda.synchronize(),
                warmups: 1, repeats: repeats,
                throughputItems: convBs * convSteps, throughputUnit: "img/s",
                notes: "TF32=true + Pure BF16 weights + FP32 loss (no torch.compile/autocast in 0.107.0)"));
        }
        catch (Exception ex)
        {
            Console.WriteLine($"  [Note] Skipping ConvNet BF16 in TorchSharp: {ex.Message}");
        }

        try
        {
            random.manual_seed(42);
            using var gptBf = new MiniGpt(vocab, dModel: 384, nLayers: 6, nHeads: 6, maxSeq: seqLen, device: device, useSdpa: true)
                .to(ScalarType.BFloat16).to(device);
            using var optGptBf = optim.AdamW(gptBf.parameters(), lr: 3e-4);
            gptBf.train();

            records.Add(BenchUtils.RunBench(
                "Track5_GPU_Training",
                "5B_minigpt_fullpower",
                "C# TorchSharp (SDPA+TF32+BF16)",
                () =>
                {
                    double lastLoss = 0;
                    for (int s = 0; s < gptSteps; s++)
                    {
                        using var stepScope = NewDisposeScope();
                        var batch = toksGpu.narrow(0, s * gptBs, gptBs);
                        var inp = batch.narrow(1, 0, seqLen);
                        var tgt = batch.narrow(1, 1, seqLen);

                        optGptBf.zero_grad();
                        var logits = gptBf.forward(inp);
                        var loss = functional.cross_entropy(logits.to(ScalarType.Float32).reshape(-1, vocab), tgt.reshape(-1));
                        loss.backward();
                        optGptBf.step();
                        lastLoss = loss.ToDouble();
                    }
                    return string.Create(CultureInfo.InvariantCulture, $"loss={lastLoss:F4}");
                },
                () => cuda.synchronize(),
                warmups: 1, repeats: repeats,
                throughputItems: (double)gptBs * gptSteps * seqLen, throughputUnit: "tok/s",
                notes: "Native SDPA FlashAttention + TF32=true + Pure BF16 (no torch.compile/autocast)"));
        }
        catch (Exception ex)
        {
            Console.WriteLine($"  [Note] Skipping Mini-GPT BF16 in TorchSharp: {ex.Message}");
        }

        BenchUtils.SaveResults(outPath, records, new Dictionary<string, object>
        {
            ["conv_steps"] = convSteps,
            ["conv_batch"] = convBs,
            ["gpt_steps"] = gptSteps,
            ["gpt_batch"] = gptBs,
            ["seq_len"] = seqLen,
        });
    }
}

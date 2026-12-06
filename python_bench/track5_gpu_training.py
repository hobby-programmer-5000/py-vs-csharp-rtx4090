#!/usr/bin/env python3
"""
Track 5 (GPU Deep Learning Training — Fair Eager vs Full-Power Ecosystem):
- 5A (Fair Eager FP32):
    1) ConvNet 64x64 with Real CPU DataLoader Preprocessing (HWC->CHW + Normalize + Flip)
    2) Mini-GPT Causal Transformer (vocab=4096, d=384, L=6, H=6, seq=256) Eager FP32
- 5B (Full-Power Ecosystem):
    1) ConvNet with torch.compile + BF16 AMP + fused AdamW
    2) Mini-GPT with torch.compile + BF16 AMP + fused AdamW
"""
from __future__ import annotations

import argparse
import math
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from bench_utils import BenchRecord, run_bench, save_results


def load_train_images(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("rb") as f:
        n, h, w, c = struct.unpack("<iiii", f.read(16))
        img_bytes = n * h * w * c
        imgs = np.frombuffer(f.read(img_bytes), dtype=np.uint8).reshape(n, h, w, c).copy()
        labels = np.frombuffer(f.read(n * 8), dtype=np.int64).copy()
    return imgs, labels


def load_train_tokens(path: Path) -> tuple[np.ndarray, int]:
    with path.open("rb") as f:
        n, seq_p1, vocab = struct.unpack("<iii", f.read(12))
        toks = np.frombuffer(f.read(), dtype=np.int64).reshape(n, seq_p1).copy()
    return toks, vocab


class ImageAugDataset(Dataset):
    def __init__(self, imgs_u8: np.ndarray, labels: np.ndarray):
        self.imgs = imgs_u8
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        img = self.imgs[idx]
        # Deterministic flip based on idx parity so CPU augmentation work matches C# 1:1
        if (idx & 1) == 1:
            img = img[:, ::-1, :]
        x = (img.astype(np.float32) * np.float32(1.0 / 255.0) - np.float32(0.5)) * np.float32(2.0)
        x = np.ascontiguousarray(np.transpose(x, (2, 0, 1)))
        return torch.from_numpy(x), int(self.labels[idx])


class TrainConvNet(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class CausalBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, use_sdpa: bool = False):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.use_sdpa = use_sdpa
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
        )

    def forward(self, x, mask):
        B, T, C = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        if self.use_sdpa:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            att = (q @ k.transpose(-2, -1)) * self.scale + mask
            att = F.softmax(att, dim=-1)
            y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.proj(y)
        x = x + self.mlp(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    def __init__(self, vocab: int = 4096, d_model: int = 384, n_layers: int = 6, n_heads: int = 6, max_seq: int = 256, use_sdpa: bool = False):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, d_model)
        self.pos_emb = nn.Embedding(max_seq, d_model)
        self.blocks = nn.ModuleList([CausalBlock(d_model, n_heads, use_sdpa=use_sdpa) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)
        self.register_buffer("pos_ids", torch.arange(max_seq, dtype=torch.long))
        mask = torch.triu(torch.full((max_seq, max_seq), float("-inf")), diagonal=1).unsqueeze(0).unsqueeze(0)
        self.register_buffer("causal_mask", mask)

    def forward(self, idx):
        B, T = idx.shape
        x = self.tok_emb(idx) + self.pos_emb(self.pos_ids[:T])
        mask = self.causal_mask[:, :, :T, :T]
        for blk in self.blocks:
            x = blk(x, mask)
        return self.head(self.ln_f(x))


def bench_conv_train(
    imgs_u8: np.ndarray,
    labels: np.ndarray,
    *,
    batch_size: int,
    steps: int,
    use_compile: bool,
    use_bf16: bool,
    num_workers: int,
) -> tuple[str, dict]:
    torch.manual_seed(42)
    model = TrainConvNet().cuda()
    if use_compile:
        model = torch.compile(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=use_bf16)
    ds = ImageAugDataset(imgs_u8, labels)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True, drop_last=True)

    last_loss = 0.0
    step = 0
    for x, y in dl:
        x = x.cuda(non_blocking=True)
        y = y.cuda(non_blocking=True)
        opt.zero_grad(set_to_none=True)
        if use_bf16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
                loss = F.cross_entropy(logits, y)
        else:
            logits = model(x)
            loss = F.cross_entropy(logits, y)
        loss.backward()
        opt.step()
        last_loss = float(loss.item())
        step += 1
        if step >= steps:
            break
    return f"loss={last_loss:.4f},steps={step}", {"steps": step}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent.parent / "data")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "results" / "py_track5_gpu_training.json")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Track 5.")

    print(f"=== [Python] Track 5: GPU Deep Learning Training on {torch.cuda.get_device_name(0)} ===")
    records: list[BenchRecord] = []
    sync_torch = torch.cuda.synchronize

    imgs_u8, labels = load_train_images(args.data_dir / "train_images.bin")
    tokens_np, vocab = load_train_tokens(args.data_dir / "train_tokens.bin")
    seq_len = tokens_np.shape[1] - 1

    # --- 5A-1: ConvNet + CPU DataLoader (Strict FP32, TF32 explicitly OFF for apples-to-apples) ---
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    CONV_BS = 128
    CONV_STEPS = min(50, len(labels) // CONV_BS)

    torch.manual_seed(42)
    conv_eager = TrainConvNet().cuda()
    opt_conv_eager = torch.optim.AdamW(conv_eager.parameters(), lr=1e-3)
    ds = ImageAugDataset(imgs_u8, labels)
    dl_w4 = DataLoader(ds, batch_size=CONV_BS, shuffle=False, num_workers=4, pin_memory=True, drop_last=True)

    def run_conv_eager_dl() -> str:
        last_loss = 0.0
        for step, (x, y) in enumerate(dl_w4):
            if step >= CONV_STEPS:
                break
            x = x.cuda(non_blocking=True)
            y = y.cuda(non_blocking=True)
            opt_conv_eager.zero_grad(set_to_none=True)
            loss = F.cross_entropy(conv_eager(x), y)
            loss.backward()
            opt_conv_eager.step()
            last_loss = float(loss.item())
        return f"loss={last_loss:.4f}"

    records.append(run_bench(
        track="Track5_GPU_Training",
        workload="5A_convnet_dataloader_fp32",
        implementation="Python PyTorch Eager (FP32, 4W)",
        fn=run_conv_eager_dl,
        sync_fn=sync_torch,
        warmups=1,
        repeats=args.repeats,
        throughput_items=CONV_BS * CONV_STEPS,
        throughput_unit="img/s",
        torch_mod=torch,
        notes="Strict FP32 (allow_tf32=False) + real CPU uint8->float32 + flip DataLoader",
    ))

    # --- 5A-2: Mini-GPT Strict Eager FP32 (TF32=False, manual attention) ---
    GPT_BS = 32
    GPT_STEPS = min(40, len(tokens_np) // GPT_BS)
    toks_gpu = torch.from_numpy(tokens_np[: GPT_BS * GPT_STEPS]).cuda()

    torch.manual_seed(42)
    gpt_eager = MiniGPT(vocab=vocab, d_model=384, n_layers=6, n_heads=6, max_seq=seq_len, use_sdpa=False).cuda()
    opt_gpt_eager = torch.optim.AdamW(gpt_eager.parameters(), lr=3e-4)

    def run_gpt_eager() -> str:
        last_loss = 0.0
        for s in range(GPT_STEPS):
            batch = toks_gpu[s * GPT_BS : (s + 1) * GPT_BS]
            inp, tgt = batch[:, :-1], batch[:, 1:]
            opt_gpt_eager.zero_grad(set_to_none=True)
            logits = gpt_eager(inp)
            loss = F.cross_entropy(logits.reshape(-1, vocab), tgt.reshape(-1))
            loss.backward()
            opt_gpt_eager.step()
            last_loss = float(loss.item())
        return f"loss={last_loss:.4f}"

    records.append(run_bench(
        track="Track5_GPU_Training",
        workload="5A_minigpt_eager_fp32",
        implementation="Python PyTorch Eager (FP32)",
        fn=run_gpt_eager,
        sync_fn=sync_torch,
        warmups=1,
        repeats=args.repeats,
        throughput_items=GPT_BS * GPT_STEPS * seq_len,
        throughput_unit="tok/s",
        torch_mod=torch,
        notes="Strict FP32 (allow_tf32=False), manual attention",
    ))

    # --- 5B: Full Power (TF32=True + SDPA FlashAttention + torch.compile + BF16 AMP + fused AdamW) ---
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    torch.manual_seed(42)
    conv_full = torch.compile(TrainConvNet().cuda())
    opt_conv_full = torch.optim.AdamW(conv_full.parameters(), lr=1e-3, fused=True)

    def run_conv_full_dl() -> str:
        last_loss = 0.0
        for step, (x, y) in enumerate(dl_w4):
            if step >= CONV_STEPS:
                break
            x = x.cuda(non_blocking=True)
            y = y.cuda(non_blocking=True)
            opt_conv_full.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(conv_full(x), y)
            loss.backward()
            opt_conv_full.step()
            last_loss = float(loss.item())
        return f"loss={last_loss:.4f}"

    records.append(run_bench(
        track="Track5_GPU_Training",
        workload="5B_convnet_fullpower",
        implementation="Python PyTorch compile+BF16",
        fn=run_conv_full_dl,
        sync_fn=sync_torch,
        warmups=1,
        repeats=args.repeats,
        throughput_items=CONV_BS * CONV_STEPS,
        throughput_unit="img/s",
        torch_mod=torch,
        notes="TF32=True + torch.compile + BF16 AMP + fused AdamW",
    ))

    torch.manual_seed(42)
    gpt_full = torch.compile(MiniGPT(vocab=vocab, d_model=384, n_layers=6, n_heads=6, max_seq=seq_len, use_sdpa=True).cuda())
    opt_gpt_full = torch.optim.AdamW(gpt_full.parameters(), lr=3e-4, fused=True)

    def run_gpt_full() -> str:
        last_loss = 0.0
        for s in range(GPT_STEPS):
            batch = toks_gpu[s * GPT_BS : (s + 1) * GPT_BS]
            inp, tgt = batch[:, :-1], batch[:, 1:]
            opt_gpt_full.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = gpt_full(inp)
                loss = F.cross_entropy(logits.reshape(-1, vocab), tgt.reshape(-1))
            loss.backward()
            opt_gpt_full.step()
            last_loss = float(loss.item())
        return f"loss={last_loss:.4f}"

    records.append(run_bench(
        track="Track5_GPU_Training",
        workload="5B_minigpt_fullpower",
        implementation="Python PyTorch compile+SDPA+BF16",
        fn=run_gpt_full,
        sync_fn=sync_torch,
        warmups=1,
        repeats=args.repeats,
        throughput_items=GPT_BS * GPT_STEPS * seq_len,
        throughput_unit="tok/s",
        torch_mod=torch,
        notes="TF32=True + SDPA FlashAttention + torch.compile + BF16 AMP + fused AdamW",
    ))

    save_results(
        args.out,
        records,
        meta={
            "gpu": torch.cuda.get_device_name(0),
            "conv_steps": CONV_STEPS,
            "conv_batch": CONV_BS,
            "gpt_steps": GPT_STEPS,
            "gpt_batch": GPT_BS,
            "seq_len": seq_len,
        },
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Shared deterministic dataset & ONNX model generator for Python vs Modern C# RunPod Benchmark.
Both Python and C# read the exact same binary/NDJSON/ONNX files so results & checksums match 1:1.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import time
from pathlib import Path

import numpy as np


SERVICES = ["auth", "billing", "search", "recommend", "gateway", "media", "ingest", "notify"]
LEVELS = ["DEBUG", "INFO", "INFO", "INFO", "WARN", "ERROR"]
REGIONS = ["us-east", "us-west", "eu-central", "ap-northeast"]


def generate_ndjson(path: Path, n_lines: int, seed: int = 42) -> None:
    print(f"  [Data] Generating {n_lines:,} NDJSON log lines -> {path.name} ...")
    rng = np.random.default_rng(seed)
    svc_idx = rng.integers(0, len(SERVICES), size=n_lines)
    lvl_idx = rng.integers(0, len(LEVELS), size=n_lines)
    reg_idx = rng.integers(0, len(REGIONS), size=n_lines)
    latencies = np.round(rng.lognormal(mean=4.2, sigma=0.95, size=n_lines), 2)
    nbytes = rng.integers(128, 65536, size=n_lines)
    user_ids = rng.integers(100000, 999999, size=n_lines)
    ts_base = 1765000000

    with path.open("w", encoding="utf-8", buffering=1024 * 1024) as f:
        lines = []
        for i in range(n_lines):
            lvl = LEVELS[int(lvl_idx[i])]
            ok = "false" if lvl == "ERROR" else "true"
            lines.append(
                f'{{"id":{i},"ts":{ts_base + i},"service":"{SERVICES[int(svc_idx[i])]}",'
                f'"level":"{lvl}","latency_ms":{latencies[i]:.2f},"bytes":{int(nbytes[i])},'
                f'"user_id":{int(user_ids[i])},"region":"{REGIONS[int(reg_idx[i])]}","ok":{ok}}}\n'
            )
            if len(lines) >= 10000:
                f.writelines(lines)
                lines.clear()
        if lines:
            f.writelines(lines)
    size_mb = path.stat().st_size / (1024 * 1024)
    print(f"         Done ({size_mb:.1f} MB)")


def generate_rag_embeddings(corpus_path: Path, queries_path: Path, n_corpus: int, n_queries: int, dim: int, seed: int = 42) -> None:
    print(f"  [Data] Generating RAG embeddings ({n_corpus:,} x {dim}, queries={n_queries}) ...")
    rng = np.random.default_rng(seed + 1)
    # Write in chunks to keep generator peak RAM modest
    chunk = 25000
    with corpus_path.open("wb") as f:
        f.write(struct.pack("<ii", n_corpus, dim))
        written = 0
        while written < n_corpus:
            cur = min(chunk, n_corpus - written)
            arr = rng.standard_normal((cur, dim), dtype=np.float32)
            # Deliberately NOT pre-normalized so cosine similarity must compute norms too
            f.write(arr.tobytes())
            written += cur

    queries = rng.standard_normal((n_queries, dim), dtype=np.float32)
    with queries_path.open("wb") as f:
        f.write(struct.pack("<ii", n_queries, dim))
        f.write(queries.tobytes())
    print(f"         Done ({corpus_path.stat().st_size / (1024*1024):.1f} MB)")


def generate_black_scholes(path: Path, n_options: int, seed: int = 42) -> None:
    print(f"  [Data] Generating Black-Scholes inputs ({n_options:,} options) ...")
    rng = np.random.default_rng(seed + 2)
    S = rng.uniform(50.0, 150.0, size=n_options).astype(np.float32)
    K = rng.uniform(50.0, 150.0, size=n_options).astype(np.float32)
    T = rng.uniform(0.1, 3.0, size=n_options).astype(np.float32)
    r = rng.uniform(0.01, 0.08, size=n_options).astype(np.float32)
    v = rng.uniform(0.10, 0.60, size=n_options).astype(np.float32)
    with path.open("wb") as f:
        f.write(struct.pack("<i", n_options))
        f.write(S.tobytes())
        f.write(K.tobytes())
        f.write(T.tobytes())
        f.write(r.tobytes())
        f.write(v.tobytes())
    print(f"         Done ({path.stat().st_size / (1024*1024):.1f} MB)")


def generate_image_2d(path: Path, height: int, width: int, seed: int = 42) -> None:
    print(f"  [Data] Generating 2D float32 image ({height}x{width}) ...")
    rng = np.random.default_rng(seed + 3)
    img = rng.uniform(0.0, 1.0, size=(height, width)).astype(np.float32)
    with path.open("wb") as f:
        f.write(struct.pack("<ii", height, width))
        f.write(img.tobytes())
    print(f"         Done ({path.stat().st_size / (1024*1024):.1f} MB)")


def generate_inference_images(path: Path, emb_path: Path, n_images: int, h: int = 224, w: int = 224, seed: int = 42) -> None:
    print(f"  [Data] Generating inference uint8 HWC images ({n_images} x {h}x{w}x3) & embed batch (32x128x384) ...")
    rng = np.random.default_rng(seed + 4)
    imgs = rng.integers(0, 256, size=(n_images, h, w, 3), dtype=np.uint8)
    with path.open("wb") as f:
        f.write(struct.pack("<iiii", n_images, h, w, 3))
        f.write(imgs.tobytes())

    emb = rng.standard_normal((32, 128, 384), dtype=np.float32)
    with emb_path.open("wb") as f:
        f.write(struct.pack("<iii", 32, 128, 384))
        f.write(emb.tobytes())
    print(f"         Done ({path.stat().st_size / (1024*1024):.1f} MB + {emb_path.stat().st_size / (1024*1024):.1f} MB)")


def generate_training_data(img_path: Path, tok_path: Path, n_imgs: int, n_seqs: int, seq_len: int, vocab: int, seed: int = 42) -> None:
    print(f"  [Data] Generating training datasets (images={n_imgs}, seqs={n_seqs}x{seq_len}) ...")
    rng = np.random.default_rng(seed + 5)
    # 1) 64x64 uint8 RGB images + 10 classes (stored HWC so CPU DataLoader must HWC->CHW + normalize + flip)
    imgs = rng.integers(0, 256, size=(n_imgs, 64, 64, 3), dtype=np.uint8)
    labels = rng.integers(0, 10, size=(n_imgs,), dtype=np.int64)
    with img_path.open("wb") as f:
        f.write(struct.pack("<iiii", n_imgs, 64, 64, 3))
        f.write(imgs.tobytes())
        f.write(labels.tobytes())

    # 2) Token sequences for Mini-GPT causal LM (seq_len + 1 for next-token shift)
    tokens = rng.integers(0, vocab, size=(n_seqs, seq_len + 1), dtype=np.int64)
    with tok_path.open("wb") as f:
        f.write(struct.pack("<iii", n_seqs, seq_len + 1, vocab))
        f.write(tokens.tobytes())
    print(f"         Done (images={img_path.stat().st_size/(1024*1024):.1f} MB, tokens={tok_path.stat().st_size/(1024*1024):.1f} MB)")


def generate_csr_graph(path: Path, n_nodes: int, avg_deg: int, seed: int = 42) -> None:
    print(f"  [Data] Generating CSR directed weighted graph ({n_nodes:,} nodes, ~{n_nodes*avg_deg:,} edges) ...")
    rng = np.random.default_rng(seed + 6)
    # Build deterministic CSR: each node i has avg_deg outgoing edges (1 guaranteed to (i+1)%n for connectivity + random)
    n_edges = n_nodes * avg_deg
    indptr = np.arange(0, n_edges + 1, avg_deg, dtype=np.int32)
    indices = rng.integers(0, n_nodes, size=n_edges, dtype=np.int32)
    # Ensure a spanning ring so almost all nodes are reachable from node 0
    indices[0::avg_deg] = (np.arange(n_nodes, dtype=np.int32) + 1) % n_nodes
    weights = rng.uniform(0.5, 25.0, size=n_edges).astype(np.float32)
    with path.open("wb") as f:
        f.write(struct.pack("<ii", n_nodes, n_edges))
        f.write(indptr.tobytes())
        f.write(indices.tobytes())
        f.write(weights.tobytes())
    print(f"         Done ({path.stat().st_size / (1024*1024):.1f} MB)")


def generate_pipeline_chunks(path: Path, n_chunks: int, chunk_bytes: int, seed: int = 42) -> None:
    print(f"  [Data] Generating concurrency pipeline chunks ({n_chunks:,} x {chunk_bytes:,} B) ...")
    rng = np.random.default_rng(seed + 7)
    raw = rng.integers(0, 256, size=(n_chunks, chunk_bytes), dtype=np.uint8)
    with path.open("wb") as f:
        f.write(struct.pack("<ii", n_chunks, chunk_bytes))
        f.write(raw.tobytes())
    print(f"         Done ({path.stat().st_size / (1024*1024):.1f} MB)")


def export_onnx_models(out_dir: Path) -> None:
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        print("  [ONNX] PyTorch not installed; skipping ONNX export (will run on RunPod).")
        return

    print("  [ONNX] Exporting deterministic Vision ResNet-like CNN & Transformer Encoder ONNX models...")
    torch.manual_seed(42)

    class ResBlock(nn.Module):
        def __init__(self, ch: int):
            super().__init__()
            self.conv1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(ch)
            self.conv2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(ch)
            self.act = nn.ReLU(inplace=True)

        def forward(self, x):
            out = self.act(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
            return self.act(out + x)

    class BenchVisionNet(nn.Module):
        def __init__(self, num_classes: int = 1000):
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(3, stride=2, padding=1),
            )
            self.stage1 = nn.Sequential(ResBlock(64), ResBlock(64))
            self.down1 = nn.Sequential(nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True))
            self.stage2 = nn.Sequential(ResBlock(128), ResBlock(128))
            self.down2 = nn.Sequential(nn.Conv2d(128, 256, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True))
            self.stage3 = nn.Sequential(ResBlock(256), ResBlock(256))
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.head = nn.Linear(256, num_classes)

        def forward(self, x):
            x = self.stem(x)
            x = self.stage1(x)
            x = self.stage2(self.down1(x))
            x = self.stage3(self.down2(x))
            x = self.pool(x).flatten(1)
            return self.head(x)

    vision = BenchVisionNet().eval()
    dummy_img = torch.randn(1, 3, 224, 224)
    vision_onnx = out_dir / "vision_net.onnx"
    export_kwargs = dict(
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    try:
        torch.onnx.export(vision, dummy_img, str(vision_onnx), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(vision, dummy_img, str(vision_onnx), **export_kwargs)
    torch.save(vision.state_dict(), out_dir / "vision_net_weights.pt")
    print(f"         vision_net.onnx ({vision_onnx.stat().st_size / (1024*1024):.1f} MB)")

    class BenchEmbedTransformer(nn.Module):
        def __init__(self, d_model: int = 384, nhead: int = 6, layers: int = 6):
            super().__init__()
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
                activation="gelu", batch_first=True, norm_first=True
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers)
            self.norm = nn.LayerNorm(d_model)

        def forward(self, x):
            y = self.norm(self.encoder(x))
            return y.mean(dim=1)

    embed = BenchEmbedTransformer().eval()
    dummy_seq = torch.randn(1, 128, 384)
    embed_onnx = out_dir / "embed_net.onnx"
    embed_kwargs = dict(
        input_names=["embeddings"],
        output_names=["pooled"],
        dynamic_axes={"embeddings": {0: "batch"}, "pooled": {0: "batch"}},
        opset_version=17,
    )
    try:
        torch.onnx.export(embed, dummy_seq, str(embed_onnx), dynamo=False, **embed_kwargs)
    except TypeError:
        torch.onnx.export(embed, dummy_seq, str(embed_onnx), **embed_kwargs)
    print(f"         embed_net.onnx  ({embed_onnx.stat().st_size / (1024*1024):.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent.parent / "data")
    parser.add_argument("--quick", action="store_true", help="Generate smaller datasets for local smoke testing")
    parser.add_argument("--cpu-only", action="store_true", help="Only generate Track 1 CPU datasets")
    args = parser.parse_args()

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    if args.quick:
        cfg = dict(
            ndjson_lines=25_000,
            rag_corpus=20_000,
            rag_queries=8,
            rag_dim=768,
            bs_options=500_000,
            img_size=512,
            infer_images=32,
            train_images=512,
            train_seqs=512,
            seq_len=128,
            vocab=4096,
            graph_nodes=25_000,
            graph_deg=6,
            pipe_chunks=512,
            pipe_chunk_bytes=8192,
        )
    else:
        cfg = dict(
            ndjson_lines=250_000,
            rag_corpus=200_000,
            rag_queries=32,
            rag_dim=768,
            bs_options=10_000_000,
            img_size=4096,
            infer_images=256,
            train_images=8_192,
            train_seqs=4_096,
            seq_len=256,
            vocab=4096,
            graph_nodes=150_000,
            graph_deg=6,
            pipe_chunks=4_096,
            pipe_chunk_bytes=8192,
        )

    print(f"Generating benchmark data in {out} (mode={'QUICK' if args.quick else 'FULL'})...")
    generate_ndjson(out / "events.ndjson", cfg["ndjson_lines"])
    generate_rag_embeddings(out / "rag_corpus.bin", out / "rag_queries.bin", cfg["rag_corpus"], cfg["rag_queries"], cfg["rag_dim"])
    generate_csr_graph(out / "graph_csr.bin", cfg["graph_nodes"], cfg["graph_deg"])
    generate_pipeline_chunks(out / "pipeline_chunks.bin", cfg["pipe_chunks"], cfg["pipe_chunk_bytes"])
    if not args.cpu_only:
        generate_black_scholes(out / "bs_inputs.bin", cfg["bs_options"])
        generate_image_2d(out / "image_2d.bin", cfg["img_size"], cfg["img_size"])
        generate_inference_images(out / "infer_images_uint8.bin", out / "embed_inputs.bin", cfg["infer_images"])
        generate_training_data(out / "train_images.bin", out / "train_tokens.bin", cfg["train_images"], cfg["train_seqs"], cfg["seq_len"], cfg["vocab"])
        export_onnx_models(out)

    (out / "manifest.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"All benchmark data ready in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()

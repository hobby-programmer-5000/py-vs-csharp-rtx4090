#!/usr/bin/env python3
"""
Track 4 (Real-World GPU Inference — Pure vs End-to-End Serving Pipeline):
- 4A: Pure GPU Inference on shared vision_net.onnx (Batch=1 low-latency & Batch=64 high-throughput)
- 4B: Pure GPU Inference on shared embed_net.onnx (6-layer Transformer Encoder, Batch=1 & Batch=32)
- 4C: End-to-End Serving Pipeline (256 raw uint8 HWC 224x224 images):
      CPU HWC->NCHW + ImageNet Normalize -> GPU ONNX Inference -> CPU Softmax + Top-5
      Tested both Single-Threaded and 8-Thread Concurrent Serving!
"""
from __future__ import annotations

import argparse
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

from bench_utils import BenchRecord, run_bench, save_results

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
INV_STD = (1.0 / np.array([0.229, 0.224, 0.225], dtype=np.float32)).reshape(3, 1, 1)


def load_uint8_images(path: Path) -> np.ndarray:
    with path.open("rb") as f:
        n, h, w, c = struct.unpack("<iiii", f.read(16))
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(n, h, w, c).copy()


def preprocess_single(img_hwc: np.ndarray) -> np.ndarray:
    # uint8 (224, 224, 3) -> float32 (1, 3, 224, 224) normalized
    x = img_hwc.astype(np.float32) * np.float32(1.0 / 255.0)
    x = np.transpose(x, (2, 0, 1))
    x = (x - MEAN) * INV_STD
    return np.ascontiguousarray(x[None, :, :, :])


def postprocess_top5(logits: np.ndarray) -> tuple[int, float]:
    row = logits[0]
    m = float(row.max())
    ex = np.exp(row - m)
    probs = ex / float(ex.sum())
    top5 = np.argpartition(probs, -5)[-5:]
    top5 = top5[np.argsort(-probs[top5])]
    return int(top5[0]), float(probs[top5[0]])


def make_ort_cuda_session(onnx_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(
        str(onnx_path),
        sess_options=opts,
        providers=[("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"],
    )
    active = sess.get_providers()
    if "CUDAExecutionProvider" not in active:
        raise RuntimeError(f"ONNX Runtime failed to activate CUDAExecutionProvider! Active={active}")
    return sess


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent.parent / "data")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "results" / "py_track4_gpu_inference.json")
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Track 4.")

    print(f"=== [Python] Track 4: GPU Inference Pure & E2E on {torch.cuda.get_device_name(0)} ===")
    records: list[BenchRecord] = []
    sync_torch = torch.cuda.synchronize

    vision_onnx = args.data_dir / "vision_net.onnx"
    embed_onnx = args.data_dir / "embed_net.onnx"
    imgs_u8 = load_uint8_images(args.data_dir / "infer_images_uint8.bin")
    n_imgs = imgs_u8.shape[0]

    # --- 4A. VisionNet Pure GPU Inference ---
    sess_vis = make_ort_cuda_session(vision_onnx)
    in_name_v = sess_vis.get_inputs()[0].name
    out_name_v = sess_vis.get_outputs()[0].name

    batch1_np = preprocess_single(imgs_u8[0])
    batch64_np = np.concatenate([preprocess_single(imgs_u8[i % n_imgs]) for i in range(64)], axis=0)

    # ORT GPU HostCopy Batch=1 (100 consecutive calls)
    B1_ITERS = 100
    def run_ort_v_b1() -> str:
        out = None
        for _ in range(B1_ITERS):
            out = sess_vis.run(None, {in_name_v: batch1_np})[0]
        return f"top1={int(np.argmax(out[0]))},sum={float(out.sum()):.3f}"

    records.append(run_bench(
        track="Track4_GPU_Inference",
        workload="4A_vision_pure_b1_x100",
        implementation="Python ORT GPU (HostCopy)",
        fn=run_ort_v_b1,
        warmups=2,
        repeats=args.repeats,
        throughput_items=B1_ITERS,
        throughput_unit="img/s",
    ))

    # ORT GPU Zero-Copy IoBinding Batch=1 (inputs & outputs stay on CUDA device)
    b1_t = torch.from_numpy(batch1_np).cuda().contiguous()
    b64_t = torch.from_numpy(batch64_np).cuda().contiguous()

    iob_b1 = sess_vis.io_binding()
    iob_b1.bind_input(in_name_v, "cuda", 0, np.float32, tuple(b1_t.shape), b1_t.data_ptr())
    iob_b1.bind_output(out_name_v, "cuda", 0)
    sess_vis.run_with_iobinding(iob_b1)
    iob_b1.synchronize_outputs()
    b1_iob_out = iob_b1.copy_outputs_to_cpu()[0]
    b1_iob_chk = f"top1={int(np.argmax(b1_iob_out[0]))},sum={float(b1_iob_out.sum()):.3f}"

    def run_ort_v_b1_iob() -> str:
        for _ in range(B1_ITERS):
            sess_vis.run_with_iobinding(iob_b1)
        iob_b1.synchronize_outputs()
        return b1_iob_chk

    records.append(run_bench(
        track="Track4_GPU_Inference",
        workload="4A_vision_pure_b1_x100",
        implementation="Python ORT GPU (IoBinding)",
        fn=run_ort_v_b1_iob,
        warmups=2,
        repeats=args.repeats,
        throughput_items=B1_ITERS,
        throughput_unit="img/s",
        notes="Zero-copy GPU-resident IoBinding (eliminates PCIe H2D/D2H per call)",
    ))

    # ORT GPU HostCopy Batch=64 (10 batches = 640 imgs)
    B64_ITERS = 10
    def run_ort_v_b64() -> str:
        out = None
        for _ in range(B64_ITERS):
            out = sess_vis.run(None, {in_name_v: batch64_np})[0]
        return f"top1_0={int(np.argmax(out[0]))},mean={float(out.mean()):.5f}"

    records.append(run_bench(
        track="Track4_GPU_Inference",
        workload="4A_vision_pure_b64_x10",
        implementation="Python ORT GPU (HostCopy)",
        fn=run_ort_v_b64,
        warmups=2,
        repeats=args.repeats,
        throughput_items=64 * B64_ITERS,
        throughput_unit="img/s",
    ))

    # ORT GPU Zero-Copy IoBinding Batch=64
    iob_b64 = sess_vis.io_binding()
    iob_b64.bind_input(in_name_v, "cuda", 0, np.float32, tuple(b64_t.shape), b64_t.data_ptr())
    iob_b64.bind_output(out_name_v, "cuda", 0)
    sess_vis.run_with_iobinding(iob_b64)
    iob_b64.synchronize_outputs()
    b64_iob_out = iob_b64.copy_outputs_to_cpu()[0]
    b64_iob_chk = f"top1_0={int(np.argmax(b64_iob_out[0]))},mean={float(b64_iob_out.mean()):.5f}"

    def run_ort_v_b64_iob() -> str:
        for _ in range(B64_ITERS):
            sess_vis.run_with_iobinding(iob_b64)
        iob_b64.synchronize_outputs()
        return b64_iob_chk

    records.append(run_bench(
        track="Track4_GPU_Inference",
        workload="4A_vision_pure_b64_x10",
        implementation="Python ORT GPU (IoBinding)",
        fn=run_ort_v_b64_iob,
        warmups=2,
        repeats=args.repeats,
        throughput_items=64 * B64_ITERS,
        throughput_unit="img/s",
        notes="Zero-copy GPU-resident IoBinding",
    ))

    # PyTorch Eager & torch.compile on exact same VisionNet weights
    model = BenchVisionNet().cuda().eval()
    model.load_state_dict(torch.load(args.data_dir / "vision_net_weights.pt", map_location="cuda", weights_only=True))

    @torch.inference_mode()
    def run_pt_v_b1(m) -> str:
        out = None
        for _ in range(B1_ITERS):
            out = m(b1_t)
        return f"top1={int(out[0].argmax().item())},sum={float(out.sum().item()):.3f}"

    @torch.inference_mode()
    def run_pt_v_b64(m) -> str:
        out = None
        for _ in range(B64_ITERS):
            out = m(b64_t)
        return f"top1_0={int(out[0].argmax().item())},mean={float(out.mean().item()):.5f}"

    records.append(run_bench(
        track="Track4_GPU_Inference",
        workload="4A_vision_pure_b1_x100",
        implementation="Python PyTorch Eager (CUDA)",
        fn=lambda: run_pt_v_b1(model),
        sync_fn=sync_torch,
        warmups=2,
        repeats=args.repeats,
        throughput_items=B1_ITERS,
        throughput_unit="img/s",
        torch_mod=torch,
    ))
    records.append(run_bench(
        track="Track4_GPU_Inference",
        workload="4A_vision_pure_b64_x10",
        implementation="Python PyTorch Eager (CUDA)",
        fn=lambda: run_pt_v_b64(model),
        sync_fn=sync_torch,
        warmups=2,
        repeats=args.repeats,
        throughput_items=64 * B64_ITERS,
        throughput_unit="img/s",
        torch_mod=torch,
    ))

    compiled_model = torch.compile(model)
    records.append(run_bench(
        track="Track4_GPU_Inference",
        workload="4A_vision_pure_b1_x100",
        implementation="Python PyTorch torch.compile",
        fn=lambda: run_pt_v_b1(compiled_model),
        sync_fn=sync_torch,
        warmups=2,
        repeats=args.repeats,
        throughput_items=B1_ITERS,
        throughput_unit="img/s",
        torch_mod=torch,
    ))
    records.append(run_bench(
        track="Track4_GPU_Inference",
        workload="4A_vision_pure_b64_x10",
        implementation="Python PyTorch torch.compile",
        fn=lambda: run_pt_v_b64(compiled_model),
        sync_fn=sync_torch,
        warmups=2,
        repeats=args.repeats,
        throughput_items=64 * B64_ITERS,
        throughput_unit="img/s",
        torch_mod=torch,
    ))

    # --- 4B. Transformer Encoder Pure GPU Inference (embed_net.onnx) ---
    sess_emb = make_ort_cuda_session(embed_onnx)
    in_name_e = sess_emb.get_inputs()[0].name
    out_name_e = sess_emb.get_outputs()[0].name
    with (args.data_dir / "embed_inputs.bin").open("rb") as f:
        eb, es, ed = struct.unpack("<iii", f.read(12))
        emb_b32 = np.frombuffer(f.read(), dtype=np.float32).reshape(eb, es, ed).copy()

    def run_ort_emb_b32() -> str:
        out = None
        for _ in range(20):
            out = sess_emb.run(None, {in_name_e: emb_b32})[0]
        return f"mean={float(out.mean()):.5f}"

    records.append(run_bench(
        track="Track4_GPU_Inference",
        workload="4B_transformer_ort_b32_x20",
        implementation="Python ORT GPU (HostCopy)",
        fn=run_ort_emb_b32,
        warmups=2,
        repeats=args.repeats,
        throughput_items=32 * 20,
        throughput_unit="seq/s",
    ))

    emb_t = torch.from_numpy(emb_b32).cuda().contiguous()
    iob_emb = sess_emb.io_binding()
    iob_emb.bind_input(in_name_e, "cuda", 0, np.float32, tuple(emb_t.shape), emb_t.data_ptr())
    iob_emb.bind_output(out_name_e, "cuda", 0)
    sess_emb.run_with_iobinding(iob_emb)
    iob_emb.synchronize_outputs()
    emb_iob_out = iob_emb.copy_outputs_to_cpu()[0]
    emb_iob_chk = f"mean={float(emb_iob_out.mean()):.5f}"

    def run_ort_emb_b32_iob() -> str:
        for _ in range(20):
            sess_emb.run_with_iobinding(iob_emb)
        iob_emb.synchronize_outputs()
        return emb_iob_chk

    records.append(run_bench(
        track="Track4_GPU_Inference",
        workload="4B_transformer_ort_b32_x20",
        implementation="Python ORT GPU (IoBinding)",
        fn=run_ort_emb_b32_iob,
        warmups=2,
        repeats=args.repeats,
        throughput_items=32 * 20,
        throughput_unit="seq/s",
        notes="Zero-copy GPU-resident IoBinding",
    ))

    # --- 4C. End-to-End Serving Pipeline (CPU preprocess -> GPU ORT -> CPU Softmax+Top5) ---
    def run_e2e_single() -> str:
        idx_sum = 0
        prob_sum = 0.0
        for i in range(n_imgs):
            inp = preprocess_single(imgs_u8[i])
            logits = sess_vis.run(None, {in_name_v: inp})[0]
            top1, p1 = postprocess_top5(logits)
            idx_sum += top1
            prob_sum += p1
        return f"idx={idx_sum},prob={prob_sum:.4f}"

    records.append(run_bench(
        track="Track4_GPU_Inference",
        workload="4C_e2e_serving_1thread",
        implementation="Python NumPy + ORT GPU (1T)",
        fn=run_e2e_single,
        warmups=1,
        repeats=5,
        throughput_items=n_imgs,
        throughput_unit="req/s",
    ))

    def worker_task(i: int) -> tuple[int, float]:
        inp = preprocess_single(imgs_u8[i])
        logits = sess_vis.run(None, {in_name_v: inp})[0]
        return postprocess_top5(logits)

    def run_e2e_multithread() -> str:
        with ThreadPoolExecutor(max_workers=8) as ex:
            results = list(ex.map(worker_task, range(n_imgs)))
        idx_sum = sum(r[0] for r in results)
        prob_sum = sum(r[1] for r in results)
        return f"idx={idx_sum},prob={prob_sum:.4f}"

    records.append(run_bench(
        track="Track4_GPU_Inference",
        workload="4C_e2e_serving_8threads",
        implementation="Python NumPy + ORT GPU (8T)",
        fn=run_e2e_multithread,
        warmups=1,
        repeats=5,
        throughput_items=n_imgs,
        throughput_unit="req/s",
    ))

    save_results(args.out, records, meta={"gpu": torch.cuda.get_device_name(0), "e2e_images": n_imgs})


if __name__ == "__main__":
    main()

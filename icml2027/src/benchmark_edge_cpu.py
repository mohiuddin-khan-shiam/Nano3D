"""Local CPU & Edge Deployment Benchmark for Nano3D family and A* conference baselines.

Profiles exact:
  - Total / trainable parameters
  - FP32 theoretical size (MB), INT8 theoretical weight size (KB)
  - Serialized state_dict disk size (raw KB & gzip KB)
  - MACs (GMACs) and FLOPs (GFLOPs) at (1, 3, 16, 224, 224)
  - Peak single-tensor activation footprint (MB, FP32) via forward hooks
  - Single-clip (B=1) CPU inference latency (ms) with 1 thread and 4 threads (warmup=3, iters=10)

Usage:
    uv run --with torch --with torchvision --with pandas --with numpy python d:\VAD\ICML2027\src\benchmark_edge_cpu.py
"""

from __future__ import annotations

import gzip
import io
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from models_baselines_astar import build_astar_baseline
from models_nano3d import build_model

NANO_MODELS = [
    "Nano3D_v1_Anchor",
    "Nano3D_v2_TDMG",
    "Nano3D_v3_Full",
    "Nano3D_Edge_v3",
]
ASTAR_MODELS = [
    "MoViNet_A0",
    "VideoMamba_Micro",
    "MGFN_Lite_E2E",
    "UR_DMU_Lite_E2E",
    "R2Plus1D_18",
    "VideoSwin_T",
    "MViTv2_S",
]
OUT_CSV = SRC_DIR.parent / "outputs" / "edge_cpu_benchmark.csv"


def _tensor_numel(obj) -> int:
    if isinstance(obj, torch.Tensor):
        return obj.numel()
    if isinstance(obj, (tuple, list)):
        return sum(_tensor_numel(o) for o in obj)
    return 0


def profile_macs_and_peak_act(model: nn.Module, x: torch.Tensor) -> tuple[float, float, float]:
    total_macs = [0]
    peak_elems = [0]
    hooks = []

    def hook(mod, inp, out):
        elems = _tensor_numel(out)
        if elems > peak_elems[0]:
            peak_elems[0] = elems
        if isinstance(mod, nn.Conv3d):
            bb, co, to, ho, wo = out.shape
            kt, kh, kw = mod.kernel_size
            total_macs[0] += bb * co * to * ho * wo * (mod.in_channels // mod.groups) * kt * kh * kw
        elif isinstance(mod, nn.Conv2d):
            bb, co, ho, wo = out.shape
            kh, kw = mod.kernel_size
            total_macs[0] += bb * co * ho * wo * (mod.in_channels // mod.groups) * kh * kw
        elif isinstance(mod, nn.Conv1d):
            bb, co, lo = out.shape
            k = mod.kernel_size[0]
            total_macs[0] += bb * co * lo * (mod.in_channels // mod.groups) * k
        elif isinstance(mod, nn.Linear):
            total_macs[0] += int(inp[0].numel() * mod.out_features)

    for m in model.modules():
        if isinstance(m, (nn.Conv3d, nn.Conv2d, nn.Conv1d, nn.Linear, nn.BatchNorm3d, nn.BatchNorm2d, nn.LayerNorm)):
            hooks.append(m.register_forward_hook(hook))
    try:
        with torch.no_grad():
            out = model(x)
            assert torch.isfinite(out).all(), "Non-finite output!"
    finally:
        for h in hooks:
            h.remove()

    gmacs = total_macs[0] / 1e9
    gflops = 2.0 * gmacs
    peak_act_mb = (peak_elems[0] * 4) / (1024 ** 2)
    return gmacs, gflops, peak_act_mb


def state_dict_sizes_kb(model: nn.Module) -> tuple[float, float]:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    raw_bytes = buf.getvalue()
    gz_bytes = gzip.compress(raw_bytes, compresslevel=6)
    return len(raw_bytes) / 1024.0, len(gz_bytes) / 1024.0


def bench_cpu_latency(model: nn.Module, x: torch.Tensor, n_threads: int, warmup: int = 3, iters: int = 10) -> tuple[float, float]:
    torch.set_num_threads(n_threads)
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            _ = model(x)
            times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.mean(times)), float(np.std(times, ddof=1)) if len(times) > 1 else 0.0


def main() -> None:
    print(f"CPU={platform.processor()} | PyTorch={torch.__version__} | ThreadsAvail={torch.get_num_threads()}")
    x = torch.randn(1, 3, 16, 224, 224)
    rows = []

    for family, name in [("Nano3D", n) for n in NANO_MODELS] + [("A*", n) for n in ASTAR_MODELS]:
        print(f"Benchmarking {name}...", flush=True)
        model = build_model(name) if family == "Nano3D" else build_astar_baseline(name, pretrained=False)
        model.eval()
        total_p = sum(p.numel() for p in model.parameters())
        train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
        raw_kb, gz_kb = state_dict_sizes_kb(model)
        gmacs, gflops, peak_mb = profile_macs_and_peak_act(model, x)
        lat1_m, lat1_s = bench_cpu_latency(model, x, n_threads=1, warmup=3, iters=10)
        lat4_m, lat4_s = bench_cpu_latency(model, x, n_threads=4, warmup=3, iters=10)
        row = {
            "Family": family,
            "Model": name,
            "Total_Params": int(total_p),
            "Trainable_Params": int(train_p),
            "FP32_MB": round((total_p * 4) / (1024 ** 2), 4),
            "INT8_KB": round(total_p / 1024.0, 2),
            "StateDict_Raw_KB": round(raw_kb, 2),
            "StateDict_Gzip_KB": round(gz_kb, 2),
            "GMACs": round(gmacs, 4),
            "GFLOPs": round(gflops, 4),
            "Peak_Act_FP32_MB": round(peak_mb, 2),
            "CPU_1T_ms_mean": round(lat1_m, 2),
            "CPU_1T_ms_std": round(lat1_s, 2),
            "CPU_4T_ms_mean": round(lat4_m, 2),
            "CPU_4T_ms_std": round(lat4_s, 2),
        }
        rows.append(row)
        print(
            f"  params={total_p:,} | INT8={row['INT8_KB']:.1f}KB | gz={gz_kb:.1f}KB | "
            f"GMACs={gmacs:.3f} | PeakAct={peak_mb:.1f}MB | 1T={lat1_m:.1f}ms | 4T={lat4_m:.1f}ms",
            flush=True,
        )
        del model

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print(f"\nSaved {OUT_CSV} ({len(df)} models)")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()

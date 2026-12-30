"""Real ONNX Runtime FP32 & INT8 CPU Benchmark for Nano3D and A* Baselines.

Exports PyTorch models to ONNX (opset 17, dynamo=False), verifies numerical fidelity
against PyTorch FP32 outputs, applies ONNX Runtime quantization (tests static QDQ
INT8 first so Conv3d/Conv2d/Linear weights are genuinely quantized; falls back cleanly
to dynamic INT8 if an operator is unsupported, recording the exact scheme used),
and benchmarks single-clip (B=1, 16x224x224) CPU latency on 1 thread and 4 threads.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
import pandas as pd
import torch

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from models_baselines_astar import build_astar_baseline
from models_nano3d import build_model

MODELS = [
    ("Nano3D", "Nano3D_Edge_v3"),
    ("Nano3D", "Nano3D_v1_Anchor"),
    ("Nano3D", "Nano3D_v4_Stable"),
    ("Nano3D", "Nano3D_v3_Full"),
    ("A*", "MoViNet_A0"),
    ("A*", "MGFN_Lite_E2E"),
    ("A*", "UR_DMU_Lite_E2E"),
    ("A*", "VideoMamba_Micro"),
    ("A*", "S3D"),
]

OUT_CSV = SRC_DIR.parent / "outputs" / "onnx_int8_benchmark.csv"


class SyntheticCalibReader(CalibrationDataReader):
    def __init__(self, input_name: str, n_samples: int = 8, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.data = [
            {input_name: rng.uniform(0.0, 1.0, size=(1, 3, 16, 224, 224)).astype(np.float32)}
            for _ in range(n_samples)
        ]
        self.idx = 0

    def get_next(self):
        if self.idx >= len(self.data):
            return None
        item = self.data[self.idx]
        self.idx += 1
        return item


def bench_ort(onnx_path: str, x_np: np.ndarray, threads: int, warmup: int = 3, iters: int = 10) -> tuple[float, float, np.ndarray]:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out = None
    for _ in range(warmup):
        out = sess.run(None, {in_name: x_np})[0]
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = sess.run(None, {in_name: x_np})[0]
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.mean(times)), float(np.std(times, ddof=1)) if len(times) > 1 else 0.0, np.asarray(out)


def export_onnx_fp32(model: torch.nn.Module, x_t: torch.Tensor, out_path: str) -> None:
    kwargs = dict(
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["clip"],
        output_names=["logit"],
    )
    try:
        torch.onnx.export(model, x_t, out_path, dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(model, x_t, out_path, **kwargs)


def main() -> None:
    print(f"PyTorch={torch.__version__} | ONNXRuntime={ort.__version__} | Providers={ort.get_available_providers()}", flush=True)
    torch.manual_seed(42)
    x_t = torch.rand(1, 3, 16, 224, 224, dtype=torch.float32)
    x_np = x_t.numpy()
    rows = []

    with tempfile.TemporaryDirectory(prefix="nano3d_onnx_") as tmpdir:
        for family, name in MODELS:
            print(f"\n[{family}] {name}...", flush=True)
            # ...
            model = build_model(name) if family == "Nano3D" else build_astar_baseline(name, pretrained=False)
            model.eval()
            with torch.no_grad():
                pt_out = model(x_t).numpy().reshape(-1)

            fp32_path = os.path.join(tmpdir, f"{name}_fp32.onnx")
            int8_path = os.path.join(tmpdir, f"{name}_int8.onnx")

            try:
                export_onnx_fp32(model, x_t, fp32_path)
            except Exception as exc:
                print(f"  EXPORT FAILED: {exc}", flush=True)
                rows.append({"Family": family, "Model": name, "Quant_Scheme": f"EXPORT_FAIL:{type(exc).__name__}"})
                del model
                continue

            fp32_kb = os.path.getsize(fp32_path) / 1024.0
            f1_m, f1_s, ort_fp32_out = bench_ort(fp32_path, x_np, threads=1)
            f4_m, f4_s, _ = bench_ort(fp32_path, x_np, threads=4)
            max_diff = float(np.max(np.abs(pt_out - ort_fp32_out.reshape(-1))))

            # Attempt static QDQ INT8 (skip static on VideoMamba_Micro whose unrolled SSM scan takes >6 min; use dynamic INT8 there)
            quant_scheme = "STATIC_QDQ_S8S8"
            i1_m = i1_s = i4_m = i4_s = float("nan")
            int8_kb = float("nan")
            int8_diff = float("nan")

            if name == "VideoMamba_Micro":
                try:
                    quantize_dynamic(model_input=fp32_path, model_output=int8_path, weight_type=QuantType.QUInt8)
                    quant_scheme = "DYNAMIC_QUINT8"
                    int8_kb = os.path.getsize(int8_path) / 1024.0
                    i1_m, i1_s, ort_i8_out = bench_ort(int8_path, x_np, threads=1)
                    i4_m, i4_s, _ = bench_ort(int8_path, x_np, threads=4)
                    int8_diff = float(np.max(np.abs(ort_fp32_out.reshape(-1) - ort_i8_out.reshape(-1))))
                except Exception as exc_dyn:
                    print(f"  Dynamic INT8 FAILED: {exc_dyn}", flush=True)
                    quant_scheme = f"QUANT_FAIL:{type(exc_dyn).__name__}"
            else:
                try:
                    reader = SyntheticCalibReader("clip", n_samples=4, seed=42)
                    quantize_static(
                        model_input=fp32_path,
                        model_output=int8_path,
                        calibration_data_reader=reader,
                        quant_format=QuantFormat.QDQ,
                        per_channel=True,
                        activation_type=QuantType.QUInt8,
                        weight_type=QuantType.QInt8,
                    )
                    quant_scheme = "STATIC_QDQ_W8A8"
                    int8_kb = os.path.getsize(int8_path) / 1024.0
                    i1_m, i1_s, ort_i8_out = bench_ort(int8_path, x_np, threads=1)
                    i4_m, i4_s, _ = bench_ort(int8_path, x_np, threads=4)
                    int8_diff = float(np.max(np.abs(ort_fp32_out.reshape(-1) - ort_i8_out.reshape(-1))))
                except Exception as exc_static:
                    print(f"  Static QDQ skipped/failed ({type(exc_static).__name__}: {str(exc_static)[:120]}); trying dynamic INT8...", flush=True)
                    try:
                        if os.path.exists(int8_path):
                            os.remove(int8_path)
                        quantize_dynamic(
                            model_input=fp32_path,
                            model_output=int8_path,
                            weight_type=QuantType.QUInt8,
                        )
                        quant_scheme = "DYNAMIC_QUINT8"
                        int8_kb = os.path.getsize(int8_path) / 1024.0
                        i1_m, i1_s, ort_i8_out = bench_ort(int8_path, x_np, threads=1)
                        i4_m, i4_s, _ = bench_ort(int8_path, x_np, threads=4)
                        int8_diff = float(np.max(np.abs(ort_fp32_out.reshape(-1) - ort_i8_out.reshape(-1))))
                    except Exception as exc_dyn:
                        print(f"  Dynamic INT8 FAILED: {exc_dyn}", flush=True)
                        quant_scheme = f"QUANT_FAIL:{type(exc_dyn).__name__}"

            ratio = fp32_kb / int8_kb if int8_kb > 0 and np.isfinite(int8_kb) else float("nan")
            speedup_4t = f4_m / i4_m if i4_m > 0 and np.isfinite(i4_m) else float("nan")
            row = {
                "Family": family,
                "Model": name,
                "Quant_Scheme": quant_scheme,
                "ONNX_FP32_KB": round(fp32_kb, 2),
                "ONNX_INT8_KB": round(int8_kb, 2) if np.isfinite(int8_kb) else None,
                "Compression_Ratio": round(ratio, 2) if np.isfinite(ratio) else None,
                "Max_Abs_Diff_FP32_vs_PT": round(max_diff, 7),
                "Max_Abs_Diff_INT8_vs_FP32": round(int8_diff, 5) if np.isfinite(int8_diff) else None,
                "ORT_FP32_1T_ms": round(f1_m, 2),
                "ORT_FP32_1T_std": round(f1_s, 2),
                "ORT_FP32_4T_ms": round(f4_m, 2),
                "ORT_FP32_4T_std": round(f4_s, 2),
                "ORT_INT8_1T_ms": round(i1_m, 2) if np.isfinite(i1_m) else None,
                "ORT_INT8_1T_std": round(i1_s, 2) if np.isfinite(i1_s) else None,
                "ORT_INT8_4T_ms": round(i4_m, 2) if np.isfinite(i4_m) else None,
                "ORT_INT8_4T_std": round(i4_s, 2) if np.isfinite(i4_s) else None,
                "Speedup_4T_INT8_vs_FP32": round(speedup_4t, 2) if np.isfinite(speedup_4t) else None,
            }
            rows.append(row)
            OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
            print(
                f"  {quant_scheme} | FP32={fp32_kb:.1f}KB -> INT8={int8_kb:.1f}KB ({ratio:.2f}x) | "
                f"diff={max_diff:.2e} | 1T: {f1_m:.1f}->{i1_m:.1f}ms | 4T: {f4_m:.1f}->{i4_m:.1f}ms ({speedup_4t:.2f}x)",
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

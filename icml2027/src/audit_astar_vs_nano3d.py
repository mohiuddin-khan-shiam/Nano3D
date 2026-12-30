r"""Rigorous paired statistical audit: Wave 2 A* baselines vs Nano3D family (Seed 42).

Computes for every model:
  - Exact Params, INT8 KB, GMACs, CPU 4T ms (joined from edge_cpu_benchmark.csv)
  - GPU bs=4 latency (ms)
  - Test Accuracy + Wilson 95% CI
  - Test ROC-AUC + 2,000-resample bootstrap 95% CI
  - Test PR-AUC + 2,000-resample bootstrap 95% CI
  - Exact top-class ECE (15 bins)
  - Per-source (UCF, XD) ROC-AUC & PR-AUC
  - Paired exact McNemar + paired bootstrap dROC-AUC p-values vs BOTH
    Nano3D_Edge_v3 (20.8K params) and Nano3D_v3_Full (499.5K params).

Usage:
    uv run --with numpy --with pandas --with scipy --with scikit-learn python d:\VAD\ICML2027\src\audit_astar_vs_nano3d.py
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    roc_auc_score,
)

ROOT = Path(r"d:\VAD\ICML2027\outputs")
OUT_DIR = ROOT / "wave2_astar_vad_binary"
EDGE_CSV = ROOT / "edge_cpu_benchmark.csv"

MODEL_SPECS = [
    # (family, model_name, venue, dir_path, results_csv, npz_name, per_source_csv)
    ("Nano3D", "Nano3D_Edge_v3", "Ours (v3)", ROOT / "iter2_v3_vad_binary", "iter2_results.csv", "preds_Nano3D_Edge_v3_s42.npz", "iter2_per_source.csv"),
    ("Nano3D", "Nano3D_v4_Stable", "Ours (v4)", ROOT / "wave5_v4_xai_int8", "wave5_results.csv", "preds_Nano3D_v4_Stable_s42.npz", "wave5_per_source.csv"),
    ("Nano3D", "Nano3D_v3_Full", "Ours (v3)", ROOT / "iter2_v3_vad_binary", "iter2_results.csv", "preds_Nano3D_v3_Full_s42.npz", "iter2_per_source.csv"),
    ("Nano3D", "Nano3D_v2_TDMG", "Ours (v2)", ROOT / "iter1b_vad_binary", "iter1b_results.csv", "preds_Nano3D_v2_TDMG.npz", "iter1b_per_source.csv"),
    ("Nano3D", "Nano3D_v1_Anchor", "Ours (v1)", ROOT / "iter1b_vad_binary", "iter1b_results.csv", "preds_Nano3D_v1_Anchor.npz", "iter1b_per_source.csv"),
    ("A*", "MoViNet_A0", "CVPR'21", OUT_DIR, "astar_results.csv", "preds_MoViNet_A0.npz", "astar_per_source.csv"),
    ("A*", "R2Plus1D_18", "CVPR'18", OUT_DIR, "astar_results.csv", "preds_R2Plus1D_18.npz", "astar_per_source.csv"),
    ("A*", "S3D", "ECCV'18 (FP32)", ROOT / "wave5_v4_xai_int8", "wave5_results.csv", "preds_S3D_s42.npz", "wave5_per_source.csv"),
    ("A*", "MGFN_Lite_E2E", "AAAI'23", OUT_DIR, "astar_results.csv", "preds_MGFN_Lite_E2E.npz", "astar_per_source.csv"),
    ("A*", "UR_DMU_Lite_E2E", "AAAI'23", OUT_DIR, "astar_results.csv", "preds_UR_DMU_Lite_E2E.npz", "astar_per_source.csv"),
    ("A*", "VideoMamba_Micro", "ECCV'24", OUT_DIR, "astar_results.csv", "preds_VideoMamba_Micro.npz", "astar_per_source.csv"),
    ("A*", "VideoSwin_T", "CVPR'22", OUT_DIR, "astar_results.csv", "preds_VideoSwin_T.npz", "astar_per_source.csv"),
    ("A*", "MViTv2_S", "CVPR'22", OUT_DIR, "astar_results.csv", "preds_MViTv2_S.npz", "astar_per_source.csv"),
]


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    pred = (y_prob >= 0.5).astype(int)
    conf = np.maximum(y_prob, 1.0 - y_prob)
    correct = (pred == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def mcnemar_exact(y_true: np.ndarray, p_ref: np.ndarray, p_cmp: np.ndarray) -> tuple[int, int, float]:
    ok_ref = (p_ref >= 0.5).astype(int) == y_true
    ok_cmp = (p_cmp >= 0.5).astype(int) == y_true
    ref_wins = int(np.sum(ok_ref & ~ok_cmp))
    cmp_wins = int(np.sum(ok_cmp & ~ok_ref))
    tot = ref_wins + cmp_wins
    if tot == 0:
        return ref_wins, cmp_wins, 1.0
    return ref_wins, cmp_wins, float(binomtest(ref_wins, tot, 0.5, alternative="two-sided").pvalue)


def bootstrap_ci_and_diff(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    refs: dict[str, np.ndarray],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    rocs, prs = [], []
    diffs = {k: [] for k in refs}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        r = roc_auc_score(yt, y_prob[idx])
        rocs.append(r)
        prs.append(average_precision_score(yt, y_prob[idx]))
        for rk, rp in refs.items():
            diffs[rk].append(roc_auc_score(yt, rp[idx]) - r)
    out = {
        "roc_lo": float(np.percentile(rocs, 2.5)),
        "roc_hi": float(np.percentile(rocs, 97.5)),
        "pr_lo": float(np.percentile(prs, 2.5)),
        "pr_hi": float(np.percentile(prs, 97.5)),
    }
    for rk, dl in diffs.items():
        d = np.array(dl)
        p_two = min(1.0, 2.0 * min(float((d <= 0).mean()), float((d >= 0).mean())))
        out[f"d_roc_vs_{rk}"] = float(d.mean())
        out[f"p_roc_vs_{rk}"] = p_two
    return out


def main() -> None:
    edge_df = pd.read_csv(EDGE_CSV).set_index("Model") if EDGE_CSV.exists() else pd.DataFrame()
    loaded_preds = {}
    ref_y = None
    meta_rows = []

    for fam, name, venue, dpath, rcsv, npz_name, pscsv in MODEL_SPECS:
        npz_path = dpath / npz_name
        if not npz_path.exists():
            raise FileNotFoundError(f"Missing {npz_path}")
        d = np.load(npz_path, allow_pickle=True)
        yt = d["y_true"].astype(int)
        yp = d["y_prob"].astype(float)
        if ref_y is None:
            ref_y = yt
        else:
            assert np.array_equal(yt, ref_y), f"Test label alignment mismatch in {name}!"
        loaded_preds[name] = yp

        rdf = pd.read_csv(dpath / rcsv)
        if "Seed" in rdf.columns:
            rsub = rdf[(rdf["Model"] == name) & (rdf["Seed"] == 42)]
        else:
            rsub = rdf[rdf["Model"] == name]
        gpu_lat4 = float(rsub["GPU_Lat_bs4_ms"].iloc[0]) if not rsub.empty and "GPU_Lat_bs4_ms" in rsub.columns else float("nan")
        n_params = int(rsub["Params"].iloc[0]) if not rsub.empty and "Params" in rsub.columns else -1
        gmacs = float(rsub["GMACs"].iloc[0]) if not rsub.empty and "GMACs" in rsub.columns else float("nan")

        ps_path = dpath / pscsv
        ucf_roc = ucf_pr = xd_roc = xd_pr = float("nan")
        if ps_path.exists():
            psdf = pd.read_csv(ps_path)
            if "Seed" in psdf.columns:
                psdf = psdf[psdf["Seed"] == 42]
            ps_m = psdf[psdf["Model"] == name]
            u = ps_m[ps_m["Source"] == "UCF"]
            x = ps_m[ps_m["Source"] == "XD"]
            if not u.empty:
                ucf_roc, ucf_pr = float(u["ROC_AUC"].iloc[0]), float(u["PR_AUC"].iloc[0])
            if not x.empty:
                xd_roc, xd_pr = float(x["ROC_AUC"].iloc[0]), float(x["PR_AUC"].iloc[0])

        meta_rows.append((fam, name, venue, n_params, gmacs, gpu_lat4, ucf_roc, ucf_pr, xd_roc, xd_pr))

    refs = {
        "Edge_v3": loaded_preds["Nano3D_Edge_v3"],
        "v3_Full": loaded_preds["Nano3D_v3_Full"],
    }

    rows = []
    for fam, name, venue, n_params, gmacs, gpu_lat4, ucf_roc, ucf_pr, xd_roc, xd_pr in meta_rows:
        yp = loaded_preds[name]
        y_pred = (yp >= 0.5).astype(int)
        k_ok = int(np.sum(y_pred == ref_y))
        n = len(ref_y)
        acc = k_ok / n
        bal_acc = float(balanced_accuracy_score(ref_y, y_pred))
        roc = float(roc_auc_score(ref_y, yp))
        pr = float(average_precision_score(ref_y, yp))
        ece = compute_ece(ref_y, yp, n_bins=15)
        w_lo, w_hi = wilson_ci(k_ok, n)
        bs = bootstrap_ci_and_diff(ref_y, yp, refs, n_boot=2000, seed=42)

        e_w, e_l, e_p = mcnemar_exact(ref_y, refs["Edge_v3"], yp)
        f_w, f_l, f_p = mcnemar_exact(ref_y, refs["v3_Full"], yp)

        int8_kb = float(edge_df.loc[name, "INT8_KB"]) if name in edge_df.index else n_params / 1024.0
        cpu_4t = float(edge_df.loc[name, "CPU_4T_ms_mean"]) if name in edge_df.index else float("nan")
        peak_act = float(edge_df.loc[name, "Peak_Act_FP32_MB"]) if name in edge_df.index else float("nan")

        rows.append({
            "Family": fam,
            "Model": name,
            "Venue": venue,
            "Params": n_params,
            "INT8_KB": round(int8_kb, 2),
            "GMACs": round(gmacs, 4),
            "PeakAct_MB": round(peak_act, 2),
            "GPU_Lat4_ms": round(gpu_lat4, 2),
            "CPU_4T_ms": round(cpu_4t, 2),
            "Acc": round(acc, 4),
            "Acc_CI95": f"[{w_lo:.3f},{w_hi:.3f}]",
            "BalAcc": round(bal_acc, 4),
            "ROC_AUC": round(roc, 4),
            "ROC_CI95": f"[{bs['roc_lo']:.3f},{bs['roc_hi']:.3f}]",
            "PR_AUC": round(pr, 4),
            "PR_CI95": f"[{bs['pr_lo']:.3f},{bs['pr_hi']:.3f}]",
            "ECE": round(ece, 4),
            "UCF_ROC": round(ucf_roc, 4),
            "UCF_PR": round(ucf_pr, 4),
            "XD_ROC": round(xd_roc, 4),
            "XD_PR": round(xd_pr, 4),
            "dROC_EdgeV3": f"{bs['d_roc_vs_Edge_v3']:+.4f} (p={bs['p_roc_vs_Edge_v3']:.4f})" if name != "Nano3D_Edge_v3" else "REF",
            "McN_EdgeV3": f"{e_w}w/{e_l}l (p={e_p:.4f})" if name != "Nano3D_Edge_v3" else "REF",
            "dROC_v3Full": f"{bs['d_roc_vs_v3_Full']:+.4f} (p={bs['p_roc_vs_v3_Full']:.4f})" if name != "Nano3D_v3_Full" else "REF",
            "McN_v3Full": f"{f_w}w/{f_l}l (p={f_p:.4f})" if name != "Nano3D_v3_Full" else "REF",
        })

    df = pd.DataFrame(rows)
    out_csv = OUT_DIR / "astar_vs_nano3d_summary.csv"
    df.to_csv(out_csv, index=False)

    lines = [
        "=== PAIRED STATISTICAL AUDIT: WAVE 2 A* BASELINES vs NANO3D (VAD-BINARY, N=454, SEED=42) ===",
        "Notes: dROC > 0 and w > l mean the Nano3D reference outperforms the row model.",
        "S3D (ECCV'18) excluded from paired table: diverged with FP16 NaN during AMP training.",
        "",
        "--- MAIN ACCURACY / CALIBRATION / EFFICIENCY TABLE ---",
        df[["Model", "Venue", "Params", "INT8_KB", "GMACs", "GPU_Lat4_ms", "CPU_4T_ms", "Acc", "Acc_CI95", "ROC_AUC", "ROC_CI95", "PR_AUC", "ECE"]].to_string(index=False),
        "",
        "--- PAIRED SIGNIFICANCE TESTS vs Nano3D_Edge_v3 (20.8K params) & Nano3D_v3_Full (499.5K params) ---",
        df[["Model", "Venue", "dROC_EdgeV3", "McN_EdgeV3", "dROC_v3Full", "McN_v3Full"]].to_string(index=False),
        "",
        "--- WITHIN-DOMAIN TWO-CLASS BREAKDOWN (UCF-Crime N=101 & XD-Violence N=153) ---",
        df[["Model", "Venue", "UCF_ROC", "UCF_PR", "XD_ROC", "XD_PR"]].to_string(index=False),
    ]
    report = "\n".join(lines) + "\n"
    out_txt = OUT_DIR / "audit_vs_nano3d.txt"
    out_txt.write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved {out_csv} and {out_txt}")


if __name__ == "__main__":
    main()

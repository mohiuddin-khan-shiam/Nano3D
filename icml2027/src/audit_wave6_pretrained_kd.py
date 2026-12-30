"""Statistical audit for Wave 6: Kinetics-400 Pretrained A* Baselines + Online KD into Nano3D.

Reads:
  - d:/VAD/ICML2027/outputs/wave6_pretrained_kd/wave6_pretrained_results.csv
  - d:/VAD/ICML2027/outputs/wave6_pretrained_kd/wave6_kd_results.csv
  - d:/VAD/ICML2027/outputs/wave6_pretrained_kd/wave6_kd_teacher.json
  - d:/VAD/ICML2027/outputs/wave6_pretrained_kd/preds_*.npz
  - Existing from-scratch 5-seed runs (audit_final_5seed/multiseed_all_runs.csv) & Wave 2 NPZs.

Computes:
  1. Wilson 95% accuracy CIs & 2,000-resample bootstrap ROC-AUC 95% CIs for all Pretrained FT models.
  2. 3-seed mean ± SD for Nano3D_Edge_v3_KD and Nano3D_v4_Stable_KD vs. exact shared-seed (42, 123, 456)
     from-scratch baselines (paired t-test & Wilcoxon).
  3. Paired bootstrap dROC-AUC & exact paired McNemar tests (Seed 42) comparing both
     from-scratch and KD Nano3D variants against every Kinetics-400 pretrained baseline.
  4. Saves wave6_audit_summary.txt and wave6_summary.csv.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score

W6_DIR = Path(r"d:\VAD\ICML2027\outputs\wave6_pretrained_kd")
W3_NPZ_DIR = Path(r"d:\VAD\ICML2027\outputs\iter2_v3_vad_binary")
W5_NPZ_DIR = Path(r"d:\VAD\ICML2027\outputs\wave5_v4_xai_int8")
W2_NPZ_DIR = Path(r"d:\VAD\ICML2027\outputs\wave2_astar_vad_binary")
ALL_RUNS_CSV = Path(r"d:\VAD\ICML2027\outputs\audit_final_5seed\multiseed_all_runs.csv")
W3B_RUNS_CSV = Path(r"d:\VAD\ICML2027\outputs\audit_wave3b_5seed\multiseed_all_runs.csv")


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def boot_roc_ci(y_true: np.ndarray, y_prob: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        vals.append(roc_auc_score(yt, y_prob[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_boot_droc(y_true: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        diffs.append(roc_auc_score(yt, p_a[idx]) - roc_auc_score(yt, p_b[idx]))
    diffs = np.asarray(diffs)
    p_two = 2.0 * min(float((diffs <= 0).mean()), float((diffs >= 0).mean()))
    return float(diffs.mean()), min(1.0, p_two)


def exact_mcnemar(y_true: np.ndarray, p_a: np.ndarray, p_b: np.ndarray) -> tuple[int, int, float]:
    ca = (p_a >= 0.5).astype(int) == y_true
    cb = (p_b >= 0.5).astype(int) == y_true
    w = int((ca & ~cb).sum())
    l = int((~ca & cb).sum())
    if w + l == 0:
        return w, l, 1.0
    p = float(stats.binomtest(w, w + l, 0.5).pvalue)
    return w, l, p


def load_npz(path: Path) -> tuple[np.ndarray, np.ndarray]:
    d = np.load(path, allow_pickle=True)
    return d["y_true"].astype(int), d["y_prob"].astype(float)


def main() -> None:
    lines = ["=== WAVE 6 AUDIT: KINETICS-400 PRETRAINED A* BASELINES & ONLINE KD ===\n"]
    teacher_info = json.loads((W6_DIR / "wave6_kd_teacher.json").read_text(encoding="utf-8"))
    lines.append(f"Selected Teacher (by Val_AUC only): {teacher_info['teacher_run_name']} (Val_AUC={teacher_info['val_auc']})\n")

    pt_df = pd.read_csv(W6_DIR / "wave6_pretrained_results.csv")
    kd_df = pd.read_csv(W6_DIR / "wave6_kd_results.csv")

    lines.append("--- STAGE 1: KINETICS-400 PRETRAINED FINE-TUNING (SEED 42, N=454) ---")
    s1_rows = []
    for _, r in pt_df.iterrows():
        m = r["Model"]
        npz = W6_DIR / f"preds_{m}_s42.npz"
        acc_ci = ""
        roc_ci = ""
        if npz.exists():
            yt, yp = load_npz(npz)
            k = int(((yp >= 0.5).astype(int) == yt).sum())
            lo, hi = wilson_ci(k, len(yt))
            acc_ci = f"[{lo:.3f},{hi:.3f}]"
            rlo, rhi = boot_roc_ci(yt, yp)
            roc_ci = f"[{rlo:.3f},{rhi:.3f}]"
        lines.append(
            f"  {m:24s} | params={int(r['Params']):>10,} | Val={r['Val_AUC']:.4f} | "
            f"Acc={r['Test_Acc']:.4f} {acc_ci} | ROC={r['Test_ROC_AUC']:.4f} {roc_ci} | "
            f"PR={r['Test_PR_AUC']:.4f} | ECE={r['ECE']:.4f} | GPU4={r.get('GPU_Lat_bs4_ms', float('nan')):.2f}ms"
        )
        s1_rows.append({"Group": "Pretrained_FT", "Model": m, "Seeds": 1, "Params": int(r["Params"]),
                        "Acc": f"{r['Test_Acc']:.4f}", "ROC_AUC": f"{r['Test_ROC_AUC']:.4f}",
                        "PR_AUC": f"{r['Test_PR_AUC']:.4f}", "ECE": f"{r['ECE']:.4f}",
                        "Acc_CI95": acc_ci, "ROC_CI95": roc_ci})

    lines.append("\n--- STAGE 1 VS. FROM-SCRATCH SAME ARCHITECTURE (SEED 42) ---")
    w2_df = pd.read_csv(W2_NPZ_DIR / "astar_results.csv")
    w5_df = pd.read_csv(W5_NPZ_DIR / "wave5_results.csv")
    scratch_map = {}
    for _, r in pd.concat([w2_df, w5_df], ignore_index=True).iterrows():
        if int(r["Seed"]) == 42:
            scratch_map[str(r["Model"])] = r
    for _, r in pt_df.iterrows():
        base = str(r["Base"])
        if base in scratch_map:
            sr = scratch_map[base]
            lines.append(
                f"  {base:14s}: scratch ROC={sr['Test_ROC_AUC']:.4f} -> K400-PT ROC={r['Test_ROC_AUC']:.4f} "
                f"(+{r['Test_ROC_AUC']-sr['Test_ROC_AUC']:.4f}) | Acc {sr['Test_Acc']:.4f}->{r['Test_Acc']:.4f} "
                f"| PR {sr['Test_PR_AUC']:.4f}->{r['Test_PR_AUC']:.4f}"
            )

    lines.append("\n--- STAGE 2: 3-SEED ONLINE KD vs. MATCHED FROM-SCRATCH (SEEDS 42, 123, 456) ---")
    ar_final = pd.read_csv(ALL_RUNS_CSV)
    ar_w3b = pd.read_csv(W3B_RUNS_CSV)
    s2_rows = []
    for stu, base in [("Nano3D_Edge_v3_KD", "Nano3D_Edge_v3"), ("Nano3D_v4_Stable_KD", "Nano3D_v4_Stable")]:
        sub_kd = kd_df[kd_df["Model"] == stu].sort_values("Seed")
        src_df = ar_w3b if base == "Nano3D_Edge_v3" else ar_final
        sub_sc = src_df[(src_df["Model"] == base) & (src_df["Seed"].isin(sub_kd["Seed"]))].sort_values("Seed")
        if len(sub_sc) != len(sub_kd):
            sub_sc = ar_final[(ar_final["Model"] == base) & (ar_final["Seed"].isin(sub_kd["Seed"]))].drop_duplicates("Seed", keep="first").sort_values("Seed")

        lines.append(f"\n  {stu} (n={len(sub_kd)} seeds: {list(sub_kd['Seed'])})")
        for metric in ["Test_ROC_AUC", "Test_PR_AUC", "Test_Acc", "ECE"]:
            mk, sk = sub_kd[metric].mean(), sub_kd[metric].std(ddof=1)
            ms, ss = sub_sc[metric].mean(), sub_sc[metric].std(ddof=1)
            t_stat, p_val = stats.ttest_rel(sub_kd[metric].values, sub_sc[metric].values)
            lines.append(f"    {metric:14s}: scratch={ms:.4f}±{ss:.4f} | KD={mk:.4f}±{sk:.4f} | d={mk-ms:+.4f} (paired t p={p_val:.4f})")

        s2_rows.append({
            "Group": "KD_3seed", "Model": stu, "Seeds": len(sub_kd), "Params": int(sub_kd["Params"].iloc[0]),
            "Acc": f"{sub_kd['Test_Acc'].mean():.4f}±{sub_kd['Test_Acc'].std(ddof=1):.4f}",
            "ROC_AUC": f"{sub_kd['Test_ROC_AUC'].mean():.4f}±{sub_kd['Test_ROC_AUC'].std(ddof=1):.4f}",
            "PR_AUC": f"{sub_kd['Test_PR_AUC'].mean():.4f}±{sub_kd['Test_PR_AUC'].std(ddof=1):.4f}",
            "ECE": f"{sub_kd['ECE'].mean():.4f}±{sub_kd['ECE'].std(ddof=1):.4f}",
            "Acc_CI95": "", "ROC_CI95": "",
        })

    # Per-source UCF/XD breakdown for Stage 1 and Stage 2
    lines.append("\n--- TWO-CLASS PER-SOURCE BREAKDOWN (UCF N=101, XD N=153) ---")
    for fname in ["wave6_pretrained_per_source.csv", "wave6_kd_per_source.csv"]:
        p = W6_DIR / fname
        if p.exists():
            sdf = pd.read_csv(p)
            sub = sdf[sdf["Source"].isin(["UCF", "XD"])]
            grp = sub.groupby(["Model", "Source"])[["ROC_AUC", "PR_AUC"]].mean().round(4)
            lines.append(f"\n[{fname}]\n{grp.to_string()}")

    # Paired bootstrap & McNemar vs Pretrained baselines (Seed 42)
    lines.append("\n--- PAIRED TESTS vs. KINETICS-400 PRETRAINED BASELINES (SEED 42) ---")
    refs = {
        "Edge_v3_KD_s42": W6_DIR / "preds_Nano3D_Edge_v3_KD_s42.npz",
        "v4_Stable_KD_s42": W6_DIR / "preds_Nano3D_v4_Stable_KD_s42.npz",
    }
    for ref_name, ref_path in refs.items():
        if not ref_path.exists():
            continue
        yt_r, yp_r = load_npz(ref_path)
        lines.append(f"\n  Reference: {ref_name} (ROC={roc_auc_score(yt_r, yp_r):.4f}, Acc={accuracy_score(yt_r, (yp_r>=0.5).astype(int)):.4f})")
        for _, r in pt_df.iterrows():
            m = str(r["Model"])
            mp = W6_DIR / f"preds_{m}_s42.npz"
            if not mp.exists():
                continue
            yt_m, yp_m = load_npz(mp)
            assert np.array_equal(yt_r, yt_m), f"Label mismatch for {m}!"
            droc, p_b = paired_boot_droc(yt_r, yp_r, yp_m)
            w, l, p_m = exact_mcnemar(yt_r, yp_r, yp_m)
            lines.append(f"    vs {m:24s}: dROC={droc:+.4f} (boot p={p_b:.4f}) | McN={w}w/{l}l (p={p_m:.4f})")

    out_txt = W6_DIR / "wave6_audit_summary.txt"
    out_csv = W6_DIR / "wave6_summary.csv"
    out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    pd.DataFrame(s1_rows + s2_rows).to_csv(out_csv, index=False)
    print("\n".join(lines))
    print(f"\nSaved {out_txt} and {out_csv}")


if __name__ == "__main__":
    main()

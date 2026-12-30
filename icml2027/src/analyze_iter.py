"""Rigorous statistical analyzer for Iteration outputs (Wilson CIs, paired McNemar, Bootstrap AUC).

Usage:
    uv run --with numpy --with pandas --with scipy --with scikit-learn python analyze_iter.py --dir outputs/iter1 --anchor Nano3D_v1_Anchor
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, roc_auc_score


def compute_ece_correct(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    """Exact top-class Expected Calibration Error using conf = max(p, 1 - p)."""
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
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def mcnemar_exact(y_true: np.ndarray, p_a: np.ndarray, p_b: np.ndarray) -> tuple[int, int, float]:
    ok_a = (p_a >= 0.5).astype(int) == y_true
    ok_b = (p_b >= 0.5).astype(int) == y_true
    b = int(np.sum(ok_b & ~ok_a))  # B wins, A loses
    c = int(np.sum(ok_a & ~ok_b))  # A wins, B loses
    n = b + c
    if n == 0:
        return b, c, 1.0
    pval = float(binomtest(b, n, 0.5, alternative="two-sided").pvalue)
    return b, c, pval


def bootstrap_auc_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    anchor_prob: np.ndarray | None = None,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    rocs = []
    prs = []
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        yp = y_prob[idx]
        r = roc_auc_score(yt, yp)
        rocs.append(r)
        prs.append(average_precision_score(yt, yp))
        if anchor_prob is not None:
            diffs.append(r - roc_auc_score(yt, anchor_prob[idx]))
    out = {
        "roc_lo": float(np.percentile(rocs, 2.5)),
        "roc_hi": float(np.percentile(rocs, 97.5)),
        "pr_lo": float(np.percentile(prs, 2.5)),
        "pr_hi": float(np.percentile(prs, 97.5)),
    }
    if anchor_prob is not None and diffs:
        d = np.array(diffs)
        p_two = 2.0 * min(float((d <= 0).mean()), float((d >= 0).mean()))
        out["d_roc_mean"] = float(d.mean())
        out["d_roc_p"] = min(1.0, p_two)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    parser.add_argument("--anchor", default="Nano3D_v1_Anchor")
    args = parser.parse_args()

    out_dir = Path(args.dir)
    res_files = sorted(out_dir.glob("*results.csv"))
    if not res_files:
        raise FileNotFoundError(f"No *results.csv in {out_dir}")
    df = pd.read_csv(res_files[0])
    print(f"Loaded {res_files[0]} ({len(df)} models)\n")

    # Noise floor
    n_test = int(df["Test_N"].iloc[0])
    p_ref = float(df["Test_Acc"].max())
    se = math.sqrt(p_ref * (1.0 - p_ref) / n_test)
    print(f"=== NOISE FLOOR (N={n_test}, p={p_ref:.3f}) ===")
    print(f"SE = {se:.4f} ({se*100:.2f} pts) | MDE_80% ≈ {2.80*se:.4f} ({2.80*se*100:.2f} pts)\n")

    anchor_npz_path = out_dir / f"preds_{args.anchor}.npz"
    anchor_y = None
    anchor_p = None
    if anchor_npz_path.exists():
        ad = np.load(anchor_npz_path, allow_pickle=True)
        anchor_y = ad["y_true"].astype(int)
        anchor_p = ad["y_prob"].astype(float)

    print("=== MAIN STATISTICAL AUDIT ===")
    audit_rows = []
    for _, row in df.iterrows():
        m = row["Model"]
        npz_path = out_dir / f"preds_{m}.npz"
        if not npz_path.exists():
            continue
        d = np.load(npz_path, allow_pickle=True)
        yt = d["y_true"].astype(int)
        yp = d["y_prob"].astype(float)
        k_ok = int(np.sum((yp >= 0.5).astype(int) == yt))
        w_lo, w_hi = wilson_ci(k_ok, len(yt))
        bs = bootstrap_auc_ci(yt, yp, anchor_p if (anchor_p is not None and m != args.anchor) else None)
        mc_str = "anchor"
        droc_str = "anchor"
        if anchor_p is not None and m != args.anchor:
            b, c, pval = mcnemar_exact(yt, anchor_p, yp)
            mc_str = f"{b}w/{c}l (p={pval:.3f})"
            droc_str = f"{bs['d_roc_mean']:+.4f} (p={bs['d_roc_p']:.3f})"
        ece_fixed = compute_ece_correct(yt, yp, n_bins=15)
        audit_rows.append(
            {
                "Model": m,
                "Params": int(row["Params"]),
                "GMACs": row["GMACs"],
                "Acc [Wilson 95%]": f"{row['Test_Acc']:.4f} [{w_lo:.3f},{w_hi:.3f}]",
                "ROC-AUC [Boot 95%]": f"{row['Test_ROC_AUC']:.4f} [{bs['roc_lo']:.3f},{bs['roc_hi']:.3f}]",
                "PR-AUC": f"{row['Test_PR_AUC']:.4f}",
                "ECE": f"{ece_fixed:.4f}",
                "dROC vs Anchor": droc_str,
                "McNemar vs Anchor": mc_str,
            }
        )
    print(pd.DataFrame(audit_rows).to_string(index=False))

    src_files = sorted(out_dir.glob("*per_source.csv"))
    if src_files:
        sdf = pd.read_csv(src_files[0])
        print("\n=== PER-SOURCE ROC-AUC ===")
        piv = sdf.pivot(index="Model", columns="Source", values="ROC_AUC")
        print(piv.to_string())
        if args.anchor in piv.index:
            print(f"\n=== PER-SOURCE DELTA ROC-AUC vs {args.anchor} ===")
            print((piv - piv.loc[args.anchor]).round(4).to_string())


if __name__ == "__main__":
    main()

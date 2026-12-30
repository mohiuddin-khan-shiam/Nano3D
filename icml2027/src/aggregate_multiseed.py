r"""Aggregate multi-seed results across iter1b, iter2_v3, and wave3b_5seed.

Computes:
  - Per-model mean ± std across seeds for Acc, BalAcc, ROC-AUC, PR-AUC, Anom_F1, ECE, Lat4, AvgEp
  - Paired Wilcoxon signed-rank and paired t-test p-values across shared seeds vs anchor
  - Within-domain per-source ROC-AUC / PR-AUC (UCF, XD) mean ± std across seeds
  - Saves summary CSVs and prints publication-ready tables

Usage:
    uv run --with numpy --with pandas --with scipy python d:\VAD\ICML2027\src\aggregate_multiseed.py --dirs d:\VAD\ICML2027\outputs\iter1b_vad_binary d:\VAD\ICML2027\outputs\iter2_v3_vad_binary --anchor Nano3D_v1_Anchor
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon


def load_results_csvs(dirs: list[Path]) -> pd.DataFrame:
    frames = []
    for d in dirs:
        if not d.exists():
            continue
        # Prefer merged *results.csv, avoiding per-gpu duplicates
        candidates = [
            p for p in sorted(d.glob("*results.csv"))
            if "gpu" not in p.name.lower()
        ]
        if not candidates:
            candidates = sorted(d.glob("*results_gpu*.csv"))
        for p in candidates:
            df = pd.read_csv(p)
            df["_src_dir"] = d.name
            if "Seed" not in df.columns:
                df["Seed"] = 42
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    merged = pd.concat(frames, ignore_index=True)
    # Deduplicate (Model, Seed) keeping latest directory order
    merged = merged.drop_duplicates(subset=["Model", "Seed"], keep="last").reset_index(drop=True)
    return merged


def load_per_source_csvs(dirs: list[Path]) -> pd.DataFrame:
    frames = []
    for d in dirs:
        if not d.exists():
            continue
        candidates = [
            p for p in sorted(d.glob("*per_source.csv"))
            if "gpu" not in p.name.lower()
        ]
        if not candidates:
            candidates = sorted(d.glob("*per_source_gpu*.csv"))
        for p in candidates:
            df = pd.read_csv(p)
            df["_src_dir"] = d.name
            if "Seed" not in df.columns:
                df["Seed"] = 42
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    merged = pd.concat(frames, ignore_index=True)
    merged = merged.drop_duplicates(subset=["Model", "Seed", "Source"], keep="last").reset_index(drop=True)
    return merged


def paired_tests(df: pd.DataFrame, model: str, anchor: str, metric: str) -> dict:
    dm = df[df["Model"] == model][["Seed", metric]].rename(columns={metric: "m"})
    da = df[df["Model"] == anchor][["Seed", metric]].rename(columns={metric: "a"})
    paired = dm.merge(da, on="Seed", how="inner").sort_values("Seed")
    n = len(paired)
    if n < 2:
        return {"n_pairs": n, "diff_mean": float("nan"), "t_p": float("nan"), "w_p": float("nan")}
    diff = paired["m"].values - paired["a"].values
    diff_mean = float(np.mean(diff))
    if np.allclose(diff, 0.0):
        return {"n_pairs": n, "diff_mean": 0.0, "t_p": 1.0, "w_p": 1.0}
    t_res = ttest_rel(paired["m"].values, paired["a"].values)
    t_p = float(t_res.pvalue)
    try:
        w_res = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
        w_p = float(w_res.pvalue)
    except ValueError:
        w_p = float("nan")
    return {"n_pairs": n, "diff_mean": diff_mean, "t_p": t_p, "w_p": w_p}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dirs", nargs="+", required=True)
    parser.add_argument("--anchor", default="Nano3D_v1_Anchor")
    parser.add_argument("--out", default=None, help="Optional directory to save CSV summaries")
    args = parser.parse_args()

    dirs = [Path(p) for p in args.dirs]
    df = load_results_csvs(dirs)
    if df.empty:
        raise FileNotFoundError(f"No *results.csv found in: {dirs}")

    # Recompute exact ECE from preds_*.npz when available (guards against legacy ECE bug)
    dir_map = {d.name: d for d in dirs}
    def _fix_ece(row):
        d = dir_map.get(row["_src_dir"])
        if d is None:
            return row["ECE"]
        for cand in (d / f"preds_{row['Model']}_s{int(row['Seed'])}.npz", d / f"preds_{row['Model']}.npz"):
            if cand.exists():
                npz = np.load(cand, allow_pickle=True)
                yt = npz["y_true"].astype(int)
                yp = npz["y_prob"].astype(float)
                pred = (yp >= 0.5).astype(int)
                conf = np.maximum(yp, 1.0 - yp)
                correct = (pred == yt).astype(np.float64)
                bins = np.linspace(0.0, 1.0, 16)
                ece = 0.0
                n = len(yt)
                for i in range(15):
                    lo, hi = bins[i], bins[i + 1]
                    mask = (conf >= lo) & (conf <= hi if i == 14 else conf < hi)
                    if mask.any():
                        ece += (mask.sum() / n) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
                return round(float(ece), 4)
        return row["ECE"]

    if "ECE" in df.columns:
        df["ECE"] = df.apply(_fix_ece, axis=1)

    metrics = [c for c in ["Test_ROC_AUC", "Test_PR_AUC", "Test_Acc", "Test_BalAcc", "Test_Anom_F1", "ECE", "GPU_Lat_bs4_ms", "AvgEp_s"] if c in df.columns]

    print(f"=== MERGED RUNS: {len(df)} rows across {df['Model'].nunique()} models ===")
    print(df[["Model", "Seed", "_src_dir", "Params", "GMACs"] + [c for c in ["Test_ROC_AUC", "Test_PR_AUC", "Test_Acc", "ECE"] if c in df.columns]].sort_values(["Model", "Seed"]).to_string(index=False))

    summary_rows = []
    for model, g in df.groupby("Model", sort=False):
        seeds = sorted(int(s) for s in g["Seed"].unique())
        row = {
            "Model": model,
            "K_Seeds": len(seeds),
            "Seeds": ",".join(str(s) for s in seeds),
            "Params": int(g["Params"].iloc[0]),
            "INT8_KB": float(g["INT8_KB"].iloc[0]) if "INT8_KB" in g.columns else float("nan"),
            "GMACs": float(g["GMACs"].iloc[0]),
        }
        for m in metrics:
            vals = g[m].dropna().values
            if len(vals) == 0:
                row[m] = "n/a"
            elif len(vals) == 1:
                row[m] = f"{vals[0]:.4f}"
            else:
                row[m] = f"{np.mean(vals):.4f}±{np.std(vals, ddof=1):.4f}"
            row[f"{m}_mean"] = float(np.mean(vals)) if len(vals) else float("nan")
            row[f"{m}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        summary_rows.append(row)

    sum_df = pd.DataFrame(summary_rows).sort_values("Test_ROC_AUC_mean", ascending=False)
    print("\n=== MULTI-SEED SUMMARY (sorted by mean ROC-AUC) ===")
    disp_cols = ["Model", "K_Seeds", "Seeds", "Params", "GMACs"] + metrics
    print(sum_df[disp_cols].to_string(index=False))

    # Paired tests vs anchor
    if args.anchor in df["Model"].values:
        print(f"\n=== PAIRED TESTS vs {args.anchor} (across shared seeds) ===")
        pt_rows = []
        for model in sum_df["Model"].tolist():
            if model == args.anchor:
                continue
            r_roc = paired_tests(df, model, args.anchor, "Test_ROC_AUC")
            r_pr = paired_tests(df, model, args.anchor, "Test_PR_AUC")
            r_acc = paired_tests(df, model, args.anchor, "Test_Acc")
            if r_roc["n_pairs"] == 0:
                continue
            pt_rows.append({
                "Model": model,
                "N_Pairs": r_roc["n_pairs"],
                "dROC": f"{r_roc['diff_mean']:+.4f}" if r_roc["n_pairs"] >= 2 else "n/a",
                "ROC_t_p": f"{r_roc['t_p']:.4f}" if np.isfinite(r_roc["t_p"]) else "n/a",
                "ROC_w_p": f"{r_roc['w_p']:.4f}" if np.isfinite(r_roc["w_p"]) else "n/a",
                "dPR": f"{r_pr['diff_mean']:+.4f}" if r_pr["n_pairs"] >= 2 else "n/a",
                "PR_t_p": f"{r_pr['t_p']:.4f}" if np.isfinite(r_pr["t_p"]) else "n/a",
                "dAcc": f"{r_acc['diff_mean']:+.4f}" if r_acc["n_pairs"] >= 2 else "n/a",
                "Acc_t_p": f"{r_acc['t_p']:.4f}" if np.isfinite(r_acc["t_p"]) else "n/a",
            })
        if pt_rows:
            print(pd.DataFrame(pt_rows).to_string(index=False))
        else:
            print("(No shared multi-seed pairs yet.)")

    # Per-source summary
    sdf = load_per_source_csvs(dirs)
    if not sdf.empty:
        print("\n=== PER-SOURCE SUMMARY (UCF & XD two-class domains) ===")
        two_class = sdf[sdf["ROC_AUC"].notna()].copy()
        if not two_class.empty:
            ps_rows = []
            for (model, src), g in two_class.groupby(["Model", "Source"], sort=True):
                rocs = g["ROC_AUC"].values
                prs = g["PR_AUC"].dropna().values
                ps_rows.append({
                    "Model": model,
                    "Source": src,
                    "K": len(rocs),
                    "ROC_AUC": f"{np.mean(rocs):.4f}" if len(rocs) == 1 else f"{np.mean(rocs):.4f}±{np.std(rocs, ddof=1):.4f}",
                    "PR_AUC": f"{np.mean(prs):.4f}" if len(prs) == 1 else f"{np.mean(prs):.4f}±{np.std(prs, ddof=1):.4f}",
                })
            print(pd.DataFrame(ps_rows).to_string(index=False))

    if args.out:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_dir / "multiseed_all_runs.csv", index=False)
        sum_df.to_csv(out_dir / "multiseed_summary.csv", index=False)
        if not sdf.empty:
            sdf.to_csv(out_dir / "multiseed_per_source.csv", index=False)
        print(f"\nSaved summaries to {out_dir}")


if __name__ == "__main__":
    main()

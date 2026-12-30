r"""Cross-domain 5-dataset analysis and figure generator for Wave 4A & Wave 4B.

Merges:
  - d:\VAD\ICML2027\outputs\wave4a_cross_domain\ (SCVD, UBI-Fights, RWF-2000)
  - d:\VAD\ICML2027\outputs\wave4b_ucf_xd\       (UCF-Crime, XD-Violence)
Gracefully handles whichever subset is present on disk.

Usage:
    uv run --with numpy --with pandas --with scipy --with matplotlib python d:\VAD\ICML2027\src\analyze_cross_domain.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

OUT_ROOT = Path(r"d:\VAD\ICML2027\outputs")
SAVE_DIR = OUT_ROOT / "audit_cross_domain"
FIG_DIR = Path(r"d:\VAD\ICML2027\paper\figures")

DS_ORDER = ["scvd", "ubi_fights", "rwf_2000", "ucf_crime", "xd_violence"]
DS_LABELS = {
    "scvd": "SCVD",
    "ubi_fights": "UBI-Fights",
    "rwf_2000": "RWF-2000",
    "ucf_crime": "UCF-Crime",
    "xd_violence": "XD-Violence",
}
MODEL_ORDER = [
    "MoViNet_A0",
    "Nano3D_Edge_v3",
    "Nano3D_v1_Anchor",
    "Nano3D_v2_TDMG",
    "Nano3D_v3_Full",
]
MODEL_LABELS = {
    "MoViNet_A0": "MoViNet-A0 (1.62M)",
    "Nano3D_Edge_v3": "Edge-v3 (20.8K)",
    "Nano3D_v1_Anchor": "Nano3D-v1 (484K)",
    "Nano3D_v2_TDMG": "v2-TDMG (508K)",
    "Nano3D_v3_Full": "v3-Full (500K)",
}
MODEL_COLORS = {
    "MoViNet_A0": "#6C757D",
    "Nano3D_Edge_v3": "#D55E00",
    "Nano3D_v1_Anchor": "#0072B2",
    "Nano3D_v2_TDMG": "#56B4E9",
    "Nano3D_v3_Full": "#009E73",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def load_csvs(name_in: str, name_zs: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    in_frames, zs_frames = [], []
    for sub in ("wave4a_cross_domain", "wave4b_ucf_xd"):
        d = OUT_ROOT / sub
        if not d.exists():
            continue
        p_in = d / (f"wave4a_indomain.csv" if "4a" in sub else "wave4b_indomain.csv")
        if not p_in.exists():
            cands = sorted(d.glob("*indomain*.csv"))
            if cands:
                in_frames.extend(pd.read_csv(c) for c in cands)
        else:
            in_frames.append(pd.read_csv(p_in))
        p_zs = d / (f"wave4a_zeroshot.csv" if "4a" in sub else "wave4b_zeroshot.csv")
        if not p_zs.exists():
            cands = sorted(d.glob("*zeroshot*.csv"))
            if cands:
                zs_frames.extend(pd.read_csv(c) for c in cands)
        else:
            zs_frames.append(pd.read_csv(p_zs))
    df_in = pd.concat(in_frames, ignore_index=True).drop_duplicates(subset=["Dataset", "Model", "Seed"], keep="last") if in_frames else pd.DataFrame()
    df_zs = pd.concat(zs_frames, ignore_index=True).drop_duplicates(subset=["TrainDataset", "EvalDataset", "Model", "Seed"], keep="last") if zs_frames else pd.DataFrame()
    return df_in, df_zs


def main() -> None:
    df_in, df_zs = load_csvs("indomain", "zeroshot")
    if df_in.empty:
        print("No Wave 4A/4B CSVs found yet.")
        return
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    present_ds = [d for d in DS_ORDER if d in df_in["Dataset"].values]
    present_m = [m for m in MODEL_ORDER if m in df_in["Model"].values]

    # 1. Per-dataset 3-seed summary table
    rows = []
    for ds in present_ds:
        for m in present_m:
            g = df_in[(df_in["Dataset"] == ds) & (df_in["Model"] == m)]
            if g.empty:
                continue
            row = {"Dataset": ds, "Model": m, "K": len(g)}
            for col in ("Test_ROC_AUC", "Test_PR_AUC", "Test_Acc", "ECE"):
                vals = g[col].dropna().values
                row[col] = f"{vals.mean():.4f}±{vals.std(ddof=1):.4f}" if len(vals) > 1 else (f"{vals[0]:.4f}" if len(vals) == 1 else "n/a")
                row[f"{col}_mean"] = float(vals.mean()) if len(vals) else float("nan")
                row[f"{col}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            rows.append(row)
    sum_df = pd.DataFrame(rows)
    sum_df.to_csv(SAVE_DIR / "cross_domain_indomain_summary.csv", index=False)

    print("=== CROSS-DOMAIN IN-DOMAIN 3-SEED SUMMARY ===")
    print(sum_df[["Dataset", "Model", "K", "Test_ROC_AUC", "Test_PR_AUC", "Test_Acc", "ECE"]].to_string(index=False))

    # 2. Macro-mean across present datasets & paired t-test vs MoViNet_A0
    macro = sum_df.groupby("Model")[["Test_ROC_AUC_mean", "Test_PR_AUC_mean", "Test_Acc_mean", "ECE_mean"]].mean()
    macro = macro.reindex([m for m in present_m if m in macro.index])
    print(f"\n=== MACRO-MEAN ACROSS {len(present_ds)} DATASETS ({', '.join(DS_LABELS[d] for d in present_ds)}) ===")
    print(macro.round(4).to_string())
    macro.round(4).to_csv(SAVE_DIR / "cross_domain_macro_mean.csv")

    if "MoViNet_A0" in df_in["Model"].values:
        print("\n=== PAIRED TESTS vs MoViNet_A0 (all shared (Dataset, Seed) pairs) ===")
        base = df_in[df_in["Model"] == "MoViNet_A0"][["Dataset", "Seed", "Test_ROC_AUC", "Test_Acc"]].rename(columns={"Test_ROC_AUC": "roc_b", "Test_Acc": "acc_b"})
        for m in present_m:
            if m == "MoViNet_A0":
                continue
            cur = df_in[df_in["Model"] == m][["Dataset", "Seed", "Test_ROC_AUC", "Test_Acc"]].merge(base, on=["Dataset", "Seed"], how="inner")
            if len(cur) >= 2:
                dr = float((cur["Test_ROC_AUC"] - cur["roc_b"]).mean())
                da = float((cur["Test_Acc"] - cur["acc_b"]).mean())
                pr = float(ttest_rel(cur["Test_ROC_AUC"], cur["roc_b"]).pvalue)
                pa = float(ttest_rel(cur["Test_Acc"], cur["acc_b"]).pvalue)
                print(f"  {m:18s} | N={len(cur):2d} | dROC={dr:+.4f} (p={pr:.4f}) | dAcc={da:+.4f} (p={pa:.4f})")

    # 3. Zero-shot transfer summary
    if not df_zs.empty:
        zs_sum = df_zs.groupby(["TrainDataset", "EvalDataset", "Model"])[["ROC_AUC", "PR_AUC", "Acc"]].agg(["mean", "std"]).round(4)
        zs_sum.to_csv(SAVE_DIR / "cross_domain_zeroshot_summary.csv")
        print("\n=== ZERO-SHOT TRANSFER MEAN ROC-AUC ===")
        piv = df_zs.pivot_table(index=["TrainDataset", "EvalDataset"], columns="Model", values="ROC_AUC", aggfunc="mean")
        piv = piv[[m for m in present_m if m in piv.columns]]
        print(piv.round(4).to_string())

    # 4. Figure 4: Grouped bar chart (in-domain) + zero-shot transfer heatmap (best Nano3D vs MoViNet)
    has_zs = not df_zs.empty
    fig, axes = plt.subplots(1, 2 if has_zs else 1, figsize=(7.4 if has_zs else 5.2, 3.15), gridspec_kw={"width_ratios": [1.45, 1.0]} if has_zs else None)
    ax = axes[0] if has_zs else axes

    x = np.arange(len(present_ds))
    n_m = len(present_m)
    bw = 0.80 / max(1, n_m)
    for idx, m in enumerate(present_m):
        means, stds = [], []
        for ds in present_ds:
            sub = sum_df[(sum_df["Dataset"] == ds) & (sum_df["Model"] == m)]
            means.append(float(sub["Test_ROC_AUC_mean"].iloc[0]) if not sub.empty else np.nan)
            stds.append(float(sub["Test_ROC_AUC_std"].iloc[0]) if not sub.empty else 0.0)
        offs = (idx - (n_m - 1) / 2.0) * bw
        ax.bar(x + offs, means, width=bw, yerr=stds, capsize=1.8, color=MODEL_COLORS[m], label=MODEL_LABELS[m], edgecolor="white", linewidth=0.4, error_kw={"elinewidth": 0.9})

    ax.set_xticks(x)
    ax.set_xticklabels([DS_LABELS[d] for d in present_ds], fontsize=7.0, rotation=15, ha="right")
    ax.set_ylim(0.74, 1.04)
    ax.set_ylabel("In-Domain Test ROC-AUC (Mean ± SD)")
    ax.set_title("(a) 3-Seed Individual-Dataset Generalization")
    ax.grid(axis="y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=6.0, frameon=True, framealpha=0.95)

    if has_zs:
        ax2 = axes[1]
        hm_model = "Nano3D_v2_TDMG" if "Nano3D_v2_TDMG" in df_zs["Model"].values else present_m[-1]
        ds_zs = [d for d in present_ds if d in set(df_zs["TrainDataset"]).union(set(df_zs["EvalDataset"]))]
        mat = np.full((len(ds_zs), len(ds_zs)), np.nan)
        for i, tr in enumerate(ds_zs):
            sub_in = sum_df[(sum_df["Dataset"] == tr) & (sum_df["Model"] == hm_model)]
            if not sub_in.empty:
                mat[i, i] = float(sub_in["Test_ROC_AUC_mean"].iloc[0])
            for j, ev in enumerate(ds_zs):
                if i == j:
                    continue
                sub_z = df_zs[(df_zs["TrainDataset"] == tr) & (df_zs["EvalDataset"] == ev) & (df_zs["Model"] == hm_model)]
                if not sub_z.empty:
                    mat[i, j] = float(sub_z["ROC_AUC"].mean())
        im = ax2.imshow(np.ma.masked_invalid(mat), cmap="YlGnBu", vmin=0.45, vmax=1.00, aspect="auto")
        ax2.set_xticks(range(len(ds_zs)))
        ax2.set_yticks(range(len(ds_zs)))
        ax2.set_xticklabels([DS_LABELS[d] for d in ds_zs], rotation=28, ha="right", fontsize=6.8)
        ax2.set_yticklabels([DS_LABELS[d] for d in ds_zs], fontsize=6.8)
        for i in range(len(ds_zs)):
            for j in range(len(ds_zs)):
                if np.isfinite(mat[i, j]):
                    col_txt = "white" if mat[i, j] >= 0.78 else "#1a1a1a"
                    ax2.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=6.5, fontweight="bold" if i == j else "normal", color=col_txt)
        ax2.set_xlabel("Evaluation Dataset")
        ax2.set_ylabel("Training Dataset")
        ax2.set_title(f"(b) Zero-Shot ROC-AUC ({MODEL_LABELS[hm_model].split()[0]})")
        fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    fig.tight_layout(w_pad=1.6)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig4_cross_domain.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {FIG_DIR / 'fig4_cross_domain.pdf'} and summary CSVs in {SAVE_DIR}")


if __name__ == "__main__":
    main()

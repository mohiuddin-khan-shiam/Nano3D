r"""Generate publication-ready ICML vector PDF (+ PNG preview) figures for Nano3D.

Produces in d:\VAD\ICML2027\paper\figures\:
  1. fig1_pareto_frontier.{pdf,png}  — 2-panel Pareto frontier (Params vs ROC-AUC; GMACs vs PR-AUC)
  2. fig2_atp_entropy.{pdf,png}      — Intrinsic ATP_v2 temporal attention entropy & learned lam_k
  3. fig3_ablation_multiseed.{pdf,png} — Multi-seed stability & component ablation deltas

Colorblind-safe Okabe-Ito palette, crisp sans-serif styling, exact logged values only.

Usage:
    uv run --with numpy --with pandas --with matplotlib python d:\VAD\ICML2027\src\generate_icml_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT_ROOT = Path(r"d:\VAD\ICML2027\outputs")
FIG_DIR = Path(r"d:\VAD\ICML2027\paper\figures")

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_GREEN = "#009E73"
C_VERM = "#D55E00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GREY = "#6C757D"
C_BLACK = "#1A1A1A"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.5,
    "axes.labelsize": 9,
    "axes.titlesize": 9.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def load_all_nano_runs() -> pd.DataFrame:
    frames = []
    for dname in ("iter1b_vad_binary", "iter2_v3_vad_binary", "wave3b_5seed", "wave5_v4_xai_int8"):
        d = OUT_ROOT / dname
        if not d.exists():
            continue
        cands = [p for p in sorted(d.glob("*results.csv")) if "gpu" not in p.name.lower()]
        if not cands:
            cands = sorted(d.glob("*results_gpu*.csv"))
        for p in cands:
            df = pd.read_csv(p)
            if "Seed" not in df.columns:
                df["Seed"] = 42
            frames.append(df)
    if not frames:
        raise FileNotFoundError("No Nano3D results CSVs found.")
    merged = pd.concat(frames, ignore_index=True)
    # Keep original iter2 Edge_v3 Seed 42 (matches Wave 2/3A paired audit) when deduplicating
    return merged.drop_duplicates(subset=["Model", "Seed"], keep="first")


def _pareto_front(xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Minimize x, maximize y."""
    order = np.argsort(xs)
    xs_s, ys_s = xs[order], ys[order]
    fx, fy = [], []
    best_y = -np.inf
    for x, y in zip(xs_s, ys_s):
        if y > best_y:
            fx.append(x)
            fy.append(y)
            best_y = y
    return np.array(fx), np.array(fy)


def fig1_pareto(nano_df: pd.DataFrame) -> None:
    astar_path = OUT_ROOT / "wave2_astar_vad_binary" / "astar_results.csv"
    if not astar_path.exists():
        print("Skipping fig1_pareto: missing astar_results.csv")
        return
    astar_df = pd.read_csv(astar_path)
    astar_df = astar_df[astar_df["Status"] == "OK"].copy()

    # Include S3D (FP32 from Wave 5) alongside Wave 2 A* baselines
    s3d_row = nano_df[(nano_df["Model"] == "S3D") & (nano_df["Seed"] == 42)]
    if not s3d_row.empty and "S3D" not in astar_df["Model"].values:
        s3d_dict = {
            "Model": "S3D",
            "Params": int(s3d_row["Params"].iloc[0]),
            "GMACs": 66.43 if pd.isna(s3d_row["GMACs"].iloc[0]) else float(s3d_row["GMACs"].iloc[0]),
            "Test_ROC_AUC": float(s3d_row["Test_ROC_AUC"].iloc[0]),
            "Test_PR_AUC": float(s3d_row["Test_PR_AUC"].iloc[0]),
            "Status": "OK",
        }
        edge_csv = OUT_ROOT / "edge_cpu_benchmark.csv"
        if edge_csv.exists():
            edf = pd.read_csv(edge_csv).set_index("Model")
            if "S3D" in edf.index:
                s3d_dict["GMACs"] = float(edf.loc["S3D", "GMACs"])
        astar_df = pd.concat([astar_df, pd.DataFrame([s3d_dict])], ignore_index=True)

    # Use multi-seed mean for flagship Nano3D models when available
    agg = nano_df[nano_df["Model"].isin(["Nano3D_Edge_v3", "Nano3D_v1_Anchor", "Nano3D_v2_TDMG", "Nano3D_v3_Full", "Nano3D_v4_Stable"])].groupby("Model").agg(
        Params=("Params", "first"),
        GMACs=("GMACs", "first"),
        ROC_mean=("Test_ROC_AUC", "mean"),
        ROC_std=("Test_ROC_AUC", lambda s: s.std(ddof=1) if len(s) > 1 else 0.0),
        PR_mean=("Test_PR_AUC", "mean"),
        PR_std=("Test_PR_AUC", lambda s: s.std(ddof=1) if len(s) > 1 else 0.0),
        K=("Seed", "count"),
    ).reset_index()
    # Fill NaN GMACs for v4_Stable from edge_cpu_benchmark.csv
    edge_csv = OUT_ROOT / "edge_cpu_benchmark.csv"
    if edge_csv.exists():
        edf = pd.read_csv(edge_csv).set_index("Model")
        for idx, r in agg.iterrows():
            if pd.isna(r["GMACs"]) and r["Model"] in edf.index:
                agg.at[idx, "GMACs"] = float(edf.loc[r["Model"], "GMACs"])

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.25))

    label_map = {
        "Nano3D_Edge_v3": ("Nano3D-Edge-v3", C_VERM, "D", (6, 8), (6, 8)),
        "Nano3D_v1_Anchor": ("Nano3D-v1", C_BLUE, "o", (-46, -15), (-58, -14)),
        "Nano3D_v2_TDMG": ("Nano3D-v2 (TDMG)", C_SKY, "s", (-40, 11), (8, -6)),
        "Nano3D_v3_Full": ("Nano3D-v3-Full", C_GREEN, "*", (8, 5), (8, 5)),
        "Nano3D_v4_Stable": ("Nano3D-v4-Stable", C_PURPLE, "P", (-54, 18), (8, -15)),
    }
    astar_labels = {
        "MoViNet_A0": ("MoViNet-A0 (CVPR'21)", (-55, -13), (-72, -16)),
        "R2Plus1D_18": ("R(2+1)D-18 (CVPR'18)", (-55, 8), (-82, -14)),
        "S3D": ("S3D (ECCV'18)", (-28, 7), (-62, -12)),
        "MGFN_Lite_E2E": ("MGFN-Lite (AAAI'23)", (6, -3), (6, -3)),
        "UR_DMU_Lite_E2E": ("UR-DMU-Lite (AAAI'23)", (-58, -12), (6, -9)),
        "VideoMamba_Micro": ("VideoMamba (ECCV'24)", (-45, -13), (-45, -13)),
        "VideoSwin_T": ("VideoSwin-T (CVPR'22)", (-85, 7), (-75, 7)),
        "MViTv2_S": ("MViTv2-S (CVPR'22)", (-75, -12), (-70, -12)),
    }

    handles_for_legend = []
    for panel_idx, (ax, xcol, ycol, ystd, xlabel, ylabel) in enumerate([
        (axes[0], "Params", "ROC_mean", "ROC_std", "Parameters (log scale)", "Test ROC-AUC"),
        (axes[1], "GMACs", "PR_mean", "PR_std", "Compute (GMACs, log scale)", "Test PR-AUC"),
    ]):
        y_astar_col = "Test_ROC_AUC" if xcol == "Params" else "Test_PR_AUC"
        all_x = np.concatenate([agg[xcol].values, astar_df[xcol].values])
        all_y = np.concatenate([agg[ycol].values, astar_df[y_astar_col].values])
        px, py = _pareto_front(all_x, all_y)
        lh = ax.step(px, py, where="post", color=C_GREY, linestyle="--", linewidth=1.1, alpha=0.8, label="Pareto frontier", zorder=1)[0]
        if panel_idx == 0:
            handles_for_legend.append(lh)

        for _, r in astar_df.iterrows():
            m = r["Model"]
            lbl, off0, off1 = astar_labels.get(m, (m, (5, 5), (5, 5)))
            offset = off0 if panel_idx == 0 else off1
            ax.scatter(r[xcol], r[y_astar_col], color=C_GREY, marker="^", s=38, alpha=0.85, edgecolors="white", linewidths=0.4, zorder=3)
            ax.annotate(lbl, (r[xcol], r[y_astar_col]), xytext=offset, textcoords="offset points", fontsize=6.0, color="#444444")

        for _, r in agg.iterrows():
            m = r["Model"]
            lbl, col, mk, off0, off1 = label_map[m]
            offset = off0 if panel_idx == 0 else off1
            size = 90 if mk == "*" else 52
            if r[ystd] > 0:
                ax.errorbar(r[xcol], r[ycol], yerr=r[ystd], fmt="none", ecolor=col, elinewidth=1.1, capsize=2.5, zorder=4)
            sc = ax.scatter(r[xcol], r[ycol], color=col, marker=mk, s=size, edgecolors="white", linewidths=0.6, label=f"{lbl} (n={int(r['K'])})", zorder=5)
            if panel_idx == 0:
                handles_for_legend.append(sc)
            ax.annotate(lbl, (r[xcol], r[ycol]), xytext=offset, textcoords="offset points", fontsize=6.2, fontweight="bold", color=col)

        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0.79, 0.992)

    axes[0].set_title("(a) Parameter Efficiency vs. ROC-AUC")
    axes[1].set_title("(b) Compute Efficiency vs. PR-AUC")
    fig.legend(handles=handles_for_legend, loc="lower center", ncol=6, frameon=True, framealpha=0.95, bbox_to_anchor=(0.5, -0.04), fontsize=6.5)
    fig.tight_layout(w_pad=1.6, rect=[0, 0.05, 1, 1])
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig1_pareto_frontier.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig1_pareto_frontier.{pdf,png}")


def fig2_atp_entropy() -> None:
    specs = [
        ("Nano3D-v3-Full", OUT_ROOT / "iter2_v3_vad_binary" / "preds_Nano3D_v3_Full_s42.npz", ["alpha_s1", "alpha_s2", "alpha_s3"], ["lam_s1", "lam_s2", "lam_s3"], C_GREEN),
        ("Nano3D-Edge-v3", OUT_ROOT / "iter2_v3_vad_binary" / "preds_Nano3D_Edge_v3_s42.npz", ["alpha_s2", "alpha_s3", "alpha_s4"], ["lam_s2", "lam_s3", "lam_s4"], C_VERM),
    ]
    available = [s for s in specs if s[1].exists()]
    if not available:
        print("Skipping fig2_atp_entropy: missing v3 NPZs")
        return

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.85), gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Panel A: Entropy separation (Normal vs Anomaly) at each stage
    ax = axes[0]
    labels, norm_means, anom_means, norm_se, anom_se = [], [], [], [], []
    for mlabel, path, akeys, _, _ in available:
        d = np.load(path, allow_pickle=True)
        yt = d["y_true"].astype(int)
        for ak in akeys:
            if ak not in d:
                continue
            p = np.clip(d[ak].astype(float), 1e-12, 1.0)
            ent = -np.sum(p * np.log(p), axis=-1)
            en, ea = ent[yt == 0], ent[yt == 1]
            short_st = ak.replace("alpha_", "").upper()
            short_m = "v3-Full" if "Full" in mlabel else "Edge-v3"
            labels.append(f"{short_m}\n{short_st}")
            norm_means.append(en.mean())
            anom_means.append(ea.mean())
            norm_se.append(en.std(ddof=1) / np.sqrt(len(en)))
            anom_se.append(ea.std(ddof=1) / np.sqrt(len(ea)))

    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w / 2, norm_means, width=w, yerr=norm_se, capsize=2, color=C_BLUE, alpha=0.88, label="Normal (class 0)")
    ax.bar(x + w / 2, anom_means, width=w, yerr=anom_se, capsize=2, color=C_ORANGE, alpha=0.92, label="Anomaly (class 1)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.8)
    ax.set_ylim(0.0, 3.40)
    ax.set_ylabel("Temporal Attention Entropy (nats)")
    ax.set_title("(a) ATP-v2 Entropy Separation (Mean ± SE)")
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94, fontsize=7.0)

    # Panel B: Learned residual anchor lambda_k vs init 0.250
    ax2 = axes[1]
    ax2.axhline(0.250, color=C_BLACK, linestyle=":", linewidth=1.2, label="Init (0.250)")
    lam_labels, lam_vals, lam_cols = [], [], []
    for mlabel, path, _, lkeys, col in available:
        d = np.load(path, allow_pickle=True)
        short_m = "v3-F" if "Full" in mlabel else "E-v3"
        for lk in lkeys:
            if lk not in d:
                continue
            lam_labels.append(f"{short_m}\n{lk.replace('lam_', '').upper()}")
            lam_vals.append(float(d[lk].mean()))
            lam_cols.append(col)
    xl = np.arange(len(lam_labels))
    bars = ax2.bar(xl, lam_vals, color=lam_cols, alpha=0.9, edgecolor="white", linewidth=0.5)
    for b, v in zip(bars, lam_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=6.5)
    ax2.set_xticks(xl)
    ax2.set_xticklabels(lam_labels, fontsize=6.8)
    ax2.set_ylim(0.0, max(lam_vals) + 0.08)
    ax2.set_ylabel(r"Learned Residual Weight $\lambda_k$")
    ax2.set_title(r"(b) Learned ATP-v2 Gate ($\lambda_k$)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=1.5)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig2_atp_entropy.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig2_atp_entropy.{pdf,png}")


def fig3_ablation_multiseed(nano_df: pd.DataFrame) -> None:
    order = [
        ("Nano3D_v1_Anchor", "v1-Anchor\n(484K)", C_BLUE),
        ("Nano3D_v2_TDMG", "v2-TDMG\n(508K)", C_SKY),
        ("Nano3D_v2_ATP2", "v2-ATP2\n(495K)", C_ORANGE),
        ("Nano3D_v4_Stable", "v4-Stable\n(500K)", C_PURPLE),
        ("Nano3D_v3_Full", "v3-Full\n(500K)", C_GREEN),
        ("Nano3D_Edge_v3", "Edge-v3\n(21K)", C_VERM),
        ("Nano3D_v3_LiteTDMG", "v3-Lite\n(518K)", "#8C564B"),
        ("Nano3D_v2_MRTM", "v2-MRTM\n(401K)", C_GREY),
        ("Nano3D_Turbo_v2", "Turbo-v2\n(233K)", C_GREY),
    ]
    present = [o for o in order if o[0] in nano_df["Model"].values]

    fig, ax = plt.subplots(figsize=(7.0, 2.9))
    anchor_vals = nano_df[nano_df["Model"] == "Nano3D_v1_Anchor"]["Test_ROC_AUC"].values
    ax.axhline(float(np.mean(anchor_vals)), color=C_BLUE, linestyle="--", linewidth=1.0, alpha=0.65, label=f"v1-Anchor mean ({np.mean(anchor_vals):.4f})")

    rng = np.random.default_rng(7)
    xs = np.arange(len(present))
    xlabels = []
    for i, (m, lbl, col) in enumerate(present):
        vals = nano_df[nano_df["Model"] == m]["Test_ROC_AUC"].values
        mean = float(np.mean(vals))
        std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        jitter = rng.uniform(-0.12, 0.12, size=len(vals)) if len(vals) > 1 else np.zeros(1)
        ax.scatter(np.full(len(vals), i) + jitter, vals, color=col, alpha=0.65, s=26, edgecolors="white", linewidths=0.4, zorder=3)
        ax.errorbar(i, mean, yerr=std if len(vals) > 1 else None, fmt="D", color=col, markersize=6, capsize=3.5, elinewidth=1.4, markeredgecolor="white", markeredgewidth=0.6, zorder=4)
        ax.text(i, max(float(np.max(vals)), mean + (std if len(vals) > 1 else 0.0)) + 0.0020, f"{mean:.4f}\n(n={len(vals)})", ha="center", va="bottom", fontsize=6.0, color=col, fontweight="bold")
        xlabels.append(lbl)

    ax.set_xticks(xs)
    ax.set_xticklabels(xlabels, fontsize=7.3)
    ax.set_ylabel("Test ROC-AUC (VAD-Binary)")
    ax.set_ylim(0.922, 0.977)
    ax.set_title("Nano3D Component Ablation & Multi-Seed Stability (Individual Seeds + Mean ± SD)")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig3_ablation_multiseed.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig3_ablation_multiseed.{pdf,png}")


def fig5_xai_ptq() -> None:
    ptq_p = OUT_ROOT / "wave5_v4_xai_int8" / "wave5_ptq_int8.csv"
    cur_p = OUT_ROOT / "wave5_v4_xai_int8" / "wave5_xai_curves.csv"
    if not ptq_p.exists() or not cur_p.exists():
        print("Skipping fig5_xai_ptq: missing Wave 5 CSVs")
        return
    ptq = pd.read_csv(ptq_p)
    cur = pd.read_csv(cur_p)

    fig, axes = plt.subplots(1, 2, figsize=(7.3, 3.0), gridspec_kw={"width_ratios": [1.2, 1.0]})

    # Panel A: Temporal Insertion ROC-AUC curves (Nano3D-Edge-v3, OOD-free, higher = more faithful)
    ax = axes[0]
    sub = cur[cur["Model"] == "Nano3D_Edge_v3"]
    styles = [
        ("ATP_v2_last", "ATP-v2 Last (0 ms, AUC=0.921)", C_VERM, "-", "D"),
        ("ATP_v2_mean", "ATP-v2 Mean (0 ms, AUC=0.918)", C_GREEN, "--", "^"),
        ("Grad_Saliency", "Grad Saliency (20 ms, AUC=0.909)", C_ORANGE, "-.", "s"),
        ("GradCAM_Temp", "Grad-CAM (20 ms, AUC=0.883)", C_BLUE, ":", "o"),
    ]
    for mkey, lbl, col, ls, mk in styles:
        g = sub[sub["Method"] == mkey].sort_values("K_Frames")
        if g.empty:
            continue
        ax.plot(g["K_Frames"], g["Ins_ROC"], color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.4, label=lbl)
    ax.axhline(0.8907, color=C_GREY, linestyle="--", linewidth=0.9, alpha=0.8, label="Random AUC (0.891)")
    ax.set_xlabel("Inserted Top-k Salient Frames (of 16)")
    ax.set_ylabel("Test ROC-AUC (all N=454 clips)")
    ax.set_title("(a) Temporal Insertion Faithfulness (Edge-v3)")
    ax.set_xticks([0, 2, 4, 6, 8, 10, 12, 14])
    ax.set_ylim(0.77, 0.975)
    ax.legend(loc="lower right", fontsize=6.0, frameon=True, framealpha=0.94)

    # Panel B: PTQ Precision Retention (FP32 -> FP16 -> INT8-W -> INT8-W8A8)
    ax2 = axes[1]
    precs = ["FP32", "FP16", "INT8_W_only", "INT8_W8A8_sym"]
    plbls = ["FP32", "FP16", "INT8\n(W-only)", "INT8\n(W8A8)"]
    xp = np.arange(len(precs))
    bw = 0.34
    for i, (mname, mlbl, col) in enumerate([
        ("Nano3D_v4_Stable", "v4-Stable (488 KB INT8)", C_PURPLE),
        ("Nano3D_Edge_v3", "Edge-v3 (20.3 KB INT8)", C_VERM),
    ]):
        vals = [float(ptq[(ptq["Model"] == mname) & (ptq["Precision"] == pr)]["ROC_AUC"].iloc[0]) for pr in precs]
        bars = ax2.bar(xp + (i - 0.5) * bw, vals, width=bw, color=col, alpha=0.9, edgecolor="white", linewidth=0.5, label=mlbl)
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.0012, f"{v:.3f}", ha="center", va="bottom", fontsize=5.8, rotation=0)
    ax2.set_xticks(xp)
    ax2.set_xticklabels(plbls, fontsize=7.0)
    ax2.set_ylim(0.92, 0.975)
    ax2.set_ylabel("Test ROC-AUC (Seed 42)")
    ax2.set_title("(b) Post-Training Quantization Retention")
    ax2.legend(loc="lower left", fontsize=6.5, frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=1.6)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig5_xai_ptq.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig5_xai_ptq.{pdf,png}")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    nano_df = load_all_nano_runs()
    print(f"Loaded {len(nano_df)} Nano3D runs across {nano_df['Model'].nunique()} variants")
    fig1_pareto(nano_df)
    fig2_atp_entropy()
    fig3_ablation_multiseed(nano_df)
    fig5_xai_ptq()


if __name__ == "__main__":
    main()

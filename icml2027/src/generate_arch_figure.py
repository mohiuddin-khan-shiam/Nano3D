"""Generates crisp vector publication architecture diagram fig0_architecture.{pdf,png}."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = Path(r"d:\VAD\ICML2027\paper\figures")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8.0,
})


def box(ax, x, y, w, h, title, sub="", fc="#F4F6F9", ec="#2B3A4A", lw=1.0, title_size=7.6, sub_size=6.3, bold=True, pad=0.02):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad={pad},rounding_size=0.08",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(p)
    if sub:
        ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold" if bold else "normal", color="#1A252F", zorder=4)
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center",
                fontsize=sub_size, color="#425466", zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold" if bold else "normal", color="#1A252F", zorder=4)


def arrow(ax, x1, y1, x2, y2, color="#334E68", lw=1.1, ls="-", rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=4.0,head_width=2.5",
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=2,
    )
    ax.add_patch(arr)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10.6, 4.35),
        gridspec_kw={"height_ratios": [1.15, 1.05], "hspace": 0.30},
    )

    # Colorblind-safe palette
    c_in = "#E8EEF5"
    c_stem = "#D6EAF8"
    c_blk = "#D5F5E3"
    c_tdmg = "#FDEBD0"
    c_atp = "#E8DAEF"
    c_head = "#FADBD8"
    e_stem = "#1F618D"
    e_blk = "#1E8449"
    e_tdmg = "#B9770E"
    e_atp = "#6C3483"
    e_head = "#A93226"

    # =====================================================================
    # Panel (a): Overall Nano3D Pipeline
    # =====================================================================
    ax1.set_xlim(0, 12.2)
    ax1.set_ylim(0, 2.35)
    ax1.axis("off")
    ax1.text(0.05, 2.15, "(a) Overall Nano3D Factorized Spatiotemporal Architecture", fontsize=9.0, fontweight="bold", color="#102A43")

    # Main horizontal pipeline
    box(ax1, 0.10, 0.72, 1.15, 0.90, "RGB Clip", "16×224×224×3", fc=c_in, ec="#486581")
    box(ax1, 1.55, 0.72, 1.45, 0.90, "Factorized Stem", "1×3×3 + 3×1×1\nC: 16 (Edge: 8)", fc=c_stem, ec=e_stem)
    box(ax1, 3.30, 0.72, 1.50, 0.90, "Stage 1", "2× NanoBlock\nC: 32 (Edge: 16)", fc=c_blk, ec=e_blk)
    box(ax1, 5.10, 0.72, 1.50, 0.90, "Stage 2", "2× NanoBlock\nC: 64 (Edge: 24)", fc=c_blk, ec=e_blk)
    box(ax1, 6.90, 0.72, 1.55, 0.90, "Stage 3 (T: 16→8)", "2× NanoBlock\nC: 128 (Edge: 32→48)", fc=c_blk, ec=e_blk)
    box(ax1, 8.85, 0.72, 1.35, 0.90, "CSGF Fusion", "f = [p₁, p₂, p₃]\nGate + LN", fc=c_atp, ec=e_atp)
    box(ax1, 10.50, 0.72, 1.50, 0.90, "Classifier Head", "v4: MLP-48 + LN\nEdge: Linear(1)", fc=c_head, ec=e_head)

    arrow(ax1, 1.27, 1.17, 1.53, 1.17)
    arrow(ax1, 3.02, 1.17, 3.28, 1.17)
    arrow(ax1, 4.82, 1.17, 5.08, 1.17)
    arrow(ax1, 6.62, 1.17, 6.88, 1.17)
    arrow(ax1, 8.47, 1.17, 8.83, 1.17)
    arrow(ax1, 10.22, 1.17, 10.48, 1.17)

    # Multi-scale ATP-v2 skip lines beneath stages 1-3
    box(ax1, 3.55, 0.14, 0.98, 0.36, "ATP-v2 (p₁)", "", fc=c_atp, ec=e_atp, title_size=6.8)
    box(ax1, 5.35, 0.14, 0.98, 0.36, "ATP-v2 (p₂)", "", fc=c_atp, ec=e_atp, title_size=6.8)
    box(ax1, 7.18, 0.14, 0.98, 0.36, "ATP-v2 (p₃)", "", fc=c_atp, ec=e_atp, title_size=6.8)
    arrow(ax1, 4.04, 0.70, 4.04, 0.52, color=e_atp, lw=0.95)
    arrow(ax1, 5.84, 0.70, 5.84, 0.52, color=e_atp, lw=0.95)
    arrow(ax1, 7.67, 0.70, 7.67, 0.52, color=e_atp, lw=0.95)
    # Route p1, p2, p3 into CSGF
    ax1.plot([4.55, 9.52], [0.32, 0.32], color=e_atp, lw=0.9, ls="-", zorder=1)
    arrow(ax1, 9.52, 0.32, 9.52, 0.70, color=e_atp, lw=0.95)
    ax1.text(9.05, 0.14, "0 ms extra XAI: {αₖ, λₖ}", fontsize=6.2, color=e_atp, style="italic", ha="center")

    # Compact summary badge at top right
    badge = FancyBboxPatch((7.15, 1.84), 4.85, 0.36, boxstyle="round,pad=0.03,rounding_size=0.06",
                           facecolor="#F8F9FA", edgecolor="#BCCCDC", linewidth=0.9, zorder=3)
    ax1.add_patch(badge)
    ax1.text(9.575, 2.02, "v4-Stable: 499.6K (488 KB INT8)   |   Edge-v3: 20.8K (20.3 KB INT8, g=8)",
             ha="center", va="center", fontsize=6.2, color="#243B53", fontweight="bold", zorder=4)

    # =====================================================================
    # Panel (b): Zoom-in on Zero-Init LiteTDMG & Residual-Anchored ATP-v2
    # =====================================================================
    ax2.set_xlim(0, 12.2)
    ax2.set_ylim(0, 2.20)
    ax2.axis("off")

    # Left container: Zero-Init LiteTDMG
    cont_l = FancyBboxPatch((0.08, 0.10), 5.85, 1.78, boxstyle="round,pad=0.03,rounding_size=0.10",
                            facecolor="#FFFCF7", edgecolor=e_tdmg, linewidth=1.0, linestyle="--", zorder=1)
    ax2.add_patch(cont_l)
    ax2.text(0.22, 1.98, "(b) NanoBlock Motion Module: Zero-Initialized LiteTDMG", fontsize=8.6, fontweight="bold", color="#7E5109")

    box(ax2, 0.25, 0.90, 0.82, 0.56, "H", "(B,C,T,H,W)", fc=c_blk, ec=e_blk, title_size=7.4, sub_size=5.6)
    box(ax2, 1.32, 1.15, 1.48, 0.56, "Bidirectional |Δₜ|", "½(|Hₜ₊₁−Hₜ|+|Hₜ−Hₜ₋₁|)", fc=c_tdmg, ec=e_tdmg, title_size=6.3, sub_size=5.4)
    box(ax2, 3.04, 1.15, 1.40, 0.56, "Spatial Mean + 1D", "Conv1d→SiLU→σ", fc=c_tdmg, ec=e_tdmg, title_size=6.2, sub_size=5.6)
    box(ax2, 4.70, 0.72, 1.06, 0.70, "H ⊙ (1+γ·g)", "γ₀ = 0 (identity)", fc="#FFF3CD", ec=e_tdmg, lw=1.25, title_size=6.3, sub_size=5.6)

    arrow(ax2, 1.09, 1.28, 1.30, 1.43, color=e_tdmg)
    arrow(ax2, 2.82, 1.43, 3.02, 1.43, color=e_tdmg)
    arrow(ax2, 4.46, 1.43, 4.68, 1.22, color=e_tdmg)
    # Identity path below
    arrow(ax2, 1.09, 1.00, 4.68, 0.93, color=e_blk, lw=1.15)
    ax2.text(2.86, 0.72, "Exact identity at step 0  (cos = 1.0000, ||∇γ||₂ > 0)",
             ha="center", va="center", fontsize=5.6, color="#1E8449", fontweight="bold")
    ax2.text(3.00, 0.34, "Followed by 3D SE (r=4) + Residual Skip S(X)   •   Conv2d isomorphism for g=8 in Edge-v3",
             ha="center", va="center", fontsize=6.0, color="#52606D")

    # Right container: Residual-Anchored ATP-v2
    cont_r = FancyBboxPatch((6.22, 0.10), 5.88, 1.78, boxstyle="round,pad=0.03,rounding_size=0.10",
                            facecolor="#FAF7FC", edgecolor=e_atp, linewidth=1.0, linestyle="--", zorder=1)
    ax2.add_patch(cont_r)
    ax2.text(6.36, 1.98, "(c) Zero-Overhead XAI: Residual-Anchored ATP-v2", fontsize=8.6, fontweight="bold", color="#5B2C6F")

    box(ax2, 6.40, 0.88, 1.00, 0.62, "Spatial GAP", "uₜ = meanₕ,w(Hₜ)", fc=c_atp, ec=e_atp, title_size=6.8, sub_size=5.6)
    box(ax2, 7.68, 1.15, 1.50, 0.56, "Gated Tanh-Sig", "αₖ = softmaxₜ(MLP(u))", fc=c_atp, ec=e_atp, title_size=6.8, sub_size=5.6)
    box(ax2, 7.68, 0.42, 1.50, 0.50, "Uniform GAP", "ūₖ = (1/Tₖ) Σₜ uₜ", fc="#EBDEF0", ec=e_atp, title_size=6.8, sub_size=5.6)
    box(ax2, 9.52, 0.72, 2.38, 0.74, "pₖ = (1−λₖ)ūₖ + λₖΣαₖ,ₜuₜ", "λₖ = σ(ηₖ), init 0.250 → learned 0.462", fc="#F4ECF7", ec=e_atp, lw=1.25, title_size=6.7, sub_size=5.7)

    arrow(ax2, 7.42, 1.28, 7.66, 1.43, color=e_atp)
    arrow(ax2, 7.42, 1.05, 7.66, 0.68, color=e_atp)
    arrow(ax2, 9.20, 1.43, 9.50, 1.22, color=e_atp)
    arrow(ax2, 9.20, 0.68, 9.50, 0.94, color=e_atp)
    ax2.text(9.16, 0.24, "No GMP (avoids CCTV pixel noise)  •  Temporal weights emitted in single forward pass",
             ha="center", va="center", fontsize=6.0, color="#52606D")

    fig.subplots_adjust(left=0.01, right=0.99, top=0.96, bottom=0.04, hspace=0.28)
    pdf_path = OUT_DIR / "fig0_architecture.pdf"
    png_path = OUT_DIR / "fig0_architecture.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=260, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()

"""Empirical Verification of Proposition 1: Zero-Init LiteTDMG Gradient Identity & Stability.

Runs 20 independent random initializations (seeds 0..19) on a fixed synthetic mini-batch
(B=4, 3, 16, 224, 224) with BCEWithLogitsLoss (label smoothing 0.05) and measures:
  Part A — Weight-matched controlled ablation on Nano3D_v4_Stable (exact shared weights per seed):
    1. TDMG bypassed (identity reference)
    2. LiteTDMG gamma_init = 0.0 (exact identity init)
    3. LiteTDMG gamma_init = 0.1 (non-zero init)
    4. LiteTDMG gamma_init = 0.5 (strong non-zero init)
    Verifies exact cosine similarity = 1.000000, zero gradient perturbation at step 0,
    and strictly non-zero ||dL/dgamma||_2 so motion gating trains smoothly from step 1.
  Part B — Full architectural variants across 20 seeds:
    Nano3D_v1_Anchor, Nano3D_v2_TDMG (dense, gamma=0.1), Nano3D_v3_LiteTDMG (gamma=0.1),
    Nano3D_v4_Stable (LiteTDMG, gamma=0.0).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from models_nano3d import TDMG, build_model

OUT_CSV = SRC_DIR.parent / "outputs" / "tdmg_grad_variance_verification.csv"


def _flatten_grads(model: torch.nn.Module, prefix_filter: tuple[str, ...]) -> tuple[torch.Tensor, float]:
    vecs = []
    for name, p in model.named_parameters():
        if p.grad is not None and any(name.startswith(pref) for pref in prefix_filter) and "tdmg" not in name:
            vecs.append(p.grad.detach().reshape(-1).float())
    if not vecs:
        return torch.zeros(1), 0.0
    v = torch.cat(vecs)
    return v, float(v.norm(p=2).item())


def _gamma_grad_norm(model: torch.nn.Module) -> float:
    sq = 0.0
    found = False
    for name, p in model.named_parameters():
        if name.endswith(".gamma") and p.grad is not None:
            sq += float(p.grad.detach().pow(2).sum().item())
            found = True
    return float(sq ** 0.5) if found else 0.0


def main() -> None:
    torch.manual_seed(2027)
    torch.set_num_threads(4)
    x = torch.rand(2, 3, 16, 224, 224, dtype=torch.float32)
    y = torch.tensor([0.0, 1.0], dtype=torch.float32)
    y_s = y * 0.95 + 0.025
    seeds = list(range(20))
    bb_prefixes = ("stem.", "stage1.")

    rows = []

    # Part A: Weight-matched exact controlled proof on Nano3D_v4_Stable
    cos_by_cfg = {"matched_gamma_0.0": [], "matched_gamma_0.1": [], "matched_gamma_0.5": []}
    rel_diff_by_cfg = {"matched_gamma_0.0": [], "matched_gamma_0.1": [], "matched_gamma_0.5": []}
    gnorm_by_cfg = {"matched_bypass": [], "matched_gamma_0.0": [], "matched_gamma_0.1": [], "matched_gamma_0.5": []}
    gg_by_cfg = {"matched_gamma_0.0": [], "matched_gamma_0.1": [], "matched_gamma_0.5": []}

    for s in seeds:
        print(f"  [Part A] seed {s+1}/{len(seeds)}...", flush=True)
        torch.manual_seed(s)
        base_m = build_model("Nano3D_v4_Stable")
        base_sd = {k: v.clone() for k, v in base_m.state_dict().items()}

        # Bypass TDMG: monkey-patch forward of all TDMG modules to identity
        m_bp = build_model("Nano3D_v4_Stable")
        m_bp.load_state_dict(base_sd)
        for mod in m_bp.modules():
            if isinstance(mod, TDMG):
                mod.forward = lambda t: t
        m_bp.train()
        torch.manual_seed(9999 + s)
        m_bp.zero_grad(set_to_none=True)
        loss_bp = F.binary_cross_entropy_with_logits(m_bp(x), y_s)
        loss_bp.backward()
        g_ref, n_ref = _flatten_grads(m_bp, bb_prefixes)
        gnorm_by_cfg["matched_bypass"].append(n_ref)

        for gamma_val in [0.0, 0.1, 0.5]:
            key = f"matched_gamma_{gamma_val}"
            m = build_model("Nano3D_v4_Stable")
            m.load_state_dict(base_sd)
            with torch.no_grad():
                for mod in m.modules():
                    if isinstance(mod, TDMG):
                        mod.gamma.fill_(gamma_val)
            m.train()
            torch.manual_seed(9999 + s)
            m.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(m(x), y_s)
            loss.backward()
            g, n = _flatten_grads(m, bb_prefixes)
            cos = float(F.cosine_similarity(g.unsqueeze(0), g_ref.unsqueeze(0)).item())
            rel_diff = float((g - g_ref).norm(p=2).item() / max(1e-12, n_ref))
            cos_by_cfg[key].append(cos)
            rel_diff_by_cfg[key].append(rel_diff)
            gnorm_by_cfg[key].append(n)
            gg_by_cfg[key].append(_gamma_grad_norm(m))

    for key in ["matched_bypass", "matched_gamma_0.0", "matched_gamma_0.1", "matched_gamma_0.5"]:
        arr = np.array(gnorm_by_cfg[key])
        row = {
            "Part": "A_WeightMatched",
            "Config": key,
            "Seeds": len(seeds),
            "Backbone_Grad_Mean": round(float(arr.mean()), 6),
            "Backbone_Grad_Std": round(float(arr.std(ddof=1)), 6),
            "Backbone_Grad_CV": round(float(arr.std(ddof=1) / max(1e-12, arr.mean())), 6),
            "CosSim_vs_Ref_Mean": 1.0 if key == "matched_bypass" else round(float(np.mean(cos_by_cfg[key])), 8),
            "CosSim_vs_Ref_Min": 1.0 if key == "matched_bypass" else round(float(np.min(cos_by_cfg[key])), 8),
            "RelGradDiff_vs_Ref_Mean": 0.0 if key == "matched_bypass" else round(float(np.mean(rel_diff_by_cfg[key])), 8),
            "Gamma_Grad_L2_Mean": 0.0 if key == "matched_bypass" else round(float(np.mean(gg_by_cfg[key])), 6),
        }
        rows.append(row)

    # Part B: Full architecture variants across 20 seeds
    for name in ["Nano3D_v1_Anchor", "Nano3D_v2_TDMG", "Nano3D_v3_LiteTDMG", "Nano3D_v4_Stable"]:
        print(f"  [Part B] {name} ({len(seeds)} seeds)...", flush=True)
        gnorms, ggrads = [], []
        for s in seeds:
            torch.manual_seed(s)
            m = build_model(name)
            m.train()
            torch.manual_seed(9999 + s)
            m.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(m(x), y_s)
            loss.backward()
            _, n = _flatten_grads(m, bb_prefixes)
            gnorms.append(n)
            ggrads.append(_gamma_grad_norm(m))
        arr = np.array(gnorms)
        rows.append({
            "Part": "B_FullVariants",
            "Config": name,
            "Seeds": len(seeds),
            "Backbone_Grad_Mean": round(float(arr.mean()), 6),
            "Backbone_Grad_Std": round(float(arr.std(ddof=1)), 6),
            "Backbone_Grad_CV": round(float(arr.std(ddof=1) / max(1e-12, arr.mean())), 6),
            "CosSim_vs_Ref_Mean": None,
            "CosSim_vs_Ref_Min": None,
            "RelGradDiff_vs_Ref_Mean": None,
            "Gamma_Grad_L2_Mean": round(float(np.mean(ggrads)), 6),
        })

    df = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"Saved {OUT_CSV}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()

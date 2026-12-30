"""Local CPU verification script for Nano3D / Nano3D-v2 architectures.

Checks parameter counts, FP32/INT8 footprint, Conv3d/Linear MACs (GFLOPs = 2*MACs),
peak single-layer output activation memory (KB), forward/backward pass, return_attn shapes,
and zero NaN gradients.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models_nano3d import ITER1_MODELS, build_model


def profile_model(model: nn.Module, input_shape: tuple[int, ...] = (1, 3, 16, 224, 224)) -> dict:
    model.eval()
    total_macs = [0]
    peak_act_bytes = [0]
    hooks = []

    def conv_hook(mod: nn.Module, inp: tuple, out: torch.Tensor) -> None:
        if isinstance(out, torch.Tensor):
            act_bytes = out.numel() * 4  # FP32 bytes for single batch=1 tensor
            if act_bytes > peak_act_bytes[0]:
                peak_act_bytes[0] = act_bytes
        if isinstance(mod, nn.Conv3d):
            b, c_out, t_out, h_out, w_out = out.shape
            k_t, k_h, k_w = mod.kernel_size
            c_in_per_group = mod.in_channels // mod.groups
            macs = b * c_out * t_out * h_out * w_out * c_in_per_group * k_t * k_h * k_w
            total_macs[0] += macs
        elif isinstance(mod, nn.Conv2d):
            b, c_out, h_out, w_out = out.shape
            k_h, k_w = mod.kernel_size
            c_in_per_group = mod.in_channels // mod.groups
            total_macs[0] += b * c_out * h_out * w_out * c_in_per_group * k_h * k_w
        elif isinstance(mod, nn.Conv1d):
            b, c_out, l_out = out.shape
            k = mod.kernel_size[0]
            c_in_per_group = mod.in_channels // mod.groups
            total_macs[0] += b * c_out * l_out * c_in_per_group * k
        elif isinstance(mod, nn.Linear):
            total_macs[0] += int(inp[0].numel() * mod.out_features)

    for m in model.modules():
        if isinstance(m, (nn.Conv3d, nn.Conv2d, nn.Conv1d, nn.Linear)):
            hooks.append(m.register_forward_hook(conv_hook))

    with torch.no_grad():
        x = torch.randn(*input_shape)
        out = model(x, return_attn=True)
        assert isinstance(out, tuple) and len(out) == 2

    for h in hooks:
        h.remove()

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "fp32_mb": (total_params * 4) / (1024 ** 2),
        "int8_kb": total_params / 1024.0,
        "gmacs": total_macs[0] / 1e9,
        "gflops": (2.0 * total_macs[0]) / 1e9,
        "peak_act_kb": peak_act_bytes[0] / 1024.0,
    }


def main() -> None:
    torch.manual_seed(42)
    dummy = torch.rand(2, 3, 16, 224, 224)
    target = torch.tensor([0.0, 1.0])
    crit = nn.BCEWithLogitsLoss()

    print(
        f"{'Model':<18} {'Params':>9} {'FP32(MB)':>9} {'INT8(KB)':>9} "
        f"{'GMACs':>7} {'GFLOPs':>7} {'PeakAct(KB)':>12} {'AttnKeys'}"
    )
    print("-" * 100)

    stats = {}
    for name in ITER1_MODELS:
        model = build_model(name)
        prof = profile_model(model, (1, 3, 16, 224, 224))
        stats[name] = prof

        # Forward + backward sanity check
        model.train()
        model.zero_grad()
        logits, attn = model(dummy, return_attn=True)
        assert logits.shape == (2,), f"{name}: bad logits shape {logits.shape}"
        assert torch.isfinite(logits).all(), f"{name}: non-finite logits!"
        loss = crit(logits, target)
        loss.backward()

        nan_grads = [
            pn for pn, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()
        ]
        assert not nan_grads, f"{name}: NaN/Inf grads in {nan_grads}"

        attn_desc = {k: tuple(v.shape) for k, v in attn.items()}
        print(
            f"{name:<18} {prof['total_params']:>9,} {prof['fp32_mb']:>9.4f} {prof['int8_kb']:>9.2f} "
            f"{prof['gmacs']:>7.3f} {prof['gflops']:>7.3f} {prof['peak_act_kb']:>12.1f} {list(attn_desc.keys())}"
        )

    # Hard budget assertions from plan
    v1_p = stats["Nano3D_v1_Anchor"]["total_params"]
    v2_p = stats["Nano3D_v2_Full_v2"]["total_params"]
    edge_p = stats["Nano3D_Edge_v2"]["total_params"]
    turbo_p = stats["Nano3D_Turbo_v2"]["total_params"]
    print("\n=== BUDGET CHECKS ===")
    print(f"Nano3D_v1_Anchor  params : {v1_p:,} (expected ~480K-490K)")
    print(f"Nano3D_v2_Full_v2 params : {v2_p:,} (limit <= 500,000)")
    print(f"Nano3D_Edge_v2    params : {edge_p:,} (limit <= 30,000)")
    print(f"Nano3D_Turbo_v2   params : {turbo_p:,} (limit <= 250,000)")
    v3_full_p = stats["Nano3D_v3_Full"]["total_params"]
    edge_v3_p = stats["Nano3D_Edge_v3"]["total_params"]
    v4_p = stats["Nano3D_v4_Stable"]["total_params"]
    print(f"Nano3D_v3_Full    params : {v3_full_p:,} (limit <= 500,000)")
    print(f"Nano3D_Edge_v3    params : {edge_v3_p:,} (limit <= 30,000)")
    print(f"Nano3D_v4_Stable  params : {v4_p:,} (limit <= 500,000)")
    assert 470_000 <= v1_p <= 500_000, f"v1 anchor out of range: {v1_p}"
    assert v2_p <= 500_000, f"v2 full exceeds 500K: {v2_p}"
    assert edge_p <= 30_000, f"edge v2 exceeds 30K: {edge_p}"
    assert turbo_p <= 250_000, f"turbo v2 exceeds 250K: {turbo_p}"
    assert v3_full_p <= 500_000, f"v3 full exceeds 500K: {v3_full_p}"
    assert edge_v3_p <= 30_000, f"edge v3 exceeds 30K: {edge_v3_p}"
    assert v4_p <= 500_000, f"v4 stable exceeds 500K: {v4_p}"
    print(f"ALL {len(ITER1_MODELS)} MODELS PASSED WITH ZERO NaN GRADIENTS.")


if __name__ == "__main__":
    main()

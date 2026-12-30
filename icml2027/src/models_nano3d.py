"""Modular PyTorch Nano3D & Nano3D-v2 architecture family for ICML 2027.

All models expect input tensors of shape (B, C, T, H, W) with C=3, T=16, H=224, W=224,
normalized to [0, 1] (or standardized). All models return raw logits of shape (B,)
for numerically stable BCEWithLogitsLoss under FP16 AMP.

When ``return_attn=True``, models return ``(logits, attn_dict)`` where ``attn_dict``
contains per-stage temporal attention weights (for ATP-enabled models) and scale gates
(for CSGF-enabled models).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class DropPath(nn.Module):
    """Stochastic Depth (per-sample drop path for residual branches)."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        random_tensor.div_(keep_prob)
        return x * random_tensor


class SEBlock3D(nn.Module):
    """3D Squeeze-and-Excitation channel attention."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(1, channels // reduction)
        self.fc1 = nn.Linear(channels, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, channels, bias=False)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=(2, 3, 4))
        s = self.act(self.fc1(s))
        s = torch.sigmoid(self.fc2(s))
        return x * s.view(x.shape[0], x.shape[1], 1, 1, 1)


class TDMG(nn.Module):
    """Temporal-Difference Motion Gating (zero-param motion cues + lightweight gate).

    Computes bidirectional first-order temporal difference magnitude:
        M_t = 0.5 * (|X_{t+1} - X_t| + |X_t - X_{t-1}|)
    and uses a compact pointwise + fast 2D depthwise spatial gate to modulate X via
        X_out = X * (1 + gamma * sigmoid(gate(M))).
    Uses mathematically identical Conv2d over (B*T, C, H, W) to bypass slow cuDNN
    3D depthwise kernels on Tesla T4 (sm_75).
    """

    def __init__(self, channels: int, reduction: int = 4, spatial_mean: bool = False, gamma_init: float = 0.1) -> None:
        super().__init__()
        self.spatial_mean = spatial_mean
        mid = max(8, channels // reduction) if not spatial_mean else max(4, channels // reduction)
        if spatial_mean:
            self.gate = nn.Sequential(
                nn.Conv1d(channels, mid, kernel_size=1, bias=False),
                nn.BatchNorm1d(mid),
                nn.SiLU(inplace=True),
                nn.Conv1d(mid, channels, kernel_size=1, bias=True),
                nn.Sigmoid(),
            )
        else:
            self.gate_in = nn.Sequential(
                nn.Conv3d(channels, mid, kernel_size=1, bias=False),
                nn.BatchNorm3d(mid),
                nn.SiLU(inplace=True),
            )
            self.gate_dw2d = nn.Sequential(
                nn.Conv2d(mid, mid, kernel_size=3, padding=1, groups=mid, bias=False),
                nn.BatchNorm2d(mid),
                nn.SiLU(inplace=True),
            )
            self.gate_out = nn.Sequential(
                nn.Conv3d(mid, channels, kernel_size=1, bias=True),
                nn.Sigmoid(),
            )
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1, 1), float(gamma_init)))

    @staticmethod
    def _motion_mag(x: torch.Tensor) -> torch.Tensor:
        if x.shape[2] <= 1:
            return torch.zeros_like(x)
        diff = (x[:, :, 1:] - x[:, :, :-1]).abs()
        fwd = F.pad(diff, (0, 0, 0, 0, 0, 1))
        bwd = F.pad(diff, (0, 0, 0, 0, 1, 0))
        return 0.5 * (fwd + bwd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m = self._motion_mag(x)
        if self.spatial_mean:
            m_t = m.mean(dim=(3, 4))  # (B, C, T)
            g = self.gate(m_t).unsqueeze(-1).unsqueeze(-1)
        else:
            h = self.gate_in(m)  # (B, mid, T, H, W)
            b, mid, t, ht, wt = h.shape
            h2d = h.permute(0, 2, 1, 3, 4).reshape(b * t, mid, ht, wt)
            h2d = self.gate_dw2d(h2d)
            h = h2d.reshape(b, t, mid, ht, wt).permute(0, 2, 1, 3, 4)
            g = self.gate_out(h)
        return x * (1.0 + self.gamma * g)


class MRTM(nn.Module):
    """Multi-Rate Temporal Mixing block (fast Conv2d isomorphism).

    Replaces dense (3,1,1) Conv3d with parallel depthwise temporal convolutions
    at dilation=1 (local impulsive motion) and dilation=2 (wider sustained motion),
    executed as mathematically identical Conv2d(kernel=(3,1)) over (B, C, T, H*W)
    to bypass slow cuDNN 3D depthwise kernels on Tesla T4 (sm_75).
    """

    def __init__(self, channels: int, temporal_stride: int = 1) -> None:
        super().__init__()
        self.t_stride = temporal_stride
        self.dw_fast = nn.Conv2d(
            channels,
            channels,
            kernel_size=(3, 1),
            stride=(temporal_stride, 1),
            padding=(1, 0),
            dilation=(1, 1),
            groups=channels,
            bias=False,
        )
        self.dw_slow = nn.Conv2d(
            channels,
            channels,
            kernel_size=(3, 1),
            stride=(temporal_stride, 1),
            padding=(2, 0),
            dilation=(2, 1),
            groups=channels,
            bias=False,
        )
        self.pw = nn.Conv3d(channels, channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm3d(channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = x.shape
        x2d = x.reshape(b, c, t, h * w)
        out2d = self.dw_fast(x2d) + self.dw_slow(x2d)
        out = out2d.reshape(b, c, out2d.shape[2], h, w)
        out = self.pw(out)
        return self.act(self.bn(out))


class ATP(nn.Module):
    """Residual-Anchored Anomaly-Aware Attentive Temporal Pooling (ATP_v2).

    Default ``use_gmp=False`` uses clean spatial GAP only (avoiding single-pixel
    CCTV noise amplification from GMP) and anchors temporal attention to uniform
    temporal GAP via a learnable residual gate lambda = sigmoid(eta), initialized
    at eta=-1.1 (lambda ≈ 0.25):
        p_k = (1 - lambda_k) * mean_t(u_k) + lambda_k * sum_t(alpha_{k,t} * u_{k,t}).
    """

    def __init__(self, channels: int, reduction: int = 4, use_gmp: bool = False, init_eta: float = -1.1) -> None:
        super().__init__()
        self.use_gmp = use_gmp
        hidden = max(8, channels // reduction)
        self.attn_v = nn.Linear(channels, hidden, bias=True)
        self.attn_u = nn.Linear(channels, hidden, bias=True)
        self.attn_w = nn.Linear(hidden, 1, bias=False)
        self.eta = nn.Parameter(torch.tensor(float(init_eta)))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: (B, C, T, H, W)
        gap = x.mean(dim=(3, 4))
        if self.use_gmp:
            gmp = x.amax(dim=(3, 4))
            u = 0.5 * (gap + gmp)
        else:
            u = gap
        u_t = u.transpose(1, 2)  # (B, T, C)
        gated = torch.tanh(self.attn_v(u_t)) * torch.sigmoid(self.attn_u(u_t))
        scores = self.attn_w(gated).squeeze(-1)  # (B, T)
        alpha = torch.softmax(scores, dim=1)  # (B, T)
        attn_pooled = torch.sum(u_t * alpha.unsqueeze(-1), dim=1)  # (B, C)
        u_mean = u_t.mean(dim=1)
        lam = torch.sigmoid(self.eta)
        pooled = (1.0 - lam) * u_mean + lam * attn_pooled
        return pooled, alpha, lam.detach().expand(x.shape[0])


class CSGF(nn.Module):
    """Cross-Scale Gated Feature Fusion across hierarchical stages."""

    def __init__(self, stage_dims: list[int], reduction: int = 4) -> None:
        super().__init__()
        total_dim = sum(stage_dims)
        hidden = max(16, total_dim // reduction)
        self.gate = nn.Sequential(
            nn.Linear(total_dim, hidden, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, total_dim, bias=True),
            nn.Sigmoid(),
        )
        self.norm = nn.LayerNorm(total_dim)

    def forward(self, stage_feats: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        fused = torch.cat(stage_feats, dim=1)
        beta = self.gate(fused)
        out = self.norm(fused * beta)
        return out, beta


class NanoBlock(nn.Module):
    """Factorized spatiotemporal residual block supporting modular v1/v2 ablations."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: tuple[int, int, int] = (1, 1, 1),
        use_se: bool = True,
        use_tdmg: bool = False,
        use_mrtm: bool = False,
        drop_path: float = 0.0,
        groups: int = 1,
        edge_tdmg: bool = False,
        tdmg_gamma_init: float = 0.1,
    ) -> None:
        super().__init__()
        t_stride, h_stride, w_stride = stride

        eff_groups = math.gcd(in_channels, out_channels) if groups > 1 else 1
        if groups > 1:
            eff_groups = min(groups, eff_groups)
            while eff_groups > 1 and (in_channels % eff_groups != 0 or out_channels % eff_groups != 0):
                eff_groups -= 1

        self.use_conv2d_spatial = eff_groups > 1
        if self.use_conv2d_spatial:
            self.spatial: nn.Module = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=3,
                    stride=(h_stride, w_stride),
                    padding=1,
                    groups=eff_groups,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
                nn.SiLU(inplace=True),
            )
        else:
            self.spatial = nn.Sequential(
                nn.Conv3d(
                    in_channels,
                    out_channels,
                    kernel_size=(1, 3, 3),
                    stride=(1, h_stride, w_stride),
                    padding=(0, 1, 1),
                    groups=1,
                    bias=False,
                ),
                nn.BatchNorm3d(out_channels),
                nn.SiLU(inplace=True),
            )

        if use_mrtm:
            self.temporal: nn.Module = MRTM(out_channels, temporal_stride=t_stride)
        else:
            self.temporal = nn.Sequential(
                nn.Conv3d(
                    out_channels,
                    out_channels,
                    kernel_size=(3, 1, 1),
                    stride=(t_stride, 1, 1),
                    padding=(1, 0, 0),
                    groups=eff_groups,
                    bias=False,
                ),
                nn.BatchNorm3d(out_channels),
                nn.SiLU(inplace=True),
            )

        self.tdmg = TDMG(out_channels, spatial_mean=edge_tdmg, gamma_init=tdmg_gamma_init) if use_tdmg else nn.Identity()
        self.se = SEBlock3D(out_channels, reduction=4) if use_se else nn.Identity()
        self.drop_path = DropPath(drop_path)

        if stride != (1, 1, 1) or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_conv2d_spatial:
            b, c_in, t, h, w = x.shape
            x2d = x.permute(0, 2, 1, 3, 4).reshape(b * t, c_in, h, w)
            s2d = self.spatial(x2d)
            out = s2d.reshape(b, t, s2d.shape[1], s2d.shape[2], s2d.shape[3]).permute(0, 2, 1, 3, 4)
        else:
            out = self.spatial(x)
        out = self.temporal(out)
        out = self.tdmg(out)
        out = self.se(out)
        return self.drop_path(out) + self.shortcut(x)


class Nano3DNet(nn.Module):
    """Unified Nano3D / Nano3D-v2 backbone with clean ablation toggles."""

    def __init__(
        self,
        in_channels: int = 3,
        stem_channels: int = 16,
        stage_channels: tuple[int, int, int] = (32, 64, 128),
        use_se: bool = True,
        use_tdmg: bool = False,
        edge_tdmg: bool = False,
        tdmg_gamma_init: float = 0.1,
        use_mrtm: bool = False,
        use_atp: bool = False,
        use_csgf: bool = False,
        csgf_reduction: int = 4,
        drop_path_rate: float = 0.0,
        dropout: float = 0.4,
        head_hidden: int = 128,
        use_head_norm: bool = False,
    ) -> None:
        super().__init__()
        self.use_atp = use_atp
        self.use_csgf = use_csgf

        # Factorized spatiotemporal stem
        self.stem = nn.Sequential(
            nn.Conv3d(
                in_channels,
                stem_channels,
                kernel_size=(1, 3, 3),
                stride=(1, 2, 2),
                padding=(0, 1, 1),
                bias=False,
            ),
            nn.BatchNorm3d(stem_channels),
            nn.SiLU(inplace=True),
            nn.Conv3d(
                stem_channels,
                stem_channels,
                kernel_size=(3, 1, 1),
                stride=(1, 1, 1),
                padding=(1, 0, 0),
                bias=False,
            ),
            nn.BatchNorm3d(stem_channels),
            nn.SiLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)),
        )

        # 6 residual blocks across 3 stages
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, 6)]
        c1, c2, c3 = stage_channels

        self.stage1 = nn.Sequential(
            NanoBlock(stem_channels, c1, stride=(1, 1, 1), use_se=use_se, use_tdmg=use_tdmg, use_mrtm=use_mrtm, drop_path=dpr[0], edge_tdmg=edge_tdmg, tdmg_gamma_init=tdmg_gamma_init),
            NanoBlock(c1, c1, stride=(1, 1, 1), use_se=use_se, use_tdmg=use_tdmg, use_mrtm=use_mrtm, drop_path=dpr[1], edge_tdmg=edge_tdmg, tdmg_gamma_init=tdmg_gamma_init),
        )
        self.stage2 = nn.Sequential(
            NanoBlock(c1, c2, stride=(1, 2, 2), use_se=use_se, use_tdmg=use_tdmg, use_mrtm=use_mrtm, drop_path=dpr[2], edge_tdmg=edge_tdmg, tdmg_gamma_init=tdmg_gamma_init),
            NanoBlock(c2, c2, stride=(1, 1, 1), use_se=use_se, use_tdmg=use_tdmg, use_mrtm=use_mrtm, drop_path=dpr[3], edge_tdmg=edge_tdmg, tdmg_gamma_init=tdmg_gamma_init),
        )
        self.stage3 = nn.Sequential(
            NanoBlock(c2, c3, stride=(2, 2, 2), use_se=use_se, use_tdmg=use_tdmg, use_mrtm=use_mrtm, drop_path=dpr[4], edge_tdmg=edge_tdmg, tdmg_gamma_init=tdmg_gamma_init),
            NanoBlock(c3, c3, stride=(1, 1, 1), use_se=use_se, use_tdmg=use_tdmg, use_mrtm=use_mrtm, drop_path=dpr[5], edge_tdmg=edge_tdmg, tdmg_gamma_init=tdmg_gamma_init),
        )

        if use_atp:
            self.pool1: nn.Module = ATP(c1)
            self.pool2: nn.Module = ATP(c2)
            self.pool3: nn.Module = ATP(c3)

        stage_dims = [c1, c2, c3]
        total_dim = sum(stage_dims)

        if use_csgf:
            self.fusion: nn.Module | None = CSGF(stage_dims, reduction=csgf_reduction)
        else:
            self.fusion = None

        layers_head: list[nn.Module] = [nn.Dropout(dropout), nn.Linear(total_dim, head_hidden)]
        if use_head_norm:
            layers_head.append(nn.LayerNorm(head_hidden))
        layers_head.extend([nn.SiLU(inplace=True), nn.Dropout(dropout), nn.Linear(head_hidden, 1)])
        self.head = nn.Sequential(*layers_head)

    def forward_features(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        x = self.stem(x)
        b1 = self.stage1(x)
        b2 = self.stage2(b1)
        b3 = self.stage3(b2)

        attn: dict[str, torch.Tensor] = {}
        if self.use_atp:
            p1, a1, l1 = self.pool1(b1)
            p2, a2, l2 = self.pool2(b2)
            p3, a3, l3 = self.pool3(b3)
            attn["alpha_s1"] = a1
            attn["alpha_s2"] = a2
            attn["alpha_s3"] = a3
            attn["lam_s1"] = l1
            attn["lam_s2"] = l2
            attn["lam_s3"] = l3
        else:
            p1 = b1.mean(dim=(2, 3, 4))
            p2 = b2.mean(dim=(2, 3, 4))
            p3 = b3.mean(dim=(2, 3, 4))

        if self.fusion is not None:
            fused, beta = self.fusion([p1, p2, p3])
            attn["scale_gate"] = beta
        else:
            fused = torch.cat([p1, p2, p3], dim=1)
        return fused, attn

    def forward(
        self, x: torch.Tensor, return_attn: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        fused, attn = self.forward_features(x)
        logits = self.head(fused).squeeze(-1)
        if return_attn:
            return logits, attn
        return logits


class Nano3DEdgeV2(nn.Module):
    """Ultra-compact Nano3D-Edge-v2 targeting <=30K params (<120 KB FP32 / <30 KB INT8)."""

    def __init__(
        self,
        in_channels: int = 3,
        stem_channels: int = 8,
        stage_channels: tuple[int, int, int, int] = (16, 24, 32, 48),
        groups: int = 8,
        dropout: float = 0.35,
        use_mrtm: bool = True,
    ) -> None:
        super().__init__()
        c1, c2, c3, c4 = stage_channels
        self.stem = nn.Sequential(
            nn.Conv3d(
                in_channels,
                stem_channels,
                kernel_size=(1, 3, 3),
                stride=(1, 2, 2),
                padding=(0, 1, 1),
                bias=False,
            ),
            nn.BatchNorm3d(stem_channels),
            nn.SiLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)),
        )

        self.stage1 = NanoBlock(
            stem_channels, c1, stride=(1, 1, 1), use_se=False, use_tdmg=True, use_mrtm=use_mrtm, groups=groups, edge_tdmg=True
        )
        self.stage2 = NanoBlock(
            c1, c2, stride=(1, 2, 2), use_se=True, use_tdmg=True, use_mrtm=use_mrtm, groups=groups, edge_tdmg=True
        )
        self.stage3 = NanoBlock(
            c2, c3, stride=(2, 2, 2), use_se=True, use_tdmg=True, use_mrtm=use_mrtm, groups=groups, edge_tdmg=True
        )
        self.stage4 = NanoBlock(
            c3, c4, stride=(1, 2, 2), use_se=True, use_tdmg=True, use_mrtm=use_mrtm, groups=groups, edge_tdmg=True
        )

        self.pool2 = ATP(c2, reduction=4)
        self.pool3 = ATP(c3, reduction=4)
        self.pool4 = ATP(c4, reduction=4)

        total_dim = c2 + c3 + c4  # 24 + 32 + 48 = 104
        self.scale_gate = nn.Sequential(
            nn.Linear(total_dim, max(8, total_dim // 4), bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(max(8, total_dim // 4), total_dim, bias=True),
            nn.Sigmoid(),
        )
        self.norm = nn.LayerNorm(total_dim)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(total_dim, 1))

    def forward(
        self, x: torch.Tensor, return_attn: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        x = self.stem(x)
        b1 = self.stage1(x)
        b2 = self.stage2(b1)
        b3 = self.stage3(b2)
        b4 = self.stage4(b3)

        p2, a2, l2 = self.pool2(b2)
        p3, a3, l3 = self.pool3(b3)
        p4, a4, l4 = self.pool4(b4)

        fused = torch.cat([p2, p3, p4], dim=1)
        beta = self.scale_gate(fused)
        fused = self.norm(fused * beta)
        logits = self.head(fused).squeeze(-1)
        if return_attn:
            return logits, {
                "alpha_s2": a2, "alpha_s3": a3, "alpha_s4": a4,
                "lam_s2": l2, "lam_s3": l3, "lam_s4": l4,
                "scale_gate": beta,
            }
        return logits


class _TurboBlockV2(nn.Module):
    """Grouped 3D bottleneck residual block with lightweight spatial-mean TDMG."""

    def __init__(self, in_c: int, out_c: int, stride: tuple[int, int, int] = (1, 1, 1), groups: int = 4) -> None:
        super().__init__()
        mid = out_c // 2
        eff_g = min(groups, mid)
        while eff_g > 1 and mid % eff_g != 0:
            eff_g -= 1
        self.pw1 = nn.Sequential(
            nn.Conv3d(in_c, mid, kernel_size=1, bias=False),
            nn.BatchNorm3d(mid),
            nn.SiLU(inplace=True),
        )
        self.dw = nn.Sequential(
            nn.Conv3d(mid, mid, kernel_size=(3, 3, 3), stride=stride, padding=1, groups=eff_g, bias=False),
            nn.BatchNorm3d(mid),
            nn.SiLU(inplace=True),
        )
        self.pw2 = nn.Sequential(
            nn.Conv3d(mid, out_c, kernel_size=1, bias=False),
            nn.BatchNorm3d(out_c),
        )
        self.tdmg = TDMG(out_c, reduction=8, spatial_mean=True)
        if stride != (1, 1, 1) or in_c != out_c:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv3d(in_c, out_c, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(out_c),
            )
        else:
            self.shortcut = nn.Identity()
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.pw2(self.dw(self.pw1(x)))
        out = self.tdmg(out)
        return self.act(out + self.shortcut(x))


class Nano3DTurboV2(nn.Module):
    """High-throughput Nano3D-Turbo-v2 targeting <=250K params."""

    def __init__(self, in_channels: int = 3, dropout: float = 0.3) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, 32, kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=1, bias=False),
            nn.BatchNorm3d(32),
            nn.SiLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)),
        )
        self.stage1 = _TurboBlockV2(32, 64, stride=(1, 2, 2), groups=4)
        self.stage2 = _TurboBlockV2(64, 128, stride=(1, 2, 2), groups=8)
        self.stage3 = _TurboBlockV2(128, 256, stride=(1, 2, 2), groups=16)
        self.pool3 = ATP(256, reduction=8, use_gmp=False)
        self.head = nn.Sequential(
            nn.Conv1d(256, 128, kernel_size=1, bias=False),
            nn.BatchNorm1d(128),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 1) if False else nn.Identity(),
        )
        self.proj = nn.Sequential(
            nn.Linear(256, 128, bias=False),
            nn.LayerNorm(128),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )
        del self.head

    def forward(
        self, x: torch.Tensor, return_attn: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        p3, a3, l3 = self.pool3(x)
        logits = self.proj(p3).squeeze(-1)
        if return_attn:
            return logits, {"alpha_s3": a3, "lam_s3": l3}
        return logits


def build_model(name: str, **overrides: Any) -> nn.Module:
    """Factory for Iteration 1b/2a models and pure-delta ablation variants (dp=0.0)."""
    if name == "Nano3D_v1_Anchor":
        cfg = dict(use_se=True, use_tdmg=False, use_mrtm=False, use_atp=False, use_csgf=False, drop_path_rate=0.0, use_head_norm=False)
        cfg.update(overrides)
        return Nano3DNet(**cfg)
    if name == "Nano3D_v2_TDMG":
        cfg = dict(use_se=True, use_tdmg=True, use_mrtm=False, use_atp=False, use_csgf=False, drop_path_rate=0.0, use_head_norm=False)
        cfg.update(overrides)
        return Nano3DNet(**cfg)
    if name == "Nano3D_v2_MRTM":
        cfg = dict(use_se=True, use_tdmg=False, use_mrtm=True, use_atp=False, use_csgf=False, drop_path_rate=0.0, use_head_norm=False)
        cfg.update(overrides)
        return Nano3DNet(**cfg)
    if name in {"Nano3D_v2_ATP", "Nano3D_v2_ATP2"}:
        cfg = dict(use_se=True, use_tdmg=False, use_mrtm=False, use_atp=True, use_csgf=False, drop_path_rate=0.0, use_head_norm=False)
        cfg.update(overrides)
        return Nano3DNet(**cfg)
    if name == "Nano3D_v2_TDMG_MRTM":
        cfg = dict(use_se=True, use_tdmg=True, use_mrtm=True, use_atp=False, use_csgf=True, drop_path_rate=0.0, use_head_norm=True)
        cfg.update(overrides)
        return Nano3DNet(**cfg)
    if name in {"Nano3D_v2_Full", "Nano3D_v2_Full_v2"}:
        cfg = dict(use_se=True, use_tdmg=True, use_mrtm=True, use_atp=True, use_csgf=True, drop_path_rate=0.0, use_head_norm=True)
        cfg.update(overrides)
        return Nano3DNet(**cfg)
    if name == "Nano3D_Edge_v2":
        return Nano3DEdgeV2(use_mrtm=True, **overrides)
    if name == "Nano3D_Edge_v3":
        return Nano3DEdgeV2(use_mrtm=False, **overrides)
    if name == "Nano3D_Turbo_v2":
        return Nano3DTurboV2(**overrides)
    if name == "Nano3D_v3_TDMG_ATP2":
        cfg = dict(
            use_se=True, use_tdmg=True, edge_tdmg=False, use_mrtm=False,
            use_atp=True, use_csgf=False, drop_path_rate=0.0,
            head_hidden=64, use_head_norm=False,
        )
        cfg.update(overrides)
        return Nano3DNet(**cfg)
    if name == "Nano3D_v3_Full":
        cfg = dict(
            use_se=True, use_tdmg=True, edge_tdmg=False, use_mrtm=False,
            use_atp=True, use_csgf=True, csgf_reduction=14, drop_path_rate=0.0,
            head_hidden=8, use_head_norm=True,
        )
        cfg.update(overrides)
        return Nano3DNet(**cfg)
    if name == "Nano3D_v3_LiteTDMG":
        cfg = dict(
            use_se=True, use_tdmg=True, edge_tdmg=True, use_mrtm=False,
            use_atp=True, use_csgf=False, drop_path_rate=0.0,
            head_hidden=128, use_head_norm=False,
        )
        cfg.update(overrides)
        return Nano3DNet(**cfg)
    if name == "Nano3D_v4_Stable":
        cfg = dict(
            use_se=True, use_tdmg=True, edge_tdmg=True, tdmg_gamma_init=0.0,
            use_mrtm=False, use_atp=True, use_csgf=False, drop_path_rate=0.0,
            head_hidden=48, use_head_norm=True,
        )
        cfg.update(overrides)
        return Nano3DNet(**cfg)
    raise ValueError(f"Unknown model name: {name}")


ITER1_MODELS = [
    "Nano3D_v1_Anchor",
    "Nano3D_v2_TDMG",
    "Nano3D_v2_MRTM",
    "Nano3D_v2_ATP2",
    "Nano3D_v2_TDMG_MRTM",
    "Nano3D_v2_Full_v2",
    "Nano3D_Edge_v2",
    "Nano3D_Turbo_v2",
    "Nano3D_v3_TDMG_ATP2",
    "Nano3D_v3_Full",
    "Nano3D_v3_LiteTDMG",
    "Nano3D_Edge_v3",
    "Nano3D_v4_Stable",
]

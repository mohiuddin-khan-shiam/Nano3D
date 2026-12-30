"""Modern A* conference video & VAD baseline suite (pure PyTorch + torchvision).

Includes zero-external-dependency implementations suitable for offline Kaggle runs
under the exact same (B, 3, 16, 224, 224) -> (B,) binary logit protocol:

End-to-end A* video backbones:
  - R2Plus1D_18 (CVPR 2018, Tran et al.)
  - S3D (ECCV 2018, Xie et al.)
  - MC3_18 (CVPR 2018, Tran et al.)
  - VideoSwin_T (CVPR 2022, Liu et al.)
  - MViTv2_S (CVPR 2022, Li et al.)
  - MoViNet_A0_Lite (CVPR 2021, Kondratyuk et al.)
  - VideoMamba_Micro (ECCV 2024, Li et al., pure-PyTorch bidirectional selective SSM)

Dedicated A* VAD modeling heads (attached to compact factorized 3D frame-clip stem
for controlled end-to-end binary comparison without frozen Kinetics/CLIP advantage):
  - MGFN_Head_E2E (AAAI 2023, Chen et al., Magnitude-Contrastive Glance-and-Focus)
  - UR_DMU_Head_E2E (AAAI 2023, Zhou et al., Dual Memory Units w/ uncertainty reg.)
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Torchvision A* video backbone wrappers
# ---------------------------------------------------------------------------
def _wrap_tv_video(name: str, pretrained: bool = False) -> nn.Module:
    import torchvision.models.video as tvm

    weights = "DEFAULT" if pretrained else None
    if name == "R2Plus1D_18":
        m = tvm.r2plus1d_18(weights=weights)
        m.fc = nn.Linear(m.fc.in_features, 1)
    elif name == "R3D_18":
        m = tvm.r3d_18(weights=weights)
        m.fc = nn.Linear(m.fc.in_features, 1)
    elif name == "MC3_18":
        m = tvm.mc3_18(weights=weights)
        m.fc = nn.Linear(m.fc.in_features, 1)
    elif name == "S3D":
        m = tvm.s3d(weights=weights)
        m.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Conv3d(1024, 1, kernel_size=1, stride=1, bias=True),
        )
    elif name == "VideoSwin_T":
        m = tvm.swin3d_t(weights=weights)
        m.head = nn.Linear(m.head.in_features, 1)
    elif name == "MViTv2_S":
        m = tvm.mvit_v2_s(weights=weights)
        m.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(m.head[1].in_features, 1))
    else:
        raise ValueError(f"Unknown torchvision video model: {name}")

    class _LogitWrapper(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.inner(x)
            return out.view(x.shape[0])

    return _LogitWrapper(m)


# ---------------------------------------------------------------------------
# MoViNet-A0-Lite (CVPR 2021) - Compact inverted-residual 3D CNN with SE
# ---------------------------------------------------------------------------
class _MoViBlock(nn.Module):
    def __init__(
        self,
        in_c: int,
        exp_c: int,
        out_c: int,
        kernel: tuple[int, int, int],
        stride: tuple[int, int, int],
        use_se: bool = True,
    ) -> None:
        super().__init__()
        self.use_res = stride == (1, 1, 1) and in_c == out_c
        pad = (kernel[0] // 2, kernel[1] // 2, kernel[2] // 2)
        self.expand = nn.Sequential(
            nn.Conv3d(in_c, exp_c, kernel_size=1, bias=False),
            nn.BatchNorm3d(exp_c),
            nn.SiLU(inplace=True),
        )
        self.is_2d_dw = kernel[0] == 1
        if self.is_2d_dw:
            self.dw: nn.Module = nn.Sequential(
                nn.Conv2d(
                    exp_c,
                    exp_c,
                    kernel_size=(kernel[1], kernel[2]),
                    stride=(stride[1], stride[2]),
                    padding=(pad[1], pad[2]),
                    groups=exp_c,
                    bias=False,
                ),
                nn.BatchNorm2d(exp_c),
                nn.SiLU(inplace=True),
            )
        else:
            self.dw = nn.Sequential(
                nn.Conv3d(exp_c, exp_c, kernel_size=kernel, stride=stride, padding=pad, groups=exp_c, bias=False),
                nn.BatchNorm3d(exp_c),
                nn.SiLU(inplace=True),
            )
        if use_se:
            mid = max(8, exp_c // 4)
            self.se: nn.Module | None = nn.Sequential(
                nn.AdaptiveAvgPool3d(1),
                nn.Conv3d(exp_c, mid, 1),
                nn.SiLU(inplace=True),
                nn.Conv3d(mid, exp_c, 1),
                nn.Sigmoid(),
            )
        else:
            self.se = None
        self.proj = nn.Sequential(
            nn.Conv3d(exp_c, out_c, kernel_size=1, bias=False),
            nn.BatchNorm3d(out_c),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.expand(x)
        if self.is_2d_dw:
            b, c, t, h, w = out.shape
            o2d = out.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
            o2d = self.dw(o2d)
            out = o2d.reshape(b, t, o2d.shape[1], o2d.shape[2], o2d.shape[3]).permute(0, 2, 1, 3, 4)
        else:
            out = self.dw(out)
        if self.se is not None:
            out = out * self.se(out)
        out = self.proj(out)
        return out + x if self.use_res else out


class MoViNetA0(nn.Module):
    """Compact MoViNet-A0 architecture (CVPR 2021)."""

    def __init__(self, dropout: float = 0.4) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(3, 8, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1), bias=False),
            nn.BatchNorm3d(8),
            nn.SiLU(inplace=True),
        )
        cfg = [
            # in, exp, out, kernel, stride, se
            (8, 24, 8, (1, 5, 5), (1, 2, 2), True),
            (8, 72, 32, (5, 3, 3), (1, 2, 2), False),
            (32, 72, 32, (3, 3, 3), (1, 1, 1), True),
            (32, 72, 32, (3, 3, 3), (1, 1, 1), False),
            (32, 72, 56, (5, 3, 3), (1, 2, 2), True),
            (56, 168, 56, (3, 3, 3), (1, 1, 1), False),
            (56, 168, 56, (3, 3, 3), (1, 1, 1), True),
            (56, 184, 56, (1, 5, 5), (1, 1, 1), False),
            (56, 184, 56, (1, 5, 5), (1, 1, 1), True),
            (56, 184, 104, (5, 3, 3), (1, 2, 2), False),
            (104, 384, 104, (1, 5, 5), (1, 1, 1), True),
            (104, 280, 104, (1, 5, 5), (1, 1, 1), False),
            (104, 344, 104, (1, 5, 5), (1, 1, 1), True),
        ]
        self.blocks = nn.Sequential(*[_MoViBlock(*c) for c in cfg])
        self.conv9 = nn.Sequential(
            nn.Conv3d(104, 480, kernel_size=1, bias=False),
            nn.BatchNorm3d(480),
            nn.SiLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(480, 2048),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(2048, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        x = self.conv9(x)
        return self.head(x).squeeze(-1)


# ---------------------------------------------------------------------------
# VideoMamba-Micro (ECCV 2024, Li et al.) - Pure PyTorch Bidirectional SSM
# ---------------------------------------------------------------------------
class _PureBiSSMBlock(nn.Module):
    """Pure-PyTorch bidirectional selective-gating SSM block (zero CUDA build req.)."""

    def __init__(self, dim: int, state_dim: int = 16, expand: int = 2, conv_k: int = 3) -> None:
        super().__init__()
        inner = dim * expand
        self.inner = inner
        self.state_dim = state_dim
        self.norm = nn.LayerNorm(dim)
        self.in_proj = nn.Linear(dim, inner * 2, bias=False)
        self.dw_conv_f = nn.Conv1d(inner, inner, conv_k, padding=conv_k // 2, groups=inner)
        self.dw_conv_b = nn.Conv1d(inner, inner, conv_k, padding=conv_k // 2, groups=inner)
        # Learnable diagonal decay (log-space) & input-dependent selective gate
        self.a_log_f = nn.Parameter(torch.linspace(-1.5, -0.1, inner))
        self.a_log_b = nn.Parameter(torch.linspace(-1.5, -0.1, inner))
        self.dt_proj_f = nn.Linear(inner, inner, bias=True)
        self.dt_proj_b = nn.Linear(inner, inner, bias=True)
        self.out_proj = nn.Linear(inner, dim, bias=False)

    def _scan(self, u: torch.Tensor, dt_proj: nn.Linear, a_log: torch.Tensor, reverse: bool = False) -> torch.Tensor:
        if reverse:
            u = torch.flip(u, dims=[1])
        dt = F.softplus(dt_proj(u)).clamp(max=4.0)  # (B, L, D)
        decay = torch.exp(-dt * torch.exp(a_log).view(1, 1, -1))  # in (0, 1)
        b_inp = (1.0 - decay) * u
        # Chunk-free associative/sequential scan (fast for L <= 196 on GPU/CPU)
        # Using parallel prefix product approximation via exact sequential loop over T-pooled tokens
        h = torch.zeros(u.shape[0], u.shape[2], device=u.device, dtype=u.dtype)
        outs = []
        for t in range(u.shape[1]):
            h = decay[:, t] * h + b_inp[:, t]
            outs.append(h)
        y = torch.stack(outs, dim=1)
        if reverse:
            y = torch.flip(y, dims=[1])
        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, D)
        residual = x
        h = self.norm(x)
        xz = self.in_proj(h)
        u, z = xz.chunk(2, dim=-1)
        z = F.silu(z)

        ut = u.transpose(1, 2)
        uf = F.silu(self.dw_conv_f(ut)).transpose(1, 2)
        ub = F.silu(self.dw_conv_b(ut)).transpose(1, 2)

        yf = self._scan(uf, self.dt_proj_f, self.a_log_f, reverse=False)
        yb = self._scan(ub, self.dt_proj_b, self.a_log_b, reverse=True)
        out = (yf + yb) * 0.5 * z
        return residual + self.out_proj(out)


class VideoMambaMicro(nn.Module):
    """Lightweight VideoMamba-style bidirectional SSM (factorized 3D tubelet + BiSSM)."""

    def __init__(self, embed_dim: int = 128, depth: int = 6, dropout: float = 0.2) -> None:
        super().__init__()
        # Tubelet embedding (T/2, H/16, W/16) -> 8*14*14 is too long for pure-PyTorch loop,
        # so use factorized spatial patchify to (16, 7, 7) -> pool spatial tokens to 16*4=64 tokens
        self.patch_embed = nn.Sequential(
            nn.Conv3d(3, embed_dim // 2, kernel_size=(1, 7, 7), stride=(1, 4, 4), padding=(0, 3, 3), bias=False),
            nn.BatchNorm3d(embed_dim // 2),
            nn.SiLU(inplace=True),
            nn.Conv3d(embed_dim // 2, embed_dim, kernel_size=(1, 4, 4), stride=(1, 4, 4), bias=False),
            nn.BatchNorm3d(embed_dim),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool3d((16, 2, 2)),  # 64 compact spatiotemporal tokens
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 65, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        self.blocks = nn.ModuleList([_PureBiSSMBlock(embed_dim) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(embed_dim, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.patch_embed(x)  # (B, D, 16, 2, 2)
        tokens = tokens.flatten(2).transpose(1, 2)  # (B, 64, D)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        tokens = torch.cat([cls, tokens], dim=1) + self.pos_embed
        for blk in self.blocks:
            tokens = blk(tokens)
        cls_out = self.norm(tokens[:, 0])
        return self.head(cls_out).squeeze(-1)


# ---------------------------------------------------------------------------
# Dedicated A* VAD Heads (MGFN AAAI'23 & UR-DMU AAAI'23) on matched compact encoder
# ---------------------------------------------------------------------------
class _CompactFrameClipEncoder(nn.Module):
    """Lightweight factorized encoder producing per-frame embeddings (B, T, D)."""

    def __init__(self, out_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(3, 16, (1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1), bias=False),
            nn.BatchNorm3d(16),
            nn.SiLU(inplace=True),
            nn.MaxPool3d((1, 2, 2), stride=(1, 2, 2)),
            nn.Conv3d(16, 32, (1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1), bias=False),
            nn.BatchNorm3d(32),
            nn.SiLU(inplace=True),
            nn.Conv3d(32, 64, (1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1), bias=False),
            nn.BatchNorm3d(64),
            nn.SiLU(inplace=True),
            nn.Conv3d(64, out_dim, (3, 1, 1), stride=(1, 1, 1), padding=(1, 0, 0), bias=False),
            nn.BatchNorm3d(out_dim),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.net(x)  # (B, D, T, H', W')
        return f.mean(dim=(3, 4)).transpose(1, 2)  # (B, T, D)


class MGFNLiteE2E(nn.Module):
    """MGFN-inspired Glance-and-Focus temporal block (AAAI 2023) end-to-end."""

    def __init__(self, dim: int = 128, dropout: float = 0.3) -> None:
        super().__init__()
        self.encoder = _CompactFrameClipEncoder(dim)
        # Glance: global temporal self-attention; Focus: multi-scale local temporal conv
        self.norm1 = nn.LayerNorm(dim)
        self.glance_attn = nn.MultiheadAttention(dim, num_heads=4, dropout=dropout, batch_first=True)
        self.focus_conv = nn.Sequential(
            nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=4, bias=False),
            nn.BatchNorm1d(dim),
            nn.GELU(),
            nn.Conv1d(dim, dim, kernel_size=1, bias=False),
        )
        self.norm2 = nn.LayerNorm(dim)
        # Feature-magnitude weighting (key MGFN idea)
        self.mag_gate = nn.Linear(1, 1)
        self.score_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = self.encoder(x)  # (B, T, D)
        h = self.norm1(t)
        attn_out, _ = self.glance_attn(h, h, h, need_weights=False)
        t = t + attn_out
        focus = self.focus_conv(t.transpose(1, 2)).transpose(1, 2)
        t = self.norm2(t + focus)
        mag = torch.norm(t, p=2, dim=-1, keepdim=True)
        w = torch.sigmoid(self.mag_gate(mag))
        pooled = (t * w).sum(dim=1) / (w.sum(dim=1) + 1e-6)
        return self.score_head(pooled).squeeze(-1)


class URDMULiteE2E(nn.Module):
    """UR-DMU-inspired Dual Memory Unit head (AAAI 2023) end-to-end."""

    def __init__(self, dim: int = 128, mem_size: int = 32, dropout: float = 0.3) -> None:
        super().__init__()
        self.encoder = _CompactFrameClipEncoder(dim)
        self.normal_mem = nn.Parameter(torch.randn(mem_size, dim) * 0.02)
        self.anom_mem = nn.Parameter(torch.randn(mem_size, dim) * 0.02)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.norm = nn.LayerNorm(dim * 2)
        self.temp_conv = nn.Conv1d(dim * 2, dim, kernel_size=3, padding=1)
        self.head = nn.Sequential(nn.SiLU(inplace=True), nn.Dropout(dropout), nn.Linear(dim, 1))

    def _read_mem(self, q: torch.Tensor, mem: torch.Tensor) -> torch.Tensor:
        attn = torch.softmax(torch.matmul(q, mem.t()) / math.sqrt(q.shape[-1]), dim=-1)
        return torch.matmul(attn, mem)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.encoder(x)  # (B, T, D)
        q = self.q_proj(f)
        m_n = self._read_mem(q, self.normal_mem)
        m_a = self._read_mem(q, self.anom_mem)
        # Dual memory contrast representation
        dual = self.norm(torch.cat([f - m_n, m_a], dim=-1))
        h = self.temp_conv(dual.transpose(1, 2)).mean(dim=-1)
        return self.head(h).squeeze(-1)


def build_astar_baseline(name: str, pretrained: bool = False, **kwargs: Any) -> nn.Module:
    if name in {"R2Plus1D_18", "R3D_18", "MC3_18", "S3D", "VideoSwin_T", "MViTv2_S"}:
        return _wrap_tv_video(name, pretrained=pretrained)
    if name == "MoViNet_A0":
        return MoViNetA0(**kwargs)
    if name == "VideoMamba_Micro":
        return VideoMambaMicro(**kwargs)
    if name == "MGFN_Lite_E2E":
        return MGFNLiteE2E(**kwargs)
    if name == "UR_DMU_Lite_E2E":
        return URDMULiteE2E(**kwargs)
    raise ValueError(f"Unknown A* baseline: {name}")


ASTAR_BASELINES = [
    "R2Plus1D_18",
    "MC3_18",
    "S3D",
    "VideoSwin_T",
    "MViTv2_S",
    "MoViNet_A0",
    "VideoMamba_Micro",
    "MGFN_Lite_E2E",
    "UR_DMU_Lite_E2E",
]

"""Mamba-based meteorological sequence model.

Motivation and Related Work:
This processing layer uses Mamba state-space blocks as a linear-time
sequence-processing alternative to Transformer self-attention. Large data-driven
weather models such as GraphCast and Pangu-Weather motivate neural forecasting,
while this project focuses on lightweight, calibrated benchmark evaluation.
CPU fallback blocks exist only for local smoke tests
and must not be reported as Mamba benchmark results.
"""

from typing import Tuple

import torch
from torch import nn

from config import SystemConfig

try:
    from mamba_ssm import Mamba
except ImportError:
    Mamba = None


MAMBA_INSTALL_MESSAGE = (
    "mamba-ssm is required for CUDA Mamba benchmarking. Install with: "
    "pip install 'causal-conv1d>=1.2.0' mamba-ssm"
)
FALLBACK_WARNING = "[WARNING] LOCAL CPU FALLBACK ACTIVE - BENCHMARK INVALID FOR SCIENTIFIC CLAIMS"


class MambaTemporalBlock(nn.Module):
    """Mamba temporal block with an explicit CPU smoke-test fallback."""

    def __init__(self, cfg: SystemConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.uses_mamba = torch.cuda.is_available() and Mamba is not None and not cfg.local_cpu_smoke_mode
        self.norm = nn.LayerNorm(cfg.hidden_dim)
        self.dropout = nn.Dropout(cfg.dropout)

        if self.uses_mamba:
            self.temporal = Mamba(
                d_model=cfg.hidden_dim,
                d_state=cfg.mamba_d_state,
                d_conv=cfg.mamba_d_conv,
                expand=cfg.mamba_expand,
            )
        else:
            if torch.cuda.is_available() and Mamba is None and not cfg.local_cpu_smoke_mode:
                raise ImportError(MAMBA_INSTALL_MESSAGE)
            print(FALLBACK_WARNING)
            self.temporal = nn.Sequential(
                nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
                nn.SiLU(),
                nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            )

        self.ffn = nn.Sequential(
            nn.LayerNorm(cfg.hidden_dim),
            nn.Linear(cfg.hidden_dim, 2 * cfg.hidden_dim),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(2 * cfg.hidden_dim, cfg.hidden_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected [batch, seq_len, hidden_dim], got shape {tuple(x.shape)}")
        residual = x
        z = self.norm(x).contiguous()
        z = self.temporal(z)
        x = residual + self.dropout(z)
        x = x + self.dropout(self.ffn(x))
        return x


class MeteorologySequenceModel(nn.Module):
    """Processing layer for spatio-temporal meteorological sequences."""

    def __init__(self, cfg: SystemConfig) -> None:
        super().__init__()
        self.cfg = cfg
        input_dim = cfg.num_locations * cfg.num_features

        self.input_projection = nn.Sequential(
            nn.Linear(input_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([MambaTemporalBlock(cfg) for _ in range(cfg.num_blocks)])
        self.uses_real_mamba = all(block.uses_mamba for block in self.blocks)
        self.uses_mamba = self.uses_real_mamba
        self.model_kind = "Mamba" if self.uses_real_mamba else "MambaFallback"
        self.final_norm = nn.LayerNorm(cfg.hidden_dim)

        self.regression_head = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim // 2, 1),
        )
        self.classification_head = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim // 2, cfg.num_classes),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 4:
            raise ValueError(
                "Expected input shape [batch_size, seq_len, num_locations, num_features], "
                f"got {tuple(x.shape)}"
            )

        batch_size, seq_len, num_locations, num_features = x.shape
        if num_locations != self.cfg.num_locations or num_features != self.cfg.num_features:
            raise ValueError(
                f"Expected num_locations={self.cfg.num_locations}, num_features={self.cfg.num_features}; "
                f"got num_locations={num_locations}, num_features={num_features}"
            )

        x = x.reshape(batch_size, seq_len, num_locations * num_features)
        x = self.input_projection(x).contiguous()
        for block in self.blocks:
            x = block(x).contiguous()

        x = self.final_norm(x)
        pooled = (x[:, -1, :] + x.mean(dim=1) + x.amax(dim=1)) / 3.0
        regression = self.regression_head(pooled)
        classification_logits = self.classification_head(pooled)
        return regression, classification_logits

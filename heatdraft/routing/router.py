"""Stage 5: Condition-based physical regime router (R0-R7).

Implements EQUATION_SEQUENCE.md (Stage 5):
  - R0: Abstain (invalid identity, Tier T3, or severe OOD) -> stops immediately.
  - R1: Dense RO Solution-Diffusion (RO, neutral |z_bar| < 0.1, lambda < 0.8)
  - R2: Steric Hindered Pore NF (NF, neutral |z_bar| < 0.1)
  - R3: Charged DSPM-DE (|z_bar| >= 0.1 and Debye overlap xi > 0.1)
  - R5: Zwitterionic / Amphoteric (f_zw > 0.5)
  - R6: PFAS Surfactant (is_pfas == True)
  - R7: Sieve-Limited / Defect Floor (lambda > 1.2 after PSD)
  (R4 Hydrophobic Transient Sorption acts sequentially in Stage 8 on top of base transport.)

Rules:
  1. Physical threshold centres are FIXED at textbook values (never drifted by ML).
  2. Soft weights mix PASSAGES (parallel flux conservation), NEVER rejections.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

ACTIVE_ROUTES: tuple[str, ...] = ("R1", "R2", "R3", "R5", "R6", "R7")

# Membrane class integer IDs
MEM_RO = 0
MEM_TIGHT_NF = 1
MEM_LOOSE_NF = 2


class RegimeRouter(nn.Module):
    """Physically centred soft regime router over active transport routes R1, R2, R3, R5, R6, R7."""

    def __init__(self, temperature: float = 0.5, learnable_sharpness: bool = False) -> None:
        super().__init__()
        self.temperature = float(temperature)
        # Log-scale multipliers around 1.0 for route logit slopes (fixed at 1.0 in Pure Physics M2)
        if learnable_sharpness:
            self.log_beta = nn.Parameter(torch.zeros(len(ACTIVE_ROUTES)))
        else:
            self.register_buffer("log_beta", torch.zeros(len(ACTIVE_ROUTES)))

    def forward(
        self,
        *,
        lam: Tensor,
        xi: Tensor,
        z_bar: Tensor,
        f_zw: Tensor,
        mem_class_id: Tensor,
        is_pfas: Tensor,
        identity_valid: Tensor,
        is_tier_t3: Tensor,
    ) -> dict[str, Tensor]:
        """Compute abstain mask and normalized passage-mixing weights over ACTIVE_ROUTES.

        Returns dict with:
          - abstain: bool Tensor [B]
          - weights: float Tensor [B, 6] corresponding to (R1, R2, R3, R5, R6, R7)
          - dominant_idx: long Tensor [B]
        """
        dtype = lam.dtype
        abstain = (~identity_valid.bool()) | is_tier_t3.bool()

        is_ro = (mem_class_id == MEM_RO).to(dtype)
        is_nf = (mem_class_id != MEM_RO).to(dtype)
        abs_z = torch.abs(z_bar)
        pfas_f = is_pfas.to(dtype)

        # Fixed physical threshold sigmoids (centres from EQUATION_SEQUENCE.md Stage 5)
        s_neutral = torch.sigmoid((0.10 - abs_z) / 0.04)
        s_charged = torch.sigmoid((abs_z - 0.10) / 0.04)
        s_debye = torch.sigmoid((xi - 0.10) / 0.05)
        s_small_ro = torch.sigmoid((1.05 - lam) / 0.15)
        s_zwit = torch.sigmoid((f_zw - 0.50) / 0.08)
        s_sieve = torch.sigmoid((lam - 1.20) / 0.15)

        # Physically anchored route scores (each in [0, ~3] before scaling)
        # R1: Dense RO Solution-Diffusion (neutral small/moderate solutes on RO)
        g_r1 = 2.6 * is_ro * s_neutral * s_small_ro * (1.0 - pfas_f)
        # R2: Steric Hindered Pore NF (neutral solutes on NF, or large neutral solutes on RO)
        g_r2 = 2.4 * (is_nf * s_neutral + 0.7 * is_ro * s_neutral * (1.0 - s_small_ro)) * (1.0 - s_zwit) * (1.0 - pfas_f)
        # R3: Charged DSPM-DE (charged solutes with active electrostatic screening)
        g_r3 = 2.8 * s_charged * (0.4 + 0.6 * s_debye) * (1.0 - pfas_f)
        # R5: Zwitterionic / Amphoteric (zwitterion fraction > 0.5)
        g_r5 = 3.2 * s_zwit * (1.0 - pfas_f)
        # R6: PFAS Surfactant specialized charged+tail route
        g_r6 = 4.0 * pfas_f
        # R7: Sieve-limited defect floor (lambda > 1.2 on neutral non-PFAS solutes)
        g_r7 = 1.8 * s_sieve * (1.0 - 0.5 * pfas_f)

        logits = torch.stack([g_r1, g_r2, g_r3, g_r5, g_r6, g_r7], dim=-1)  # [B, 6]
        beta = torch.exp(torch.clamp(self.log_beta, -0.5, 0.5))
        weights = torch.softmax((logits * beta) / self.temperature, dim=-1)

        dominant_idx = torch.argmax(weights, dim=-1)
        return {
            "abstain": abstain,
            "weights": weights,
            "dominant_idx": dominant_idx,
        }

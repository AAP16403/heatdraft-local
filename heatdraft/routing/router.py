"""Stage 5: Condition-based physical regime router (R0-R7).

Implements EQUATION_SEQUENCE.md (Stage 5):
  - R0: Abstain (invalid identity, Tier T3, non-finite/severe OOD domain bounds) -> stops immediately.
  - R1: Dense RO Solution-Diffusion (RO, neutral |z_bar| < 0.1, lambda < 0.8)
  - R2: Steric Hindered Pore NF (NF, neutral |z_bar| < 0.1; or large neutral solutes on RO)
  - R3: Charged DSPM-DE (|z_bar| >= 0.1 and Debye overlap xi > 0.1)
  - R5: Zwitterionic / Amphoteric (f_zw > 0.5)
  - R6: PFAS Surfactant (is_pfas == True)
  - R7: Sieve-Limited / Defect Floor (neutral non-PFAS, lambda > 1.2 after PSD)
  (R4 Hydrophobic Transient Sorption acts sequentially in Stage 8 on top of base transport.)

Rules:
  1. Physical threshold centres are FIXED at textbook values (never drifted by ML).
  2. Physically ineligible routes are hard-masked (-20.0 logit floor) to eliminate inactive softmax leakage.
  3. Soft weights mix PASSAGES (parallel flux conservation), NEVER rejections.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

ACTIVE_ROUTES: tuple[str, ...] = ("R1", "R2", "R3", "R5", "R6", "R7")

# Membrane class integer IDs
MEM_RO = 0
MEM_TIGHT_NF = 1
MEM_LOOSE_NF = 2

_INACTIVE_LOGIT: float = -20.0


class RegimeRouter(nn.Module):
    """Physically centred soft regime router over active transport routes R1, R2, R3, R5, R6, R7."""

    def __init__(self, temperature: float = 0.5, learnable_sharpness: bool = False) -> None:
        super().__init__()
        self.temperature = float(temperature)
        # Smoothly bounded log-scale multipliers around 1.0 for route logit slopes (fixed at 1.0 in Pure Physics M2)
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
        domain_ood: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute abstain mask and normalized passage-mixing weights over ACTIVE_ROUTES.

        Returns dict with:
          - abstain: bool Tensor [B]
          - weights: float Tensor [B, 6] corresponding to (R1, R2, R3, R5, R6, R7)
          - dominant_idx: long Tensor [B]
        """
        dtype = lam.dtype
        # Stage 0 / R0 severe-OOD & non-finite abstention (fixes P-049)
        phys_ood = (~torch.isfinite(lam)) | (~torch.isfinite(xi)) | (~torch.isfinite(z_bar)) | (lam <= 0.0) | (lam > 20.0)
        if domain_ood is not None:
            phys_ood = phys_ood | domain_ood.bool()
        abstain = (~identity_valid.bool()) | is_tier_t3.bool() | phys_ood

        # Replace non-finite values safely before computing logits so autograd stays NaN-free on abstained rows
        lam_safe = torch.where(torch.isfinite(lam), lam, torch.full_like(lam, 0.5))
        xi_safe = torch.where(torch.isfinite(xi), xi, torch.full_like(xi, 1.0))
        z_safe = torch.where(torch.isfinite(z_bar), z_bar, torch.zeros_like(z_bar))
        fzw_safe = torch.where(torch.isfinite(f_zw), f_zw, torch.zeros_like(f_zw))

        is_ro_b = mem_class_id == MEM_RO
        is_ro = is_ro_b.to(dtype)
        is_nf = (~is_ro_b).to(dtype)
        abs_z = torch.abs(z_safe)
        pfas_b = is_pfas.bool()
        pfas_f = pfas_b.to(dtype)

        # Fixed physical threshold sigmoids (centres aligned with EQUATION_SEQUENCE.md Stage 5, fixes P-045)
        s_neutral = torch.sigmoid((0.10 - abs_z) / 0.04)
        s_charged = torch.sigmoid((abs_z - 0.10) / 0.04)
        s_debye = torch.sigmoid((xi_safe - 0.10) / 0.05)
        s_small_ro = torch.sigmoid((0.80 - lam_safe) / 0.12)
        s_zwit = torch.sigmoid((fzw_safe - 0.50) / 0.08)
        s_sieve = torch.sigmoid((lam_safe - 1.20) / 0.15)

        # Physically anchored route scores
        # R1: Dense RO Solution-Diffusion (RO, neutral |z| < 0.1, lambda < 0.8)
        g_r1 = 2.6 * is_ro * s_neutral * s_small_ro * (1.0 - pfas_f)
        # R2: Steric Hindered Pore NF (neutral NF, or large neutral RO before sieve-exclusion cutoff)
        g_r2 = (
            2.4
            * (is_nf * s_neutral + 0.7 * is_ro * s_neutral * (1.0 - s_small_ro))
            * (1.0 - s_zwit)
            * (1.0 - s_sieve)
            * (1.0 - pfas_f)
        )
        # R3: Charged DSPM-DE (charged non-PFAS solutes)
        g_r3 = 2.8 * s_charged * (0.4 + 0.6 * s_debye) * (1.0 - pfas_f)
        # R5: Zwitterionic / Amphoteric (zwitterion fraction > 0.5)
        g_r5 = 3.2 * s_zwit * (1.0 - pfas_f)
        # R6: PFAS Surfactant specialized charged+tail route
        g_r6 = 4.0 * pfas_f
        # R7: Sieve-limited defect floor (strictly neutral non-PFAS, lambda > 1.2; fixes P-046)
        g_r7 = 2.8 * s_sieve * s_neutral * (1.0 - pfas_f)

        # Hard physical eligibility masks (-20.0 logit floor) eliminating inactive softmax leakage (fixes P-042!)
        neg_inf = torch.full_like(lam_safe, _INACTIVE_LOGIT)
        elig_r1 = is_ro_b & (~pfas_b) & (abs_z < 0.30)
        elig_r2 = (~pfas_b) & ((abs_z < 0.30) | (fzw_safe < 0.50))
        elig_r3 = (~pfas_b) & (abs_z >= 0.02)
        elig_r5 = (~pfas_b) & (fzw_safe >= 0.05)
        elig_r6 = pfas_b
        elig_r7 = (~pfas_b) & (abs_z < 0.30) & (lam_safe > 0.90)

        # When PFAS is True, strictly mask all non-R6 routes so PFAS routes 100% through R6 (and 0% leakage otherwise!)
        l_r1 = torch.where(elig_r1, g_r1, neg_inf)
        l_r2 = torch.where(elig_r2, g_r2, neg_inf)
        l_r3 = torch.where(elig_r3, g_r3, neg_inf)
        l_r5 = torch.where(elig_r5, g_r5, neg_inf)
        l_r6 = torch.where(elig_r6, g_r6, neg_inf)
        l_r7 = torch.where(elig_r7, g_r7, neg_inf)

        logits = torch.stack([l_r1, l_r2, l_r3, l_r5, l_r6, l_r7], dim=-1)  # [B, 6]
        # Smooth tanh bound preserves non-zero gradients at boundary (fixes P-054)
        beta = torch.exp(0.5 * torch.tanh(self.log_beta))
        # Apply beta only to eligible positive scores so masked -20.0 stays <= -20.0
        scaled_logits = torch.where(logits > -10.0, logits * beta, logits)
        weights = torch.softmax(scaled_logits / self.temperature, dim=-1)

        dominant_idx = torch.argmax(weights, dim=-1)
        return {
            "abstain": abstain,
            "weights": weights,
            "dominant_idx": dominant_idx,
        }

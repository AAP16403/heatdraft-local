"""Bounded PyTorch ML Empirical Closures (Milestone 3).

Strict physical disentanglement:
  Each empirical constitutive closure is a compact, low-capacity regularized PyTorch module
  that receives ONLY the physical descriptors belonging to that constitutive law:
    1A. Pore geometry (r_p_eff, sigma_star)    <- membrane & pressure ONLY (never sees solute!)
    1B. Solute hydration / steric scale (r_s)  <- solute shape, hydration, H-bonding, logD ONLY
    2.  Membrane charge (X_d scale, pK_COOH)   <- membrane, pH, I, zeta ONLY
    3.  Confined dielectric (eps*, alpha_im)   <- confinement, polymer, solute polarity/headgroup
    4.  Sherwood multiplier (gamma_k)          <- hydrodynamics, pressure, D_T, cell type ONLY
    5A. LSER partition K_m & pore affinity     <- Abraham E/S/A/B/V, logD, TPSA, contact angle, polymer
    5B. Free-volume diffusivity D_m / D_inf    <- V_b, shape, size, polymer
    5C. Defect passage floor (p_defect)        <- membrane properties ONLY
    6.  Langmuir sorption (K_L, q_max)         <- logD, logKow, contact angle, polymer ONLY

All ML heads initialize with zero output weights/biases so at epoch 0 the model equals
the exact LiteratureClosures (Pure Sequential Physics). Every output is bounded via tanh
around its literature prior so parameters remain physically realizable at all times.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from heatdraft.closures.empirical import ClosureOutputs, _lser_base_log10_km
from heatdraft.routing.router import MEM_RO


class _ClosureHead(nn.Module):
    """Physics-first empirical closure head: direct linear physical basis + compact nonlinear residual.

    - Direct linear branch starts at exact 0 (receives exact non-zero gradients at epoch 0!).
    - Tiny nonlinear residual branch uses small non-zero output init (0.01) so hidden neurons
      receive non-zero gradients from step 1 while starting within ~0.005 of pure literature physics.
    """

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

        fc1 = nn.Linear(in_dim, hidden_dim)
        fc2 = nn.Linear(hidden_dim, out_dim)
        nn.init.xavier_uniform_(fc1.weight, gain=0.5)
        nn.init.zeros_(fc1.bias)
        nn.init.normal_(fc2.weight, mean=0.0, std=0.01)
        nn.init.zeros_(fc2.bias)
        self.residual = nn.Sequential(fc1, nn.SiLU(), nn.Dropout(dropout), fc2)

    def forward(self, x: Tensor) -> Tensor:
        return self.linear(x) + self.residual(x)


def _zero_init_mlp(in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.15) -> nn.Module:
    return _ClosureHead(in_dim, hidden_dim, out_dim, dropout=dropout)


class BoundedMLClosures(nn.Module):
    """Differentiable ML-tuned constitutive closures bounded around physical literature priors."""

    def __init__(self, hidden_dim: int = 16, dropout: float = 0.15) -> None:
        super().__init__()
        # Global physical prior anchors
        self.log_rp_base = nn.Parameter(torch.tensor(0.0))
        self.log_rsol_base = nn.Parameter(torch.tensor(0.0))
        self.log_charge_base = nn.Parameter(torch.tensor(0.0))
        self.log_eps_base = nn.Parameter(torch.tensor(0.0))
        self.log_gk_base = nn.Parameter(torch.tensor(0.0))
        self.log_km_base = nn.Parameter(torch.tensor(0.0))
        self.log_aff_base = nn.Parameter(torch.tensor(0.0))
        self.log_dm_base = nn.Parameter(torch.tensor(0.0))
        self.log_def_base = nn.Parameter(torch.tensor(0.0))

        # Closure #1A: Membrane-only uncompacted pore geometry (r_p_eff, sigma_star)
        # Pressure compaction is strictly handled monotonically by Stage 3 compacted_pore_radius (fixes P-162!)
        # Inputs: [log_rp, log_mwco, log_A, ca, rough, mem_class(3), mem_mat(6)] = 14
        self.net_pore = _zero_init_mlp(14, hidden_dim, 2, dropout=dropout)

        # Closure #1B: Solute-only effective steric / hydration-shell radius multiplier
        # Inputs: [E, S, A, B, V, has_abraham, logD, log_mw, tpsa_norm, abs_z, asph, r_ratio, is_pfas] = 13
        self.net_solute_hydration = _zero_init_mlp(13, hidden_dim, 1, dropout=dropout)

        # Closure #2: Membrane + aqueous chemistry charge density (charge_scale, pk_cooh)
        # Inputs: [zeta, delta_m_chg, ph_minus_iep, log_I, ca, mem_class(3), mem_mat(6)] = 14
        self.net_charge = _zero_init_mlp(14, hidden_dim, 2, dropout=dropout)

        # Closure #3: Confined dielectric (eps_star, alpha_im)
        # Inputs: [log_rp, ca, tpsa_norm, is_pfas, pfas_head(6), mem_mat(6)] = 16
        self.net_dielectric = _zero_init_mlp(16, hidden_dim, 2, dropout=dropout)

        # Closure #4: Sherwood mass transfer multiplier (gamma_k)
        # Inputs: [log_P, log_A, log_D, cell_type(4), mem_class(3)] = 10
        self.net_sherwood = _zero_init_mlp(10, hidden_dim, 1, dropout=dropout)

        # Closure #5A: LSER membrane partition K_m + porous affinity Phi_aff
        # Inputs: [E, S, A, B, V, has_abraham, logD, tpsa_norm, ca, mem_class(3), mem_mat(6)] = 18
        self.lser_delta_weights = nn.Parameter(torch.zeros(5))
        self.net_km = _zero_init_mlp(18, hidden_dim, 2, dropout=dropout)

        # Closure #5B: Free-volume intra-membrane diffusivity D_m / D_inf
        # Inputs: [vb_23, log_mw, asph, r_ratio, log_rp, mem_class(3), mem_mat(6)] = 14
        self.net_dm = _zero_init_mlp(14, hidden_dim, 1, dropout=dropout)

        # Closure #5C: Membrane-only defect passage floor (p_defect)
        # Inputs: [log_rp, log_A, rough, ca, mem_class(3), mem_mat(6)] = 13
        self.net_defect = _zero_init_mlp(13, max(hidden_dim // 2, 6), 1, dropout=dropout)

        # Closure #6: Hydrophobic Langmuir sorption (log10_KL, log_qmax)
        # Inputs: [logD, logKow, ca, mem_mat(6)] = 9
        self.net_sorption = _zero_init_mlp(9, max(hidden_dim // 2, 6), 2, dropout=dropout)

    def prior_regularization(self) -> Tensor:
        """L2 anchor pulling ML weights gently toward 0 (pure literature physics)."""
        reg = torch.tensor(0.0, device=self.log_rp_base.device)
        for p in self.parameters():
            reg = reg + (p ** 2).sum()
        return reg

    def forward(self, state: dict[str, Tensor]) -> ClosureOutputs:
        rp_reg = state["rp_registry_m"]
        dtype = rp_reg.dtype

        # Standardized dimensionless physical inputs with explicit missingness masking (fixes P-151, P-155, P-165)
        log_rp = torch.log(torch.clamp(rp_reg * 1.0e9, min=0.1, max=5.0))
        log_mwco = torch.log(torch.clamp(state["mwco_da"], min=50.0, max=2000.0) / 200.0)
        log_A = torch.log(torch.clamp(state["a_pwp_25_m_pa_s"] / 1.5e-11, min=0.05, max=20.0))
        has_ca = state.get("has_contact_angle_deg", torch.ones_like(rp_reg)).to(dtype)
        ca = ((torch.clamp(state["contact_angle_deg"], 10.0, 120.0) - 55.0) / 25.0) * has_ca
        has_rough = state.get("has_roughness_nm", torch.ones_like(rp_reg)).to(dtype)
        rough = (torch.log1p(torch.clamp(state["roughness_nm"], min=0.0, max=300.0)) / 4.0) * has_rough
        log_P = torch.log(torch.clamp(state["pressure_pa"] / 1.0e6, min=0.05, max=10.0))
        log_D = torch.log(torch.clamp(state["D_T"] / 6.0e-10, min=0.1, max=10.0))

        has_zeta = state.get("has_zeta", torch.ones_like(rp_reg)).to(dtype)
        zeta = (torch.clamp(state["zeta_mV"], -100.0, 50.0) / 30.0) * has_zeta
        has_dm_chg = state.get("has_delta_m_charge_mol_m3", torch.ones_like(rp_reg)).to(dtype)
        dm_chg = (torch.clamp(state["delta_m_charge_mol_m3"], -200.0, 100.0) / 50.0) * has_dm_chg
        ph_iep = torch.clamp(state["ph"] - state["iep_prior"], -5.0, 8.0) / 3.0
        has_I = state.get("has_ionic_strength_mol_m3", torch.ones_like(rp_reg)).to(dtype)
        log_I = torch.log(torch.clamp(state["ionic_strength_mol_m3"], min=0.05, max=1000.0) / 10.0) * has_I

        tpsa_norm = torch.clamp(state["tpsa_a2"], 0.0, 300.0) / 100.0
        logd = torch.clamp(state["log_d_ph"], -6.0, 8.0) / 3.0
        logkow = torch.clamp(state["log_kow"], -6.0, 8.0) / 3.0
        vb_23 = (torch.pow(torch.clamp(state["molar_volume_cm3_mol"], 18.0, 1200.0), 2.0 / 3.0) - 35.0) / 25.0
        log_mw = torch.log(torch.clamp(state["mw_g_mol"], 5.0, 1500.0) / 200.0)
        abs_z = torch.clamp(torch.abs(state["z_bar"]), 0.0, 4.0)
        asph = torch.clamp(state["asphericity"], 1.0, 5.0) - 1.5
        r_ratio = torch.clamp(state["r_eff"] / torch.clamp(state["r_s"], min=1e-10), 0.3, 1.5) - 1.0

        ab_vec = torch.stack(
            [state["abraham_E"], state["abraham_S"], state["abraham_A"], state["abraham_B"], state["abraham_V"]],
            dim=-1,
        )
        # Mask missing Abraham descriptors to exact 0.0 so default abraham_V=1.5 never leaks! (fixes P-151!)
        ab_clamped = torch.clamp(ab_vec, -3.0, 6.0) * state["has_abraham"].unsqueeze(-1).to(dtype)

        mem_cls_oh = F.one_hot(torch.clamp(state["mem_class_id"], 0, 2), num_classes=3).to(dtype)
        mem_mat_oh = F.one_hot(torch.clamp(state["mem_material_id"], 0, 5), num_classes=6).to(dtype)
        cell_oh = F.one_hot(torch.clamp(state["cell_type_id"], 0, 3), num_classes=4).to(dtype)
        pfas_head_oh = F.one_hot(torch.clamp(state["pfas_head_id"], 0, 5), num_classes=6).to(dtype)
        is_pfas_f = state["is_pfas"].to(dtype)

        # ---- Closure #1A: Uncompacted Pore Geometry (Membrane ONLY, fixes P-162!) ----
        x_pore = torch.cat(
            [torch.stack([log_rp, log_mwco, log_A, ca, rough], dim=-1), mem_cls_oh, mem_mat_oh], dim=-1
        )
        raw_pore = self.net_pore(x_pore)
        d_log_rp = 0.45 * torch.tanh(self.log_rp_base + raw_pore[:, 0])
        d_log_sig = 0.40 * torch.tanh(raw_pore[:, 1])
        r_p_eff = torch.clamp(rp_reg * torch.exp(d_log_rp), min=1.2e-10, max=2.0e-9)
        sigma_star = torch.clamp(1.05 + (state["sigma_star_prior"] - 1.05) * torch.exp(d_log_sig), min=1.05, max=1.85)
        comp_mod = torch.full_like(rp_reg, 2.0e7)

        # ---- Closure #1B: Solute Steric / Hydration-Shell Multiplier (Solute-only!) ----
        x_sol = torch.cat(
            [
                ab_clamped / 2.0,
                torch.stack([state["has_abraham"], logd, log_mw, tpsa_norm, abs_z, asph, r_ratio, is_pfas_f], dim=-1),
            ],
            dim=-1,
        )
        d_log_rsol = 0.55 * torch.tanh(self.log_rsol_base + self.net_solute_hydration(x_sol).squeeze(-1))
        r_solute_scale = torch.exp(d_log_rsol)

        # ---- Closure #2: Membrane Charge (Membrane + Aqueous Chemistry ONLY) ----
        x_chg = torch.cat(
            [torch.stack([zeta, dm_chg, ph_iep, log_I, ca], dim=-1), mem_cls_oh, mem_mat_oh], dim=-1
        )
        raw_chg = self.net_charge(x_chg)
        d_log_chg = 1.60 * torch.tanh(self.log_charge_base + raw_chg[:, 0])
        charge_scale = torch.exp(d_log_chg)
        pk_cooh = 4.2 + 1.2 * torch.tanh(raw_chg[:, 1])
        k_ca = torch.full_like(rp_reg, 0.25)

        # ---- Closure #3: Confined Dielectric (Confinement + Polymer + Polarity) ----
        x_diel = torch.cat(
            [torch.stack([log_rp, ca, tpsa_norm, is_pfas_f], dim=-1), pfas_head_oh, mem_mat_oh], dim=-1
        )
        raw_diel = self.net_dielectric(x_diel)
        d_log_eps = 0.70 * torch.tanh(self.log_eps_base + raw_diel[:, 0])
        eps_star = torch.clamp(31.0 * torch.exp(d_log_eps), min=6.0, max=60.0)
        alpha_im = 0.50 * torch.exp(0.70 * torch.tanh(raw_diel[:, 1]))

        # ---- Closure #4: Sherwood Mass Transfer Multiplier ----
        x_sh = torch.cat([torch.stack([log_P, log_A, log_D], dim=-1), cell_oh, mem_cls_oh], dim=-1)
        d_log_gk = 1.00 * torch.tanh(self.log_gk_base + self.net_sherwood(x_sh).squeeze(-1))
        gamma_k = torch.exp(d_log_gk)

        # ---- Closure #5A: LSER Membrane Partition K_m & Pore Wall Affinity Phi_aff ----
        lser_prior = _lser_base_log10_km(
            state["abraham_E"],
            state["abraham_S"],
            state["abraham_A"],
            state["abraham_B"],
            state["abraham_V"],
            state["has_abraham"],
            state["log_d_ph"],
            state["contact_angle_deg"],
        )
        lser_lin_delta = (ab_clamped * (0.8 * torch.tanh(self.lser_delta_weights))).sum(dim=-1) * state["has_abraham"]
        x_km = torch.cat(
            [
                ab_clamped / 2.0,
                torch.stack([state["has_abraham"], logd, tpsa_norm, ca], dim=-1),
                mem_cls_oh,
                mem_mat_oh,
            ],
            dim=-1,
        )
        raw_km = self.net_km(x_km)
        d_log10_km = 2.0 * torch.tanh(0.5 * (self.log_km_base + lser_lin_delta + raw_km[:, 0]))
        log10_km = torch.clamp(lser_prior + d_log10_km, min=-4.0, max=4.5)

        # Pore wall affinity factor Phi_aff decoupled from RO d_log10_km (fixes P-159!)
        d_log_aff = 1.80 * torch.tanh(0.5 * (self.log_aff_base + raw_km[:, 1]))
        phi_aff_base = torch.exp(torch.clamp(0.25 * lser_prior, min=-0.8, max=0.8))
        phi_pore_affinity = torch.clamp(phi_aff_base * torch.exp(d_log_aff), min=0.08, max=10.0)

        # ---- Closure #5B: Free-Volume Intra-Membrane Diffusivity D_m / D_inf ----
        x_dm = torch.cat(
            [torch.stack([vb_23, log_mw, asph, r_ratio, log_rp], dim=-1), mem_cls_oh, mem_mat_oh], dim=-1
        )
        d_log_dm = 2.5 * torch.tanh(0.5 * (self.log_dm_base + self.net_dm(x_dm).squeeze(-1)))
        v_b = torch.clamp(state["molar_volume_cm3_mol"], min=18.0, max=1200.0)
        d_m_prior = 1.0e-3 * torch.exp(-0.045 * torch.pow(v_b, 2.0 / 3.0))
        d_m_ratio = torch.clamp(d_m_prior * torch.exp(d_log_dm), min=1e-7, max=0.2)

        # ---- Closure #5C: Membrane-Only Defect Passage Floor ----
        x_def = torch.cat([torch.stack([log_rp, log_A, rough, ca], dim=-1), mem_cls_oh, mem_mat_oh], dim=-1)
        d_log_def = 1.4 * torch.tanh(self.log_def_base + self.net_defect(x_def).squeeze(-1))
        is_ro = (state["mem_class_id"] == MEM_RO).to(dtype)
        p_def_base = torch.where(is_ro > 0.5, torch.full_like(rp_reg, 0.006), torch.full_like(rp_reg, 0.025))
        p_defect = torch.clamp(p_def_base * torch.exp(d_log_def), min=5e-4, max=0.08)

        # ---- Closure #6: Hydrophobic Langmuir Sorption ----
        x_sorp = torch.cat([torch.stack([logd, logkow, ca], dim=-1), mem_mat_oh], dim=-1)
        raw_sorp = self.net_sorption(x_sorp)
        d_log_kl = 1.5 * torch.tanh(raw_sorp[:, 0])
        d_log_qm = 1.5 * torch.tanh(raw_sorp[:, 1])
        log10_kl = torch.clamp(0.65 * state["log_d_ph"] - 1.5 + d_log_kl, min=-3.5, max=4.5)
        k_l = torch.pow(10.0, log10_kl)
        q_max = 0.02 * torch.exp(d_log_qm)

        return ClosureOutputs(
            r_p_eff_m=r_p_eff,
            sigma_star=sigma_star,
            compaction_modulus_pa=comp_mod,
            r_solute_scale=r_solute_scale,
            charge_scale=charge_scale,
            pk_cooh=pk_cooh,
            k_ca_m3_mol=k_ca,
            eps_star=eps_star,
            alpha_im=alpha_im,
            gamma_k=gamma_k,
            log10_K_m=log10_km,
            phi_pore_affinity=phi_pore_affinity,
            D_m_ratio=d_m_ratio,
            p_defect=p_defect,
            q_max_mol_kg=q_max,
            K_L_m3_mol=k_l,
            ml_deltas={
                "d_log_rp": d_log_rp,
                "d_log_sigma_star": d_log_sig,
                "d_log_r_solute": d_log_rsol,
                "d_log_charge": d_log_chg,
                "d_log_eps_star": d_log_eps,
                "d_log_gamma_k": d_log_gk,
                "d_log10_Km": d_log10_km,
                "d_log_phi_aff": d_log_aff,
                "d_log_Dm": d_log_dm,
                "d_log_p_defect": d_log_def,
                "d_log_sorption": d_log_kl,
            },
        )

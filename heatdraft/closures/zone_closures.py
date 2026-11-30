"""Zone-Specialized Bounded Constitutive Closures (HeatDraft v2.1 / M6).

Addresses the core physical limitation of a single global constitutive closure:
  One global empirical mapping across all membrane transport regimes induces
  severe inter-regime gradient conflict (e.g., high-rejection steric rows tighten r_p
  and over-predict small neutral NF solutes by +35 pp; co-ions and counter-ions push
  membrane charge X_d and confined dielectric eps* in opposite directions; dense RO
  solution-diffusion fights porous NF pore-wall affinity).

Architecture (strictly preserving NO_ADDITIVE_RESIDUAL = True):
  1. Shared Physical Invariants (STRICTLY membrane-only for #1A & #5C, invariant to solute):
       - #1A Membrane Pore Geometry (r_p_eff, sigma_star)   <- membrane & pressure ONLY
       - #5C Membrane Defect Passage Floor (p_defect)       <- membrane ONLY
       - #4  Sherwood Mass Transfer Multiplier (gamma_k)    <- hydrodynamics & cell ONLY
       - #6  Hydrophobic Langmuir Sorption (K_L, q_max)     <- Stage 8 transient sorption
  2. Dedicated Zone-Specialized Constitutive Experts (each tanh-bounded around literature priors):
       - Z1_RO  : Dense RO LSER K_m + Free-Volume D_m
       - Z2_NF  : NF Neutral Dual-Pathway (hindered pore r_sol, Phi_aff + parallel polyamide matrix SD leakage)
       - Z3_CO  : Charged Co-Ion Exclusion (z*X_d > 0: co-ion X_d, pk_cooh, eps*_co, alpha_im, r_sol_co, Phi_aff_co)
       - Z4_CI  : Charged Counter-Ion Coupling (z*X_d < 0: counter-ion X_d, 2-interface beta_ci, eps*_ci, r_sol_ci, Phi_aff_ci)
       - Z5_ZW  : Zwitterion Dipole Exclusion (f_zw > 0.5: Born eps*_zw, r_sol_zw, Phi_aff_zw)
       - Z6_PFAS: PFAS Amphiphile Transport (n_CF2 >= 3: Ca2+ bridging K_Ca, headgroup eps*_pfas, r_sol_pfas, Phi_aff_pfas)
  3. Abraham-Dropout Regularization (p=0.50 during training):
       Randomly masks Abraham E-V availability during training so every zone expert learns a
       shift-free universal fallback using RDKit + logD descriptors when Abraham E-V are absent.
"""

from __future__ import annotations

from typing import Iterable

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from heatdraft.closures.empirical import ClosureOutputs, _lser_base_log10_km
from heatdraft.closures.ml_closures import _ClosureHead
from heatdraft.routing.router import MEM_RO


class ZoneSpecializedClosures(nn.Module):
    """Physics-routed Mixture-of-Constitutive-Experts with shared membrane invariants."""

    ZONE_EXPERT_KEYS: tuple[str, ...] = ("Z1_RO", "Z2_NF", "Z3_CO", "Z4_CI", "Z5_ZW", "Z6_PFAS")

    def __init__(
        self,
        hidden_dim: int = 16,
        dropout: float = 0.15,
        abraham_dropout_p: float = 0.50,
        enable_dual_pathway_nf: bool = True,
    ) -> None:
        super().__init__()
        self.abraham_dropout_p = float(abraham_dropout_p)
        self.enable_dual_pathway_nf = bool(enable_dual_pathway_nf)
        h_small = max(hidden_dim // 2, 8)

        # ================================================================= Shared Physical Invariants
        # #1A: Strictly membrane + pressure ONLY (zero solute inputs!)
        self.log_rp_base = nn.Parameter(torch.tensor(0.0))
        self.net_pore = _ClosureHead(15, hidden_dim, 2, dropout=dropout)

        # #5C: Strictly membrane ONLY (zero solute inputs!)
        self.log_def_base = nn.Parameter(torch.tensor(0.0))
        self.net_defect = _ClosureHead(13, h_small, 1, dropout=dropout)

        # #4: Sherwood hydrodynamics multiplier
        self.log_gk_base = nn.Parameter(torch.tensor(0.0))
        self.net_sherwood = _ClosureHead(10, h_small, 1, dropout=dropout)

        # #6: Transient sorption
        self.net_sorption = _ClosureHead(9, h_small, 2, dropout=dropout)

        # Shared baseline charge pK_COOH & image-force coupling
        self.base_pk_cooh_shift = nn.Parameter(torch.tensor(0.0))
        self.base_alpha_im_shift = nn.Parameter(torch.tensor(0.0))

        # ================================================================= Zone Expert Z1_RO (Dense RO SD)
        # Inputs: ab(5) + [has_ab, logd, tpsa, ca, vb_23, log_mw, asph] + mem_mat(6) = 18
        self.z1_lser_delta = nn.Parameter(torch.zeros(5))
        self.z1_log_km_base = nn.Parameter(torch.tensor(0.0))
        self.z1_log_dm_base = nn.Parameter(torch.tensor(0.0))
        self.z1_net_sd = _ClosureHead(18, hidden_dim, 2, dropout=dropout)  # -> [d_log10_Km, d_log_Dm]

        # ================================================================= Zone Expert Z2_NF (NF Neutral Dual-Pathway)
        # Inputs: ab(5) + [has_ab, logd, log_mw, vb_23, tpsa, asph, r_ratio, ca, log_rp, log_A] + mem_cls(3) + mem_mat(6) = 24
        self.z2_rsol_base = nn.Parameter(torch.tensor(0.0))
        self.z2_aff_base = nn.Parameter(torch.tensor(0.0))
        self.z2_mat_frac_logit = nn.Parameter(torch.tensor(1.5))  # high parallel matrix connectivity (~0.82); B_NF controls passage!
        self.z2_mat_B_base = nn.Parameter(torch.tensor(0.0))
        self.z2_net_nf = _ClosureHead(24, hidden_dim, 4, dropout=dropout)  # -> [r_sol, phi_aff, mat_frac, mat_B]

        # ================================================================= Zone Expert Z3_CO (Charged Co-Ion Exclusion)
        # Charge inputs: [zeta, dm_chg, ph_iep, log_I, ca] + mem_cls(3) + mem_mat(6) = 14
        # Solute/diel/dehydration inputs:
        #   [log_rp, ca, tpsa, logd, log_mw, abs_z, asph, r_ratio, hyd_energy_norm, bare_ratio, is_inorg] + mem_mat(6) = 17
        self.z3_chg_base = nn.Parameter(torch.tensor(0.0))
        self.z3_eps_base = nn.Parameter(torch.tensor(0.0))
        self.z3_rsol_base = nn.Parameter(torch.tensor(0.0))
        self.z3_aff_base = nn.Parameter(torch.tensor(0.0))
        self.z3_net_chg = _ClosureHead(14, hidden_dim, 2, dropout=dropout)   # -> [d_log_chg_co, d_pk_cooh]
        self.z3_net_sol = _ClosureHead(17, hidden_dim, 3, dropout=dropout)   # -> [d_eps_co, d_rsol_co, d_aff_co]

        # ================================================================= Zone Expert Z4_CI (Charged Counter-Ion Coupling)
        self.z4_chg_base = nn.Parameter(torch.tensor(0.0))
        self.z4_beta_base = nn.Parameter(torch.tensor(0.0))  # around beta_ci = 0.60
        self.z4_eps_base = nn.Parameter(torch.tensor(0.0))
        self.z4_rsol_base = nn.Parameter(torch.tensor(0.0))
        self.z4_aff_base = nn.Parameter(torch.tensor(0.0))
        self.z4_net_chg = _ClosureHead(14, hidden_dim, 2, dropout=dropout)   # -> [d_log_chg_ci, d_beta_ci]
        self.z4_net_sol = _ClosureHead(17, hidden_dim, 3, dropout=dropout)   # -> [d_eps_ci, d_rsol_ci, d_aff_ci]

        # ================================================================= Zone Expert Z5_ZW (Zwitterions)
        self.z5_eps_base = nn.Parameter(torch.tensor(0.0))
        self.z5_rsol_base = nn.Parameter(torch.tensor(0.0))
        self.z5_aff_base = nn.Parameter(torch.tensor(0.0))
        self.z5_net_zw = _ClosureHead(17, h_small, 3, dropout=dropout)       # -> [d_eps_zw, d_rsol_zw, d_aff_zw]

        # ================================================================= Zone Expert Z6_PFAS (PFAS Amphiphiles)
        # Inputs: [log_rp, log_A, ca, tpsa, logd, log_mw, abs_z, n_cf2_norm, ca_div_norm, doc_norm, ph_iep, log_I] + pfas_head(6) + mem_mat(6) = 24
        self.z6_chg_base = nn.Parameter(torch.tensor(0.0))
        self.z6_kca_base = nn.Parameter(torch.tensor(0.0))
        self.z6_eps_base = nn.Parameter(torch.tensor(0.0))
        self.z6_rsol_base = nn.Parameter(torch.tensor(0.0))
        self.z6_aff_base = nn.Parameter(torch.tensor(0.0))
        self.z6_net_pfas = _ClosureHead(24, hidden_dim, 5, dropout=dropout)  # -> [chg, kca, eps, rsol, aff]

    # ---------------------------------------------------------------- Parameter Group Accessors
    def shared_invariant_parameters(self) -> list[nn.Parameter]:
        mods: list[nn.Module | nn.Parameter] = [
            self.log_rp_base,
            self.net_pore,
            self.log_def_base,
            self.net_defect,
            self.log_gk_base,
            self.net_sherwood,
            self.net_sorption,
            self.base_pk_cooh_shift,
            self.base_alpha_im_shift,
        ]
        return self._collect_params(mods)

    def zone_expert_parameters(self, zone_key: str) -> list[nn.Parameter]:
        mapping: dict[str, list[nn.Module | nn.Parameter]] = {
            "Z1_RO": [self.z1_lser_delta, self.z1_log_km_base, self.z1_log_dm_base, self.z1_net_sd],
            "Z2_NF": [self.z2_rsol_base, self.z2_aff_base, self.z2_mat_frac_logit, self.z2_mat_B_base, self.z2_net_nf],
            "Z3_CO": [self.z3_chg_base, self.z3_eps_base, self.z3_rsol_base, self.z3_aff_base, self.z3_net_chg, self.z3_net_sol],
            "Z4_CI": [self.z4_chg_base, self.z4_beta_base, self.z4_eps_base, self.z4_rsol_base, self.z4_aff_base, self.z4_net_chg, self.z4_net_sol],
            "Z5_ZW": [self.z5_eps_base, self.z5_rsol_base, self.z5_aff_base, self.z5_net_zw],
            "Z6_PFAS": [self.z6_chg_base, self.z6_kca_base, self.z6_eps_base, self.z6_rsol_base, self.z6_aff_base, self.z6_net_pfas],
        }
        return self._collect_params(mapping[zone_key])

    @staticmethod
    def _collect_params(items: Iterable[nn.Module | nn.Parameter]) -> list[nn.Parameter]:
        out: list[nn.Parameter] = []
        for it in items:
            if isinstance(it, nn.Parameter):
                out.append(it)
            else:
                out.extend(list(it.parameters()))
        return out

    def prior_regularization(self, params: Iterable[nn.Parameter] | None = None) -> Tensor:
        """L2 anchor pulling ML closure weights gently toward pure literature priors."""
        plist = list(self.parameters()) if params is None else list(params)
        reg = torch.tensor(0.0, device=self.log_rp_base.device)
        for p in plist:
            if p is self.z2_mat_frac_logit:
                reg = reg + ((p - 1.5) ** 2).sum()
            elif p is self.log_def_base:
                reg = reg + 3.0 * (p ** 2).sum()
            else:
                reg = reg + (p ** 2).sum()
        return reg

    def forward(self, state: dict[str, Tensor]) -> ClosureOutputs:
        rp_reg = state["rp_registry_m"]
        dtype = rp_reg.dtype
        device = rp_reg.device

        # Standardized dimensionless physical inputs
        log_rp = torch.log(torch.clamp(rp_reg * 1.0e9, min=0.1, max=5.0))
        log_mwco = torch.log(torch.clamp(state["mwco_da"], min=50.0, max=2000.0) / 200.0)
        log_A = torch.log(torch.clamp(state["a_pwp_25_m_pa_s"] / 1.5e-11, min=0.05, max=20.0))
        ca = (torch.clamp(state["contact_angle_deg"], 10.0, 120.0) - 55.0) / 25.0
        rough = torch.log1p(torch.clamp(state["roughness_nm"], min=0.0, max=300.0)) / 4.0
        p_bar = torch.clamp(state["pressure_pa"] / 1.0e5, min=0.5, max=80.0) / 10.0
        log_P = torch.log(torch.clamp(state["pressure_pa"] / 1.0e6, min=0.05, max=10.0))
        log_D = torch.log(torch.clamp(state["D_T"] / 6.0e-10, min=0.1, max=10.0))

        zeta = torch.clamp(state["zeta_mV"], -100.0, 50.0) / 30.0
        dm_chg = torch.clamp(state["delta_m_charge_mol_m3"], -200.0, 100.0) / 50.0
        ph_iep = torch.clamp(state["ph"] - state["iep_prior"], -5.0, 8.0) / 3.0
        log_I = torch.log(torch.clamp(state["ionic_strength_mol_m3"], min=0.05, max=1000.0) / 10.0)

        tpsa_norm = torch.clamp(state["tpsa_a2"], 0.0, 300.0) / 100.0
        logd = torch.clamp(state["log_d_ph"], -6.0, 8.0) / 3.0
        logkow = torch.clamp(state["log_kow"], -6.0, 8.0) / 3.0
        v_b = torch.clamp(state["molar_volume_cm3_mol"], min=18.0, max=1200.0)
        vb_23 = (torch.pow(v_b, 2.0 / 3.0) - 35.0) / 25.0
        log_mw = torch.log(torch.clamp(state["mw_g_mol"], 30.0, 1500.0) / 200.0)
        abs_z = torch.abs(state["z_bar"])
        asph = torch.clamp(state["asphericity"], 1.0, 5.0) - 1.5
        r_ratio = torch.clamp(state["r_eff"] / torch.clamp(state["r_s"], min=1e-10), 0.3, 1.5) - 1.0
        n_cf2_norm = torch.clamp(state["pfas_n_cf2"], 0.0, 16.0) / 8.0
        ca_div_norm = torch.log1p(torch.clamp(state["divalent_cation_mol_m3"], 0.0, 50.0)) / 3.0

        # Abraham-Dropout during training: prevents has_abraham=0 OOD shift!
        has_ab = state["has_abraham"]
        ab_vec = torch.stack(
            [state["abraham_E"], state["abraham_S"], state["abraham_A"], state["abraham_B"], state["abraham_V"]],
            dim=-1,
        )
        ab_clamped = torch.clamp(ab_vec, -3.0, 6.0)
        if self.training and self.abraham_dropout_p > 0.0:
            keep = (torch.rand(has_ab.shape, device=device, dtype=dtype) >= self.abraham_dropout_p).to(dtype)
            has_ab = has_ab * keep
        ab_eff = ab_clamped * has_ab.unsqueeze(-1)

        mem_cls_oh = F.one_hot(torch.clamp(state["mem_class_id"], 0, 2), num_classes=3).to(dtype)
        mem_mat_oh = F.one_hot(torch.clamp(state["mem_material_id"], 0, 5), num_classes=6).to(dtype)
        cell_oh = F.one_hot(torch.clamp(state["cell_type_id"], 0, 3), num_classes=4).to(dtype)
        pfas_head_oh = F.one_hot(torch.clamp(state["pfas_head_id"], 0, 5), num_classes=6).to(dtype)

        # ================================================================= Shared Membrane Invariants
        # #1A: Strictly membrane + pressure ONLY (solute-invariant! Wide enough for high-A loose NF/UF coupons)
        x_pore = torch.cat(
            [torch.stack([log_rp, log_mwco, log_A, ca, rough, p_bar], dim=-1), mem_cls_oh, mem_mat_oh], dim=-1
        )
        raw_pore = self.net_pore(x_pore)
        d_log_rp = 0.72 * torch.tanh(self.log_rp_base + raw_pore[:, 0])
        d_log_sig = 0.45 * torch.tanh(raw_pore[:, 1])
        r_p_eff = torch.clamp(rp_reg * torch.exp(d_log_rp), min=1.2e-10, max=2.5e-9)
        sigma_star = torch.clamp(1.05 + (state["sigma_star_prior"] - 1.05) * torch.exp(d_log_sig), min=1.05, max=1.85)
        comp_mod = torch.full_like(rp_reg, 2.0e7)

        # #5C: Strictly membrane ONLY (solute-invariant!) — realistic intact polyamide defect bounds
        x_def = torch.cat([torch.stack([log_rp, log_A, rough, ca], dim=-1), mem_cls_oh, mem_mat_oh], dim=-1)
        d_log_def = 0.90 * torch.tanh(self.log_def_base + self.net_defect(x_def).squeeze(-1))
        is_ro = (state["mem_class_id"] == MEM_RO).to(dtype)
        is_loose = (state["mem_class_id"] == 2).to(dtype)
        p_def_base = torch.where(
            is_ro > 0.5,
            torch.full_like(rp_reg, 0.004),
            torch.where(is_loose > 0.5, torch.full_like(rp_reg, 0.022), torch.full_like(rp_reg, 0.011)),
        )
        p_defect = torch.clamp(p_def_base * torch.exp(d_log_def), min=4e-4, max=0.045)

        # #4: Sherwood hydrodynamics multiplier
        x_sh = torch.cat([torch.stack([log_P, log_A, log_D], dim=-1), cell_oh, mem_cls_oh], dim=-1)
        d_log_gk = 1.00 * torch.tanh(self.log_gk_base + self.net_sherwood(x_sh).squeeze(-1))
        gamma_k = torch.exp(d_log_gk)

        # #6: Hydrophobic Langmuir Sorption
        x_sorp = torch.cat([torch.stack([logd, logkow, ca], dim=-1), mem_mat_oh], dim=-1)
        raw_sorp = self.net_sorption(x_sorp)
        log10_kl = torch.clamp(0.65 * state["log_d_ph"] - 1.5 + 1.5 * torch.tanh(raw_sorp[:, 0]), min=-3.5, max=4.5)
        k_l = torch.pow(10.0, log10_kl)
        q_max = 0.02 * torch.exp(1.5 * torch.tanh(raw_sorp[:, 1]))

        alpha_im = 0.50 * torch.exp(0.70 * torch.tanh(self.base_alpha_im_shift)) * torch.ones_like(rp_reg)

        # ================================================================= Zone Expert Z1_RO (Dense RO SD)
        lser_prior = _lser_base_log10_km(
            ab_eff[:, 0], ab_eff[:, 1], ab_eff[:, 2], ab_eff[:, 3], ab_eff[:, 4],
            has_ab, state["log_d_ph"], state["contact_angle_deg"],
        )
        lser_lin = (ab_eff * (0.8 * torch.tanh(self.z1_lser_delta))).sum(dim=-1)
        x_z1 = torch.cat(
            [ab_eff / 2.0, torch.stack([has_ab, logd, tpsa_norm, ca, vb_23, log_mw, asph], dim=-1), mem_mat_oh], dim=-1
        )
        raw_z1 = self.z1_net_sd(x_z1)
        d_log10_km = 2.2 * torch.tanh(0.5 * (self.z1_log_km_base + lser_lin + raw_z1[:, 0]))
        log10_km = torch.clamp(lser_prior + d_log10_km, min=-4.0, max=4.5)
        d_log_dm = 2.6 * torch.tanh(0.5 * (self.z1_log_dm_base + raw_z1[:, 1]))
        d_m_prior = 1.0e-3 * torch.exp(-0.045 * torch.pow(v_b, 2.0 / 3.0))
        d_m_ratio = torch.clamp(d_m_prior * torch.exp(d_log_dm), min=1e-7, max=0.25)

        # ================================================================= Zone Expert Z2_NF (Dual-Pathway NF Neutral)
        x_z2 = torch.cat(
            [
                ab_eff / 2.0,
                torch.stack([has_ab, logd, log_mw, vb_23, tpsa_norm, asph, r_ratio, ca, log_rp, log_A], dim=-1),
                mem_cls_oh,
                mem_mat_oh,
            ],
            dim=-1,
        )
        raw_z2 = self.z2_net_nf(x_z2)
        d_rsol_z2 = 0.65 * torch.tanh(self.z2_rsol_base + raw_z2[:, 0])
        r_sol_z2 = torch.exp(d_rsol_z2)
        d_aff_z2 = 1.80 * torch.tanh(0.5 * (self.z2_aff_base + raw_z2[:, 1]))
        phi_aff_z2 = torch.clamp(torch.exp(torch.clamp(0.25 * lser_prior, -0.8, 0.8)) * torch.exp(d_aff_z2), 0.08, 12.0)

        if self.enable_dual_pathway_nf:
            # Physically uncapped parallel polyamide matrix SD leakage (f_mat up to 0.98; B_NF controls passage!)
            f_mat = 0.98 * torch.sigmoid(self.z2_mat_frac_logit + 2.5 * torch.tanh(raw_z2[:, 2]))
            # NF matrix permeability B_NF = (D_T * d_m_nf * K_m_nf) / delta_m
            log10_b_nf_prior = (
                torch.log10(torch.clamp(state["D_T"], min=1e-12))
                - 3.0
                - 0.022 * torch.pow(v_b, 2.0 / 3.0)
                + 0.45 * torch.clamp(state["log_d_ph"], -4.0, 5.0)
                - torch.log10(torch.clamp(state["delta_m_prior_m"], min=1e-8))
            )
            d_log10_b_nf = 3.2 * torch.tanh(0.5 * (self.z2_mat_B_base + raw_z2[:, 3]))
            nf_matrix_B = torch.pow(10.0, torch.clamp(log10_b_nf_prior + d_log10_b_nf, min=-9.5, max=-2.0))
        else:
            f_mat = torch.zeros_like(rp_reg)
            nf_matrix_B = torch.full_like(rp_reg, 1e-12)

        # Shared feature tensors for charged & zwitterion zone experts (including ion partial-dehydration physics!)
        # Born hydration intensity ~ z_rms^2 / (r_s / 0.3 nm): distinguishes weakly hydrated NO3-/Na+/Li+ from SO4^2-/Mg^2+
        hyd_energy_norm = torch.clamp((state["z_rms"] ** 2) / torch.clamp(state["r_s"] / 3.0e-10, min=0.5), 0.0, 8.0) / 3.0
        bare_ratio = torch.clamp(state["r_min_proj_m"] / torch.clamp(state["r_s"], min=1e-10), 0.2, 1.0)
        bare_ratio = torch.where(state["has_min_proj"] > 0.5, bare_ratio, torch.ones_like(bare_ratio))
        is_inorg = ((state["molar_volume_cm3_mol"] < 55.0) & (state["tpsa_a2"] <= 1.0)).to(dtype)
        doc_norm = torch.log1p(torch.clamp(state["doc_mg_l"], 0.0, 50.0)) / 3.0

        x_chg = torch.cat([torch.stack([zeta, dm_chg, ph_iep, log_I, ca], dim=-1), mem_cls_oh, mem_mat_oh], dim=-1)
        x_sol_elec = torch.cat(
            [
                torch.stack(
                    [log_rp, ca, tpsa_norm, logd, log_mw, abs_z, asph, r_ratio, hyd_energy_norm, bare_ratio, is_inorg],
                    dim=-1,
                ),
                mem_mat_oh,
            ],
            dim=-1,
        )

        # ================================================================= Zone Expert Z3_CO (Co-ion Exclusion)
        raw_z3_c = self.z3_net_chg(x_chg)
        raw_z3_s = self.z3_net_sol(x_sol_elec)
        # Allow weak-charge attenuation down to ~0.06x in high-I / loose-NF pores (exp(-2.8) = 0.06)
        chg_co = torch.exp(2.60 * torch.tanh(0.6 * (self.z3_chg_base + raw_z3_c[:, 0])))
        pk_cooh = 4.2 + 1.2 * torch.tanh(self.base_pk_cooh_shift + raw_z3_c[:, 1])
        # Allow confined water permittivity up to bulk water 78.0 in loose/wide pores (so Born -> 1 physically!)
        eps_co = torch.clamp(31.0 * torch.exp(0.95 * torch.tanh(self.z3_eps_base + raw_z3_s[:, 0])), 6.0, 78.0)
        r_sol_co = torch.clamp(torch.exp(0.85 * torch.tanh(self.z3_rsol_base + raw_z3_s[:, 1])), 0.42, 1.65)
        phi_aff_co = torch.clamp(torch.exp(1.80 * torch.tanh(0.5 * (self.z3_aff_base + raw_z3_s[:, 2]))), 0.08, 12.0)

        # ================================================================= Zone Expert Z4_CI (Counter-ion Coupling)
        raw_z4_c = self.z4_net_chg(x_chg)
        raw_z4_s = self.z4_net_sol(x_sol_elec)
        chg_ci = torch.exp(2.20 * torch.tanh(0.6 * (self.z4_chg_base + raw_z4_c[:, 0])))
        counter_ion_beta = torch.clamp(0.60 * torch.exp(0.85 * torch.tanh(self.z4_beta_base + raw_z4_c[:, 1])), 0.05, 1.40)
        eps_ci = torch.clamp(31.0 * torch.exp(0.95 * torch.tanh(self.z4_eps_base + raw_z4_s[:, 0])), 6.0, 78.0)
        r_sol_ci = torch.clamp(torch.exp(0.85 * torch.tanh(self.z4_rsol_base + raw_z4_s[:, 1])), 0.42, 1.65)
        phi_aff_ci = torch.clamp(torch.exp(1.80 * torch.tanh(0.5 * (self.z4_aff_base + raw_z4_s[:, 2]))), 0.08, 12.0)

        # ================================================================= Zone Expert Z5_ZW (Zwitterions)
        raw_z5 = self.z5_net_zw(x_sol_elec)
        eps_zw = torch.clamp(31.0 * torch.exp(0.95 * torch.tanh(self.z5_eps_base + raw_z5[:, 0])), 6.0, 78.0)
        r_sol_zw = torch.exp(0.60 * torch.tanh(self.z5_rsol_base + raw_z5[:, 1]))
        phi_aff_zw = torch.clamp(torch.exp(1.60 * torch.tanh(0.5 * (self.z5_aff_base + raw_z5[:, 2]))), 0.08, 10.0)

        # ================================================================= Zone Expert Z6_PFAS (PFAS Amphiphiles)
        x_z6 = torch.cat(
            [
                torch.stack(
                    [log_rp, log_A, ca, tpsa_norm, logd, log_mw, abs_z, n_cf2_norm, ca_div_norm, doc_norm, ph_iep, log_I],
                    dim=-1,
                ),
                pfas_head_oh,
                mem_mat_oh,
            ],
            dim=-1,
        )
        raw_z6 = self.z6_net_pfas(x_z6)
        # Allow strong charge attenuation on loose/neutral membranes (SB90, HYDRACORE50, PDADMAC) at trace I=0.05 mM
        chg_pfas = torch.exp(3.00 * torch.tanh(0.6 * (self.z6_chg_base + raw_z6[:, 0])))
        pfas_k_ca = torch.clamp(0.25 * torch.exp(1.60 * torch.tanh(self.z6_kca_base + raw_z6[:, 1])), 0.02, 4.0)
        eps_pfas = torch.clamp(31.0 * torch.exp(0.95 * torch.tanh(self.z6_eps_base + raw_z6[:, 2])), 6.0, 78.0)
        r_sol_pfas = torch.clamp(torch.exp(0.75 * torch.tanh(self.z6_rsol_base + raw_z6[:, 3])), 0.45, 1.65)
        phi_aff_pfas = torch.clamp(torch.exp(1.80 * torch.tanh(0.5 * (self.z6_aff_base + raw_z6[:, 4]))), 0.08, 12.0)

        return ClosureOutputs(
            r_p_eff_m=r_p_eff,
            sigma_star=sigma_star,
            compaction_modulus_pa=comp_mod,
            r_solute_scale=r_sol_z2,
            charge_scale=chg_co,
            pk_cooh=pk_cooh,
            k_ca_m3_mol=torch.full_like(rp_reg, 0.25),
            eps_star=eps_co,
            alpha_im=alpha_im,
            gamma_k=gamma_k,
            log10_K_m=log10_km,
            phi_pore_affinity=phi_aff_z2,
            D_m_ratio=d_m_ratio,
            p_defect=p_defect,
            q_max_mol_kg=q_max,
            K_L_m3_mol=k_l,
            ml_deltas={
                "d_log_rp": d_log_rp,
                "d_log_sigma_star": d_log_sig,
                "d_log_rsol_z2": d_rsol_z2,
                "f_mat_nf": f_mat,
                "counter_ion_beta": counter_ion_beta,
                "d_log10_Km_z1": d_log10_km,
                "d_log_Dm_z1": d_log_dm,
                "d_log_p_defect": d_log_def,
                "d_log_gamma_k": d_log_gk,
            },
            nf_matrix_leak_frac=f_mat,
            nf_matrix_B_m_s=nf_matrix_B,
            counter_ion_beta=counter_ion_beta,
            zone_eps_star={"Z3_CO": eps_co, "Z4_CI": eps_ci, "Z5_ZW": eps_zw, "Z6_PFAS": eps_pfas},
            zone_r_solute_scale={
                "Z2_NF": r_sol_z2,
                "Z3_CO": r_sol_co,
                "Z4_CI": r_sol_ci,
                "Z5_ZW": r_sol_zw,
                "Z6_PFAS": r_sol_pfas,
            },
            zone_phi_aff={
                "Z2_NF": phi_aff_z2,
                "Z3_CO": phi_aff_co,
                "Z4_CI": phi_aff_ci,
                "Z5_ZW": phi_aff_zw,
                "Z6_PFAS": phi_aff_pfas,
            },
            zone_charge_scale={"Z3_CO": chg_co, "Z4_CI": chg_ci, "Z6_PFAS": chg_pfas},
            pfas_k_ca_m3_mol=pfas_k_ca,
        )

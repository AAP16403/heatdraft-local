"""Standard NF/RO transport relations (pure functions, SI units unless noted).

Proposed location: src/transport_equations.py. Every function is side-effect
free so it can be unit-tested against textbook values and reused by the gated
engine, the router experts and the legacy engine.
"""
from __future__ import annotations

import math

K_B = 1.380649e-23
N_A = 6.02214076e23
E_CHARGE = 1.602176634e-19
EPS_0 = 8.8541878128e-12
R_GAS = 8.314462618
FARADAY = 96485.33212
LMH_TO_M_S = 1e-3 / 3600.0          # 1 L m-2 h-1 = 2.778e-7 m/s


# ------------------------------------------------------------- properties
def water_viscosity_pa_s(T_kelvin: float) -> float:
    """Vogel-type correlation, ~1% accurate 0-100 C (0.00089 Pa s at 25 C)."""
    return 2.414e-5 * 10.0 ** (247.8 / (T_kelvin - 140.0))


def stokes_einstein(radius_m: float, T_kelvin: float = 298.15,
                    mu: float | None = None) -> float:
    mu = water_viscosity_pa_s(T_kelvin) if mu is None else mu
    return K_B * T_kelvin / (6.0 * math.pi * mu * radius_m)


def hayduk_laudie_cm2_s(molar_volume_cm3_mol: float, mu_cP: float = 0.89) -> float:
    """Hayduk-Laudie diffusivity in water (cm2/s); V_b = molar volume at bp."""
    return 13.26e-5 / (mu_cP ** 1.14 * molar_volume_cm3_mol ** 0.589)


def debye_length_nm(ionic_strength_mM: float, T_kelvin: float = 298.15) -> float:
    """kappa^-1 for a symmetric background, water eps_r = 78.4."""
    I = max(ionic_strength_mM, 1e-9)                    # mM == mol/m3
    eps = 78.4 * EPS_0
    return math.sqrt(eps * K_B * T_kelvin / (2.0 * N_A * E_CHARGE ** 2 * I)) * 1e9


# ------------------------------------------------------------- steric
def ferry_partition(lam: float) -> float:
    return (1.0 - lam) ** 2 if lam < 1.0 else 0.0


def dechadilok_deen(lam: float) -> tuple[float, float, float]:
    """Hindrance for a sphere in a cylindrical pore (Dechadilok & Deen 2006),
    valid 0 <= lambda <= 0.95. Returns (Phi, K_d, K_c) where
    H = Phi*K_d is the polynomial below (H -> 0 as lambda -> 1) and
    K_c is the rational expression (K_c -> 1 as lambda -> 1)."""
    phi = ferry_partition(lam)
    if lam <= 0.0:
        return 1.0, 1.0, 1.0
    if lam >= 1.0:
        return 0.0, 0.0, 1.0
    H = (1.0 + 9.0 / 8.0 * lam * math.log(lam) - 1.56034 * lam + 0.528155 * lam ** 2
         + 1.91521 * lam ** 3 - 2.81903 * lam ** 4 + 0.270788 * lam ** 5
         + 1.10115 * lam ** 6 - 0.435933 * lam ** 7)
    K_c = ((1.0 + 3.867 * lam - 1.907 * lam ** 2 - 0.834 * lam ** 3)
           / (1.0 + 1.867 * lam - 0.741 * lam ** 2))
    K_d = max(H, 0.0) / phi
    return phi, K_d, K_c


# ------------------------------------------------------------- electrostatics
def donnan_partition(z: float, X_d: float, c_salt_mol_m3: float) -> float:
    """Ideal Donnan partition of a trace ion (valence z) in a 1:1 background.
    Co-ions (same sign as X_d) are excluded, counter-ions enriched."""
    if abs(z) < 1e-12 or abs(X_d) < 1e-12:
        return 1.0
    rho = abs(X_d) / (2.0 * max(c_salt_mol_m3, 1e-12))
    gamma = math.sqrt(rho * rho + 1.0) - rho            # < 1
    return gamma ** abs(z) if z * X_d > 0 else gamma ** (-abs(z))


def grahame_charge_density(zeta_mV: float, ionic_strength_mM: float,
                           T_kelvin: float = 298.15) -> float:
    """Surface charge density (C/m2) from zeta potential (Grahame, 1:1)."""
    eps = 78.4 * EPS_0
    c = max(ionic_strength_mM, 1e-9) * N_A              # ions per m3
    return (math.sqrt(8.0 * eps * K_B * T_kelvin * c)
            * math.sinh(E_CHARGE * zeta_mV * 1e-3 / (2.0 * K_B * T_kelvin)))


def volume_charge_from_surface(sigma_C_m2: float, pore_radius_m: float) -> float:
    """X_d (mol/m3) for a cylindrical pore: X = 2 sigma / (F r_p)."""
    return 2.0 * sigma_C_m2 / (FARADAY * pore_radius_m)


def born_partition(z_rms_sq: float, radius_m: float, eps_pore: float,
                   eps_bulk: float = 78.4, T_kelvin: float = 298.15) -> float:
    dW = (z_rms_sq * E_CHARGE ** 2 / (8.0 * math.pi * EPS_0 * radius_m)
          * (1.0 / eps_pore - 1.0 / eps_bulk))
    return math.exp(-min(dW / (K_B * T_kelvin), 50.0))


# ------------------------------------------------------------- speciation
def site_speciation(sites: list[tuple[float, str]], pH: float) -> dict:
    """Independent-site speciation. sites = [(pKa, "acid"|"base"), ...].
    An acid site carries -1 when deprotonated, a base site +1 when protonated.
    Returns the net mean charge (Donnan), the expected sum of squared site
    charges (Born/hydration - this is what a net charge hides for
    zwitterions) and the zwitterion fraction (>=1 + and >=1 - site charged)."""
    acid_f, base_f = [], []
    for pka, kind in sites:
        if kind == "acid":
            acid_f.append(1.0 / (1.0 + 10.0 ** (pka - pH)))
        elif kind == "base":
            base_f.append(1.0 / (1.0 + 10.0 ** (pH - pka)))
        else:
            raise ValueError(f"unknown site type {kind!r}")
    z_mean = sum(base_f) - sum(acid_f)
    z_site_sq = sum(base_f) + sum(acid_f)      # E[sum z_i^2] with z_i in {0, +-1}
    p_no_neg = math.prod(1.0 - f for f in acid_f) if acid_f else 1.0
    p_no_pos = math.prod(1.0 - f for f in base_f) if base_f else 1.0
    f_zw = (1.0 - p_no_neg) * (1.0 - p_no_pos) if acid_f and base_f else 0.0
    return {"z_mean": z_mean, "z_site_sq": z_site_sq, "f_zwitterion": f_zw}


# ------------------------------------------------------------- transport
def film_mass_transfer(Sh: float, D_m2_s: float, d_h_m: float) -> float:
    return Sh * D_m2_s / d_h_m


def sherwood_crossflow(Re: float, Sc: float, d_h: float, L: float) -> float:
    if Re < 2100:
        return 1.85 * (Re * Sc * d_h / L) ** (1.0 / 3.0)
    return 0.023 * Re ** 0.8 * Sc ** 0.33


def skk_rejection(sigma: float, J_w: float, P_s: float) -> float:
    """Spiegler-Kedem-Katchalsky intrinsic rejection (correct exponent)."""
    if P_s <= 0.0:
        return sigma
    F = math.exp(-min((1.0 - sigma) * J_w / P_s, 700.0))
    return sigma * (1.0 - F) / (1.0 - sigma * F)


def observed_rejection(R_int: float, J_w: float, k: float) -> float:
    """Film-theory correction: R_obs = R/(R + (1-R) exp(+J/k))."""
    cp = math.exp(min(J_w / max(k, 1e-30), 50.0))
    return R_int / (R_int + (1.0 - R_int) * cp) if R_int > 0 else 0.0


def dx_over_eps_from_lp(pore_radius_m: float, Lp_m_s_Pa: float,
                        mu: float = 8.9e-4) -> float:
    """Hagen-Poiseuille: Lp = r_p^2 / (8 mu (dx/eps))."""
    return pore_radius_m ** 2 / (8.0 * mu * Lp_m_s_Pa)


def dspm_neutral_rejection(lam: float, J_w: float, D_inf: float,
                           dx_over_eps: float) -> float:
    """Trace neutral solute, hindered convection-diffusion (steric DSPM)."""
    phi, K_d, K_c = dechadilok_deen(lam)
    if phi <= 0.0:
        return 1.0
    sigma = 1.0 - phi * K_c
    P_s = phi * K_d * D_inf / dx_over_eps
    return skk_rejection(sigma, J_w, P_s)


def lser_log_partition(E, S, A, B, V, coef):
    """log K = c + eE + sS + aA + bB + vV (coefficients fitted per route)."""
    c, e, s, a, b, v = coef
    return c + e * E + s * S + a * A + b * B + v * V

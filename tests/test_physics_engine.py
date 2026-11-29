"""Milestone 2 tests: analytical limits, parity with next_phase SI equations, monotonicity, and autograd."""

import math
import sys
from pathlib import Path

import pytest
import torch

from heatdraft.closures.empirical import LiteratureClosures
from heatdraft.data.loaders import load_nature_dataset
from heatdraft.engine import SequentialMembraneEngine, dataframe_to_batch
from heatdraft.physics.fluid_solute import water_permeability_at_T, water_viscosity
from heatdraft.physics.hydrodynamics import coupled_water_flux
from heatdraft.physics.membrane_state import (
    amphoteric_site_charge,
    bowen_pore_dielectric,
)
from heatdraft.physics.speciation import debye_length_m, multiprotic_speciation
from heatdraft.physics.transport import (
    born_dielectric_partition,
    dechadilok_deen,
    donnan_partition,
    ferry_partition,
    film_theory_observed_rejection,
    hindered_enp_intrinsic_passage,
    spiegler_kedem_intrinsic_passage,
)

ROOT = Path(__file__).resolve().parents[1]


def test_corrected_spiegler_kedem_fixes_ed1():
    """Audit ED-1: at sigma=0.95 and J_w/P_s=1.0, exact SKK gives R = 0.481, NOT legacy 0.92."""
    sigma = torch.tensor([0.95])
    j_w = torch.tensor([1.0e-5])
    p_s = torch.tensor([1.0e-5])
    p_int = spiegler_kedem_intrinsic_passage(sigma, j_w, p_s)
    r_int = float(1.0 - p_int.item())
    # Analytical: F = exp(-0.05) = 0.9512294, R = 0.95*(1-F)/(1-0.95*F) = 0.4812
    expected = 0.95 * (1.0 - math.exp(-0.05)) / (1.0 - 0.95 * math.exp(-0.05))
    assert abs(r_int - expected) < 1e-5
    assert 0.47 < r_int < 0.49


def test_film_theory_cp_fixes_ed2():
    """Audit ED-2: higher J_w / k_mt strictly lowers R_obs < R_int; J_w=0 gives R_obs == R_int."""
    r_int = torch.tensor([0.90, 0.90, 0.0, 1.0])
    j_w = torch.tensor([0.0, 2.0e-5, 2.0e-5, 2.0e-5])
    k_mt = torch.tensor([2.0e-5, 2.0e-5, 2.0e-5, 2.0e-5])
    r_obs = film_theory_observed_rejection(r_int, j_w, k_mt)
    assert abs(float(r_obs[0]) - 0.90) < 1e-6
    # Analytical at J/k=1, R_int=0.9: 0.9*e^-1 / (1 - 0.9*(1 - e^-1)) = 0.7680
    expected = 0.9 * math.exp(-1.0) / (1.0 - 0.9 * (1.0 - math.exp(-1.0)))
    assert abs(float(r_obs[1]) - expected) < 1e-5
    assert float(r_obs[1]) < 0.90
    assert float(r_obs[2]) == 0.0
    assert abs(float(r_obs[3]) - 1.0) < 1e-6


def test_donnan_coion_and_counterion_symmetry():
    """N12: Negative membrane repels anions (Phi_D < 1), enriches cations (Phi_D > 1), screens at high I."""
    xd = torch.tensor([-50.0, -50.0, -50.0, -50.0])
    z = torch.tensor([-1.0, +1.0, -1.0, 0.0])
    I = torch.tensor([10.0, 10.0, 500.0, 10.0])
    phi = donnan_partition(z, xd, I)
    # Exact co-ion formula: (sqrt(50^2 + 4*10^2) - 50) / 20
    exact_co = (math.sqrt(2500.0 + 400.0) - 50.0) / 20.0
    assert abs(float(phi[0]) - exact_co) < 1e-5
    # Counter-ion is exact reciprocal of co-ion
    assert abs(float(phi[0] * phi[1]) - 1.0) < 1e-5
    assert float(phi[1]) > 1.0
    # Higher ionic strength screens Donnan closer to 1
    assert float(phi[2]) > float(phi[0])
    # Neutral solute has Phi_D == 1
    assert abs(float(phi[3]) - 1.0) < 1e-6


def test_amphoteric_charge_inverts_across_iep():
    """N11: Membrane charge crosses zero at pH == IEP (positive below, negative above)."""
    ph = torch.tensor([2.5, 4.0, 7.0])
    iep = torch.tensor([4.0, 4.0, 4.0])
    x_mag = torch.tensor([40.0, 40.0, 40.0])
    xd = amphoteric_site_charge(ph, iep, x_mag)
    assert float(xd[0]) > 0.0
    assert abs(float(xd[1])) < 1e-4
    assert float(xd[2]) < -30.0


def test_zwitterion_preserves_born_exclusion():
    """N18-N19: Amino acid (pKa1=2.2, pKa2=9.1) at pH 6 has z_bar ~ 0 but z_rms ~ 1 -> active Born."""
    ph = torch.tensor([6.0])
    spec = multiprotic_speciation(
        ph,
        pka1=torch.tensor([2.2]),
        has_pka1=torch.tensor([1.0]),
        pka2=torch.tensor([9.1]),
        has_pka2=torch.tensor([1.0]),
        reported_charge=torch.tensor([0.0]),
        ionic_strength_mol_m3=torch.tensor([10.0]),
    )
    assert abs(float(spec["z_bar"])) < 0.02
    assert float(spec["f_zw"]) > 0.98
    assert float(spec["z_rms"]) > 0.95
    eps_p = bowen_pore_dielectric(torch.tensor([0.40e-9]))
    phi_b = born_dielectric_partition(spec["z_rms"], torch.tensor([0.32e-9]), eps_p, torch.tensor([298.15]))
    assert float(phi_b) < 0.85


def test_parity_with_next_phase_reference_equations():
    """Cross-verify PyTorch equations against pure-Python next_phase/equations/ SI formulas."""
    np_root = ROOT / "heatdraft-next-phase"
    if not np_root.exists():
        pytest.skip("heatdraft-next-phase reference directory not present")
    sys.path.insert(0, str(np_root))
    from next_phase.equations import born_speciation, electrostatics, steric, transport

    for lam_val in (0.1, 0.35, 0.65, 0.85):
        lt = torch.tensor([lam_val], dtype=torch.float64)
        h, kd, kc, sig = dechadilok_deen(lt)
        assert abs(float(ferry_partition(lt)) - steric.ferry_partition(lam_val)) < 1e-6
        assert abs(float(h) - steric.dechadilok_deen_H(lam_val)) < 1e-6
        assert abs(float(kd) - steric.dechadilok_deen_Kd(lam_val)) < 1e-6
        assert abs(float(kc) - steric.dechadilok_deen_Kc(lam_val)) < 1e-6
        assert abs(float(sig) - steric.dechadilok_deen_sigma(lam_val)) < 1e-6

    # N13 closed-form trace ENP rejection parity
    kc_v, kd_v, phi_v, jw_v, dx_v, d_v = 1.15, 0.42, 0.35, 1.5e-5, 2.0e-6, 7.0e-10
    r_ref = electrostatics.closed_form_trace_rejection(kc_v, kd_v, phi_v, jw_v, d_v, dx_v)
    p_pt = hindered_enp_intrinsic_passage(
        torch.tensor([kc_v], dtype=torch.float64),
        torch.tensor([kd_v], dtype=torch.float64),
        torch.tensor([phi_v], dtype=torch.float64),
        torch.tensor([jw_v], dtype=torch.float64),
        torch.tensor([dx_v], dtype=torch.float64),
        torch.tensor([d_v], dtype=torch.float64),
    )
    assert abs((1.0 - float(p_pt)) - r_ref) < 1e-6

    # Bowen permittivity parity
    rp_v = 0.45e-9
    eps_ref = born_speciation.bowen_permittivity(0.28e-9 / rp_v, 31.0, 78.36)
    eps_pt = float(bowen_pore_dielectric(torch.tensor([rp_v], dtype=torch.float64), eps_star=31.0, eps_b=78.36))
    assert abs(eps_pt - eps_ref) < 1e-6

    # Film-theory observed rejection parity
    robs_ref = transport.observed_rejection(0.88, 1.5e-5, 3.0e-5)
    robs_pt = float(film_theory_observed_rejection(torch.tensor([0.88]), torch.tensor([1.5e-5]), torch.tensor([3.0e-5])))
    assert abs(robs_pt - robs_ref) < 1e-6


def test_matlab_enp_weakly_charged_agreement():
    """Verify PyTorch hindered ENP matches MATLAB 1D bvp4c ENP solver in weakly charged near-symmetric cases."""
    import pandas as pd

    csv_path = ROOT / "heatdraft-next-phase" / "simulation" / "matlab" / "sim_outputs" / "enp_dataset.csv"
    if not csv_path.exists():
        pytest.skip("MATLAB ENP dataset not present")
    df = pd.read_csv(csv_path)
    ok = df[df["flag"] == "ok"].copy()
    # Select near-neutral, near-symmetric ion draws where trace closed-form N13 applies closely
    mask = (
        (ok["Xd"].abs() / ok["cb"] < 0.15)
        & ((ok["lam_plus"] - ok["lam_minus"]).abs() < 0.08)
        & ((ok["D_plus"] / ok["D_minus"] - 1.0).abs() < 0.25)
    )
    sub = ok[mask]
    if len(sub) == 0:
        pytest.skip("No near-symmetric weakly charged rows in MATLAB dataset")
    lam = torch.tensor(0.5 * (sub["lam_plus"].to_numpy() + sub["lam_minus"].to_numpy()), dtype=torch.float64)
    phi_s = ferry_partition(lam)
    _, kd, kc, _ = dechadilok_deen(lam)
    p_pt = hindered_enp_intrinsic_passage(
        kc,
        kd,
        phi_s,
        torch.tensor(sub["Jv"].to_numpy(), dtype=torch.float64),
        torch.tensor(sub["L"].to_numpy(), dtype=torch.float64),
        torch.tensor(0.5 * (sub["D_plus"].to_numpy() + sub["D_minus"].to_numpy()), dtype=torch.float64),
    )
    r_pt = (1.0 - p_pt).numpy()
    r_matlab = sub["R_cation"].to_numpy()
    mae = float(abs(r_pt - r_matlab).mean())
    assert mae < 0.05, f"PyTorch ENP diverged from MATLAB 1D bvp4c solver: MAE={mae:.4f}"


def test_full_engine_forward_and_autograd_on_nature_data():
    """Run the full Stage 1->8 sequential engine on Nature paper.xlsx and verify clean gradients."""
    df = load_nature_dataset(validate=True).head(64)
    batch = dataframe_to_batch(df)

    closures = LiteratureClosures(trainable_global_scalars=True)
    engine = SequentialMembraneEngine(closures=closures)
    out = engine(batch)

    assert out.rejection_frac.shape == (64,)
    assert torch.isfinite(out.rejection_frac).all()
    assert ((out.rejection_frac >= 0.0) & (out.rejection_frac <= 1.0)).all()
    assert (~out.abstain).all()
    assert torch.allclose(out.route_weights.sum(dim=-1), torch.ones(64), atol=1e-5)

    # Backpropagate loss through ALL 8 physics stages -> finite gradients on empirical scalars!
    loss = torch.mean(torch.abs(out.rejection_frac - batch["rejection_frac"]))
    loss.backward()
    grads = [p.grad for p in closures.parameters() if p.grad is not None]
    assert len(grads) > 0
    for g in grads:
        assert torch.isfinite(g).all()

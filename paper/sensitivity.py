"""How the error of the unfitted model depends on its assumed constants and approximations (no learning involved).

Each variant changes one constant or switches one term off for all 1,501 primary rows. Writes paper/sensitivity.json.
Run: python -X utf8 paper/sensitivity.py
"""
from __future__ import annotations

import inspect
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
import heatdraft.engine as E
from heatdraft.closures import coupled_tree_closures as ctc
from heatdraft.closures import empirical as em
from heatdraft.data.loaders import load_nature_dataset
from heatdraft.eval.metrics import make_cv_splits
from heatdraft.physics import fluid_solute as fs
from heatdraft.physics import hydrodynamics as hy
from heatdraft.physics import membrane_state as ms
from heatdraft.physics import transport as tr
from heatdraft.routing.router import RegimeRouter
from paper.analysis import paired

torch.set_num_threads(2)
D = load_nature_dataset(validate=True)
Y = 100.0 * D.rejection_frac.to_numpy(float)


def predict(d=D, temperature=0.5):
    b = E.dataframe_to_batch(d)
    cl = ctc.ParameterOverrideClosures(torch.zeros((len(d), ctc.N_PARAMS)))
    with torch.no_grad():
        return E.SequentialMembraneEngine(cl, RegimeRouter(temperature=temperature, learnable_sharpness=False)).eval()(b)


def patched(home, name, old, new, also=()):
    """Recompile function `name` of module `home` with one piece of source text replaced; return an undo function."""
    f = getattr(home, name)
    src = inspect.getsource(f)
    assert old in src, (name, old)
    ns = dict(vars(home))
    exec(compile(src.replace(old, new), name, "exec"), ns)
    mods = [home, E, *also]
    keep = [(q, getattr(q, name)) for q in mods if hasattr(q, name)]
    for q, _ in keep:
        setattr(q, name, ns[name])
    return lambda: [setattr(q, name, v) for q, v in keep]


def method(old, new):
    c, f = ctc.ParameterOverrideClosures, ctc.ParameterOverrideClosures.forward
    src = inspect.getsource(f)
    assert old in src, old
    ns = dict(vars(ctc))
    exec(compile(__import__("textwrap").dedent(src).replace(old, new), "forward", "exec"), ns)
    c.forward = ns["forward"]
    return lambda: setattr(c, "forward", f)


def forward(old, new):
    c, f = E.SequentialMembraneEngine, E.SequentialMembraneEngine.forward
    src = __import__("textwrap").dedent(inspect.getsource(f))
    assert old in src, old
    ns = dict(vars(E))
    exec(compile(src.replace(old, new), "forward", "exec"), ns)
    c.forward = ns["forward"]
    return lambda: setattr(c, "forward", f)


def column(**kw):
    d = D.copy()
    for k, v in kw.items():
        d[k] = v(d) if callable(v) else v
    return d


CAP = "max=300.0"
LSER = "        -0.40\n"
VARIANTS = [
    # (label, group, low-setting name, how)
    ("Pore-size spread removed (σ* = 1.05)", "Membrane", lambda: column(sigma_star_prior=1.05)),
    ("Pore radius −10%", "Membrane", lambda: column(rp_registry_m=lambda d: 0.9 * d.rp_registry_m)),
    ("Pore radius +10%", "Membrane", lambda: column(rp_registry_m=lambda d: 1.1 * d.rp_registry_m)),
    ("No narrowing under pressure", "Membrane", lambda: patched(ms, "compacted_pore_radius", "(1.0 - strain)", "1.0")),
    ("Defect passage halved", "Membrane", lambda: method("torch.full_like(rp_base, 0.004), torch.full_like(rp_base, 0.015)", "torch.full_like(rp_base, 0.002), torch.full_like(rp_base, 0.0075)")),
    ("Defect passage doubled", "Membrane", lambda: method("torch.full_like(rp_base, 0.004), torch.full_like(rp_base, 0.015)", "torch.full_like(rp_base, 0.008), torch.full_like(rp_base, 0.030)")),
    ("Charge limit 100 mol m⁻³", "Charge", lambda: patched(ms, "effective_membrane_charge", CAP, "max=100.0")),
    ("Charge limit 1,000 mol m⁻³", "Charge", lambda: patched(ms, "effective_membrane_charge", CAP, "max=1000.0")),
    ("Counter-ion factor β = 0.3", "Charge", lambda: method("0.60 * torch.exp(d_beta_ci)", "0.30 * torch.exp(d_beta_ci)")),
    ("Counter-ion factor β = 1.0", "Charge", lambda: method("0.60 * torch.exp(d_beta_ci)", "1.00 * torch.exp(d_beta_ci)")),
    ("Background salt excluded from pore (factor 0.3)", "Charge", lambda: patched(tr, "two_interface_donnan_transport_factor", "(2.0 * I_safe)", "(0.6 * I_safe)")),
    ("Wall permittivity ε* = 20", "Dielectric", lambda: method("31.0 * torch.exp(d_eps", "20.0 * torch.exp(d_eps")),
    ("Wall permittivity ε* = 45", "Dielectric", lambda: method("31.0 * torch.exp(d_eps", "45.0 * torch.exp(d_eps")),
    ("No image term", "Dielectric", lambda: method("alpha_im = torch.full_like(rp_base, 0.5)", "alpha_im = torch.full_like(rp_base, 0.0)")),
    ("Image term without salinity gate", "Dielectric", lambda: patched(tr, "image_force_partition", "if apply_low_i_gate:", "if False:")),
    ("No end-on entry", "Solute", lambda: patched(fs, "effective_entry_radius", "elong_gate * orientation_weight", "elong_gate * 0.0")),
    ("No wall affinity", "Solute", lambda: method("0.25 * lser_prior", "0.0 * lser_prior")),
    ("Wall affinity exponent doubled", "Solute", lambda: method("0.25 * lser_prior", "0.5 * lser_prior")),
    ("Polymer path in NF removed", "Solute", lambda: method("0.96 * torch.sigmoid(-2.0", "0.0 * torch.sigmoid(-2.0")),
    ("Polymer path in NF three times as permeable", "Solute", lambda: method("2.5e-6 * torch.exp(d_b_nf)", "7.5e-6 * torch.exp(d_b_nf)")),
    ("RO partition coefficient ÷ 3", "RO", lambda: method("lser_prior + d_km", "lser_prior - 0.4771 + d_km")),
    ("RO partition coefficient × 3", "RO", lambda: method("lser_prior + d_km", "lser_prior + 0.4771 + d_km")),
    ("Salinity 1 mM instead of 10 mM", "Operation", lambda: column(ionic_strength_mol_m3=1.0)),
    ("Salinity 50 mM instead of 10 mM", "Operation", lambda: column(ionic_strength_mol_m3=50.0)),
    ("Cross-flow 0.25 m s⁻¹ instead of 0.50", "Operation", lambda: column(crossflow_u_m_s=0.25)),
    ("Cross-flow 1.0 m s⁻¹ instead of 0.50", "Operation", lambda: column(crossflow_u_m_s=1.0)),
    ("No concentration polarization", "Operation", lambda: patched(tr, "film_theory_observed_rejection", *FILM)),
    ("No sorption correction", "Operation", lambda: column(meas_time_s=np.nan)),
    ("Sharper route weights (0.25)", "Routes", 0.25),
    ("Softer route weights (1.0)", "Routes", 1.0),
    ("Sieve route passes nothing itself", "Routes", lambda: forward("P_r7 = cl.p_defect", "P_r7 = 0.0 * cl.p_defect")),
]
src = inspect.getsource(tr.film_theory_observed_rejection)
FILM = ("def film_theory_observed_rejection(", "def film_theory_observed_rejection(*a, **k):\n    return a[0]\n\ndef _unused(")


def refit_radius(d):
    """One global multiplier on the registry pore radius, chosen on the training studies of each fold."""
    grid = np.round(np.arange(0.70, 1.41, 0.05), 2)
    P = np.stack([predict(d.assign(rp_registry_m=m * d.rp_registry_m)).rejection_pct.numpy() for m in grid])
    e, out, pick = np.abs(P - Y), np.empty(len(Y)), []
    for a, b, _ in make_cv_splits(D, "reference"):
        k = int(e[:, a].mean(1).argmin())
        out[b] = P[k, b]
        pick.append(float(grid[k]))
    return out, pick


def main():
    o = predict()
    base, led = o.rejection_pct.numpy(), o.ledger
    st, cls = D.reference.to_numpy(), D.membrane_class.to_numpy()
    R = dict(base=dict(mae=float(np.abs(base - Y).mean()), bias=float((base - Y).mean())), variants=[])
    print("base", R["base"], {c: round(float(np.abs(base - Y)[cls == c].mean()), 1) for c in np.unique(cls)})
    for label, group, how in VARIANTS:
        undo = None
        if isinstance(how, float):
            p = predict(temperature=how).rejection_pct.numpy()
        else:
            q = how()
            if callable(q):
                undo, p = q, predict().rejection_pct.numpy()
                undo()
            else:
                p = predict(q).rejection_pct.numpy()
        v = paired(Y, p, base, st)
        R["variants"].append(dict(label=label, group=group, mae=float(np.abs(p - Y).mean()), bias=float((p - Y).mean()), moved=float(np.abs(p - base).mean()), changed=int((np.abs(p - base) > 0.1).sum()), **v))
        print(f"{label:52s} MAE {np.abs(p - Y).mean():.2f} ({v['diff']:+.2f} [{v['lo']:+.2f},{v['hi']:+.2f}]) bias {(p - Y).mean():+.1f} mean shift {np.abs(p - base).mean():.2f} rows {int((np.abs(p - base) > 0.1).sum())}", flush=True)
    assert np.allclose(predict().rejection_pct.numpy(), base), "a variant was not undone"
    a, ka = refit_radius(D)
    b, kb = refit_radius(D.assign(sigma_star_prior=1.05))
    R["radius_refit"] = dict(spread=dict(mae=float(np.abs(a - Y).mean()), factor=ka), uniform=dict(mae=float(np.abs(b - Y).mean()), factor=kb), uniform_minus_spread=paired(Y, b, a, st))
    print("radius refitted on training studies", R["radius_refit"])
    # breakdown of the unfitted model
    w = o.route_weights.numpy().argmax(1)
    R["routes"] = {n: dict(n=int((w == i).sum()), mae=float(np.abs(base - Y)[w == i].mean()), bias=float((base - Y)[w == i].mean()), const=float(np.abs(np.median(Y) - Y)[w == i].mean()), median=float(np.median(Y[w == i])))
                   for i, n in enumerate(("R1", "R2", "R3", "R5", "R6", "R7")) if (w == i).any()}
    R["classes"] = {c: dict(n=int((cls == c).sum()), mae=float(np.abs(base - Y)[cls == c].mean()), bias=float((base - Y)[cls == c].mean())) for c in ("RO", "tight-NF", "loose-NF")}
    R["capped"] = float((np.abs(led["X_d"].numpy()) > 0).mean())
    print(R["routes"], R["classes"])
    (ROOT / "paper" / "sensitivity.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()

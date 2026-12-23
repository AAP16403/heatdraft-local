"""Regenerate the manuscript figures from corpus loaders and saved M9/M9b metrics.

Run from the repository root with python -m paper.generate_figures.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

from heatdraft.data.loaders import load_nature_dataset, load_pfas_external_dataset
from heatdraft.data.open_loaders import (
    load_est_inorg_ions_dataset,
    load_est_single_salt_dataset,
    load_est_trocs_dataset,
    load_zenodo_2025_dataset,
)
from heatdraft.training.run_m9b_expanded_corpus_v24 import _band_counts

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "paper" / "figures"
BANDS = ("0-20%", "20-40%", "40-60%", "60-80%", "80-100%")
BAND_LABELS = ("<20%", "20–<40%", "40–<60%", "60–<80%", "80–100%")
BAND_COLORS = ("#663c80", "#8956a4", "#ab85bd", "#cbb4d7", "#365a7b")

REFERENCE = "Pure_Physics"
HEATDRAFT = "V24_Coupled_Ens_g0.45"
UNWEIGHTED = "V24_Coupled_Ens_g0.0"
XGB = "FAIR_XGBoost"
WEIGHTED_XGB = "FAIR_XGBoost_5BandW"
FOREST = "FAIR_RandomForest"
MLP = "FAIR_BlackBoxMLP"
ADDITIVE = "FAIR_UnconstrainedHybrid"

MODELS = {
    REFERENCE: ("Reference transport", "#555b62", "s"),
    HEATDRAFT: ("HeatDraft (γ = 0.45)", "#0072b2", "o"),
    UNWEIGHTED: ("HeatDraft (γ = 0)", "#009e73", "o"),
    XGB: ("XGBoost", "#d55e00", "^"),
    WEIGHTED_XGB: ("Band-weighted XGBoost", "#a65628", "v"),
    FOREST: ("Random forest", "#a76b00", "D"),
    MLP: ("Multilayer perceptron", "#805528", "P"),
    ADDITIVE: ("Additive residual", "#985884", "X"),
}

HOLDOUTS = {
    "ions_unseen_refs_holdout": "Mixed ions",
    "pfas_unseen_refs_holdout": "PFAS",
    "zenodo_2025_untouched": "External workbook",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlesize": 10,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "savefig.dpi": 400,
    }
)


def save(fig, name: str) -> None:
    fig.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def corpus_and_bands(m9: dict) -> None:
    primary = load_nature_dataset(validate=True)
    corpora = (
        ("Primary trace organics", primary),
        ("Wang et al. trace organics", load_est_trocs_dataset(nature_df=primary)),
        ("Jeong et al. mixed ions", load_est_inorg_ions_dataset()),
        ("Jeong et al. single salts", load_est_single_salt_dataset()),
        ("Tomsovic et al. PFAS", load_pfas_external_dataset(uncensored_only=True, verify_sha256=True)),
        ("Šurlan et al. workbook", load_zenodo_2025_dataset()),
    )
    band_counts = [_band_counts(frame) for _, frame in corpora]
    counts = np.array([[counts[band] for band in BANDS] for counts in band_counts])
    share = 100.0 * counts / counts.sum(axis=1, keepdims=True)

    fig, (composition, lomo) = plt.subplots(1, 2, figsize=(10.6, 3.9), layout="constrained")
    y = np.arange(len(corpora))
    left = np.zeros(len(corpora))
    for j, (band, color) in enumerate(zip(BAND_LABELS, BAND_COLORS)):
        composition.barh(y, share[:, j], left=left, color=color, height=0.68, label=band)
        left += share[:, j]
    for yi, high in zip(y, share[:, -1]):
        composition.text(100 - high / 2, yi, f"{high:.1f}%", color="white", ha="center", va="center")
    composition.set_yticks(y, [f"{label} ({len(frame):,})" for label, frame in corpora])
    composition.set(xlim=(0, 100), xlabel="Share of observations (%)")
    composition.invert_yaxis()
    composition.set_title("a  Rejection distribution", loc="left")
    handles, labels = composition.get_legend_handles_labels()
    order = (0, 3, 1, 4, 2)
    composition.legend(
        [handles[i] for i in order], [labels[i] for i in order],
        ncol=3, loc="upper left", bbox_to_anchor=(0, -0.19),
    )

    data = m9["nature_cv_5band"]["membrane_lomo"]
    selected = (REFERENCE, HEATDRAFT, WEIGHTED_XGB, ADDITIVE)
    x = np.arange(len(BANDS))
    for offset, key in zip((-0.285, -0.095, 0.095, 0.285), selected):
        label, color, _ = MODELS[key]
        values = [data[key]["bands_20pct"][band]["mae"] for band in BANDS]
        lomo.bar(x + offset, values, 0.18, label=label, color=color)
    sizes = [data[REFERENCE]["bands_20pct"][band]["n"] for band in BANDS]
    lomo.set_xticks(x, [f"{band}\n(n={size})" for band, size in zip(BAND_LABELS, sizes)])
    lomo.set(xlabel="Observed rejection band", ylabel="MAE (pp)", ylim=(0, 39))
    lomo.set_title("b  Held-out membrane errors", loc="left")
    lomo.set_axisbelow(True)
    lomo.grid(axis="y", alpha=0.23)
    lomo.legend(ncol=2, loc="upper left", bbox_to_anchor=(0, -0.19))
    save(fig, "fig1_corpus_asymmetry_and_lomo_bands")


def grouped_cv(m9: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.4), sharex=True, sharey=True, layout="constrained")
    protocols = {
        "membrane_lomo": "a  Held-out membranes",
        "reference": "b  Held-out studies",
        "molecule": "c  Held-out molecules",
    }
    keys = (REFERENCE, HEATDRAFT, UNWEIGHTED, XGB, WEIGHTED_XGB, FOREST, ADDITIVE)
    rows = np.arange(len(keys))[::-1]
    for ax, (protocol, title) in zip(axes, protocols.items()):
        data = m9["nature_cv_5band"][protocol]
        for row, key in zip(rows, keys):
            _, color, marker = MODELS[key]
            value = data[key]["mae"]
            lo, hi = data[key]["mae_ci95"]
            ax.errorbar(
                value, row, xerr=[[value - lo], [hi - value]], fmt=marker, ms=5,
                color=color, capsize=2.5, lw=1.25,
            )
        ax.set_title(title, loc="left")
        ax.set(xlim=(9, 18), xticks=[10, 12, 14, 16, 18], ylim=(-0.5, len(keys) - 0.5))
        ax.grid(axis="x", alpha=0.24)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(rows, [MODELS[key][0] for key in keys])
    fig.supxlabel("Overall MAE (pp)")
    save(fig, "fig2_internal_cv_comparison")


def training_comparisons(m9: dict, m9b: dict) -> None:
    fig, (scarcity, change) = plt.subplots(
        1, 2, figsize=(10.5, 4.1), gridspec_kw={"width_ratios": (1, 1.15)},
        layout="constrained",
    )
    fractions = (25, 50, 100)
    curve = m9b["scarcity_learning_curve_nature_ref"]
    for key in (REFERENCE, HEATDRAFT, XGB, FOREST, ADDITIVE):
        label, color, marker = MODELS[key]
        errors = [curve[f"{fraction}pct_papers"][key]["mae"] for fraction in fractions]
        scarcity.plot(
            fractions, errors, label=label, color=color, marker=marker,
            linestyle="--" if key == REFERENCE else "-", ms=5, lw=1.6,
        )
    scarcity.set(xlabel="Training studies retained (%)", ylabel="Overall MAE (pp)", xticks=fractions)
    scarcity.set_title("a  Training-study availability", loc="left")
    scarcity.grid(axis="y", alpha=0.23)
    scarcity.legend(loc="upper right")

    keys = (HEATDRAFT, UNWEIGHTED, XGB, WEIGHTED_XGB, FOREST, MLP, ADDITIVE)
    base = m9["multicorpus_holdouts"]
    expanded = m9b["multicorpus_holdouts_expanded"]
    delta = np.array(
        [[expanded[test][key]["mae"] - base[test][key]["mae"] for test in HOLDOUTS] for key in keys]
    )
    span = np.ceil(np.abs(delta).max())
    raster = change.imshow(
        delta, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-span, vcenter=0, vmax=span), aspect="auto",
    )
    for row, values in enumerate(delta):
        for col, value in enumerate(values):
            change.text(
                col, row, f"{value:+.2f}", ha="center", va="center",
                color="white" if abs(value) > 0.45 * span else "#20252a",
            )
    change.set_yticks(np.arange(len(keys)), [MODELS[key][0] for key in keys])
    change.set_xticks(np.arange(len(HOLDOUTS)), ["Mixed ions", "PFAS", "External\nworkbook"])
    change.tick_params(length=0)
    change.set_title("b  Change in MAE after expansion", loc="left")
    fig.colorbar(raster, ax=change, shrink=0.88, label="Expanded minus base (pp)")
    save(fig, "fig3_scaling_and_scarcity")


def transport_diagnostics(m9: dict, m9b: dict) -> None:
    base = m9["physical_audit_v24_g045"]
    expanded = m9b["physical_audit_expanded_g045"]
    variants = ((base, "Base training", "#0072b2", "o"), (expanded, "Expanded training", "#d55e00", "^"))
    fig, ((ph, salinity), (pressure, pore)) = plt.subplots(
        2, 2, figsize=(8.0, 6.2), layout="constrained"
    )
    for ax, dataset, key, title, xlabel in (
        (ph, "ph_sweep", "ph", "a  pH sweep", "Feed pH"),
        (salinity, "ionic_strength_sweep", "I_mM", "b  Ionic-strength sweep", "Ionic strength (mM)"),
        (pressure, "pressure_sweep", "P_bar", "c  Pressure sweep", "Pressure (bar)"),
    ):
        for audit, label, color, marker in variants:
            x = [row[key] for row in audit[dataset]]
            y = [row["rejection_pct"] for row in audit[dataset]]
            ax.plot(x, y, label=label, color=color, marker=marker, ms=4)
        ax.set(xlabel=xlabel, ylabel="Predicted rejection (%)", ylim=(0, 100))
        ax.set_title(title, loc="left")
        ax.grid(alpha=0.23)
    salinity.set_xscale("log")
    ph.legend()

    limits = (0.20, 0.70)
    pore.plot(limits, limits, "--", color="#777777", lw=1)
    for audit, _, color, marker in variants:
        rows = audit["membrane_pore_audit"]
        pore.scatter(
            [row["rp_registry_nm"] for row in rows],
            [row["rp_learned_nm"] for row in rows],
            marker=marker, facecolors="none", edgecolors=color, s=29,
        )
    pore.set(xlabel="Registry radius (nm)", ylabel="Model radius (nm)", aspect="equal")
    pore.set_title("d  Effective pore radius", loc="left")
    save(fig, "fig4_physical_verification")


def interval_coverage(m9: dict, m9b: dict) -> None:
    fig, (coverage, width) = plt.subplots(1, 2, figsize=(7.3, 2.8), sharey=True, layout="constrained")
    y = np.arange(len(HOLDOUTS))[::-1]
    for run, label, offset, color, marker in (
        (m9, "Base training", 0.12, "#0072b2", "o"),
        (m9b, "Expanded training", -0.12, "#d55e00", "^"),
    ):
        records = [run["conformal_eval_80pct"][key] for key in HOLDOUTS]
        for ax, field in ((coverage, "empirical_coverage_pct"), (width, "mean_half_width_pp")):
            ax.scatter([record[field] for record in records], y + offset, c=color, marker=marker, label=label)
            ax.grid(axis="x", alpha=0.23)
    coverage.axvline(80, color="#777777", linestyle="--", lw=1, label="Nominal 80%")
    coverage.set_yticks(y, list(HOLDOUTS.values()))
    coverage.set(xlabel="Empirical coverage (%)", xlim=(50, 90), ylim=(-0.52, 2.52))
    width.set(xlabel="Mean half-width (pp)", xlim=(0, 27))
    coverage.set_title("a  Coverage", loc="left")
    width.set_title("b  Interval half-width", loc="left")
    coverage.legend(ncol=2, loc="upper left", bbox_to_anchor=(0, -0.31))
    save(fig, "fig5_multicorpus_and_conformal")


def feed_state_figure() -> None:
    """Illustrate Stage 1–2 functions with fixed, explicitly specified inputs."""
    import torch

    from heatdraft.constants import T_REF_K
    from heatdraft.physics.fluid_solute import (
        bulk_diffusivity_at_T,
        stokes_radius_at_T,
        water_viscosity,
    )
    from heatdraft.physics.speciation import AB_ACID, AB_AMPHOTERIC, debye_length_m, multiprotic_speciation

    blue, orange, green = "#0072b2", "#b84c00", "#007a5e"
    fig, axes = plt.subplots(2, 2, figsize=(8.7, 5.8), layout="constrained")

    temp = torch.linspace(5, 55, 251, dtype=torch.float64)
    kelvin = temp + 273.15
    d25 = torch.full_like(temp, 6.5e-10)
    mu = water_viscosity(kelvin)
    d = bulk_diffusivity_at_T(d25, kelvin, mu)
    radius = stokes_radius_at_T(d, kelvin, mu)
    ref = 100
    assert float(temp[ref]) == 25.0 and torch.allclose(radius, radius[ref].expand_as(radius), rtol=1e-12, atol=0)
    ax = axes[0, 0]
    ax.plot(temp, d / d25, color=blue, label=r"$D_\infty(T)/D_{25}$")
    ax.plot(temp, radius / radius[ref], "--", color=orange, label=r"$r_s(T)/r_{s,25}$")
    ax.axvline(25, color="0.65", linewidth=0.8, linestyle=":")
    ax.set(title="a  Temperature and aqueous transport", xlabel="Temperature (°C)", ylabel="Ratio to value at 25 °C")
    ax.legend(loc="upper left")

    ph = torch.linspace(2, 10, 401, dtype=torch.float64)

    def speciation(class_id: int, pka1: float, pka2: float | None, ionic_strength: float) -> dict:
        constant = lambda value: torch.full_like(ph, value)
        return multiprotic_speciation(
            ph, constant(pka1), constant(1), constant(pka2 or 0),
            constant(int(pka2 is not None)), constant(0), constant(ionic_strength),
            acid_base_type_id=torch.full(ph.shape, class_id, dtype=torch.long),
            T_K=constant(T_REF_K),
        )

    ax = axes[0, 1]
    acid_low = speciation(AB_ACID, 4.5, None, 10)
    acid_high = speciation(AB_ACID, 4.5, None, 100)
    at_pka = 125
    assert abs(float(acid_low["alpha_neutral"][at_pka]) - 0.5) < 1e-12
    assert acid_high["alpha_neutral"][at_pka] < acid_low["alpha_neutral"][at_pka]
    for data, color, style, label in ((acid_low, blue, "-", "10 mM"), (acid_high, orange, "--", "100 mM")):
        ax.plot(ph, 1 - data["alpha_neutral"], color=color, linestyle=style, label=label)
    ax.axvline(4.5, color="0.65", linewidth=0.8, linestyle=":")
    ax.set(title="b  Monoprotic acid", xlabel="pH", ylabel="Anionic fraction", xlim=(2, 8), ylim=(-0.03, 1.03))
    ax.legend(loc="lower right", title="Ionic strength")

    ax = axes[1, 0]
    amph = speciation(AB_AMPHOTERIC, 3, 9, 10)
    centered = 200
    assert abs(float(amph["z_bar"][centered])) < 1e-12 and float(amph["z_rms"][centered]) > 1.4
    ax.plot(ph, amph["z_bar"], color=blue, label=r"Mean charge $\bar{z}$")
    ax.plot(ph, amph["z_rms"], "--", color=orange, label=r"Dielectric descriptor $z_{\mathrm{rms}}$")
    ax.plot(ph, amph["f_zw"], "-.", color=green, label=r"Zwitterion fraction $f_{\mathrm{zw}}$")
    ax.axvline(6, color="0.65", linewidth=0.8, linestyle=":")
    ax.axhline(0, color="0.75", linewidth=0.8)
    ax.set(title="c  Ampholyte with a zwitterionic middle state", xlabel="pH", ylabel="Charge descriptor or fraction", xlim=(2, 10))
    ax.legend(loc="lower left")

    ax = axes[1, 1]
    ionic = torch.logspace(-2, 3, 251, dtype=torch.float64)
    debye_nm = 1e9 * debye_length_m(ionic, torch.full_like(ionic, T_REF_K))
    assert abs(float(debye_nm[100]) - 9.62) < 0.04
    assert abs(float(debye_nm[200]) - 0.962) < 0.004
    ax.loglog(ionic, debye_nm, color=blue)
    ax.scatter(ionic[[100, 200]], debye_nm[[100, 200]], s=23, color=blue, zorder=3)
    for index in (100, 200):
        ax.annotate(
            f"{debye_nm[index]:.2g} nm",
            (float(ionic[index]), float(debye_nm[index])),
            xytext=(8, 7), textcoords="offset points",
        )
    ax.set(title="d  Electrostatic screening at 25 °C", xlabel="Background ionic strength (mM)", ylabel="Debye length (nm)")
    for ax in axes.flat:
        ax.grid(axis="y", color="0.9", linewidth=0.6)
        ax.set_axisbelow(True)
    save(fig, "fig_feed_state")


def membrane_hydraulics_figure() -> None:
    """Illustrate the implemented membrane and hydraulic closures before routing."""
    import torch

    from heatdraft.constants import BAR_TO_PA, LMH_PER_BAR_TO_SI, LMH_TO_M_S, T_REF_K
    from heatdraft.physics.fluid_solute import water_density, water_viscosity
    from heatdraft.physics.hydrodynamics import (
        CELL_CROSSFLOW_FLAT,
        background_osmotic_pressure,
        coupled_water_flux,
        default_salt_reflection,
        mass_transfer_coefficient,
    )
    from heatdraft.physics.membrane_state import (
        compacted_pore_radius,
        default_compaction_modulus_pa,
        effective_membrane_charge,
    )

    blue, orange, green = "#0072b2", "#b84c00", "#007a5e"
    fig, axes = plt.subplots(2, 2, figsize=(8.7, 5.7), layout="constrained")

    pressure = torch.linspace(0, 45, 181, dtype=torch.float64) * BAR_TO_PA
    radius = torch.full_like(pressure, 0.42e-9)
    ax = axes[0, 0]
    for class_id, label, color, style in (
        (0, "RO", blue, "-"), (1, "Tight NF", green, "--"), (2, "Loose NF", orange, "-."),
    ):
        modulus = default_compaction_modulus_pa(torch.full_like(pressure, class_id), dtype=pressure.dtype)
        radius_ratio = compacted_pore_radius(radius, pressure, modulus) / radius
        assert torch.all(torch.diff(radius_ratio) <= 1e-12)
        ax.plot(pressure / BAR_TO_PA, radius_ratio, color=color, linestyle=style, label=label)
    ax.set(title="a  Pressure and pore compaction", xlabel="Transmembrane pressure (bar)", ylabel=r"$r_p/r_{p,0}$")
    ax.legend()

    ph = torch.linspace(2, 9, 141, dtype=torch.float64)
    ax = axes[0, 1]
    charge_curves = []
    for c_d, style, color in ((0, "-", blue), (2, "--", orange)):
        charge = effective_membrane_charge(
            ph, torch.full_like(ph, 4), torch.full_like(ph, -20), torch.ones_like(ph),
            torch.full_like(ph, 75), torch.full_like(ph, 0.42e-9),
            torch.full_like(ph, T_REF_K), torch.full_like(ph, c_d),
        )
        assert abs(float(charge[40])) < 1e-10
        charge_curves.append(charge)
        ax.plot(ph, charge, color=color, linestyle=style, label=f"{c_d} mM divalent cations")
    unscreened, screened = charge_curves
    assert torch.allclose(screened, torch.where(unscreened < 0, unscreened * (2 / 3), unscreened))
    ax.axvline(4, color="0.6", linewidth=0.8, linestyle=":")
    ax.axhline(0, color="0.65", linewidth=0.8)
    ax.set(title="b  Membrane charge across pH", xlabel="Feed pH", ylabel=r"Effective charge $X_d$ (mol m$^{-3}$)")
    ax.legend(loc="upper right")

    pressure_bar = torch.linspace(1, 14, 131, dtype=torch.float64)
    pressure = pressure_bar * BAR_TO_PA
    temp = torch.full_like(pressure, T_REF_K)
    ionic = torch.full_like(pressure, 75)
    permeance = torch.full_like(pressure, 5 * LMH_PER_BAR_TO_SI)
    diffusivity = torch.full_like(pressure, 6.5e-10)
    salt_reflection = default_salt_reflection(torch.ones_like(pressure), dtype=pressure.dtype)
    pi_bulk = background_osmotic_pressure(ionic, temp)
    bulk_flux = (permeance * (pressure - salt_reflection * pi_bulk).clamp(min=0)) / LMH_TO_M_S
    axes[1, 0].plot(pressure_bar, bulk_flux, ":", color="0.35", label="Bulk osmotic pressure only")
    for velocity, color, style in ((0.15, orange, "--"), (0.50, blue, "-")):
        k_mt = mass_transfer_coefficient(
            diffusivity, water_viscosity(temp), water_density(temp, ionic),
            torch.full_like(pressure, CELL_CROSSFLOW_FLAT),
            crossflow_u_m_s=torch.full_like(pressure, velocity),
            has_crossflow_u=torch.ones_like(pressure),
        )
        flux, modulus = coupled_water_flux(
            permeance, pressure, ionic, k_mt, temp,
            torch.zeros_like(pressure), torch.zeros_like(pressure), sigma_salt=salt_reflection,
        )
        update = (permeance * (pressure - salt_reflection * pi_bulk * modulus).clamp(min=0)).clamp(min=1e-11)
        assert float((abs(flux - update) / (flux.abs() + 1e-12)).max()) < 0.002
        assert torch.all(modulus >= 1) and torch.all(flux / LMH_TO_M_S <= bulk_flux + 0.0001)
        label = f"{velocity:.2f} m s$^{{-1}}$ cross-flow"
        axes[1, 0].plot(pressure_bar, flux / LMH_TO_M_S, color=color, linestyle=style, label=label)
        axes[1, 1].plot(pressure_bar, modulus, color=color, linestyle=style, label=label)
    axes[1, 0].set(title="c  Water flux with osmotic feedback", ylabel=r"$J_w$ (L m$^{-2}$ h$^{-1}$)")
    axes[1, 1].set(title="d  Osmotic polarization at the wall", ylabel=r"$\pi_m/\pi_b$")
    for ax in axes[1]:
        ax.set(xlabel="Transmembrane pressure (bar)", xlim=(1, 14))
        ax.legend(loc="upper left")
    for ax in axes.flat:
        ax.grid(axis="y", color="0.9", linewidth=0.6)
        ax.set_axisbelow(True)
    save(fig, "fig_membrane_hydraulics")


def main() -> None:
    FIG_DIR.mkdir(exist_ok=True)
    feed_state_figure()
    membrane_hydraulics_figure()
    m9 = json.loads((ROOT / "runs/m9_coupled_tree_v24/metrics.json").read_text(encoding="utf-8"))
    m9b = json.loads((ROOT / "runs/m9b_expanded_corpus_v24/metrics.json").read_text(encoding="utf-8"))
    corpus_and_bands(m9)
    grouped_cv(m9)
    training_comparisons(m9, m9b)
    transport_diagnostics(m9, m9b)
    interval_coverage(m9, m9b)
    print(f"Figures saved to {FIG_DIR}")


if __name__ == "__main__":
    main()

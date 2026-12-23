"""Generate upgraded publication-quality figures and typeset HeatDraft_v24_Manuscript.pdf.

Run from repository root: python "paper/build_publication_pdf.py"
"""

from __future__ import annotations

import base64
import json
import re
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from heatdraft.data.loaders import load_nature_dataset, load_pfas_external_dataset
from heatdraft.data.open_loaders import (
    load_est_inorg_ions_dataset,
    load_est_single_salt_dataset,
    load_est_trocs_dataset,
    load_zenodo_2025_dataset,
)
from heatdraft.training.run_m9b_expanded_corpus_v24 import _band_counts

PAPER_DIR = ROOT / "paper"
FIG_DIR = PAPER_DIR / "figures_v2"
MANUSCRIPT_MD = PAPER_DIR / "HeatDraft_v24_Manuscript.md"
OUT_HTML = PAPER_DIR / "HeatDraft_v24_Manuscript.html"
OUT_PDF = PAPER_DIR / "HeatDraft_v24_Manuscript.pdf"
EDGE_EXE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

BANDS = ("0-20%", "20-40%", "40-60%", "60-80%", "80-100%")
BAND_LABELS = ("<20%", "20–<40%", "40–<60%", "60–<80%", "80–100%")
BAND_COLORS = ("#b2182b", "#d6604d", "#f4a582", "#92c5de", "#2166ac")

REFERENCE = "Pure_Physics"
HEATDRAFT = "V24_Coupled_Ens_g0.45"
UNWEIGHTED = "V24_Coupled_Ens_g0.0"
XGB = "FAIR_XGBoost"
WEIGHTED_XGB = "FAIR_XGBoost_5BandW"
FOREST = "FAIR_RandomForest"
MLP = "FAIR_BlackBoxMLP"
ADDITIVE = "FAIR_UnconstrainedHybrid"

MODELS = {
    REFERENCE: ("Reference transport", "#64748b", "s"),
    HEATDRAFT: ("Bounded hybrid (γ = 0.45)", "#0f4c81", "o"),
    UNWEIGHTED: ("Bounded hybrid (γ = 0)", "#0d9488", "o"),
    XGB: ("XGBoost", "#d95f02", "^"),
    WEIGHTED_XGB: ("Band-weighted XGBoost", "#b45309", "v"),
    FOREST: ("Random forest", "#7c3aed", "D"),
    MLP: ("Multilayer perceptron", "#9ca3af", "P"),
    ADDITIVE: ("Additive residual", "#be185d", "X"),
}

HOLDOUTS = {
    "ions_unseen_refs_holdout": "Mixed ions",
    "pfas_unseen_refs_holdout": "PFAS",
    "zenodo_2025_untouched": "External workbook",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.8,
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlesize": 9.8,
        "axes.labelcolor": "#1e293b",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "legend.frameon": False,
        "legend.fontsize": 8.0,
        "savefig.dpi": 400,
    }
)


def save_fig(fig, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight", facecolor="white", pad_inches=0.08)
    plt.close(fig)


def draw_box(ax, x, y, w, h, title, subtitle="", fc="#f8fafc", ec="#334155", title_color="#0f172a", lw=1.2):
    patch = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
    )
    ax.add_patch(patch)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=8.3, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center", fontsize=7.0, color="#475569")
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=8.3, fontweight="bold", color=title_color)


def draw_arrow(ax, x1, y1, x2, y2, color="#475569", style="-|>", lw=1.3, rad=0.0):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle=style,
            color=color,
            lw=lw,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=2,
            shrinkB=2,
        ),
    )


def make_fig0_architecture() -> None:
    fig, ax = plt.subplots(figsize=(10.4, 4.35))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Top panel: Direct feature-augmented regression (Zhao et al., 2026)
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (0.01, 0.64), 0.98, 0.33,
            boxstyle="round,pad=0.01,rounding_size=0.02",
            facecolor="#fff7ed", edgecolor="#fdba74", linewidth=1.0,
        )
    )
    ax.text(0.028, 0.925, "a  Feature-augmented direct regression (e.g., Zhao et al., 2026)",
            fontsize=9.2, fontweight="bold", color="#9a3412", va="center")
    draw_box(ax, 0.03, 0.68, 0.22, 0.19, "Solute, membrane &\noperating descriptors", "fingerprints + physical inputs", fc="white", ec="#fb923c")
    draw_box(ax, 0.30, 0.68, 0.21, 0.19, "Transport-derived\ndescriptors", "used as static input features", fc="#ffedd5", ec="#ea580c", title_color="#9a3412")
    draw_box(ax, 0.56, 0.68, 0.22, 0.19, "Unconstrained ML\nregressor", "direct mapping to rejection", fc="white", ec="#fb923c")
    draw_box(ax, 0.83, 0.68, 0.14, 0.19, "Predicted R", "not coupled to\nsolver equations", fc="#fef2f2", ec="#dc2626", title_color="#991b1b")
    draw_arrow(ax, 0.25, 0.775, 0.30, 0.775, "#c2410c")
    draw_arrow(ax, 0.51, 0.775, 0.56, 0.775, "#c2410c")
    draw_arrow(ax, 0.78, 0.775, 0.83, 0.775, "#c2410c")

    # Bottom panel: HeatDraft solver-in-the-loop bounded parameter learning
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (0.01, 0.03), 0.98, 0.56,
            boxstyle="round,pad=0.01,rounding_size=0.02",
            facecolor="#f0f9ff", edgecolor="#7dd3fc", linewidth=1.1,
        )
    )
    ax.text(0.028, 0.545, "b  Bounded transport-parameter learning (this study)",
            fontsize=9.2, fontweight="bold", color="#0c4a6e", va="center")

    draw_box(ax, 0.03, 0.27, 0.18, 0.21, "Screened inputs &\nmembrane registry", "pH, flux/pressure, radius,\ncharge, availability flags", fc="white", ec="#0284c7")
    draw_box(ax, 0.25, 0.27, 0.21, 0.21, "Tree ensembles\n(Extra Trees + XGBoost)", "4 rounds + support gate\n& membrane shrinkage", fc="#e0f2fe", ec="#0369a1", title_color="#0c4a6e")
    draw_box(ax, 0.50, 0.27, 0.22, 0.21, "19 bounded parameter\nupdates (tanh + clamps)", "pore radius, charge, affinity,\ndiffusion, defects, mass transfer", fc="#dbeafe", ec="#1d4ed8", title_color="#1e3a8a")
    draw_box(ax, 0.76, 0.27, 0.21, 0.21, "Differentiable NF/RO\ntransport solver", "6 routed channels + defects\n+ film theory  $\\rightarrow\\; R_{\\mathrm{obs,ss}}$", fc="#0f4c81", ec="#0c4a6e", title_color="white")
    ax.texts[-1].set_color("#dbeafe")

    draw_arrow(ax, 0.21, 0.375, 0.25, 0.375, "#0369a1")
    draw_arrow(ax, 0.46, 0.375, 0.50, 0.375, "#0369a1")
    draw_arrow(ax, 0.72, 0.375, 0.76, 0.375, "#0369a1")

    # Feedback loop at bottom
    draw_box(
        ax, 0.19, 0.055, 0.62, 0.135,
        "Automatic-differentiation sensitivities  ($s_{ij} = L_j\\,\\partial\\hat{R}_i / \\partial\\delta_{ij}$)",
        "Converts rejection residuals $e_i$ into bounded Gauss–Newton targets $\\Delta\\delta_{ij}^{\\star}$ for active mechanisms",
        fc="white", ec="#0d9488", title_color="#115e59", lw=1.15,
    )
    draw_arrow(ax, 0.87, 0.27, 0.81, 0.125, "#0d9488", lw=1.35, rad=-0.22)
    draw_arrow(ax, 0.19, 0.125, 0.27, 0.27, "#0d9488", lw=1.35, rad=-0.20)
    ax.text(0.915, 0.165, "training\nfeedback", fontsize=7.2, color="#0f766e", fontweight="bold", ha="center")
    ax.text(0.11, 0.165, "fit targets", fontsize=7.2, color="#0f766e", fontweight="bold", ha="center")

    save_fig(fig, "fig0_architecture_diagram")


def make_fig1_corpus_and_bands(m9: dict) -> None:
    primary = load_nature_dataset(validate=True)
    corpora = (
        ("Primary trace organics", primary),
        ("Wang et al. trace organics", load_est_trocs_dataset(nature_df=primary)),
        ("Jeong et al. mixed ions", load_est_inorg_ions_dataset()),
        ("Jeong et al. single salts", load_est_single_salt_dataset()),
        ("Tomsovic et al. PFAS", load_pfas_external_dataset(uncensored_only=True, verify_sha256=True)),
        ("Šurlan et al. CEC workbook", load_zenodo_2025_dataset()),
    )
    band_counts = [_band_counts(frame) for _, frame in corpora]
    counts = np.array([[bc[b] for b in BANDS] for bc in band_counts])
    share = 100.0 * counts / counts.sum(axis=1, keepdims=True)

    fig, (comp, lomo) = plt.subplots(
        1, 2, figsize=(10.8, 4.15), gridspec_kw={"width_ratios": (1.02, 1.12)}, layout="constrained"
    )
    y = np.arange(len(corpora))
    left = np.zeros(len(corpora))
    for j, (band, color) in enumerate(zip(BAND_LABELS, BAND_COLORS)):
        comp.barh(y, share[:, j], left=left, color=color, height=0.64, edgecolor="white", linewidth=0.6, label=band)
        left += share[:, j]
    for yi, (low, high) in enumerate(zip(share[:, 0], share[:, -1])):
        comp.text(100 - high / 2, yi, f"{high:.1f}%", color="white", ha="center", va="center", fontsize=8.0, fontweight="bold")
        if low >= 7.0:
            comp.text(low / 2, yi, f"{low:.0f}%", color="white", ha="center", va="center", fontsize=7.3, fontweight="bold")
    comp.set_yticks(y, [f"{label} ({len(frame):,})" for label, frame in corpora])
    comp.set(xlim=(0, 100), xlabel="Share of archived observations (%)")
    comp.invert_yaxis()
    comp.set_title("a  Rejection-band skew across harmonized corpora", loc="left", pad=8)
    comp.legend(ncol=5, loc="upper left", bbox_to_anchor=(-0.02, -0.17), columnspacing=0.9, handlelength=1.1)

    data = m9["nature_cv_5band"]["membrane_lomo"]
    selected = (REFERENCE, HEATDRAFT, WEIGHTED_XGB, ADDITIVE)
    x = np.arange(len(BANDS))
    lomo.axvspan(-0.46, 0.46, color="#eff6ff", zorder=0)
    for offset, key in zip((-0.285, -0.095, 0.095, 0.285), selected):
        label, color, _ = MODELS[key]
        values = [data[key]["bands_20pct"][b]["mae"] for b in BANDS]
        lomo.bar(x + offset, values, 0.175, label=label, color=color, edgecolor="white", linewidth=0.5, zorder=3)

    # Callout highlighting -4.3 pp low-rejection gain vs 0.13 pp equal-band difference
    lomo.annotate(
        "−4.3 pp vs. band-weighted XGB\n(equal-band Δ = 0.13 pp)",
        xy=(0 - 0.095, 25.81),
        xytext=(0.72, 34.8),
        fontsize=7.6,
        fontweight="bold",
        color="#0f4c81",
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#93c5fd", lw=0.9),
        arrowprops=dict(arrowstyle="-|>", color="#0f4c81", lw=1.1, connectionstyle="arc3,rad=0.15"),
    )

    sizes = [data[REFERENCE]["bands_20pct"][b]["n"] for b in BANDS]
    lomo.set_xticks(x, [f"{band}\n(n={size})" for band, size in zip(BAND_LABELS, sizes)])
    lomo.set(xlabel="Observed rejection band", ylabel="MAE (percentage points)", ylim=(0, 41))
    lomo.set_title("b  Held-out membrane error by rejection band", loc="left", pad=8)
    lomo.set_axisbelow(True)
    lomo.grid(axis="y", alpha=0.28, linestyle="--")
    lomo.legend(ncol=2, loc="upper left", bbox_to_anchor=(0.0, -0.17))
    save_fig(fig, "fig1_corpus_asymmetry_and_lomo_bands")


def make_fig2_grouped_cv(m9: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.7), sharex=True, sharey=True, layout="constrained")
    protocols = {
        "membrane_lomo": "a  Held-out membranes (n=1,348)",
        "reference": "b  Held-out studies (n=1,501)",
        "molecule": "c  Held-out molecules (n=1,501)",
    }
    keys = (REFERENCE, HEATDRAFT, UNWEIGHTED, XGB, WEIGHTED_XGB, FOREST, ADDITIVE)
    rows = np.arange(len(keys))[::-1]

    for idx, (ax, (protocol, title)) in enumerate(zip(axes, protocols.items())):
        data = m9["nature_cv_5band"][protocol]
        hd_val = data[HEATDRAFT]["mae"]
        ax.axvline(hd_val, color="#0f4c81", linestyle=":", lw=1.0, alpha=0.65, zorder=1)
        for r in range(len(keys)):
            if r % 2 == 0:
                ax.axhspan(r - 0.5, r + 0.5, color="#f8fafc", zorder=0)
        for row, key in zip(rows, keys):
            _, color, marker = MODELS[key]
            value = data[key]["mae"]
            lo, hi = data[key]["mae_ci95"]
            ms = 6.2 if key == HEATDRAFT else 5.0
            lw = 1.8 if key == HEATDRAFT else 1.25
            ax.errorbar(
                value, row, xerr=[[value - lo], [hi - value]], fmt=marker, ms=ms,
                color=color, capsize=2.6, lw=lw, zorder=3,
            )
            ax.text(
                hi + 0.18, row, f"{value:.2f}",
                va="center", ha="left", fontsize=7.3,
                fontweight="bold" if key in (HEATDRAFT, XGB if protocol == "molecule" else HEATDRAFT) else "normal",
                color=color,
            )
        ax.set_title(title, loc="left", pad=7)
        ax.set(xlim=(8.8, 19.9), xticks=[10, 12, 14, 16, 18], ylim=(-0.5, len(keys) - 0.5))
        ax.grid(axis="x", alpha=0.26, linestyle="--")
        ax.tick_params(axis="y", length=0)
        if protocol == "molecule":
            ax.text(
                17.35, 2.55, "1,498 / 1,501 rows\nshare train membranes",
                fontsize=6.5, color="#9a3412", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.20", fc="#fff7ed", ec="#fdba74", lw=0.8),
            )

    axes[0].set_yticks(rows, [MODELS[k][0] for k in keys])
    fig.supxlabel("Overall MAE (pp) with 95% compound-cluster bootstrap CI", fontsize=9.0, color="#1e293b")
    save_fig(fig, "fig2_internal_cv_comparison")


def make_fig3_training_comparisons(m9: dict, m9b: dict) -> None:
    fig, (scarcity, change) = plt.subplots(
        1, 2, figsize=(10.6, 4.2), gridspec_kw={"width_ratios": (1.02, 1.15)}, layout="constrained"
    )
    fractions = (25, 50, 100)
    curve = m9b["scarcity_learning_curve_nature_ref"]
    hd_errs = [curve[f"{f}pct_papers"][HEATDRAFT]["mae"] for f in fractions]
    best_base_errs = [
        min(curve[f"{f}pct_papers"][k]["mae"] for k in (XGB, FOREST, ADDITIVE))
        for f in fractions
    ]
    scarcity.fill_between(fractions, hd_errs, best_base_errs, color="#dbeafe", alpha=0.55, zorder=1)

    for key in (REFERENCE, HEATDRAFT, XGB, FOREST, ADDITIVE):
        label, color, marker = MODELS[key]
        errors = [curve[f"{f}pct_papers"][key]["mae"] for f in fractions]
        scarcity.plot(
            fractions, errors, label=label, color=color, marker=marker,
            linestyle="--" if key == REFERENCE else "-",
            ms=6.0 if key == HEATDRAFT else 4.8,
            lw=2.2 if key == HEATDRAFT else 1.45,
            zorder=4 if key == HEATDRAFT else 3,
        )

    scarcity.annotate(
        "−3.76 pp gap\nat 25% studies",
        xy=(25, 16.35), xytext=(42, 18.0),
        fontsize=7.6, fontweight="bold", color="#0f4c81",
        bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#93c5fd", lw=0.9),
        arrowprops=dict(arrowstyle="-|>", color="#0f4c81", lw=1.0),
    )
    scarcity.set(xlabel="Training studies retained per fold (%)", ylabel="Held-out study MAE (pp)", xticks=fractions, ylim=(12.8, 20.4))
    scarcity.set_title("a  Data-scarcity advantage on held-out studies", loc="left", pad=8)
    scarcity.grid(axis="y", alpha=0.28, linestyle="--")
    scarcity.legend(loc="upper right", fontsize=7.6)

    keys = (HEATDRAFT, UNWEIGHTED, XGB, WEIGHTED_XGB, FOREST, MLP, ADDITIVE)
    base = m9["multicorpus_holdouts"]
    expanded = m9b["multicorpus_holdouts_expanded"]
    delta = np.array(
        [[expanded[test][k]["mae"] - base[test][k]["mae"] for test in HOLDOUTS] for k in keys]
    )
    span = max(6.0, float(np.ceil(np.abs(delta).max())))
    raster = change.imshow(
        delta, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-span, vcenter=0, vmax=span), aspect="auto"
    )
    for row, values in enumerate(delta):
        for col, value in enumerate(values):
            is_key_cell = (row == 0 and col in (0, 1))
            change.text(
                col, row, f"{value:+.2f}",
                ha="center", va="center",
                fontsize=8.3 if is_key_cell else 7.9,
                fontweight="bold" if is_key_cell else "normal",
                color="white" if abs(value) > 0.42 * span else "#0f172a",
            )
    change.set_xticks(np.arange(len(HOLDOUTS)), ["Mixed ions\n(n=353)", "PFAS\n(n=645)", "External CEC\n(n=120)"])
    change.set_yticks(np.arange(len(keys)), [MODELS[k][0] for k in keys])
    change.set_xticks(np.arange(-0.5, len(HOLDOUTS), 1), minor=True)
    change.set_yticks(np.arange(-0.5, len(keys), 1), minor=True)
    change.grid(which="minor", color="white", linestyle="-", linewidth=1.6)
    change.tick_params(which="both", length=0)
    change.set_title("b  Solute-class trade-off after +2,315 aqueous rows", loc="left", pad=8)
    cbar = fig.colorbar(raster, ax=change, shrink=0.88, pad=0.03)
    cbar.set_label("Expanded minus base MAE (pp)", fontsize=8.2)
    save_fig(fig, "fig3_scaling_and_scarcity")


def make_fig4_transport_diagnostics(m9: dict, m9b: dict) -> None:
    base = m9["physical_audit_v24_g045"]
    expanded = m9b["physical_audit_expanded_g045"]
    variants = ((base, "Base training (4,668)", "#0f4c81", "o"), (expanded, "Expanded training (6,983)", "#d95f02", "^"))
    fig, ((ph, salinity), (pressure, pore)) = plt.subplots(2, 2, figsize=(8.8, 6.2), layout="constrained")

    for ax, dataset, key, title, xlabel in (
        (ph, "ph_sweep", "ph", "a  Feed pH sweep (NF270–bromoacetic acid)", "Feed pH"),
        (salinity, "ionic_strength_sweep", "I_mM", "b  Ionic-strength sweep (pH 7)", "Ionic strength (mM)"),
        (pressure, "pressure_sweep", "P_bar", "c  Transmembrane pressure sweep (pH 7)", "Pressure (bar)"),
    ):
        for audit, label, color, marker in variants:
            x = [row[key] for row in audit[dataset]]
            y = [row["rejection_pct"] for row in audit[dataset]]
            ax.plot(x, y, label=label, color=color, marker=marker, ms=4.5, lw=1.7)
        ax.set(xlabel=xlabel, ylabel="Predicted rejection (%)", ylim=(0, 102))
        ax.set_title(title, loc="left", pad=6)
        ax.grid(alpha=0.26, linestyle="--")

    salinity.set_xscale("log")
    ph.legend(loc="lower right")
    pressure.annotate(
        "Peaks at 5 bar,\nthen drops to 24.0% at 40 bar",
        xy=(5, base["pressure_sweep"][1]["rejection_pct"] if len(base["pressure_sweep"]) > 1 else 60),
        xytext=(16, 78),
        fontsize=7.3, color="#991b1b", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="#fef2f2", ec="#fca5a5", lw=0.8),
        arrowprops=dict(arrowstyle="-|>", color="#991b1b", lw=1.0),
    )

    limits = np.array([0.20, 0.70])
    pore.fill_between(limits, limits - 0.04, limits + 0.04, color="#e2e8f0", alpha=0.55, label="±0.04 nm band")
    pore.plot(limits, limits, "--", color="#64748b", lw=1.1, label="Equality")
    for audit, label, color, marker in variants:
        rows = audit["membrane_pore_audit"]
        pore.scatter(
            [row["rp_registry_nm"] for row in rows],
            [row["rp_learned_nm"] for row in rows],
            marker=marker, facecolors="none", edgecolors=color, s=38, lw=1.4, label=label,
        )
    pore.text(
        0.23, 0.63, "Spearman ρ = 0.9965\n(base, 12 membranes)",
        fontsize=7.6, fontweight="bold", color="#0f4c81",
        bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#93c5fd", lw=0.8),
    )
    pore.set(xlim=(0.20, 0.70), ylim=(0.20, 0.70), xlabel="Registry pore radius (nm)", ylabel="Model effective radius (nm)", aspect="equal")
    pore.set_title("d  Effective vs. registry pore radius", loc="left", pad=6)
    pore.grid(alpha=0.26, linestyle="--")
    save_fig(fig, "fig4_physical_verification")


def make_fig5_interval_coverage(m9: dict, m9b: dict) -> None:
    fig, (cov, wid) = plt.subplots(1, 2, figsize=(8.4, 3.1), sharey=True, layout="constrained")
    y = np.arange(len(HOLDOUTS))[::-1]
    base_rec = [m9["conformal_eval_80pct"][k] for k in HOLDOUTS]
    exp_rec = [m9b["conformal_eval_80pct"][k] for k in HOLDOUTS]

    cov.axvspan(78, 82, color="#ecfdf5", alpha=0.9, zorder=0)
    cov.axvline(80, color="#059669", linestyle="--", lw=1.2, label="Nominal 80%")

    for ax, field in ((cov, "empirical_coverage_pct"), (wid, "mean_half_width_pp")):
        b_vals = [r[field] for r in base_rec]
        e_vals = [r[field] for r in exp_rec]
        for yi, bv, ev in zip(y, b_vals, e_vals):
            ax.plot([bv, ev], [yi, yi], color="#94a3b8", lw=1.6, zorder=2)
            ax.text(bv, yi + 0.19, f"{bv:.1f}", ha="center", va="bottom", fontsize=7.4, color="#0f4c81", fontweight="bold")
            ax.text(ev, yi - 0.21, f"{ev:.1f}", ha="center", va="top", fontsize=7.4, color="#d95f02", fontweight="bold")
        ax.scatter(b_vals, y, c="#0f4c81", marker="o", s=46, label="Base training", zorder=4)
        ax.scatter(e_vals, y, c="#d95f02", marker="^", s=48, label="Expanded training", zorder=4)
        ax.grid(axis="x", alpha=0.26, linestyle="--")

    cov.set_yticks(y, list(HOLDOUTS.values()))
    cov.set(xlabel="Empirical coverage (%)", xlim=(54, 86), ylim=(-0.6, 2.6))
    wid.set(xlabel="Mean interval half-width (pp)", xlim=(10, 27))
    cov.set_title("a  Empirical coverage of nominal 80% intervals", loc="left", pad=7)
    wid.set_title("b  Mean half-width (shrinks after expansion)", loc="left", pad=7)
    cov.legend(ncol=3, loc="upper left", bbox_to_anchor=(0.0, -0.26))
    save_fig(fig, "fig5_multicorpus_and_conformal")


def img_to_data_uri(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def render_math(markdown_text: str) -> tuple[str, list[str]]:
    import os

    equations = list(re.finditer(r"(?ms)^\$\$\s*(.*?)\s*^\$\$[ \t]*$|\$([^$\n]+)\$", markdown_text))
    katex_module = os.environ.get("HEATDRAFT_KATEX_MODULE", "katex")
    renderer = (
        "const fs = require('fs'); const katex = require(process.argv[1]);"
        "const rows = JSON.parse(fs.readFileSync(0, 'utf8'));"
        "process.stdout.write(JSON.stringify(rows.map(([tex, displayMode]) => "
        "katex.renderToString(tex, {displayMode, output: 'mathml', throwOnError: true}))));"
    )
    inputs = [(match.group(1) or match.group(2), match.group(1) is not None) for match in equations]
    result = subprocess.run(
        ["node", "-e", renderer, katex_module],
        input=json.dumps(inputs), encoding="utf-8", capture_output=True, check=False,
    )
    if result.returncode:
        raise RuntimeError(f"KaTeX rendering failed: {result.stderr.strip()}")
    fragments = json.loads(result.stdout)
    index = 0
    number = 0
    for i, match in enumerate(equations):
        if match.group(1) is not None:
            number += 1
            fragments[i] = (
                f'<div class="equation-block">{fragments[i]}'
                f'<span class="eq-num">({number})</span></div>'
            )

    def placeholder(match):
        nonlocal index
        key = f"HEATDRAFTMATHTOKEN{index:04d}END"
        index += 1
        return key

    return re.sub(r"(?ms)^\$\$\s*(.*?)\s*^\$\$[ \t]*$|\$([^$\n]+)\$", placeholder, markdown_text), fragments


def build_html_and_pdf() -> None:
    import markdown

    raw = MANUSCRIPT_MD.read_text(encoding="utf-8")

    # Fix `&code&...&code&` artifact in S1 if present
    raw = re.sub(r"&code&([^&]+)&code&", r"`\1`", raw)

    # Extract title
    lines = raw.splitlines()
    title = lines[0].lstrip("# ").strip()
    body_md = "\n".join(lines[1:])

    # Insert Figure 1 architecture diagram right after the first paragraph of Section 2.1
    anchor = "The learned parameters enter the individual transport calculations described below."
    fig0_md = (
        f"{anchor}\n\n"
        "![Architecture comparison between feature-augmented direct regression and bounded parameter learning](figures_v2/fig0_architecture_diagram.png)\n\n"
        "**Figure 1.** Architectural comparison between (a) feature-augmented direct regression, where transport-derived descriptors are supplied as static inputs to an unconstrained ML regressor (e.g., Zhao et al., 2026) whose output is decoupled from the physical equations, and (b) HeatDraft's bounded transport-parameter learning, where tree ensembles (Extra Trees and XGBoost) predict bounded updates to 19 physical closure parameters across four boosting rounds using exact automatic-differentiation sensitivities ($s_{ij} = L_j\\,\\partial\\hat{R}_i / \\partial\\delta_{ij}$). **How to read:** Rather than adding an unconstrained black-box residual onto rejection, every prediction passes back through the six routed physical transport channels, defect floor, and film-theory concentration-polarization equations to compute $R_{\\mathrm{obs,ss}}$, ensuring that learned adjustments act only where the governing physics is locally sensitive."
    )
    if anchor in body_md:
        body_md = body_md.replace(anchor, fig0_md, 1)

    # Point figure paths to figures_v2/
    def upgraded_figure(match: re.Match) -> str:
        name = match.group(1)
        return f"](figures_v2/{name})" if (FIG_DIR / name).is_file() else match.group(0)

    body_md = re.sub(r"\]\(figures/([^\)]+)\)", upgraded_figure, body_md)

    # Inline math conversion before markdown
    body_md, math_fragments = render_math(body_md)

    # Convert markdown to HTML
    html_body = markdown.markdown(body_md, extensions=["tables", "fenced_code", "sane_lists"])
    html_body = re.sub(r"<p>(HEATDRAFTMATHTOKEN\d+END)</p>", r"\1", html_body)
    html_body = re.sub(
        r"HEATDRAFTMATHTOKEN(\d+)END",
        lambda match: math_fragments[int(match.group(1))],
        html_body,
    )

    html_body = re.sub(
        r"<table>(\s*<thead>\s*<tr>\s*<th>Class</th>\s*<th>Species charges)",
        r'<table class="speciation-states">\1',
        html_body,
        count=1,
    )

    # Embed all figures as base64 data URIs and wrap image + caption into <figure>
    def embed_img(match: re.Match) -> str:
        rel = match.group(1)
        alt = match.group(2) if match.lastindex >= 2 else ""
        img_path = PAPER_DIR / rel
        if img_path.exists():
            return f'<img src="{img_to_data_uri(img_path)}" alt="{alt}" />'
        return match.group(0)

    html_body = re.sub(r'<img alt="([^"]*)" src="([^"]+)"\s*/?>', lambda m: f'<img src="{img_to_data_uri(PAPER_DIR / m.group(2))}" alt="{m.group(1)}" />' if (PAPER_DIR / m.group(2)).exists() else m.group(0), html_body)

    # Wrap <p><img .../></p>\n<p><strong>Figure ...</strong>...</p> into <figure class="pub-figure">
    html_body = re.sub(
        r'<p>(<img [^>]+/>)</p>\s*<p>(<strong>Figure [^<]+</strong>.*?)</p>',
        r'<figure class="pub-figure">\1<figcaption>\2</figcaption></figure>',
        html_body,
        flags=re.S,
    )

    # Wrap Abstract section in a styled callout card
    html_body = re.sub(
        r'<h2>Abstract</h2>\s*(<p>.*?</p>)\s*(<p><strong>Keywords</strong>.*?</p>)',
        r'<section class="abstract-box"><div class="abstract-label">Abstract</div>\1<div class="keywords">\2</div></section>',
        html_body,
        count=1,
        flags=re.S,
    )

    # Wrap Table title + <table> in a keep-together div
    html_body = re.sub(
        r'<p>(<strong>Table [^<]+</strong>.*?)</p>\s*(<table>.*?</table>)',
        r'<div class="table-block"><p class="table-caption">\1</p>\2</div>',
        html_body,
        flags=re.S,
    )

    # Page break before Supporting Information

    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{title}</title>
<style>
  @page {{
    size: A4;
    margin: 18mm 17mm 19mm 17mm;
    @bottom-center {{
      content: counter(page);
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 8.5pt;
      color: #64748b;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Georgia", "Cambria", "Times New Roman", serif;
    font-variant-numeric: lining-nums;
    font-size: 9.8pt;
    line-height: 1.52;
    color: #1e293b;
    margin: 0;
    padding: 0;
  }}
  header.manuscript-header {{
    border-bottom: 2.2pt solid #0f4c81;
    padding-bottom: 10pt;
    margin-bottom: 14pt;
  }}
  .kicker {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 7.8pt;
    font-weight: 700;
    letter-spacing: 1.1pt;
    text-transform: uppercase;
    color: #0f4c81;
    margin-bottom: 5pt;
  }}
  h1.title {{
    font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
    font-size: 17.5pt;
    line-height: 1.22;
    font-weight: 700;
    color: #0f172a;
    margin: 0 0 6pt 0;
  }}
  .subtitle-meta {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 8.6pt;
    color: #475569;
    margin: 0;
  }}
  .abstract-box {{
    background: #f8fafc;
    border-left: 3.5pt solid #0f4c81;
    border-top: 0.5pt solid #e2e8f0;
    border-right: 0.5pt solid #e2e8f0;
    border-bottom: 0.5pt solid #e2e8f0;
    border-radius: 3pt;
    padding: 11pt 13pt 9pt 13pt;
    margin: 0 0 14pt 0;
    break-inside: avoid;
  }}
  .abstract-label {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 8.5pt;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.8pt;
    color: #0f4c81;
    margin-bottom: 5pt;
  }}
  .abstract-box p {{
    margin: 0 0 6pt 0;
    font-size: 9.3pt;
    line-height: 1.48;
  }}
  .keywords p {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 8.3pt;
    color: #475569;
    margin: 4pt 0 0 0;
  }}
  h2 {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 12.2pt;
    font-weight: 700;
    color: #0f4c81;
    border-bottom: 0.8pt solid #cbd5e1;
    padding-bottom: 2.5pt;
    margin: 16pt 0 7pt 0;
    break-after: avoid;
  }}
  h3 {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 10.3pt;
    font-weight: 700;
    color: #1e293b;
    margin: 11pt 0 4.5pt 0;
    break-after: avoid;
  }}
  p {{
    margin: 0 0 7.5pt 0;
    text-align: justify;
    hyphens: auto;
  }}
  ol, ul {{
    margin: 4pt 0 8pt 0;
    padding-left: 16pt;
  }}
  li {{
    margin-bottom: 4.5pt;
    text-align: left;
  }}
  p:has(code) {{
    text-align: left;
  }}
  code {{
    font-family: "Consolas", "Courier New", monospace;
    font-size: 8.2pt;
    background: #f1f5f9;
    padding: 0.8pt 3pt;
    border-radius: 2pt;
    color: #0f172a;
    overflow-wrap: anywhere;
  }}
  td code {{
    font-size: 7.2pt;
    white-space: nowrap;
    overflow-wrap: normal;
  }}
  .math {{
    font-family: "Cambria Math", "Georgia", serif;
    white-space: nowrap;
  }}
  .equation-block {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: #f8fafc;
    border: 0.5pt solid #e2e8f0;
    border-radius: 3pt;
    padding: 7pt 12pt;
    margin: 8pt 0 10pt 0;
    break-inside: avoid;
    font-family: "Cambria Math", "Georgia", serif;
    font-size: 10pt;
  }}
  .eq-content {{
    flex: 1;
    text-align: center;
  }}
  .eq-num {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 8.8pt;
    color: #64748b;
    margin-left: 10pt;
  }}
  .frac {{
    display: inline-flex;
    flex-direction: column;
    vertical-align: middle;
    text-align: center;
    margin: 0 2pt;
    font-size: 9.2pt;
  }}
  .frac .num {{
    border-bottom: 0.75pt solid #1e293b;
    padding: 0 3pt 1pt 3pt;
  }}
  .frac .den {{
    padding: 1pt 3pt 0 3pt;
  }}
  .big-paren {{
    font-size: 13pt;
    vertical-align: middle;
  }}
  figure.pub-figure {{
    margin: 10pt 0 12pt 0;
    padding: 8pt 8pt 6pt 8pt;
    background: #ffffff;
    border: 0.6pt solid #e2e8f0;
    border-radius: 4pt;
    break-inside: avoid;
    text-align: center;
  }}
  figure.pub-figure img {{
    max-width: 100%;
    height: auto;
    display: block;
    margin: 0 auto 6pt auto;
  }}
  figure.pub-figure img[alt^="Implemented temperature, speciation"],
  figure.pub-figure img[alt^="Computed membrane compaction"] {{
    width: 92%;
    margin-inline: auto;
  }}
  figure.pub-figure figcaption {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 8.2pt;
    line-height: 1.42;
    color: #334155;
    text-align: left;
    border-top: 0.5pt solid #f1f5f9;
    padding-top: 5pt;
  }}
  .table-block {{
    margin: 10pt 0 12pt 0;
    break-inside: avoid;
  }}
  .table-caption {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 8.4pt;
    line-height: 1.38;
    color: #1e293b;
    margin: 0 0 4pt 0;
    text-align: left;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 8.0pt;
    line-height: 1.32;
  }}
  thead tr {{
    border-top: 1.4pt solid #0f4c81;
    border-bottom: 0.9pt solid #0f4c81;
    background: #f1f5f9;
  }}
  th {{
    padding: 4.5pt 5pt;
    font-weight: 700;
    color: #0f172a;
    text-align: left;
  }}
  th[align="right"], td[align="right"] {{ text-align: right; }}
  td {{
    padding: 3.6pt 5pt;
    border-bottom: 0.4pt solid #e2e8f0;
    color: #1e293b;
  }}
  tbody tr:nth-child(even) {{
    background: #f8fafc;
  }}
  tbody tr:last-child {{
    border-bottom: 1.2pt solid #0f4c81;
  }}
  a {{
    color: #0f4c81;
    text-decoration: none;
  }}
  math[display="block"] {{
    margin: 0.4em 0;
    font-size: 0.92em;
  }}
  .equation-block {{
    break-inside: avoid;
  }}
  .speciation-states {{ break-inside: avoid; }}
  h4 {{
    break-after: avoid;
    margin-bottom: 0.3em;
  }}
</style>
</head>
<body>
  <header class="manuscript-header">
    <h1 class="title">{title}</h1>
  </header>
  {html_body}
</body>
</html>
"""
    OUT_HTML.write_text(full_html, encoding="utf-8")

    cmd = [
        str(EDGE_EXE),
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={OUT_PDF}",
        OUT_HTML.as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not OUT_PDF.exists():
        raise RuntimeError(f"Edge PDF export failed (code {res.returncode}): {res.stderr}")
    print(f"PDF written: {OUT_PDF} ({OUT_PDF.stat().st_size:,} bytes)")


def main() -> None:
    m9 = json.loads((ROOT / "runs/m9_coupled_tree_v24/metrics.json").read_text(encoding="utf-8"))
    m9b = json.loads((ROOT / "runs/m9b_expanded_corpus_v24/metrics.json").read_text(encoding="utf-8"))
    print("Generating upgraded 400-DPI figures...")
    make_fig0_architecture()
    make_fig1_corpus_and_bands(m9)
    make_fig2_grouped_cv(m9)
    make_fig3_training_comparisons(m9, m9b)
    make_fig4_transport_diagnostics(m9, m9b)
    make_fig5_interval_coverage(m9, m9b)
    print(f"All 6 figures written to {FIG_DIR}")
    build_html_and_pdf()


if __name__ == "__main__":
    main()

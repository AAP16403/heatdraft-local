"""Data and model-response figures for the manuscript. Run: python -X utf8 paper/figures.py [name ...]"""
from __future__ import annotations
import json, sys, warnings
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches as mp
from matplotlib.colors import LinearSegmentedColormap, LightSource, Normalize
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
from heatdraft.closures.empirical import LiteratureClosures
from heatdraft.data.loaders import load_nature_dataset
from heatdraft.engine import SequentialMembraneEngine, dataframe_to_batch
from heatdraft.routing.router import RegimeRouter

OUT = ROOT / "paper" / "figures_v3"
from paper import analysis as an
RUN = an.RUN
INK, MUTE, GRID = "#1d2733", "#5b6672", "#e4e7eb"
# one colour per model, used in every figure
REF, HD, HD0, XGB, XGBW, RF, ADD, MLP = ("ZeroCorrection", "V24_Coupled_Ens_g0.45", "V24_Coupled_Ens_g0.0", "FAIR_XGBoost",
    "FAIR_XGBoost_5BandW", "FAIR_RandomForest", "FAIR_UnconstrainedHybrid", "FAIR_BlackBoxMLP")
M = {REF: ("Unfitted model", "#6b7480", "s"), HD: ("HeatDraft (γ = 0.45)", "#257de0", "o"),
     HD0: ("HeatDraft (γ = 0)", "#84b9f3", "o"), XGB: ("XGBoost", "#f47230", "^"), XGBW: ("Band-weighted XGBoost", "#b84c12", "v"),
     RF: ("Random forest", "#008a17", "D"), ADD: ("Additive network", "#c2468d", "X"),
     MLP: ("Neural network", "#8a94a0", "P"), "TreeResidual_g0.45": ("Additive trees", "#9c86ee", "P"),
     "MatchedAdditive": ("Matched additive", "#4a2fc0", "h")}
TREE, MATCH = "TreeResidual_g0.45", "MatchedAdditive"
BANDS = ("<20", "20–40", "40–60", "60–80", "80–100")
BLUES = LinearSegmentedColormap.from_list("b", ["#e8f2fe", "#9dc8f7", "#338ced", "#1757ac", "#0b2f62"])
DIV = LinearSegmentedColormap.from_list("d", ["#1757ac", "#84b9f3", "#f2f2f2", "#f3a08c", "#c22f30"])
plt.rcParams.update({
    "font.family": "Segoe UI", "font.size": 8.6, "mathtext.fontset": "stixsans", "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": MUTE, "ytick.color": MUTE, "axes.edgecolor": "#aab2bb", "axes.linewidth": 0.7, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 9.2, "axes.titleweight": "semibold", "axes.titlelocation": "left",
    "legend.frameon": False, "legend.fontsize": 7.8, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=330, facecolor="white", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def run(df):
    """The unfitted model: HeatDraft with every learned coordinate at zero."""
    from paper.sensitivity import predict
    return predict(df)


def template(d, name, mem):
    return d[(d.compound_name.str.lower() == name.lower()) & (d.membrane_name == mem)].iloc[0].copy()


def frame(row, **cols):
    n = len(next(iter(cols.values())))
    f = pd.DataFrame([row.to_dict()] * n)
    for k, v in cols.items():
        f[k] = v
    return f


def ana():
    return json.loads((ROOT / "paper" / "analysis.json").read_text(encoding="utf-8"))


def surf(ax, X, Y, Z, cmap=BLUES, lim=(0, 100), base=0):
    norm = Normalize(*lim)
    rgb = cmap(norm(Z))
    ax.plot_surface(X, Y, Z, facecolors=rgb, rstride=1, cstride=1, linewidth=0, antialiased=True, shade=False)
    s = max(1, len(X) // 12)
    ax.plot_wireframe(X, Y, Z, rstride=s, cstride=s, color="white", linewidth=0.45, alpha=0.75)
    ax.set_zlim(base, 100)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.set_pane_color((1, 1, 1, 0))
        a._axinfo["grid"].update(color="#dfe3e8", linewidth=0.5)
        a.line.set_color("#aab2bb")
    ax.tick_params(labelsize=7, pad=-1.5)


# ------------------------------------------------------------------ calculation chain and learning loop
def fig_chain():
    fig, ax = plt.subplots(figsize=(7.4, 3.75))
    ax.set(xlim=(0, 100), ylim=(0, 52))
    ax.axis("off")
    st = [("0", "Identity\nand units"), ("1", "Fluid and\nsolute size"), ("2", "Speciation,\nscreening"), ("3", "Pore and\ncharge"),
          ("4", "Water flux,\nwall load"), ("5", "Route\nweights"), ("6", "Intrinsic\npassage"), ("7", "Film\ncorrection"), ("8", "Sorption\ntransient")]
    w, g = 9.6, 1.45
    xs = [0.2 + i * (w + g) for i in range(9)]
    fills = ["#eef1f4"] * 3 + ["#dcebfd"] * 2 + ["#eef1f4", "#dcebfd"] + ["#eef1f4"] * 2
    for x, (k, t), f in zip(xs, st, fills):
        ax.add_patch(mp.FancyBboxPatch((x, 25), w, 10.5, boxstyle="round,pad=0,rounding_size=0.9", fc=f, ec="#9aa6b2", lw=0.8))
        ax.text(x + w / 2, 33.4, f"Stage {k}", ha="center", va="center", fontsize=7, color=MUTE)
        ax.text(x + w / 2, 28.8, t, ha="center", va="center", fontsize=7.2, linespacing=1.15)
    arr = dict(arrowstyle="-|>", mutation_scale=8, lw=1.0, shrinkA=0, shrinkB=0)
    for a in xs[:-1]:
        ax.add_patch(mp.FancyArrowPatch((a + w, 30.2), (a + w + g, 30.2), color="#5b6672", **arr))
    ax.text(0.2, 49.6, "Recorded inputs", fontsize=8.2, fontweight="semibold")
    ax.text(0.2, 46.6, "structure, membrane, pH, pressure or flux, ionic strength, temperature, cross-flow, time", fontsize=7.7, color=MUTE)
    for i in (0, 1, 2, 3, 4, 8):
        ax.add_patch(mp.FancyArrowPatch((xs[i] + w / 2, 45.0), (xs[i] + w / 2, 35.8), color="#b5bec8", **{**arr, "lw": 0.8}))
    # learned closures
    blue = "#1f6fc9"
    ax.add_patch(mp.FancyBboxPatch((14, 11.2), 70.5, 8.3, boxstyle="round,pad=0,rounding_size=0.9", fc="white", ec=blue, lw=1.1))
    ax.text(49.25, 17.2, "19 bounded coordinates $d_j$", ha="center", va="center", fontsize=8.2, fontweight="semibold", color="#134c8c")
    ax.text(49.25, 13.6, "membrane (3)  ·  solute size (3)  ·  electrostatics (6)  ·  partition, diffusion, mass transfer (7)",
            ha="center", va="center", fontsize=7.3, color=INK)
    for i in (3, 4, 6):
        ax.add_patch(mp.FancyArrowPatch((xs[i] + w / 2, 19.7), (xs[i] + w / 2, 24.7), color=blue, **arr))
    ax.add_patch(mp.FancyBboxPatch((14, 0.6), 31, 7.0, boxstyle="round,pad=0,rounding_size=0.9", fc="#f4f9ff", ec=blue, lw=0.9))
    ax.text(29.5, 4.1, "Extra Trees + XGBoost\nfit the targets from descriptors", ha="center", va="center", fontsize=7.5)
    ax.add_patch(mp.FancyBboxPatch((54, 0.6), 45.5, 7.0, boxstyle="round,pad=0,rounding_size=0.9", fc="#f4f9ff", ec=blue, lw=0.9))
    ax.text(76.75, 4.1, "Training only: error $e_i$ and sensitivities $\\partial\\hat R_i/\\partial\\delta_{ij}$\ngive a damped target for each coordinate",
            ha="center", va="center", fontsize=7.5)
    ax.add_patch(mp.FancyArrowPatch((54, 4.1), (45.2, 4.1), color=blue, **arr))
    ax.add_patch(mp.FancyArrowPatch((29.5, 7.8), (29.5, 11.0), color=blue, **arr))
    ax.add_patch(mp.FancyArrowPatch((xs[8] + w / 2, 24.8), (xs[8] + w / 2, 7.9), color=blue, linestyle="--", **arr))
    ax.text(xs[8] + w / 2 - 1.0, 21.6, r"$\hat R$ vs. observed", fontsize=7.5, color="#134c8c", ha="right")
    save(fig, "f0_chain")


# ------------------------------------------------------------------ 3D response surfaces of the reference model
def fig_response():
    d = load_nature_dataset(validate=True)
    fig = plt.figure(figsize=(7.5, 4.7))
    n = 45
    t = template(d, "Bromoacetic acid", "NF270")
    t["zeta_mV"] = np.nan
    pH, lI = np.meshgrid(np.linspace(2, 10, n), np.linspace(0, 2.7, n))
    Z1 = run(frame(t, ph=pH.ravel(), ionic_strength_mol_m3=10 ** lI.ravel())).rejection_pct.numpy().reshape(n, n)
    t = template(d, "Caffeine", "NF270")
    P, u = np.meshgrid(np.linspace(1, 25, n), np.linspace(0.05, 1.0, n))
    f = frame(t, pressure_pa=P.ravel() * 1e5, crossflow_u_m_s=u.ravel())
    f["cell_type"] = "crossflow_flat"
    Z2 = run(f).rejection_pct.numpy().reshape(n, n)
    re, rp = np.meshgrid(np.linspace(0.18, 0.62, n), np.linspace(0.26, 0.60, n))
    f = frame(t, rp_registry_m=rp.ravel() * 1e-9)
    kT = 1.380649e-23 * 298.15 / (6 * np.pi * 8.90e-4)
    f["d_bulk_25_m2_s"] = kT / (re.ravel() * 1e-9)
    f["asphericity"] = 1.0
    f["pressure_pa"] = 5e5
    Z3 = run(f).rejection_pct.numpy().reshape(n, n)
    print("surface ranges", [(round(z.min(), 1), round(z.max(), 1)) for z in (Z1, Z2, Z3)])
    ob1 = d[(d.compound_name.str.lower() == "bromoacetic acid") & (d.membrane_name == "NF270")]
    ob3 = d[(d.compound_name.str.lower() == "caffeine") & (d.membrane_name == "NF270")].groupby("reference").agg(p=("pressure_pa", "mean"), R=("rejection_frac", "mean"))
    print("observed on the maps", ob1[["ph", "pressure_pa", "rejection_frac"]].values.tolist(), ob3.values.tolist())
    OBS = ((ob1.ph.to_numpy(), np.full(len(ob1), 1.0), 100 * ob1.rejection_frac.to_numpy()), ((), (), ()), (ob3.p.to_numpy() / 1e5, np.full(len(ob3), 0.5), 100 * ob3.R.to_numpy()))
    spec = ((pH, lI, Z1, "a  Charged solute", "pH", "Ionic strength (mM)", (24, -128)),
            (re, rp, Z3, "b  Neutral solute size", "$r_e$ (nm)", "$r_p$ (nm)", (24, -140)),
            (P, u, Z2, "c  Operating conditions", "Pressure (bar)", "Cross-flow (m s$^{-1}$)", (24, -128)))
    for i, (X, Y, Z, ti, xl, yl, view) in enumerate(spec):
        ax = fig.add_axes([0.022 + 0.333 * i, 0.44, 0.305, 0.54], projection="3d")
        surf(ax, X, Y, Z)
        ax.view_init(*view)
        ax.set_box_aspect((1, 1, 0.82), zoom=0.90)
        ax.set_xlabel(xl.split(" (")[0], labelpad=-7, fontsize=8)
        ax.set_ylabel(yl.split(" (")[0], labelpad=-6, fontsize=8)
        ax.set_zlabel("Rejection (%)", labelpad=-5, fontsize=8)
        ax.zaxis.set_rotate_label(False)
        ax.zaxis.label.set_rotation(90)
        c = fig.add_axes([0.062 + 0.333 * i, 0.085, 0.255, 0.31])
        c.contourf(X, Y, Z, levels=np.arange(0, 101, 10), cmap=BLUES, vmin=0, vmax=100)
        cs = c.contour(X, Y, Z, levels=[40, 60, 80, 90] if i == 0 else [20, 40, 60, 80, 90], colors="white", linewidths=0.8)
        for t_ in c.clabel(cs, fmt="%d%%", fontsize=7, colors="white", manual=[(18, 0.72), (19, 0.21)] if i == 2 else False):
            t_.set_fontweight("semibold")
        c.set_xlabel(xl, fontsize=8.2, labelpad=1.5)
        c.set_ylabel(yl, fontsize=8.2, labelpad=1.5)
        ob = OBS[i]
        if len(ob[0]):
            c.scatter(ob[0], ob[1], c=ob[2], cmap=BLUES, vmin=0, vmax=100, s=34, edgecolor="#e2703a", linewidth=1.3, zorder=5, clip_on=False)
        for q_ in (ax, c):
            if i == 0:
                q_.set_yticks([0, 1, 2], ["1", "10", "100"])
            if i == 1:
                q_.set_yticks([0.3, 0.4, 0.5, 0.6]); q_.set_xticks([0.2, 0.3, 0.4, 0.5, 0.6])
            if i == 2:
                q_.set_yticks([0.2, 0.6, 1.0])
        fig.text(0.012 + 0.333 * i, 0.965, ti, fontsize=9.2, fontweight="semibold")
    save(fig, "f5_response3d")


# ------------------------------------------------------------------ pore-size distribution
def fig_psd():
    from heatdraft.physics.transport import dechadilok_deen, psd_hindered_pore_passage
    s, rp0 = np.log(1.30), 0.42
    lams = np.array([0.6, 0.8, 1.0, 1.2, 1.4])
    r = np.linspace(0.12, 1.15, 400)
    g = np.exp(-0.5 * (np.log(r / rp0) / s) ** 2) / (r * s * np.sqrt(2 * np.pi))
    flow = g * r ** 4
    flow /= np.trapezoid(flow, r)
    J, dxe, mu = 30 / 3.6e6, 6e-7, 8.90e-4
    kT = 1.380649e-23 * 298.15 / (6 * np.pi * mu)
    u2, u4 = np.exp(2 * s * s), np.exp(8 * s * s)
    fig = plt.figure(figsize=(7.4, 2.9))
    ax = fig.add_axes([0.075, 0.145, 0.42, 0.76])
    cols = BLUES(np.linspace(0.95, 0.35, len(lams)))

    def pas(lam_i, re, v):
        x = torch.tensor(np.clip(lam_i, 0, None))
        _, kd, kc, _ = dechadilok_deen(x)
        kd, kc = kd.numpy(), kc.numpy()
        phi = np.clip(1 - lam_i, 0, None) ** 2
        pe = kc * v * dxe / (kd * kT / (re * 1e-9))
        return np.clip(kc * phi / np.maximum(1 - (1 - kc * phi) * np.exp(-np.minimum(pe, 50)), 1e-12), 0, 1)
    ax.fill_between(r, flow, color="#e3e7ec", lw=0, label="all water")
    for lam, c in zip(lams, cols):
        re = lam * rp0
        y = flow * pas(re / r, re, J * (r / rp0) ** 2 * u2 / u4)
        ax.plot(r, y, color=c, lw=1.8, label=f"$\\lambda$ = {lam:.1f}")
    ax.axvline(rp0, color="#8a94a0", lw=0.9, ls=":")
    ax.text(rp0 - 0.012, flow.max() * 0.97, "median\npore", ha="right", va="top", fontsize=7.4, color=MUTE)
    ax.set(xlim=(0.2, 1.1), ylim=(0, flow.max() * 1.03), xlabel="Pore radius $r$ (nm)", ylabel="Flow-weighted density (nm$^{-1}$)")
    ax.grid(axis="y")
    ax.legend(loc="upper right")
    ax.set_title("a  Solute carried by each pore size")
    b = fig.add_axes([0.585, 0.145, 0.405, 0.76])
    lam = np.linspace(0.1, 1.8, 120)
    tt = lambda x: torch.tensor(np.broadcast_to(x, lam.shape).copy())
    out = {}
    for sig, c, ls in ((1.02, "#6b7480", "--"), (1.20, "#84b9f3", "-"), (1.30, "#257de0", "-"), (1.40, "#0e3d7e", "-")):
        p = psd_hindered_pore_passage(tt(lam * rp0 * 1e-9), tt(rp0 * 1e-9), tt(sig), tt(1.0), tt(J), tt(dxe), torch.tensor(kT / (lam * rp0 * 1e-9)), mode="enp").numpy()
        out[sig] = p
        b.plot(lam, 100 * (1 - p), color=c, ls=ls, lw=1.8, label="nearly uniform" if sig == 1.02 else f"$\\sigma^*$ = {sig:.2f}")
    print("PSD intrinsic rejection at lam 0.8/1.0/1.2:", {k: [round(100 * (1 - np.interp(x, lam, v)), 1) for x in (0.8, 1.0, 1.2)] for k, v in out.items()})
    b.axvline(1, color="#c3cad2", lw=0.8)
    b.text(1.02, 4, "solute = median pore", fontsize=7.4, color=MUTE)
    b.set(xlabel=r"$\lambda = r_e/r_p$", ylabel="Intrinsic rejection (%)", xlim=(0.1, 1.8), ylim=(0, 101))
    b.grid(axis="y")
    b.legend(loc="lower right", bbox_to_anchor=(1.0, 0.10))
    b.set_title("b  Effect of the spread on rejection")
    save(fig, "f6_psd3d")


# ------------------------------------------------------------------ observations against the size surface
def fig_landscape():
    d = load_nature_dataset(validate=True)
    o = run(d)
    d["re"], d["z"], d["R"] = o.ledger["r_eff"].numpy() * 1e9, o.ledger["z_bar"].numpy(), 100 * d.rejection_frac
    q = d[(d.membrane_class != "RO") & (d.z.abs() < 0.1) & (~d.is_pfas.astype(bool))].copy()
    t = template(d, "Caffeine", "NF270")
    n = 40
    re, rp = np.meshgrid(np.linspace(0.16, 0.62, n), np.linspace(0.33, 0.53, n))
    f = frame(t, rp_registry_m=rp.ravel() * 1e-9)
    f["d_bulk_25_m2_s"] = 1.380649e-23 * 298.15 / (6 * np.pi * 8.90e-4) / (re.ravel() * 1e-9)
    f["asphericity"] = 1.0
    f["pressure_pa"] = float(q.pressure_pa.median())
    Z = run(f).rejection_pct.numpy().reshape(n, n)
    q["rp"] = q.rp_registry_m * 1e9
    from scipy.interpolate import RegularGridInterpolator
    fi = RegularGridInterpolator((rp[:, 0], re[0]), Z, bounds_error=False, fill_value=None)
    q["dev"] = q.R - fi(q[["rp", "re"]].to_numpy())
    print("landscape n", len(q), "above", (q.dev > 10).sum(), "below", (q.dev < -10).sum(), "within", (q.dev.abs() <= 10).sum(), "P", q.pressure_pa.median() / 1e5)
    fig = plt.figure(figsize=(7.4, 3.45))
    ax = fig.add_axes([0.0, 0.0, 0.56, 1.0], projection="3d")
    ax.plot_surface(re, rp, Z, color="#9dc8f7", alpha=0.34, linewidth=0, shade=False)
    ax.plot_wireframe(re, rp, Z, rstride=5, cstride=5, color="#338ced", linewidth=0.5, alpha=0.7)
    q = q[(q.re < 0.63) & (q.rp < 0.54)]
    rng = np.random.default_rng(0)
    grp = ((q.dev.abs() <= 10, "#8a94a0", "within 10 pp"), (q.dev > 10, "#257de0", "observed higher"), (q.dev < -10, "#d1483f", "observed lower"))
    for m, c, l in grp:
        x = q[m]
        ax.scatter(x.re, x.rp + rng.uniform(-.004, .004, len(x)), x.R, s=9, color=c, edgecolor="white", linewidth=0.25, depthshade=False, label=f"{l} ({len(x)})")
    ax.view_init(20, -56)
    ax.set_box_aspect((1.15, 1, 0.8), zoom=0.95)
    ax.set_xlabel("$r_e$ (nm)", labelpad=-5)
    ax.set_ylabel("$r_p$ (nm)", labelpad=-4)
    ax.set_zlabel("Rejection (%)", labelpad=-6)
    ax.set_zlim(0, 100)
    ax.set_yticks([0.35, 0.40, 0.45, 0.50])
    ax.tick_params(labelsize=7, pad=-2)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.set_pane_color((1, 1, 1, 0))
        a._axinfo["grid"].update(color="#dfe3e8", linewidth=0.5)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.93), handletextpad=0.1)
    fig.text(0.015, 0.95, "a  Neutral solutes on NF membranes", fontsize=9.2, fontweight="semibold")
    from heatdraft.data.loaders import load_pfas_external_dataset
    from heatdraft.data.open_loaders import load_est_inorg_ions_dataset, load_est_single_salt_dataset, load_est_trocs_dataset, load_zenodo_2025_dataset
    sets = (("Primary organics", d), ("Wang organics", load_est_trocs_dataset(nature_df=d)), ("Jeong mixed ions", load_est_inorg_ions_dataset()),
            ("Jeong single salts", load_est_single_salt_dataset()), ("Tomsovic PFAS", load_pfas_external_dataset(uncensored_only=True, verify_sha256=True)),
            ("Šurlan CECs", load_zenodo_2025_dataset().query("rejection_frac > 0")))
    b = fig.add_axes([0.70, 0.15, 0.295, 0.70])
    ramp = ["#a32c25", "#e08a72", "#e9d9c9", "#9dc8f7", "#1757ac"]
    for i, (nme, x) in enumerate(sets):
        y = 100 * pd.to_numeric(x["rejection_frac"], errors="coerce").dropna().to_numpy()
        h = np.histogram(np.clip(y, 0, 100), bins=[0, 20, 40, 60, 80, 100.01])[0] / len(y) * 100
        L = 0
        for k in range(5):
            b.barh(i, h[k], left=L, color=ramp[k], height=0.68, edgecolor="white", linewidth=0.9, label=BANDS[k] + "%" if i == 0 else None)
            L += h[k]
        b.text(100 - h[4] / 2, i, f"{h[4]:.0f}%", color="white", ha="center", va="center", fontsize=7.6)
    b.set_yticks(range(6), [f"{nme}\n({len(x):,})" for nme, x in sets], fontsize=7.6, color=INK)
    b.invert_yaxis()
    b.set(xlim=(0, 100), xlabel="Share of observations (%)")
    b.spines["left"].set_visible(False)
    b.tick_params(axis="y", length=0)
    b.legend(ncol=5, loc="lower right", bbox_to_anchor=(1.03, 0.985), handlelength=0.8, columnspacing=0.7, handletextpad=0.3, fontsize=7)
    fig.text(0.575, 0.95, "b  Rejection bands by source", fontsize=9.2, fontweight="semibold")
    save(fig, "f7_landscape3d")


# ------------------------------------------------------------------ results
PROT = (("membrane_lomo", "New membranes"), ("reference", "New studies"), ("molecule", "New molecules"))


def fig_paired():
    A = ana()["cv"]
    keys = [REF, MATCH, TREE, ADD, XGB, XGBW, RF]
    fig, ax = plt.subplots(2, 3, figsize=(7.4, 4.7), sharex="row", sharey=True, layout="constrained")
    for j, (p, t) in enumerate(PROT):
        for i, fld in enumerate(("hd_minus_this", "low_band")):
            a = ax[i, j]
            for y, k in enumerate(keys[::-1]):
                q, c = A[p][k][fld], M[k][1]
                sig = q["hi"] < 0 or q["lo"] > 0
                a.plot([q["lo"], q["hi"]], [y, y], color=c, lw=2.0, solid_capstyle="round")
                a.plot(q["diff"], y, M[k][2], ms=6, mfc=c if sig else "white", mec=c, mew=1.4)
            a.axvline(0, color="#8a94a0", lw=0.9)
            a.set_yticks(range(len(keys)), [M[k][0] for k in keys[::-1]], color=INK)
            a.tick_params(axis="y", length=0)
            a.grid(axis="x")
            a.spines["left"].set_visible(False)
            a.set_ylim(-0.6, len(keys) - 0.4)
            a.set_title(f"{'abcdef'[3 * i + j]}  {t}" + ("" if i == 0 else ", <20%"))
    fig.supxlabel("MAE of HeatDraft minus MAE of comparator (pp)", fontsize=8.6)
    save(fig, "f8_paired")


def fig_bands():
    A = ana()["cv"]
    keys = [REF, HD, MATCH, TREE, ADD, XGB, XGBW, RF]
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 3.0), sharey=True, layout="constrained")
    n = {"membrane_lomo": (90, 84, 93, 172, 909)}
    for a, (p, t) in zip(ax, PROT):
        Z = np.array([A[p][k]["bands"] for k in keys])
        im = a.imshow(Z, cmap=BLUES, vmin=5, vmax=42, aspect="auto")
        best = Z.argmin(0)
        for i in range(len(keys)):
            for j in range(5):
                a.text(j, i, f"{Z[i, j]:.1f}", ha="center", va="center", fontsize=7.6, color="white" if Z[i, j] > 21 else INK,
                       fontweight="bold" if best[j] == i else "normal")
        nn = n.get(p, (107, 99, 115, 202, 978))
        a.set_xticks(range(5), [f"{b}\n{m}" for b, m in zip(BANDS, nn)], fontsize=7)
        a.set_yticks(range(len(keys)), [M[k][0] for k in keys], color=INK)
        a.tick_params(length=0)
        for sp in a.spines.values():
            sp.set_visible(False)
        a.set_xticks(np.arange(-.5, 5), minor=True)
        a.set_yticks(np.arange(-.5, len(keys)), minor=True)
        a.grid(which="minor", color="white", lw=1.6)
        a.tick_params(which="minor", length=0)
        a.set_title(t)
    ax[1].set_xlabel("Observed rejection band (%) and number of observations")
    fig.colorbar(im, ax=ax, shrink=0.9, pad=0.01, label="MAE (pp)").outline.set_visible(False)
    save(fig, "f9_bands")


def fig_data():
    A = ana()
    H, cur, n = A["holdout"], A["curve"]["models"], A["curve"]["studies"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.5), width_ratios=(1, 1.25), layout="constrained")
    x = [n["25"], n["50"], 46.4]
    for k, dx in ((REF, 0), (HD, 0), (TREE, .5), (MATCH, -.5), (XGB, .9), (RF, -.9)):
        v = [cur[k][f] for f in ("25", "50", "100")]
        xx = np.array(x) + dx
        a.plot(xx, [q["mean"] for q in v], color=M[k][1], marker=M[k][2], ms=5, lw=1.8, ls="--" if k == REF else "-", label=M[k][0], mec="white", mew=0.6)
        if k != REF:
            a.vlines(xx, [q["lo"] for q in v], [q["hi"] for q in v], color=M[k][1], lw=1, alpha=0.75)
    a.set(xlabel="Training studies per fold", ylabel="MAE on new studies (pp)", xticks=[round(q) for q in x])
    a.grid(axis="y")
    a.legend(loc="upper right", fontsize=7.2)
    a.set_title("a  Fewer training studies")
    yl, yt, y = [], [], 0
    for h, t in (("ions", "Ions"), ("pfas", "PFAS"), ("cec", "CECs")):
        for p in ("base", "expanded"):
            v = np.array(H[h][p][HD]["seeds"])
            b.plot([v.min(), v.max()], [y, y], color="#b6d5f8", lw=5, solid_capstyle="round", zorder=1)
            b.plot(v, [y] * len(v), "o", ms=3.6, color=M[HD][1], mec="white", mew=0.4, zorder=3, label="HeatDraft, five fits" if y == 0 else None)
            b.plot([v.mean()] * 2, [y - .3, y + .3], color="#0e3d7e", lw=1.8, zorder=4)
            for k, dy in ((XGB, -.3), (RF, .3), (MATCH, -.3), (TREE, .3)):
                b.plot(H[h][p][k]["mae"], y + dy, M[k][2], ms=5, color=M[k][1], mec="white", mew=0.5, zorder=5, label=M[k][0] if y == 0 else None)
            b.plot(H[h][p][REF]["mae"], y, "s", ms=6, mfc="white", mec=INK, mew=1.1, zorder=2, label="Unfitted model" if y == 0 else None)
            yl.append(f"{t}, {p}"); yt.append(y)
            y += 1
        y += 0.6
    b.set_yticks(yt, yl, color=INK)
    b.invert_yaxis()
    b.tick_params(axis="y", length=0)
    b.spines["left"].set_visible(False)
    b.grid(axis="x")
    b.set(xlabel="MAE on withheld studies (pp)")
    b.legend(loc="upper center", bbox_to_anchor=(0.42, -0.17), ncol=3, fontsize=7.2, columnspacing=1.0, handletextpad=0.2)
    b.set_title("b  Transfer with two training pools")
    save(fig, "f10_data")


COORD = ("pore radius", "pore-size spread", "defect passage", "solute size, neutral", "solute size, charged", "solute size, PFAS", "charge, repelled",
         "charge, attracted", "counter-ion factor", "permittivity, charged", "PFAS charge", "PFAS permittivity", "RO partition $K_m$",
         "RO diffusivity $D_m$", "wall affinity, neutral", "wall affinity, charged", "PFAS affinity", "polymer path, NF", "mass transfer")


def fig_learned():
    from heatdraft.closures import coupled_tree_closures as ctc
    d = load_nature_dataset(validate=True)
    z = np.load(RUN / "cv_reference.npz")
    te = d.iloc[z["row"]].reset_index(drop=True)
    b, deltas = dataframe_to_batch(te), z["delta"]
    f = lambda D: ctc._eval_engine_with_delta(b, D)[0]
    r0, fulls = f(np.zeros_like(deltas[0])), [f(q) for q in deltas]
    alone, drop = np.zeros((len(deltas), 19)), np.zeros((len(deltas), 19))
    for i, (delta, full) in enumerate(zip(deltas, fulls)):
        for j in range(19):
            D = np.zeros_like(delta); D[:, j] = delta[:, j]
            alone[i, j] = np.abs(f(D) - r0).mean()
            D = delta.copy(); D[:, j] = 0
            drop[i, j] = np.abs(f(D) - z["y"]).mean() - np.abs(full - z["y"]).mean()
    dlo, dhi = drop.min(0), drop.max(0)
    alone, drop = alone.mean(0), drop.mean(0)
    full = np.mean(fulls, axis=0)
    print("shift per fit: mean", [round(float(np.abs(q - r0).mean()), 2) for q in fulls], "median", [round(float(np.median(np.abs(q - r0))), 2) for q in fulls])
    print("removal range", {COORD[j]: (round(float(dlo[j]), 2), round(float(dhi[j]), 2)) for j in np.argsort(-alone)[:12]})
    o = np.argsort(-alone)[:12][::-1]
    print("alone", {COORD[j]: (round(alone[j], 2), round(drop[j], 2)) for j in o[::-1]}, "mean |R-R0|", np.abs(full - r0).mean().round(2), "median", np.median(np.abs(full-r0)).round(2))
    fig, (a, c, e) = plt.subplots(1, 3, figsize=(7.4, 3.1), width_ratios=(1, 0.8, 1.05), layout="constrained")
    y = np.arange(len(o))
    a.barh(y, alone[o], color="#257de0", height=0.62)
    a.set_yticks(y, [COORD[j] for j in o], color=INK)
    a.set(xlabel="Mean shift alone (pp)")
    a.set_title("a  Size of each correction")
    c.barh(y, drop[o], color=np.where(drop[o] >= 0, "#257de0", "#d1483f"), height=0.62)
    c.hlines(y, dlo[o], dhi[o], color=INK, lw=0.9)
    c.axvline(0, color="#8a94a0", lw=0.9)
    c.set_yticks([])
    c.set(xlabel="MAE rise if removed (pp)")
    c.set_title("b  Value on new studies")
    for q in (a, c):
        q.grid(axis="x"); q.spines["left"].set_visible(False); q.tick_params(axis="y", length=0)
    sh = full - r0
    hb = e.hexbin(r0, sh, gridsize=26, cmap=BLUES, mincnt=1, bins="log", linewidths=0.2)
    e.axhline(0, color="#8a94a0", lw=0.9)
    e.set(xlabel="Rejection before correction (%)", ylabel="Shift from all corrections (pp)", xlim=(-2, 102))
    e.set_title("c  Where corrections act")
    fig.colorbar(hb, ax=e, label="Observations", pad=0.02).outline.set_visible(False)
    save(fig, "f11_learned")


def fig_between():
    d = load_nature_dataset(validate=True)
    d["R"] = 100 * d.rejection_frac
    u = an.near_identical(d)
    u["half"] = u.gap / 2
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.8), width_ratios=(1, 1), layout="constrained")
    ecdf = lambda x: (np.r_[0, np.sort(x)], np.arange(0, len(x) + 1) / len(x) * 100)
    for x, c, l in ((u.half, INK, "half the difference\nbetween two studies"), (u.err, M[HD][1], "HeatDraft error,\nsame observations")):
        a.step(*ecdf(x), where="post", color=c, lw=1.9, label=l)
        a.axvline(x.mean(), color=c, lw=0.9, ls=":")
        a.text(x.mean() + 0.6, 3 if x.mean() > 10 else 93, f"mean {x.mean():.1f}", fontsize=7.6, color=INK)
    a.set(xlabel="Mean absolute error over a pair (pp)", ylabel="Cumulative share of pairs (%)", xlim=(0, 60), ylim=(0, 100))
    a.grid(axis="y"); a.legend(loc="center right")
    a.set_title("a  Nearly identical conditions")
    sp = pd.read_csv(RUN / "between_study_pairs.csv")
    near = sp[(sp.dph <= 1) & (sp.dlogp <= 1)]
    top = near.groupby(["compound", "membrane"]).gap.max().sort_values(ascending=False).head(9)[::-1]
    for i, (cm, me) in enumerate(top.index):
        s = d[(d.compound_name == cm) & (d.membrane_name == me)].groupby("reference").R.mean()
        b.plot([s.min(), s.max()], [i, i], color="#b5bec8", lw=1.6)
        b.plot(s, [i] * len(s), "o", ms=5.5, color="#257de0", mec="white", mew=0.7)
    b.set_yticks(range(len(top)), [f"{'DEET' if c.startswith('N,N-Di') else c}, {m}" for c, m in top.index], fontsize=7.6, color=INK)
    b.set(xlabel="Study-mean rejection (%)", xlim=(0, 102))
    b.tick_params(axis="y", length=0); b.spines["left"].set_visible(False); b.grid(axis="x")
    b.set_title("b  Largest disagreements")
    save(fig, "f12_between")


def fig_reliability():
    A = ana()
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.1), width_ratios=(1, 1.25), layout="constrained")
    a.plot([0, 100], [0, 100], "--", color="#aab2bb", lw=1)
    for k in (REF, HD, MATCH, XGB):
        n, X, Y = np.array(A["flags"]["models"][k]["by_band"]).T
        a.plot(X, Y, color=M[k][1], lw=1.4, zorder=2)
        a.scatter(X, Y, s=n * 0.16 + 9, color=M[k][1], marker=M[k][2], edgecolor="white", linewidth=0.6, zorder=3, label=M[k][0])
    a.set(xlabel="Mean predicted rejection (%)", ylabel="Mean observed rejection (%)", xlim=(0, 100), ylim=(0, 100))
    a.grid(); a.set_title("a  Reliability, new studies")
    h = [plt.Line2D([], [], color=M[k][1], marker=M[k][2], ms=5, lw=1.4, mec="white") for k in (REF, HD, MATCH, XGB)]
    a.legend(h, [M[k][0] for k in (REF, HD, MATCH, XGB)], loc="lower right", fontsize=7.2)
    keys = ["cutoff", "permeance", REF, HD, MATCH, TREE, ADD, XGB, RF]
    M2 = M | {"cutoff": ("Lower cut-off (data sheet)", "#1d2733", "*"), "permeance": ("Lower permeance (data sheet)", "#1d2733", "*")}
    out = {p: [A["ranking"][p]["share"][k] for k in keys] for p in ("reference", "membrane_lomo")}
    Y = np.arange(len(keys))[::-1]
    for i, k in enumerate(keys):
        p, q = out["reference"][i], out["membrane_lomo"][i]
        b.plot([p, q], [Y[i]] * 2, color="#d3d9df", lw=2, zorder=1)
        b.plot(p, Y[i], "o", ms=7.5, color=M2[k][1], mec="white", zorder=3)
        b.plot(q, Y[i], "o", ms=6.5, mfc="white", mec=M2[k][1], mew=1.6, zorder=3)
    b.set_yticks(Y, [M2[k][0] for k in keys], color=INK)
    b.set(xlabel="Membrane pairs ordered correctly (%)", xlim=(60, 90), ylim=(-0.6, 8.6))
    b.grid(axis="x"); b.tick_params(axis="y", length=0); b.spines["left"].set_visible(False)
    b.legend([plt.Line2D([], [], marker="o", ls="", ms=7, color=MUTE), plt.Line2D([], [], marker="o", ls="", ms=6.5, mfc="white", mec=MUTE, mew=1.6)],
             ["new studies", "new membranes"], loc="lower right")
    b.set_title("b  Ranking of membranes")
    save(fig, "f14_reliability")


def fig_sources():
    """Neutral solutes against the size ratio, and the share of each source in five rejection bands."""
    d = load_nature_dataset(validate=True)
    o = run(d)
    d["lam"], d["z"], d["R"], d["p"] = o.ledger["lambda"].numpy(), o.ledger["z_bar"].numpy(), 100 * d.rejection_frac, o.rejection_pct.numpy()
    q = d[(d.membrane_class != "RO") & (d.z.abs() < 0.1) & (~d.is_pfas.astype(bool))]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.3), width_ratios=(1.15, 1), layout="constrained")
    for cl, c, m, t in (("tight-NF", "#0e3d7e", "o", "Tight NF"), ("loose-NF", "#f47230", "^", "Loose NF")):
        x = q[q.membrane_class == cl]
        a.scatter(x.lam, x.R, s=13, color=c, marker=m, edgecolor="white", linewidth=0.3, alpha=0.85, label=f"{t} ({len(x)})")
        bins = pd.cut(x.lam, np.arange(0.3, 1.9, 0.15))
        g = x.groupby(bins, observed=True).agg(l=("lam", "mean"), p=("p", "mean"), n=("p", "size"))
        g = g[g.n >= 5]
        a.plot(g.l, g.p, color=c, lw=1.9)
    print("neutral NF rows", len(q), "bias", round(float((q.p - q.R).mean()), 2), "MAE", round(float((q.p - q.R).abs().mean()), 1), "spearman", round(float(q.lam.corr(q.R, method="spearman")), 2))
    a.axvline(1, color="#8a94a0", lw=0.9, ls=":")
    a.set(xlabel=r"Size ratio $\lambda = r_e/r_p$", ylabel="Observed rejection (%)", xlim=(0.3, 1.85), ylim=(-2, 102))
    a.grid(axis="y"); a.legend(loc="lower right")
    a.set_title("a  Neutral solutes on NF membranes")
    from heatdraft.data.loaders import load_pfas_external_dataset
    from heatdraft.data.open_loaders import load_est_inorg_ions_dataset, load_est_single_salt_dataset, load_est_trocs_dataset, load_zenodo_2025_dataset
    sets = (("Primary organics", d), ("Wang organics", load_est_trocs_dataset(nature_df=d)), ("Jeong mixed ions", load_est_inorg_ions_dataset()),
            ("Jeong single salts", load_est_single_salt_dataset()), ("Tomsovic PFAS", load_pfas_external_dataset(uncensored_only=True, verify_sha256=True)),
            ("Šurlan CECs", load_zenodo_2025_dataset().query("rejection_frac > 0")))
    for i, (nme, x) in enumerate(sets):
        y = 100 * pd.to_numeric(x["rejection_frac"], errors="coerce").dropna().to_numpy()
        h, L = np.bincount(an.band(np.clip(y, 0, 100)), minlength=5) / len(y) * 100, 0
        print(nme, len(y), np.bincount(an.band(np.clip(y, 0, 100)), minlength=5))
        for k in range(5):
            b.barh(i, h[k], left=L, color=["#a32c25", "#e08a72", "#e9d9c9", "#9dc8f7", "#1757ac"][k], height=0.68, edgecolor="white", linewidth=0.9, label=BANDS[k] + "%" if i == 0 else None)
            L += h[k]
        b.text(100 - h[4] / 2, i, f"{h[4]:.0f}%", color="white", ha="center", va="center", fontsize=7.6)
    b.set_yticks(range(6), [f"{nme}\n({len(x):,})" for nme, x in sets], fontsize=7.6, color=INK)
    b.invert_yaxis()
    b.set(xlim=(0, 100), xlabel="Share of observations (%)")
    b.spines["left"].set_visible(False); b.tick_params(axis="y", length=0)
    b.legend(ncol=5, loc="lower center", bbox_to_anchor=(0.42, 0.995), handlelength=0.8, columnspacing=0.7, handletextpad=0.3, fontsize=7)
    b.set_title("b  Rejection bands by source", pad=19)
    save(fig, "f7_sources")


def fig_parity():
    y, _, P, _ = an.cv("reference")
    A = ana()["cv"]["reference"]
    fig, ax = plt.subplots(1, 4, figsize=(7.5, 2.35), sharey=True, layout="constrained")
    for i, (a, k) in enumerate(zip(ax, (REF, HD, MATCH, XGB))):
        hb = a.hexbin(np.tile(y, len(P[k])), P[k].ravel(), C=np.full(P[k].size, 1 / len(P[k])), reduce_C_function=np.sum, gridsize=22, extent=(0, 100, 0, 100), cmap=BLUES, bins="log", vmin=1, vmax=120, linewidths=0.2)
        a.plot([0, 100], [0, 100], "--", color="#d1483f", lw=1)
        a.set(xlabel="Observed (%)", xlim=(-2, 102), ylim=(-2, 102), aspect="equal", xticks=[0, 50, 100], yticks=[0, 50, 100])
        a.set_title(f"{'abcd'[i]}  {M[k][0].replace(' (γ = 0.45)', '')}", fontsize=8.8)
        a.text(98, 4, f"MAE {A[k]['mae']:.1f}\nbias {A[k]['bias']:+.1f}".replace("-0.0", "0.0").replace("+0.0", "0.0").replace("-", "−"), ha="right", va="bottom", fontsize=7.4, color=INK, bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.2))
    ax[0].set_ylabel("Predicted (%)")
    fig.colorbar(hb, ax=ax, label="Observations", pad=0.01, shrink=0.8).outline.set_visible(False)
    save(fig, "f16_parity")


def fig_sensitivity():
    S = json.loads((ROOT / "paper" / "sensitivity.json").read_text(encoding="utf-8"))
    V = S["variants"]
    G = ("Membrane", "Charge", "Dielectric", "Solute", "RO", "Operation", "Routes")
    C = dict(zip(G, ("#257de0", "#6a4ce2", "#c2468d", "#f47230", "#8a5a16", "#008a17", "#5b6672")))
    fig, a = plt.subplots(figsize=(7.2, 5.7), layout="constrained")
    y, yt, yl = 0, [], []
    for g in G:
        for v in (q for q in V if q["group"] == g):
            a.plot([v["lo"], v["hi"]], [y, y], color=C[g], lw=1.8, alpha=0.65, solid_capstyle="round")
            sure = v["lo"] > 0 or v["hi"] < 0
            a.plot(v["diff"], y, "o", ms=5.2, mfc=C[g] if sure else "white", mec=C[g], mew=1.2)
            yt.append(y); yl.append(v["label"]); y += 1
        a.text(3.02, np.mean(yt[-sum(q["group"] == g for q in V):]), g, color=C[g], fontsize=8.2, fontweight="semibold", va="center", ha="right")
        y += 0.5
    a.axvline(0, color="#8a94a0", lw=0.9)
    a.set_yticks(yt, yl, color=INK, fontsize=7.8)
    a.invert_yaxis(); a.grid(axis="x"); a.tick_params(axis="y", length=0); a.spines["left"].set_visible(False)
    a.set(xlabel=f"Change in MAE from {S['base']['mae']:.1f} pp (pp)", xlim=(-1.4, 3.05))
    save(fig, "f17_sensitivity")


def fig_values():
    """Learned multipliers on new studies, and how well five fits agree on them."""
    from heatdraft.closures import coupled_tree_closures as ctc
    d = load_nature_dataset(validate=True)
    z = np.load(RUN / "cv_reference.npz")
    te = d.iloc[z["row"]].reset_index(drop=True)
    b = dataframe_to_batch(te)
    mask = ctc._compute_mechanism_mask(b, ctc._eval_engine_with_delta(b, np.zeros((len(te), ctc.N_PARAMS)))[2]) > 0
    L = ctc.PARAM_LIMITS
    D = L * np.tanh(z["delta"] / L)
    dec = np.log(10)
    show = (0, 3, 4, 6, 9, 12, 13, 14, 15, 17, 18)
    fig, (a, c) = plt.subplots(1, 2, figsize=(7.4, 3.3), width_ratios=(1.7, 1), sharey=True, layout="constrained")
    out = {}
    for i, j in enumerate(show):
        m, k = mask[:, j], (dec if j == 12 else 1.0)
        v = D[:, m, j] * k
        mean = v.mean(0)
        q = np.percentile(mean, [5, 25, 50, 75, 95])
        lim = L[j] * np.tanh(1) * k
        a.plot([-lim, lim], [i, i], color="#e4e7eb", lw=9, solid_capstyle="butt", zorder=1)
        a.plot(q[[0, 4]], [i, i], color="#84b9f3", lw=2.2, zorder=2)
        a.plot(q[[1, 3]], [i, i], color="#257de0", lw=5.5, solid_capstyle="butt", zorder=3)
        a.plot(q[2], i, "o", ms=4.6, color="white", mec="#0e3d7e", mew=1.2, zorder=4)
        big = np.abs(mean) > np.log(1.05)
        same = (np.sign(v[:, big]) == np.sign(mean[big])).all(0).mean() * 100 if big.any() else np.nan
        cc = np.corrcoef(v)
        r_ = cc[np.triu_indices(len(v), 1)].mean()
        c.plot(r_, i, "o", ms=6, color="#257de0", mec="white")
        out[COORD[j]] = dict(n=int(m.sum()), median=round(float(np.exp(q[2])), 2), p5=round(float(np.exp(q[0])), 2), p95=round(float(np.exp(q[4])), 2), beyond5=int(big.sum()), same_sign=round(float(same)), r=round(float(r_), 2))
    print(json.dumps(out, indent=1, ensure_ascii=False))
    a.axvline(0, color="#8a94a0", lw=0.9)
    a.set_yticks(range(len(show)), [COORD[j] for j in show], color=INK)
    t = [0.03, 0.1, 0.3, 1, 3, 10, 30]
    a.set_xticks(np.log(t), [f"{x:g}" for x in t]); a.set_xlim(np.log(0.028), np.log(36))
    a.invert_yaxis()
    a.set_xlabel("Learned multiplier on the assumed value")
    a.set_title("a  Values used on new studies")
    c.set(xlabel="Mean correlation between two fits", xlim=(0, 1.02))
    c.set_title("b  Agreement of five fits")
    for q_ in (a, c):
        q_.grid(axis="x"); q_.tick_params(axis="y", length=0); q_.spines["left"].set_visible(False)
    save(fig, "f18_values")


def fig_supporting():
    """Feed-state and hydraulic panels from the earlier generator, drawn in the common style."""
    from paper import generate_figures as g
    g.FIG_DIR = OUT
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9.4, "axes.titlesize": 9.8, "axes.titleweight": "semibold", "legend.fontsize": 8.6, "savefig.dpi": 330})
    g.feed_state_figure(); g.membrane_hydraulics_figure()


def fig_development():
    L = ["No fit", "Global\nrefit", "One neural\nnetwork", "Networks by\nsolute class", "Ensemble of\nnetworks", "Networks,\nband weights", "Trees\n(this paper)"]
    D = {"membrane_lomo": [13.96, 14.98, 13.81, 13.86, 13.36, 13.59, 13.28], "reference": [14.69, 15.05, 14.96, 14.29, 14.50, 15.88, 13.63],
         "molecule": [14.69, 14.88, 14.30, 13.43, 13.11, 15.38, 12.92]}
    for p in D:
        D[p][-1] = ana()["cv"][p][HD]["mae"]
    fig, a = plt.subplots(figsize=(7.2, 2.6), layout="constrained")
    for (p, t), c, m in zip(PROT, ("#257de0", "#f47230", "#008a17"), "o^D"):
        a.plot(np.arange(7) + {"o": -.13, "^": 0, "D": .13}[m], D[p], color=c, marker=m, ls="", ms=6.5, mec="white", mew=0.7, label=t)
        q = ana()["cv"][p][HD]
        a.vlines(6 + {"o": -.13, "^": 0, "D": .13}[m], q["lo"], q["hi"], color=c, lw=1.2)
    a.set_xticks(range(7), L, color=INK)
    a.set(ylabel="MAE (pp)", ylim=(12.0, 16.4), xlim=(-0.25, 6.25))
    for x in range(6):
        a.axvline(x + .5, color=GRID, lw=0.8)
    a.grid(axis="y"); a.legend(ncol=3, loc="upper left")
    save(fig, "f13_development")


def fig_intervals():
    m9, m9b = (ana()["transfer_info"][p] for p in ("base", "expanded"))
    fig, ax = plt.subplots(1, 4, figsize=(7.4, 2.35), layout="constrained")
    H = (("ions", "Ions"), ("pfas", "PFAS"), ("cec", "CECs"))
    for q, off, c, l in ((m9, -.18, "#257de0", "base pool"), (m9b, .18, "#9dc8f7", "expanded pool")):
        w = np.array([[f["conformal_eval"][k]["empirical_coverage_pct"] for f in q] for k, _ in H])
        v = w.mean(1)
        ax[0].bar(np.arange(3) + off, v, 0.33, color=c, label=l)
        ax[0].vlines(np.arange(3) + off, w.min(1), w.max(1), color=INK, lw=0.9)
        for i, u in enumerate(v):
            ax[0].text(i + off, 5, f"{u + 1e-6:.0f}", ha="center", fontsize=7, color="white" if off < 0 else INK)
    ax[0].axhline(80, color=INK, lw=0.9, ls="--")
    ax[0].set_xticks(range(3), ["Ions", "PFAS", "CEC"], color=INK)
    ax[0].set(ylabel="Coverage (%)", ylim=(0, 112))
    ax[0].legend(loc="upper left", fontsize=7, ncol=1)
    ax[0].set_title("a  Nominal 80%")
    for a, key, xk, t, xl in ((ax[1], "ph_sweep", "ph", "b  pH", "pH"), (ax[2], "ionic_strength_sweep", "I_mM", "c  Salinity", "Ionic strength (mM)"),
                              (ax[3], "pressure_sweep", "P_bar", "d  Pressure", "Pressure (bar)")):
        for q, c, m in ((m9, "#257de0", "o"), (m9b, "#9dc8f7", "^")):
            r = np.array([[u["rejection_pct"] for u in f["audit"][key]] for f in q])
            xs = [u[xk] for u in q[0]["audit"][key]]
            a.fill_between(xs, r.min(0), r.max(0), color=c, alpha=0.25, lw=0)
            a.plot(xs, r.mean(0), color=c, marker=m, ms=4, lw=1.6)
        a.set(xlabel=xl, ylim=(0, 100)); a.grid(axis="y"); a.set_title(t)
    ax[1].set_ylabel("Predicted rejection (%)")
    ax[2].set_xscale("log")
    save(fig, "s1_intervals_sweeps")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for a in sys.argv[1:]:
        globals()["fig_" + a]()

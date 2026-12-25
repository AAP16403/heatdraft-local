"""3D geometry figures (all distances in nm; molecules and pores share one scale within a panel)."""
from __future__ import annotations
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paper.render3d import *  # noqa: F403

OUT = Path(__file__).resolve().parent / "figures_v3"
INK, MUTE = "#1d2733", "#5b6672"
PA, PA2, SUP, WATER = hexrgb("#c9a878"), hexrgb("#b98f5a"), hexrgb("#d9dde2"), hexrgb("#8fc3ea")
SOL, SOLP = hexrgb("#e2703a"), hexrgb("#e2703a")
BLUE, RED = hexrgb("#2f7fd6"), hexrgb("#d63c3c")
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9, "text.color": INK, "mathtext.fontset": "stixsans"})


def show(ax, img):
    ax.imshow(img, interpolation="lanczos")
    ax.set_axis_off()


def lab(ax, cam, p, txt, off=(0, 0), ha="center", va="center", color=INK, size=9, arrow_=True, **kw):
    x, y = cam.project(p)
    ap = dict(arrowstyle="-", color=color, lw=0.8, shrinkA=1, shrinkB=0) if arrow_ and off != (0, 0) else None
    ax.annotate(txt, (x, y), xytext=(x + off[0], y + off[1]), ha=ha, va=va, color=color, fontsize=size,
                arrowprops=ap, annotation_clip=False, **kw)


def fig_membrane():
    """Composite membrane, film layer and pore-size distribution."""
    rng = np.random.default_rng(5)
    s = np.log(1.30)
    # pores on a jittered lattice; radii log-normal about 0.42 nm (NF270 registry values)
    pores = []
    for i in range(-3, 4):
        for j in range(0, 4):
            xy = np.array([i * 1.55 + (j % 2) * 0.75, j * 1.4 + 0.0]) + rng.uniform(-0.17, 0.17, 2) * (j > 0)
            pores.append((xy, 0.42 * np.exp(s * np.clip(rng.standard_normal(), -1.9, 1.9))))
    zt, zb, W, D = 0.0, -2.6, 5.4, 4.9
    holes = [zcyl(xy, r) for xy, r in pores]
    layer = minus(box([0, D / 2, (zt + zb) / 2], [W, D / 2, (zt - zb) / 2], 0.05), *holes)
    sup_block = box([0, D / 2, zb - 1.55], [W, D / 2, 1.5], 0.05)
    cav = []
    for _ in range(260):
        cav.append(np.r_[rng.uniform(-W, W), rng.uniform(-0.2, D), rng.uniform(zb - 3.1, zb - 0.35), rng.uniform(0.28, 0.62)])
    cav = np.array(cav)
    support = minus(sup_block, spheres(cav[:, :3], cav[:, 3], smooth=0.05))
    # feed solutes: density rises exponentially toward the wall (film theory, ratio 7 at the wall)
    pts = []
    while len(pts) < 118:
        p = np.r_[rng.uniform(-W, W), rng.uniform(0, D), 0.42 + rng.uniform(0, 5.2)]
        if rng.uniform() < (1 + 6 * np.exp(-(p[2] - 0.42) / 0.75)) / 7 and all(np.linalg.norm(p - q) > 0.66 for q in pts):
            pts.append(p)
    pts = np.array(pts)
    perm = np.array([[-3.2, 0.6, -6.4], [1.1, 0.3, -7.0], [3.9, 1.2, -6.2]])
    big = [xy for xy, r in pores if r > 0.47 and xy[1] < 0.6]
    inside = np.array([[xy[0], xy[1], z] for xy, z in zip(big, (-0.9, -1.9, -1.2, -2.0))])
    parts = [dict(sdf=layer, color=PA), dict(sdf=support, color=SUP),
             dict(sdf=spheres(pts, np.full(len(pts), 0.29)), color=SOL),
             dict(sdf=spheres(perm, np.full(3, 0.29)), color=SOL),
             dict(sdf=spheres(inside, np.full(len(inside), 0.29)), color=SOL),
             dict(sdf=box([0, D / 2, 0.95], [W, D / 2, 0.93], 0.05), color=WATER, alpha=0.13)]
    ar = [arrow([-W - 1.0, 0, 4.2], [-W - 1.0, 0, 0.2], 0.09), arrow([-W - 1.0, 0, -5.9], [-W - 1.0, 0, -8.0], 0.09)]
    parts += [dict(sdf=a, color=BLUE) for a in ar]
    cam = Camera([0.6, 1.6, -0.9], -68, 17, 38, 24, (1900, 1300))
    img = render(parts, cam, eps=2e-3, far=80, amb=0.6)
    fig = plt.figure(figsize=(8.6, 4.7))
    ax = fig.add_axes([0, 0, 0.79, 1])
    show(ax, img)
    # b: concentration along the same vertical direction
    q = fig.add_axes([0.835, 0.16, 0.16, 0.70])
    zf = np.linspace(0, 1, 60)
    film = np.exp(np.log(2.4) * (1 - zf))
    q.axhspan(0, 1, color="#8fc3ea", alpha=0.28, lw=0)
    q.axhspan(-1, 0, color="#c9a878", alpha=0.55, lw=0)
    q.plot([1, 1], [1, 2.1], color="#e2703a", lw=2)
    q.plot(film, zf, color="#e2703a", lw=2)
    q.plot([1.05, 0.55], [0, -1], color="#e2703a", lw=2)
    q.plot([0.45, 0.45], [-1, -2.1], color="#e2703a", lw=2)
    q.set(xlim=(0, 2.7), ylim=(-2.1, 2.1), xticks=[0.45, 1, 2.4], xticklabels=["$c_p$", "$c_b$", "$c_m$"], yticks=[1.55, 0.5, -0.5, -1.55])
    q.set_yticklabels(["bulk", "film", "layer", "permeate"], fontsize=8.4)
    q.tick_params(length=0)
    q.set_xlabel("Concentration", fontsize=8.8)
    for sp in ("top", "right"):
        q.spines[sp].set_visible(False)
    q.set_title("b", loc="left", fontsize=9.6, fontweight="semibold")
    fig.text(0.012, 0.95, "a", fontsize=9.6, fontweight="semibold")
    kw = dict(ha="left", size=9.5)
    lab(ax, cam, [W, 0, 4.6], "Bulk feed, $c_b$", (215, -30), **kw)
    lab(ax, cam, [W, 0.0, 1.35], "Film layer: $c$ rises from $c_b$ to $c_m$\nat the wall; $k_{mt}$ sets its thickness", (215, -40), **kw)
    lab(ax, cam, [W, 0, -1.3], "Selective layer, thickness $\\delta_m$;\npore radii $r_i$ spread about $r_p$", (215, 0), **kw)
    lab(ax, cam, [W, 0, -4.0], "Porous support\n(no rejection assigned)", (215, 10), **kw)
    lab(ax, cam, perm[2] + [0.3, 0, 0], "Permeate, $c_p$\n$R = 1 - c_p/c_b$", (215, 55), **kw)
    lab(ax, cam, [-W - 1.0, 0, 2.4], "$J_w$", (-30, 0), "right", arrow_=False, size=12, color="#1f5fa8")
    ax.set_xlim(260, cam.w + 330)
    ax.set_ylim(1240, 40)
    fig.savefig(OUT / "f1_membrane3d.png", dpi=330, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


# ---------------------------------------------------------------- pores and molecules at one scale
SOLUTES = (("Bromoacetic acid", "O=C(O)CBr"), ("Caffeine", None), ("Carbamazepine", None), ("PFOS", None))
PORES = (("NF270", 0.42), ("NF90", 0.34), ("BW30", 0.27))


def fig_truescale():
    import torch
    from heatdraft.closures.empirical import LiteratureClosures
    from heatdraft.data.loaders import load_nature_dataset
    from heatdraft.engine import SequentialMembraneEngine, dataframe_to_batch
    from heatdraft.routing.router import RegimeRouter

    d = load_nature_dataset(validate=True)
    eng = SequentialMembraneEngine(LiteratureClosures(False), RegimeRouter(learnable_sharpness=False)).eval()
    with torch.no_grad():
        d["re"] = eng(dataframe_to_batch(d)).ledger["r_eff"].numpy() * 1e9
    d["cn"] = d.compound_name.str.lower().str.strip()
    fig, axes = plt.subplots(3, 4, figsize=(7.4, 5.9))
    fig.subplots_adjust(0.075, 0.035, 0.998, 0.925, wspace=0.02, hspace=0.20)
    for j, (name, _) in enumerate(SOLUTES):
        rows = d[d.cn == name.lower()] if name != "PFOS" else d[d.cn.str.contains("pfos|perfluorooctanesulfon|perfluorooctane sulfon")]
        rows = rows[(rows.mw_g_mol - rows.mw_g_mol.median()).abs() < 1]
        smi, re_ = rows.smiles.mode()[0], float(rows.re.median())
        mol = molecule(smi)
        for i, (mem, rp) in enumerate(PORES):
            lam = re_ / rp
            slab = minus(box([0, 0, -0.30], [0.98, 0.98, 0.30], 0.03), zcyl([0, 0], rp))
            low = float((mol[0][:, 2] - mol[1]).min())
            z = 0.12 - 0.45 * low * (lam < 0.8) if lam < 1 else 0.03 - low
            parts = [dict(sdf=slab, color=PA), mol_part(mol, (0, 0, z)),
                     dict(sdf=spheres([[0, 0, z]], [re_]), color=hexrgb("#a9c9ee"), alpha=0.10)]
            cam = Camera([0, 0, 0.22], -58, 30, 7.4, 21.5, (760, 640))
            ax = axes[i, j]
            show(ax, render(parts, cam, eps=6e-4, far=20, amb=0.25))
            obs = rows[rows.membrane_name == mem].rejection_frac * 100
            phi = max(0, 1 - lam) ** 2
            txt = f"$\\lambda$ = {lam:.2f}   $\\Phi_s$ = {phi:.2f}\n" + (
                f"observed {obs.median():.0f}% (n = {len(obs)})" if len(obs) else "no observation")
            ax.text(0.5, -0.005, txt, transform=ax.transAxes, ha="center", va="top", fontsize=7.8, linespacing=1.25)
            if i == 0:
                ax.set_title(f"{name}\n$r_e$ = {re_:.2f} nm", fontsize=9, pad=3)
            if j == 0:
                ax.text(-0.09, 0.5, f"{mem}\n$r_p$ = {rp:.2f} nm", transform=ax.transAxes, rotation=90,
                        ha="center", va="center", fontsize=9, fontweight="semibold")
    fig.savefig(OUT / "f2_truescale3d.png", dpi=330, facecolor="white", pad_inches=0.03, bbox_inches="tight")
    plt.close(fig)


def halfpore(rp, W=1.25, H=2.0, D=1.25):
    """Pore cut along its axis so that the inside faces the viewer (viewer at -y)."""
    return minus(box([0, D / 2, 0], [W, D / 2, H / 2], 0.02), zcyl([0, 0], rp))


def fig_mechanisms():
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.45))
    fig.subplots_adjust(0.002, 0.0, 0.998, 0.80, wspace=0.02)
    cam = Camera([0, 0.1, 0.36], -90, 14, 8.9, 20.5, (760, 780))
    C = lambda **k: render(cam=cam, eps=6e-4, far=20, amb=0.25, **k)
    rp, rs = 0.60, 0.24
    # a: steric exclusion
    core = inter(zcyl([0, 0], rp - rs, -1.0, 1.0), halfspace([0, -1, 0], 0.02))
    a = C(parts=[dict(sdf=halfpore(rp), color=PA),
                 dict(sdf=spheres([[rp - rs, 0, 0.35], [-0.12, 0.05, -0.55], [0.3, 0, 1.45]], [rs] * 3), color=SOL),
                 dict(sdf=core, color=BLUE, alpha=0.30)])
    # b: pore-size distribution with r^2 velocity
    parts, xs = [], [-1.0, -0.42, 0.3]
    radii = [0.17, 0.27, 0.39]
    holes = [zcyl([x, 0], r) for x, r in zip(xs, radii)]
    parts.append(dict(sdf=minus(box([-0.12, 0.6, 0], [1.38, 0.6, 1.0], 0.02), *holes), color=PA))
    for x, r in zip(xs, radii):
        L = 9.5 * r * r
        parts.append(dict(sdf=arrow([x, 0.0, 0.85], [x, 0.0, 0.85 - L], 0.10 * r / 0.3, 2.0, 0.24), color=BLUE))
    b = C(parts=parts)
    # c: Donnan exclusion; wall charges, screening cations, repelled anion
    rng = np.random.default_rng(3)
    th = rng.uniform(0.12, np.pi - 0.12, 26)
    zz = np.linspace(-0.92, 0.92, 26)
    wall = np.stack([rp * np.cos(th), rp * np.sin(th), rng.permutation(zz)], 1)
    top = np.array([[-0.95, 0.4, 1.0], [0.95, 0.3, 1.0], [-0.8, 0.9, 1.0], [0.8, 0.95, 1.0]])
    cat = np.array([[-0.3, 0.1, 0.5], [0.28, 0.2, 0.05], [-0.22, 0.15, -0.35], [0.2, 0.05, -0.72], [0.75, 0.1, 1.45]])
    c = C(parts=[dict(sdf=halfpore(rp), color=PA),
                 dict(sdf=spheres(np.r_[wall, top], np.full(30, 0.062)), color=RED),
                 dict(sdf=spheres(cat, np.full(5, 0.12)), color=BLUE),
                 dict(sdf=spheres([[-0.1, 0, 1.6]], [0.24]), color=hexrgb("#7a4bb5"))])
    # d: ordered water shell at true ratio for r_p = 0.42 nm, d = 0.28 nm
    k = rp / 0.42
    shell = inter(zcyl([0, 0], rp, -1.0, 1.0), halfspace([0, -1, 0], 0.0), lambda p: -zcyl([0, 0], (0.42 - 0.28) * k)(p))
    free = inter(zcyl([0, 0], 0.14 * k, -1.0, 1.0), halfspace([0, -1, 0], 0.03))
    dd = C(parts=[dict(sdf=halfpore(rp), color=PA), dict(sdf=shell, color=hexrgb("#5b8fc9"), alpha=0.55),
                  dict(sdf=free, color=hexrgb("#bfe2f7")),
                  dict(sdf=spheres([[0, 0, 1.55]], [0.24]), color=hexrgb("#7a4bb5"))])
    text = (("a  Steric access", "centre confined to $r_p - r_e$\n$\\Phi_s=(1-\\lambda)^2$"),
            ("b  Pore-size spread", "velocity $\\propto r^2$, flow $\\propto r^4$\nwide pores carry the solute"),
            ("c  Donnan exclusion", "fixed charge $X_d$ (red wall)\nrepels like-charged solute"),
            ("d  Dielectric exclusion", "ordered water, $d$ = 0.28 nm\nlowers $\\varepsilon_p$; Born penalty"))
    for ax, im, (t, sub) in zip(axes, (a, b, c, dd), text):
        show(ax, im)
        ax.set_title(t, fontsize=9, loc="left", fontweight="semibold", pad=24, x=0.05)
        ax.text(0.05, 1.015, sub, transform=ax.transAxes, fontsize=7.6, va="bottom", color=MUTE, linespacing=1.2)
    fig.savefig(OUT / "f3_mechanisms3d.png", dpi=330, facecolor="white", pad_inches=0.03, bbox_inches="tight")
    plt.close(fig)


def fig_routes():
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 5.0))
    fig.subplots_adjust(0.002, 0.0, 0.998, 0.92, wspace=0.02, hspace=0.18)
    cam = Camera([0, 0.1, 0.42], -90, 13, 8.8, 22, (820, 740))
    C = lambda parts: render(parts, cam, eps=6e-4, far=20, amb=0.25)
    mol = {k: molecule(v) for k, v in dict(
        bpa="CC(C)(c1ccc(O)cc1)c1ccc(O)cc1", caf="Cn1c(=O)c2c(ncn2C)n(C)c1=O", ibu="CC(C)Cc1ccc(cc1)C(C)C(=O)[O-]",
        gly="C(C(=O)[O-])[NH3+]", pfos="O=S(=O)([O-])C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
        ery="CC1CCC2CC(=O)CCC2(C)C1c1ccc(O)cc1").items()}
    net = inter(gyroid(0.92, 0.52), box([0, 0.6, 0], [1.3, 0.6, 1.0], 0.02))
    clear = lambda m, at, g=0.05: (lambda p: spheres(m[0] + np.asarray(at), m[1] + g)(p))
    rng = np.random.default_rng(3)

    def charges(rp, n=24):
        th = rng.uniform(0.12, np.pi - 0.12, n)
        return dict(sdf=spheres(np.stack([rp * np.cos(th), rp * np.sin(th), rng.permutation(np.linspace(-.92, .92, n))], 1),
                                np.full(n, 0.055)), color=RED)
    at = (0.05, 0.0, 0.05)
    r1 = C([dict(sdf=minus(net, clear(mol["caf"], at)), color=PA2), mol_part(mol["caf"], at)])
    half = inter(net, halfspace([-1, 0, 0], -0.55))
    pore2 = minus(box([-0.36, 0.6, 0], [0.92, 0.6, 1.0], 0.02), zcyl([-0.35, 0], 0.5))
    r2 = C([dict(sdf=pore2, color=PA), dict(sdf=minus(half, clear(mol["gly"], (0.93, 0, 0.1))), color=PA2),
            mol_part(mol["caf"], (-0.35, 0, 0.2)), mol_part(mol["caf"], (0.95, 0.1, 1.45), scale=1.0),
            dict(sdf=arrow([-0.35, -0.1, -0.35], [-0.35, -0.1, -0.95], 0.035), color=BLUE),
            dict(sdf=arrow([0.93, -0.12, 0.55], [0.93, -0.12, -0.75], 0.035), color=BLUE)])
    r3 = C([dict(sdf=halfpore(0.55), color=PA), charges(0.55), mol_part(mol["ibu"], (0, 0, 1.35), rot("y", 65)),
            dict(sdf=spheres([[-.25, .1, .3], [.2, .1, -.1], [-.1, .1, -.6]], [0.11] * 3), color=BLUE)])
    r5 = C([dict(sdf=halfpore(0.55), color=PA), charges(0.55), mol_part(mol["gly"], (0, 0.02, 0.25)),
            dict(sdf=spheres([[0, 0.02, 0.25]], [0.42]), color=hexrgb("#7fb2e5"), alpha=0.22)])
    r6 = C([dict(sdf=halfpore(0.42), color=PA), charges(0.42), mol_part(mol["pfos"], (0, -0.02, 0.62), rot("x", 180))])
    r7 = C([dict(sdf=minus(box([0, .6, 0], [1.3, .6, 1.0], .02), zcyl([-0.45, 0], 0.27), capsule([0.85, 0.05, 1.2], [0.72, 0.05, -1.2], 0.10)), color=PA),
            mol_part(mol["ery"], (-0.45, 0.1, 1.42), rot("y", 80)),
            dict(sdf=arrow([0.83, -0.03, 0.85], [0.73, -0.03, -0.92], 0.035), color=BLUE)])
    text = (("R1  Dense RO", "partition into polymer, then diffusion"), ("R2  Neutral pore", "hindered pore flow + polymer matrix path"),
            ("R3  Charged pore", "Donnan, Born and image terms"), ("R4  Zwitterion", "zero net charge, dielectric penalty stays"),
            ("R5  PFAS", "dedicated size, charge and affinity"), ("R6  Sieve limit", "pore closed; defect passage only"))
    for ax, im, (t, sub) in zip(axes.flat, (r1, r2, r3, r5, r6, r7), text):
        show(ax, im)
        ax.set_title(t, fontsize=9.4, loc="left", fontweight="semibold", pad=13, x=0.06)
        ax.text(0.06, 1.012, sub, transform=ax.transAxes, fontsize=7.8, va="bottom", color=MUTE)
    fig.savefig(OUT / "f4_routes3d.png", dpi=330, facecolor="white", pad_inches=0.03, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    for name in sys.argv[1:] or ["membrane"]:
        globals()[f"fig_{name}"]()

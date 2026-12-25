"""Figures of the thesis paper redrawn with everyday labels for the plain-language pages.

The drawings, data and scales are those of the paper; only the words change.
Run: python -X utf8 -m heatdraft.eval.plain_figures [membrane truescale mechanisms routes chain landscape development]
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.text as mtext

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "reports" / "assets" / "source"

WORDS = {
    # membrane
    "Bulk feed, $c_b$": "Incoming water",
    "Film layer: $c$ rises from $c_b$ to $c_m$\nat the wall; $k_{mt}$ sets its thickness": "Build-up layer: more of the\nsubstance close to the surface",
    "Selective layer, thickness $\\delta_m$;\npore radii $r_i$ spread about $r_p$": "Thin filtering layer\nwith pores of different sizes",
    "Porous support\n(no rejection assigned)": "Support layer: gives strength,\ndoes not filter", "Permeate, $c_p$\n$R = 1 - c_p/c_b$": "Filtered water", "$J_w$": "flow",
    "bulk": "incoming\nwater", "film": "build-up\nlayer", "layer": "filtering\nlayer", "permeate": "filtered\nwater", "$c_b$": "", "$c_m$": "high", "$c_p$": "low",
    # mechanisms
    "a  Steric access": "a  Size", "centre confined to $r_p - r_e$\n$\\Phi_s=(1-\\lambda)^2$": "a molecule's centre cannot\nreach the wall",
    "b  Pore-size spread": "b  Unequal pores", "velocity $\\propto r^2$, flow $\\propto r^4$\nwide pores carry the solute": "wider pores carry\nmuch more water",
    "c  Donnan exclusion": "c  Electrical charge", "fixed charge $X_d$ (red wall)\nrepels like-charged solute": "charged wall (red) repels\nlike-charged molecules",
    "d  Dielectric exclusion": "d  Ordered water", "ordered water, $d$ = 0.28 nm\nlowers $\\varepsilon_p$; Born penalty": "ordered water at the wall (dark)\nkeeps charged molecules out",
    # routes
    "R1  Dense RO": "1  Dense membrane", "partition into polymer, then diffusion": "dissolves in the plastic, moves slowly", "R2  Neutral pore": "2  Uncharged molecule",
    "hindered pore flow + polymer matrix path": "through a pore, or through the plastic", "R3  Charged pore": "3  Charged molecule", "Donnan, Born and image terms": "repelled by charges on the wall",
    "R4  Zwitterion": "4  Both charges at once", "zero net charge, dielectric penalty stays": "avoids the ordered water at the wall", "R5  PFAS": "5  PFAS chemical",
    "dedicated size, charge and affinity": "long, charged and water-repelling", "R6  Sieve limit": "6  Too wide for the pore", "pore closed; defect passage only": "passes only through flaws",
    # chain
    "Recorded inputs": "What you enter", "structure, membrane, pH, pressure or flux, ionic strength, temperature, cross-flow, time": "molecule, membrane, acidity (pH), pressure, salt content, temperature, water speed, test duration",
    "Identity\nand units": "Check the\ninput", "Fluid and\nsolute size": "Water and\nmolecule", "Speciation,\nscreening": "Molecule's\ncharge", "Pore and\ncharge": "Pores and\ntheir charge",
    "Water flux,\nwall load": "Water flow,\nbuild-up", "Route\nweights": "Which\nmechanism", "Intrinsic\npassage": "Amount\npassing", "Film\ncorrection": "Build-up\ncorrection", "Sorption\ntransient": "Sticking\ncorrection",
    "19 bounded coordinates $d_j$": "19 adjustable quantities, each within fixed limits",
    "membrane (3)  ·  solute size (3)  ·  electrostatics (6)  ·  partition, diffusion, mass transfer (7)": "membrane pores  ·  molecule size  ·  electrical effects  ·  dissolving, spreading, mixing",
    "Extra Trees + XGBoost\nfit the targets from descriptors": "Two tree-based methods learn\nwhich case needs which change",
    "Training only: error $e_i$ and sensitivities $\\partial\\hat R_i/\\partial\\delta_{ij}$\ngive a damped target for each coordinate": "Training only: compare with the measurement\nand see which quantities matter most",
    r"$\hat R$ vs. observed": "prediction",
    # landscape
    "a  Neutral solutes on NF membranes": "Uncharged molecules, nanofiltration", "b  Rejection bands by source": "Measured rejection by source", "$r_e$ (nm)": "molecule radius (nm)", "$r_p$ (nm)": "pore radius (nm)",
    "Primary organics\n(1,501)": "Organic, main set\n(1,501)", "Wang organics\n(2,160)": "Organic, second set\n(2,160)", "Jeong mixed ions\n(941)": "Mixed salts\n(941)", "Jeong single salts\n(644)": "Single salts\n(644)",
    "Tomsovic PFAS\n(2,210)": "PFAS\n(2,210)", "Šurlan CECs\n(114)": "2025 study\n(114)", "Share of observations (%)": "Share of measurements (%)",
    # development
    "No fit": "Physics\nonly", "Global\nrefit": "One common\nadjustment", "One neural\nnetwork": "One neural\nnetwork", "Networks by\nsolute class": "Networks by\nsubstance type",
    "Networks,\nband weights": "Networks, more\nweight on low", "Trees\n(this paper)": "Trees\n(present)", "MAE (pp)": "Average miss (points)", "New molecules": "New substances",
}
PATTERNS = (
    (re.compile(r"^\$\\lambda\$ = ([\d.]+)   \$\\Phi_s\$ = [\d.]+\nobserved (\d+)% \(n = (\d+)\)$"), lambda m: f"size ratio {m[1]}\nmeasured {m[2]}%"),
    (re.compile(r"^\$\\lambda\$ = ([\d.]+)   \$\\Phi_s\$ = [\d.]+\nno observation$"), lambda m: f"size ratio {m[1]}\nnot measured"),
    (re.compile(r"^(.+)\n\$r_e\$ = ([\d.]+) nm$"), lambda m: f"{m[1]}\nradius {m[2]} nm"),
    (re.compile(r"^(.+)\n\$r_p\$ = ([\d.]+) nm$"), lambda m: f"{m[1]}\npore {m[2]} nm"),
    (re.compile(r"^Stage (\d)$"), lambda m: f"Step {m[1]}"),
    (re.compile(r"^within 10 pp \((\d+)\)$"), lambda m: f"within 10 points ({m[1]})"),
    (re.compile(r"^observed (higher|lower) \((\d+)\)$"), lambda m: f"measured {m[1]} than calculated ({m[2]})"),
)
_set = mtext.Text.set_text


def _plain(self, s):
    s = "" if s is None else str(s)
    s = WORDS.get(s, s)
    for p, f in PATTERNS:
        s = p.sub(f, s)
    _set(self, s)


def main(names: list[str]) -> None:
    mtext.Text.set_text = _plain
    from paper import fig3d_geometry as g
    from paper import figures as f
    OUT.mkdir(parents=True, exist_ok=True)
    g.OUT = f.OUT = OUT
    for n in names or ["chain", "landscape", "development", "mechanisms", "routes", "truescale", "membrane"]:
        getattr(g if hasattr(g, f"fig_{n}") else f, f"fig_{n}")()
        print("drawn", n, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])

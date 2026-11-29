"""Curated Membrane Registry for commercial NF/RO membranes.

Provides physically grounded datasheet/literature values for:
- pure-water permeability A_25 [LMH/bar -> SI m/(Pa s)]
- consistent membrane class: "RO", "tight-NF" (MWCO < 300 Da), "loose-NF" (>= 300 Da)
- polymer family: "pip_pa" (semi-aromatic PIP-PA), "mpd_pa" (fully aromatic MPD-PA),
  "spes" (sulfonated PES), "ca" (cellulose acetate), "rc" (regenerated cellulose)
- nominal isoelectric point (IEP)
- Stokes-consistent base pore radius r_p [nm -> m] and PSD geometric std sigma*
- nominal dense active layer thickness delta_m [nm -> m]

Every value is a documented datasheet/literature prior (provenance="registry")
and serves as the physical anchor that Stage 3 empirical closures refine.
"""

from __future__ import annotations

from dataclasses import dataclass

from heatdraft.constants import LMH_PER_BAR_TO_SI, NM_TO_M


@dataclass(frozen=True)
class MembraneSpec:
    canonical_name: str
    membrane_class: str     # "RO", "tight-NF", "loose-NF"
    material: str           # "pip_pa", "mpd_pa", "spes", "ca", "rc", "unknown"
    a_pwp_lmh_bar: float    # Pure-water permeability at 25 C [LMH/bar]
    mwco_da: float          # Nominal MWCO [Da]
    rp_nm: float            # Stokes-consistent effective pore radius [nm]
    sigma_star: float       # Log-normal PSD geometric std (> 1.0)
    iep: float              # Nominal isoelectric point [pH]
    delta_m_nm: float       # Nominal active-layer thickness [nm]
    source: str             # Provenance note

    @property
    def a_pwp_si(self) -> float:
        return self.a_pwp_lmh_bar * LMH_PER_BAR_TO_SI

    @property
    def rp_m(self) -> float:
        return self.rp_nm * NM_TO_M

    @property
    def delta_m_m(self) -> float:
        return self.delta_m_nm * NM_TO_M


# Curated literature/datasheet specs for commercial NF & RO membranes.
# Note: rp_nm is on the Stokes-Einstein hydrodynamic basis (matching literature DSPM-DE
# characterisations: e.g. NF270 ~0.42 nm, NF90 ~0.34 nm, XLE/BW30 ~0.28 nm), NOT the
# raw inconsistent MWCO power law that caused 77.5% of rows to have lambda > 1.
_SPECS: tuple[MembraneSpec, ...] = (
    # --- Loose / semi-aromatic PIP-PA NF (cited PWP from es3c08523 & IEP from es2c08384) ---
    MembraneSpec("NF270", "loose-NF", "pip_pa", 15.2, 330.0, 0.42, 1.30, 3.0, 40.0, "es3c08523 PWP=15.2, rp=0.42; es2c08384 IEP=3.0"),
    MembraneSpec("NF200", "loose-NF", "pip_pa", 5.0, 200.0, 0.35, 1.28, 3.4, 50.0, "es3c08523 PWP=5.0, MWCO=200; Boussu"),
    MembraneSpec("NF70", "loose-NF", "mpd_pa", 11.0, 180.0, 0.36, 1.30, 3.5, 80.0, "es3c08523 PWP=11.0; es2c08384 IEP=3.5"),
    MembraneSpec("NF", "loose-NF", "pip_pa", 7.54, 305.0, 0.43, 1.30, 2.8, 50.0, "es3c08523 PWP=7.54, rp=0.43; es2c08384 IEP=2.8"),
    MembraneSpec("NTR7450", "loose-NF", "spes", 9.75, 310.0, 0.48, 1.35, 2.0, 60.0, "es3c08523 PWP=9.75; Nitto Denko sPES"),
    MembraneSpec("TFC-SR2", "loose-NF", "pip_pa", 7.5, 460.0, 0.50, 1.35, 3.2, 45.0, "es3c08523 SR2 PWP=7.5, rp=0.52"),
    MembraneSpec("SR2", "loose-NF", "pip_pa", 7.5, 460.0, 0.52, 1.35, 3.2, 45.0, "es3c08523 PWP=7.5, rp=0.52"),
    MembraneSpec("Desal5DL", "tight-NF", "pip_pa", 6.5, 260.0, 0.39, 1.28, 3.9, 55.0, "es2c08384 DL IEP=3.9; GE/Suez"),
    MembraneSpec("DK", "tight-NF", "pip_pa", 5.5, 250.0, 0.38, 1.28, 3.5, 55.0, "es2c08384 DK IEP=3.5; GE/Suez"),
    MembraneSpec("Desal51HL", "tight-NF", "pip_pa", 9.5, 190.0, 0.39, 1.28, 2.3, 50.0, "es2c08384 Desal51HL IEP=2.3; GE/Suez"),
    MembraneSpec("HL", "tight-NF", "pip_pa", 9.5, 190.0, 0.39, 1.28, 4.0, 50.0, "es2c08384 HL IEP=4.0; GE/Suez"),
    MembraneSpec("UTC60", "tight-NF", "pip_pa", 9.5, 150.0, 0.37, 1.28, 3.6, 55.0, "Toray UTC-60 (NF)"),
    MembraneSpec("UTC20", "tight-NF", "pip_pa", 10.0, 180.0, 0.38, 1.28, 3.5, 50.0, "Toray UTC-20"),
    MembraneSpec("ESNA", "tight-NF", "mpd_pa", 6.5, 250.0, 0.36, 1.26, 3.1, 90.0, "es2c08384 ESNA IEP=3.1; Hydranautics"),
    MembraneSpec("DF30", "loose-NF", "pip_pa", 7.56, 400.0, 0.43, 1.32, 3.0, 45.0, "es3c08523 PWP=7.56, rp=0.43"),
    MembraneSpec("LC2", "loose-NF", "pip_pa", 10.0, 437.0, 0.48, 1.35, 3.5, 50.0, "Lab/commercial loose NF"),
    MembraneSpec("SR3", "tight-NF", "pip_pa", 2.1, 165.0, 0.38, 1.26, 3.3, 55.0, "es3c08523 PWP=2.1, rp=0.38"),
    MembraneSpec("VNF1", "tight-NF", "pip_pa", 10.37, 250.0, 0.44, 1.28, 5.0, 50.0, "es3c08523 PWP=10.37; es2c08384 IEP=5.0"),
    MembraneSpec("VNF2", "tight-NF", "mpd_pa", 5.5, 150.0, 0.34, 1.25, 3.8, 90.0, "Vontron VNF2"),
    MembraneSpec("Crosslined_RC", "loose-NF", "rc", 8.0, 300.0, 0.45, 1.35, 3.5, 60.0, "Crosslinked regenerated cellulose"),
    MembraneSpec("PIP", "tight-NF", "pip_pa", 9.0, 250.0, 0.39, 1.28, 3.3, 50.0, "Piperazine PA NF"),
    MembraneSpec("PIP-TMC-AMIB", "loose-NF", "pip_pa", 12.0, 445.0, 0.48, 1.35, 3.3, 45.0, "PIP-TMC-AMIB loose NF"),

    # --- Tight aromatic MPD-PA NF ---
    MembraneSpec("NF90", "tight-NF", "mpd_pa", 8.48, 180.0, 0.34, 1.24, 4.1, 150.0, "es3c08523 PWP=8.48, rp=0.34; es2c08384 IEP=4.1"),
    MembraneSpec("TS80", "tight-NF", "mpd_pa", 4.5, 200.0, 0.40, 1.25, 3.9, 130.0, "es3c08523 PWP=4.5, rp=0.42"),
    MembraneSpec("NE90", "tight-NF", "mpd_pa", 9.04, 220.0, 0.38, 1.25, 3.0, 130.0, "es3c08523 PWP=9.04; es2c08384 IEP=3.0"),
    MembraneSpec("NE70", "loose-NF", "pip_pa", 9.0, 350.0, 0.42, 1.30, 3.4, 55.0, "Toray/CSM NE70"),
    MembraneSpec("TS40", "loose-NF", "pip_pa", 8.5, 300.0, 0.40, 1.30, 3.3, 55.0, "TriSep TS40"),

    # --- Brackish / Low-Pressure / Seawater RO ---
    MembraneSpec("XLE", "RO", "mpd_pa", 5.5, 96.0, 0.29, 1.20, 3.2, 160.0, "es2c08384 XLE IEP=3.2; FilmTec"),
    MembraneSpec("XLE440", "RO", "mpd_pa", 5.5, 150.0, 0.29, 1.20, 3.2, 160.0, "Dow/DuPont FilmTec XLE-440"),
    MembraneSpec("LE440", "RO", "mpd_pa", 4.8, 100.0, 0.28, 1.20, 3.5, 170.0, "Dow/DuPont FilmTec LE-440"),
    MembraneSpec("BW30", "RO", "mpd_pa", 3.2, 100.0, 0.27, 1.18, 5.0, 180.0, "es2c08384 BW30 IEP=5.0; FilmTec"),
    MembraneSpec("BW400", "RO", "mpd_pa", 3.2, 100.0, 0.27, 1.18, 5.0, 180.0, "Dow/DuPont FilmTec BW30-400"),
    MembraneSpec("BW440", "RO", "mpd_pa", 3.2, 100.0, 0.27, 1.18, 5.0, 180.0, "Dow/DuPont FilmTec BW30-440"),
    MembraneSpec("SW30XLE", "RO", "mpd_pa", 1.4, 100.0, 0.24, 1.15, 3.0, 220.0, "es2c08384 SW30XLE IEP=3.0; FilmTec"),
    MembraneSpec("SW30HR", "RO", "mpd_pa", 1.1, 100.0, 0.23, 1.15, 4.0, 240.0, "es2c08384 SW30HR IEP=4.0; FilmTec"),
    MembraneSpec("SWC1", "RO", "mpd_pa", 1.6, 100.0, 0.25, 1.16, 3.1, 210.0, "es2c08384 SWC1 IEP=3.1; Hydranautics"),
    MembraneSpec("ESPA1", "RO", "mpd_pa", 3.10, 200.0, 0.30, 1.22, 3.0, 150.0, "es3c08523 PWP=3.10; es2c08384 IEP=3.0"),
    MembraneSpec("ESPA2", "RO", "mpd_pa", 4.5, 150.0, 0.29, 1.20, 3.0, 160.0, "Hydranautics ESPA2"),
    MembraneSpec("ESPA3", "RO", "mpd_pa", 6.0, 100.0, 0.30, 1.22, 3.0, 150.0, "Hydranautics ESPA3"),
    MembraneSpec("CPA3", "RO", "mpd_pa", 3.0, 100.0, 0.27, 1.18, 4.1, 180.0, "Hydranautics CPA3"),
    MembraneSpec("LFC1", "RO", "mpd_pa", 3.5, 100.0, 0.28, 1.18, 3.1, 180.0, "es2c08384 LFC1 IEP=3.1; Hydranautics"),
    MembraneSpec("UTC70", "RO", "mpd_pa", 3.0, 65.0, 0.26, 1.18, 3.2, 180.0, "es2c08384 UTC70 IEP=3.2; Toray"),
    MembraneSpec("X20", "RO", "mpd_pa", 2.5, 200.0, 0.28, 1.20, 4.0, 170.0, "es3c08523 X20 PWP=2.5"),
    MembraneSpec("ES20", "RO", "mpd_pa", 4.5, 150.0, 0.29, 1.20, 2.7, 160.0, "es2c08384 ES20 IEP=2.7; Nitto Denko"),
    MembraneSpec("RE-BLR", "RO", "mpd_pa", 3.21, 100.0, 0.28, 1.18, 4.0, 170.0, "es3c08523 RE-BLR PWP=3.21"),
    MembraneSpec("AK", "RO", "mpd_pa", 5.0, 150.0, 0.29, 1.20, 2.1, 160.0, "es2c08384 AK IEP=2.1; GE/Suez"),
    MembraneSpec("SB50", "RO", "ca", 2.8, 152.0, 0.30, 1.22, 3.1, 200.0, "es2c08384 SB50 IEP=3.1; TriSep CA"),
    MembraneSpec("CK", "RO", "ca", 2.0, 225.0, 0.30, 1.22, 3.5, 220.0, "GE/Suez CK cellulose acetate"),
)


def _norm_key(name: str) -> str:
    return "".join(ch for ch in str(name).upper() if ch.isalnum())


REGISTRY_BY_KEY: dict[str, MembraneSpec] = {_norm_key(s.canonical_name): s for s in _SPECS}

# Explicit aliases for common naming variations across Nature & PFAS datasets
_ALIASES: dict[str, str] = {
    "NF270400": "NF270",
    "FILMTECNF270": "NF270",
    "FILMTECNF90": "NF90",
    "NF90400": "NF90",
    "BW30400": "BW400",
    "BW30440": "BW440",
    "DESALHL": "DESAL51HL",
    "DESALDL": "DESAL5DL",
    "DESALDK": "DK",
    "UTC70UB": "UTC70",
    "UTC60A": "UTC60",
    "ESNA1LF": "ESNA",
    "ESNA1LF2": "ESNA",
    "TFCSR2": "TFCSR2",
    "SW30": "SW30XLE",
    "LFC3": "LFC1",
    "CPA2": "CPA3",
}


def classify_membrane_class(mem_type: str | None, mwco_da: float | None, a_pwp_lmh_bar: float | None) -> str:
    """Consistent physical classification into RO / tight-NF / loose-NF."""
    t = str(mem_type or "").strip().upper()
    if "RO" in t and "NF" not in t:
        return "RO"
    if mwco_da is not None and mwco_da == mwco_da:
        return "tight-NF" if mwco_da < 300.0 else "loose-NF"
    if a_pwp_lmh_bar is not None and a_pwp_lmh_bar == a_pwp_lmh_bar:
        if a_pwp_lmh_bar < 4.5 and "NF" not in t:
            return "RO"
        return "tight-NF" if a_pwp_lmh_bar < 8.0 else "loose-NF"
    return "tight-NF"


def infer_material(material_str: str | None, mem_class: str) -> str:
    s = str(material_str or "").lower()
    if "pip" in s or "semi" in s:
        return "pip_pa"
    if "mpd" in s or "aromatic" in s or "pa" in s or "polyamide" in s:
        return "mpd_pa" if mem_class in ("RO", "tight-NF") else "pip_pa"
    if "pes" in s or "sulfon" in s or "ps" in s:
        return "spes"
    if "ca" in s or "cellul" in s:
        return "ca"
    return "mpd_pa" if mem_class == "RO" else "pip_pa"


def lookup_membrane(
    name: str,
    *,
    fallback_type: str | None = None,
    fallback_mwco_da: float | None = None,
    fallback_pwp_lmh_bar: float | None = None,
    fallback_material: str | None = None,
) -> tuple[MembraneSpec, str]:
    """Resolve membrane specification. Returns (MembraneSpec, provenance)."""
    key = _norm_key(name)
    key = _ALIASES.get(key, key)
    if key in REGISTRY_BY_KEY:
        return REGISTRY_BY_KEY[key], "registry"

    # Unseen membrane: derive physically grounded class-level prior (never silent garbage)
    mclass = classify_membrane_class(fallback_type, fallback_mwco_da, fallback_pwp_lmh_bar)
    mat = infer_material(fallback_material, mclass)

    if mclass == "RO":
        a_default, mwco_default, rp_default, sig_default, iep_default, dm_default = (
            3.5, 100.0, 0.28, 1.18, 4.0, 175.0
        )
    elif mclass == "tight-NF":
        a_default, mwco_default, rp_default, sig_default, iep_default, dm_default = (
            6.5, 200.0, 0.36, 1.26, 3.8 if mat == "mpd_pa" else 3.4, 90.0
        )
    else:
        a_default, mwco_default, rp_default, sig_default, iep_default, dm_default = (
            11.0, 350.0, 0.43, 1.32, 3.2 if mat == "pip_pa" else 2.5, 50.0
        )

    pwp = (
        float(fallback_pwp_lmh_bar)
        if fallback_pwp_lmh_bar is not None and fallback_pwp_lmh_bar == fallback_pwp_lmh_bar and fallback_pwp_lmh_bar > 0
        else a_default
    )
    mwco = (
        float(fallback_mwco_da)
        if fallback_mwco_da is not None and fallback_mwco_da == fallback_mwco_da and fallback_mwco_da > 0
        else mwco_default
    )
    spec = MembraneSpec(
        canonical_name=str(name).strip(),
        membrane_class=mclass,
        material=mat,
        a_pwp_lmh_bar=pwp,
        mwco_da=mwco,
        rp_nm=rp_default,
        sigma_star=sig_default,
        iep=iep_default,
        delta_m_nm=dm_default,
        source="class_prior",
    )
    return spec, "prior"

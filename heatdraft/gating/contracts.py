"""Formal data contracts for theoretical equation gating (zero silent defaults)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class MeasurementStatus(str, Enum):
    """Exact provenance of a physical quantity — strictly forbids silent guessing."""

    MEASURED = "measured"            # Directly measured in the experiment
    DATASHEET = "datasheet"          # Manufacturer / cited literature membrane spec
    DERIVED_EXACT = "derived_exact"  # Computed from measured inputs via an exact law / RDKit
    MISSING = "missing"              # Not measured — MUST NOT be silently replaced with a point guess


class GateStatus(str, Enum):
    """Outcome of evaluating an equation's theoretical & empirical gate BEFORE running it."""

    ACTIVE_EXACT = "ACTIVE_EXACT"            # All requirements met; exact equation runs
    INACTIVE = "INACTIVE"                    # Mechanism physically negligible / does not apply; skipped
    FALLBACK = "FALLBACK"                    # Routed cleanly to a named valid reduced equation
    INTERVAL_BOUNDED = "INTERVAL_BOUNDED"    # Mechanism active, missing input -> propagate physical [lo, hi]
    ABSTAIN = "ABSTAIN"                      # Critical domain violation or missing driving force -> halt


@dataclass(frozen=True)
class Quantity:
    """A physical quantity in SI units paired with its exact measurement status."""

    value: float | None
    unit: str
    status: MeasurementStatus
    source: str = ""

    @property
    def is_known(self) -> bool:
        return (
            self.status != MeasurementStatus.MISSING
            and self.value is not None
            and math.isfinite(float(self.value))
        )

    @property
    def is_measured(self) -> bool:
        return self.status == MeasurementStatus.MEASURED and self.is_known

    @classmethod
    def missing(cls, unit: str, source: str = "unrecorded") -> "Quantity":
        return cls(value=None, unit=unit, status=MeasurementStatus.MISSING, source=source)

    @classmethod
    def measured(cls, value: float, unit: str, source: str = "experiment") -> "Quantity":
        if value is None or not math.isfinite(float(value)):
            return cls.missing(unit, source="non_finite")
        return cls(value=float(value), unit=unit, status=MeasurementStatus.MEASURED, source=source)

    @classmethod
    def datasheet(cls, value: float, unit: str, source: str = "registry") -> "Quantity":
        if value is None or not math.isfinite(float(value)):
            return cls.missing(unit, source="non_finite")
        return cls(value=float(value), unit=unit, status=MeasurementStatus.DATASHEET, source=source)

    @classmethod
    def derived(cls, value: float, unit: str, source: str = "derived") -> "Quantity":
        if value is None or not math.isfinite(float(value)):
            return cls.missing(unit, source="non_finite")
        return cls(value=float(value), unit=unit, status=MeasurementStatus.DERIVED_EXACT, source=source)


@dataclass(frozen=True)
class GateDecision:
    """Auditable record emitted BEFORE each equation is evaluated (or skipped)."""

    eq_id: str
    stage: int
    name: str
    status: GateStatus
    reason: str
    selected_equation: str | None = None
    missing_inputs: tuple[str, ...] = ()
    admissible_range: tuple[str, float, float, str] | None = None  # (param_name, lo, hi, unit)
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class PhysicalState:
    """Complete SI physical state of one membrane filtration experiment with strict provenance.

    Notice: Missing measurements stay `Quantity.missing(...)` — NEVER filled with fake constants!
    """

    # Identity & metadata
    row_id: str
    compound_name: str
    smiles: str
    identity_valid: bool
    membrane_name: str
    membrane_class: str               # "RO", "tight-NF", "loose-NF"
    membrane_material: str            # "pip_pa", "mpd_pa", "spes", "ca", "rc", "unknown"
    cell_type: str                    # "crossflow_flat", "spacer_spiral", "dead_end", "unknown"
    is_pfas: bool = False
    pfas_n_cf2: int = 0
    pfas_headgroup: str = "none"

    # Solute chemistry (SI)
    mw_g_mol: Quantity = field(default_factory=lambda: Quantity.missing("g/mol"))
    molar_volume_cm3_mol: Quantity = field(default_factory=lambda: Quantity.missing("cm^3/mol"))
    d_bulk_25_m2_s: Quantity = field(default_factory=lambda: Quantity.missing("m^2/s"))
    r_min_proj_m: Quantity = field(default_factory=lambda: Quantity.missing("m"))
    r_max_proj_m: Quantity = field(default_factory=lambda: Quantity.missing("m"))
    log_kow: Quantity = field(default_factory=lambda: Quantity.missing("log10"))
    log_d_55: Quantity = field(default_factory=lambda: Quantity.missing("log10"))
    log_d_74: Quantity = field(default_factory=lambda: Quantity.missing("log10"))
    pka1: Quantity = field(default_factory=lambda: Quantity.missing("pKa"))
    pka2: Quantity = field(default_factory=lambda: Quantity.missing("pKa"))
    reported_charge: Quantity = field(default_factory=lambda: Quantity.missing("e"))
    abraham_E: Quantity = field(default_factory=lambda: Quantity.missing("dimless"))
    abraham_S: Quantity = field(default_factory=lambda: Quantity.missing("dimless"))
    abraham_A: Quantity = field(default_factory=lambda: Quantity.missing("dimless"))
    abraham_B: Quantity = field(default_factory=lambda: Quantity.missing("dimless"))
    abraham_V: Quantity = field(default_factory=lambda: Quantity.missing("dimless"))

    # Membrane properties (SI)
    mwco_da: Quantity = field(default_factory=lambda: Quantity.missing("Da"))
    a_pwp_25_m_pa_s: Quantity = field(default_factory=lambda: Quantity.missing("m/(Pa*s)"))
    rp_m: Quantity = field(default_factory=lambda: Quantity.missing("m"))
    sigma_star: Quantity = field(default_factory=lambda: Quantity.missing("dimless"))
    delta_m_m: Quantity = field(default_factory=lambda: Quantity.missing("m"))
    iep: Quantity = field(default_factory=lambda: Quantity.missing("pH"))
    zeta_mV: Quantity = field(default_factory=lambda: Quantity.missing("mV"))
    contact_angle_deg: Quantity = field(default_factory=lambda: Quantity.missing("deg"))

    # Operating & feed conditions (SI)
    ph: Quantity = field(default_factory=lambda: Quantity.missing("pH"))
    pressure_pa: Quantity = field(default_factory=lambda: Quantity.missing("Pa"))
    flux_measured_m_s: Quantity = field(default_factory=lambda: Quantity.missing("m/s"))
    temperature_k: Quantity = field(default_factory=lambda: Quantity.missing("K"))
    crossflow_u_m_s: Quantity = field(default_factory=lambda: Quantity.missing("m/s"))
    stirrer_rpm: Quantity = field(default_factory=lambda: Quantity.missing("rpm"))
    ionic_strength_mol_m3: Quantity = field(default_factory=lambda: Quantity.missing("mol/m^3"))
    divalent_cation_mol_m3: Quantity = field(default_factory=lambda: Quantity.missing("mol/m^3"))
    feed_conc_mol_m3: Quantity = field(default_factory=lambda: Quantity.missing("mol/m^3"))
    meas_time_s: Quantity = field(default_factory=lambda: Quantity.missing("s"))

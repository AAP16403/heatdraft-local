"""Formal data contracts for theoretical equation gating (zero silent defaults)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping

from heatdraft.data.schema import (
    VALID_CELL_TYPES,
    VALID_MEMBRANE_CLASSES,
    VALID_MEMBRANE_MATERIALS,
    VALID_PFAS_HEADGROUPS,
)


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
    """A physical quantity in SI units paired with its exact measurement status (fixes P-212, P-221)."""

    value: float | None
    unit: str
    status: MeasurementStatus
    source: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.value, bool):
            raise TypeError(f"Quantity.value must be numeric or None, got bool {self.value!r}")
        if self.status == MeasurementStatus.MISSING:
            if self.value is not None:
                raise ValueError(
                    f"Quantity marked MISSING must carry value=None (got {self.value!r} for unit {self.unit!r})"
                )
        else:
            if self.value is None or not math.isfinite(float(self.value)):
                raise ValueError(
                    f"Quantity marked {self.status.value} must carry a finite numeric value (got {self.value!r})"
                )
            object.__setattr__(self, "value", float(self.value))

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
    def _from_status(cls, value: Any, unit: str, status: MeasurementStatus, source: str) -> "Quantity":
        if value is None or isinstance(value, bool):
            return cls.missing(unit, source=f"{source}:missing")
        try:
            x = float(value)
        except (TypeError, ValueError):
            return cls.missing(unit, source=f"{source}:non_numeric")
        if not math.isfinite(x):
            return cls.missing(unit, source=f"{source}:non_finite")
        return cls(value=x, unit=unit, status=status, source=source)

    @classmethod
    def measured(cls, value: float | None, unit: str, source: str = "experiment") -> "Quantity":
        return cls._from_status(value, unit, MeasurementStatus.MEASURED, source)

    @classmethod
    def datasheet(cls, value: float | None, unit: str, source: str = "registry") -> "Quantity":
        return cls._from_status(value, unit, MeasurementStatus.DATASHEET, source)

    @classmethod
    def derived(cls, value: float | None, unit: str, source: str = "derived") -> "Quantity":
        return cls._from_status(value, unit, MeasurementStatus.DERIVED_EXACT, source)


@dataclass(frozen=True)
class GateDecision:
    """Auditable immutable record emitted BEFORE each equation is evaluated (or skipped) (fixes P-221)."""

    eq_id: str
    stage: int
    name: str
    status: GateStatus
    reason: str
    selected_equation: str | None = None
    missing_inputs: tuple[str, ...] = ()
    admissible_range: tuple[str, float, float, str] | None = None  # (param_name, lo, hi, unit)
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "diagnostics", MappingProxyType(dict(self.diagnostics)))


@dataclass
class PhysicalState:
    """Complete SI physical state of one membrane filtration experiment with strict provenance (fixes P-229).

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
    acid_base_type: str = "unknown"
    is_inorganic: bool = False

    # Solute chemistry (SI)
    mw_g_mol: Quantity = field(default_factory=lambda: Quantity.missing("g/mol"))
    molar_volume_cm3_mol: Quantity = field(default_factory=lambda: Quantity.missing("cm^3/mol"))
    d_bulk_25_m2_s: Quantity = field(default_factory=lambda: Quantity.missing("m^2/s"))
    r_min_proj_m: Quantity = field(default_factory=lambda: Quantity.missing("m"))
    r_max_proj_m: Quantity = field(default_factory=lambda: Quantity.missing("m"))
    r_bare_m: Quantity = field(default_factory=lambda: Quantity.missing("m"))
    log_kow: Quantity = field(default_factory=lambda: Quantity.missing("log10"))
    log_d_55: Quantity = field(default_factory=lambda: Quantity.missing("log10"))
    log_d_74: Quantity = field(default_factory=lambda: Quantity.missing("log10"))
    pka1: Quantity = field(default_factory=lambda: Quantity.missing("pKa"))
    pka2: Quantity = field(default_factory=lambda: Quantity.missing("pKa"))
    reported_charge: Quantity = field(default_factory=lambda: Quantity.missing("e"))
    tpsa_a2: Quantity = field(default_factory=lambda: Quantity.missing("A^2"))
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
    roughness_nm: Quantity = field(default_factory=lambda: Quantity.missing("nm"))

    # Operating & feed conditions (SI)
    ph: Quantity = field(default_factory=lambda: Quantity.missing("pH"))
    pressure_pa: Quantity = field(default_factory=lambda: Quantity.missing("Pa"))
    flux_measured_m_s: Quantity = field(default_factory=lambda: Quantity.missing("m/s"))
    temperature_k: Quantity = field(default_factory=lambda: Quantity.missing("K"))
    crossflow_u_m_s: Quantity = field(default_factory=lambda: Quantity.missing("m/s"))
    stirrer_rpm: Quantity = field(default_factory=lambda: Quantity.missing("rpm"))
    ionic_strength_mol_m3: Quantity = field(default_factory=lambda: Quantity.missing("mol/m^3"))
    divalent_cation_mol_m3: Quantity = field(default_factory=lambda: Quantity.missing("mol/m^3"))
    doc_mg_l: Quantity = field(default_factory=lambda: Quantity.missing("mg/L"))
    feed_conc_mol_m3: Quantity = field(default_factory=lambda: Quantity.missing("mol/m^3"))
    meas_time_s: Quantity = field(default_factory=lambda: Quantity.missing("s"))

    def __post_init__(self) -> None:
        if self.membrane_class not in VALID_MEMBRANE_CLASSES:
            raise ValueError(f"Invalid membrane_class {self.membrane_class!r}; expected {VALID_MEMBRANE_CLASSES}")
        if self.membrane_material not in VALID_MEMBRANE_MATERIALS:
            raise ValueError(f"Invalid membrane_material {self.membrane_material!r}; expected {VALID_MEMBRANE_MATERIALS}")
        if self.cell_type not in VALID_CELL_TYPES:
            raise ValueError(f"Invalid cell_type {self.cell_type!r}; expected {VALID_CELL_TYPES}")
        if self.pfas_headgroup not in VALID_PFAS_HEADGROUPS:
            raise ValueError(f"Invalid pfas_headgroup {self.pfas_headgroup!r}; expected {VALID_PFAS_HEADGROUPS}")

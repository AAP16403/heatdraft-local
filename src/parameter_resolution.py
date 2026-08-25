"""Bounded missing-parameter resolution for the RO/NF simulator.

The resolver is intentionally independent of the rejection target.  Measured
rejection may be used by offline calibration scripts, never by this runtime
component.  Every resolved value carries provenance, confidence, and a
plausible interval so uncertainty can be propagated through the equations.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np


@dataclass(frozen=True)
class ParameterSpec:
    default: float
    low: float
    high: float
    units: str
    distribution: str = "triangular"


@dataclass(frozen=True)
class ResolvedParameter:
    value: float | None
    low: float | None
    high: float | None
    source: str
    confidence: float
    inferred: bool
    units: str = ""

    def to_dict(self):
        return asdict(self)


# Conservative RO/NF ranges.  These are runtime safety bounds, not claims that
# every value is equally likely.  Dataset- or ML-backed estimators may narrow
# them, but may not exceed them.
PARAMETER_REGISTRY: dict[str, ParameterSpec] = {
    "pore_radius_nm": ParameterSpec(0.50, 0.05, 10.0, "nm"),
    "pressure_bar": ParameterSpec(10.0, 0.10, 200.0, "bar"),
    "membrane_zeta_mv": ParameterSpec(-10.0, -500.0, 500.0, "mV"),
    "contact_angle_deg": ParameterSpec(60.0, 0.0, 180.0, "degree"),
    "pH": ParameterSpec(7.0, 0.0, 14.0, "pH"),
    "pka": ParameterSpec(7.0, -20.0, 30.0, "pKa"),
    "ionic_strength_mM": ParameterSpec(10.0, 1e-4, 5000.0, "mM", "log"),
    "membrane_thickness_m": ParameterSpec(100e-9, 1e-9, 1e-3, "m", "log"),
    "rms_roughness_nm": ParameterSpec(5.0, 0.0, 1000.0, "nm", "log1p"),
    "measurement_time_min": ParameterSpec(60.0, 0.0, 100000.0, "min", "log1p"),
    "mwco_da": ParameterSpec(200.0, 50.0, 500000.0, "Da", "log"),
    "defect_fraction": ParameterSpec(0.0, 0.0, 0.20, "fraction"),
    "pore_scale": ParameterSpec(1.0, 0.70, 2.0, "multiplier"),
    "pore_distribution_sigma": ParameterSpec(0.0, 0.0, 0.40, "log-radius sigma"),
    "donnan_screening": ParameterSpec(1.0, 0.05, 1.0, "fraction"),
    "polymer_permeability_multiplier": ParameterSpec(1.0, 0.10, 10.0, "multiplier", "log"),
    "concentration_polarization_multiplier": ParameterSpec(1.0, 0.50, 3.0, "multiplier"),
}
PARAMETER_REGISTRY_VERSION = 1


class MissingParameterError(ValueError):
    pass


class JsonReferenceParameterProvider:
    """Hierarchical parameter priors stored in a portable JSON artifact.

    Expected top-level lanes are ``compound_membrane``, ``membrane``,
    ``compound``, ``membrane_type``, and ``global``.  Each selected record maps
    parameter names to either a number or a value/low/high/confidence object.
    """

    def __init__(self, path):
        self.path = Path(path)
        self.payload = json.loads(self.path.read_text(encoding="utf-8"))

    def lookup_parameter(self, name, context):
        compound = str(context.get("compound_name", "")).strip()
        membrane = str(context.get("membrane_name", "")).strip()
        membrane_type = str(context.get("membrane_type", "")).strip().upper()
        candidates = [
            ("compound_membrane", f"{compound}|{membrane}"),
            ("membrane", membrane),
            ("compound", compound),
            ("membrane_type", membrane_type),
            ("global", "default"),
        ]
        for lane, key in candidates:
            if not key:
                continue
            record = self.payload.get(lane, {}).get(key, {})
            if name not in record:
                continue
            item = record[name]
            if not isinstance(item, Mapping):
                item = {"value": item}
            output = dict(item)
            output.setdefault("source", f"reference_database:{lane}")
            return output
        return None


class ParameterResolver:
    """Resolve inputs using explicit values, derivations, estimator, then priors."""

    VALID_POLICIES = {"legacy", "infer", "strict"}

    def __init__(self, policy="legacy", estimator=None, reference_provider=None):
        if policy not in self.VALID_POLICIES:
            raise ValueError(
                f"missing_parameter_policy must be one of {sorted(self.VALID_POLICIES)}"
            )
        self.policy = policy
        self.estimator = estimator
        self.reference_provider = reference_provider

    @staticmethod
    def _finite(value):
        try:
            number = float(value)
            return number if math.isfinite(number) else None
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _clip(value, spec):
        return float(min(max(float(value), spec.low), spec.high))

    def _estimated(self, name, context):
        if self.estimator is None:
            return None
        prediction = self.estimator.predict_parameter_distributions(context)
        item = prediction.get(name) if isinstance(prediction, Mapping) else None
        if not isinstance(item, Mapping):
            return None
        spec = PARAMETER_REGISTRY[name]
        value = self._finite(item.get("value"))
        if value is None:
            return None
        return ResolvedParameter(
            self._clip(value, spec),
            self._clip(item.get("low", value), spec),
            self._clip(item.get("high", value), spec),
            "ml_estimate",
            float(np.clip(item.get("confidence", 0.5), 0.0, 1.0)),
            True,
            spec.units,
        )

    def _reference_value(self, name, context):
        if self.reference_provider is None:
            return None
        item = self.reference_provider.lookup_parameter(name, context)
        if item is None:
            return None
        spec = PARAMETER_REGISTRY[name]
        if not isinstance(item, Mapping):
            item = {"value": item}
        value = self._finite(item.get("value"))
        if value is None:
            return None
        return ResolvedParameter(
            self._clip(value, spec),
            self._clip(item.get("low", value), spec),
            self._clip(item.get("high", value), spec),
            str(item.get("source", "reference_database")),
            float(np.clip(item.get("confidence", 0.75), 0.0, 1.0)),
            True,
            spec.units,
        )

    def resolve(self, supplied: Mapping[str, Any], context=None):
        context = dict(context or {})
        resolved: dict[str, ResolvedParameter] = {}
        missing = []
        for name, spec in PARAMETER_REGISTRY.items():
            value = self._finite(supplied.get(name))
            if value is not None:
                if value < spec.low or value > spec.high:
                    raise ValueError(
                        f"parameter '{name}'={value:g} is outside "
                        f"[{spec.low:g}, {spec.high:g}]"
                    )
                resolved[name] = ResolvedParameter(
                    value, value, value,
                    "explicit", 1.0, False, spec.units,
                )
                continue

            # Safe deterministic relations used before statistical inference.
            derived = None
            if name == "ionic_strength_mM":
                c_feed = self._finite(context.get("C_feed"))
                if c_feed is not None:
                    derived = ResolvedParameter(
                        self._clip(c_feed, spec),
                        self._clip(max(c_feed * 0.5, spec.low), spec),
                        self._clip(min(c_feed * 2.0, spec.high), spec),
                        "derived_from_feed_concentration", 0.55, True, spec.units,
                    )
            elif name == "membrane_thickness_m":
                default_thickness = self._finite(context.get("default_membrane_thickness_m"))
                if default_thickness is not None:
                    derived = ResolvedParameter(
                        self._clip(default_thickness, spec),
                        self._clip(default_thickness * 0.5, spec),
                        self._clip(default_thickness * 2.0, spec),
                        "simulator_geometry", 0.65, True, spec.units,
                    )
            if derived is not None:
                resolved[name] = derived
                continue

            reference_value = self._reference_value(name, {**context, **supplied})
            if reference_value is not None:
                resolved[name] = reference_value
                continue

            estimate = self._estimated(name, {**context, **supplied})
            if estimate is not None:
                resolved[name] = estimate
                continue

            if self.policy == "strict":
                missing.append(name)
                continue

            # Legacy values are tagged separately so callers can distinguish
            # silent historical behavior from an uncertainty-bearing prior.
            if self.policy == "legacy":
                resolved[name] = ResolvedParameter(
                    spec.default, spec.default, spec.default,
                    "legacy_default", 0.25, True, spec.units,
                )
            else:
                # The central theory value is accompanied by a deliberately broad
                # prior interval.  The distribution method propagates this range.
                low = max(spec.low, spec.default * 0.5) if spec.default > 0 else spec.low
                high = min(spec.high, spec.default * 2.0) if spec.default > 0 else spec.high
                resolved[name] = ResolvedParameter(
                    spec.default, low, high,
                    "theory_prior", 0.20, True, spec.units,
                )

        if missing:
            raise MissingParameterError(
                "Missing required RO/NF parameters: " + ", ".join(sorted(missing))
            )
        return resolved

    @staticmethod
    def serialize(resolved):
        return {name: item.to_dict() for name, item in resolved.items()}

    @staticmethod
    def deterministic_seed(context):
        payload = repr(sorted((str(k), str(v)) for k, v in context.items())).encode("utf-8")
        return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**32)

    def sample(self, resolved, samples, seed):
        """Draw bounded joint samples; an estimator may optionally supply covariance later."""
        rng = np.random.default_rng(seed)
        output = []
        for _ in range(int(samples)):
            row = {}
            for name, item in resolved.items():
                if item.value is None:
                    row[name] = None
                    continue
                if item.low == item.high:
                    row[name] = item.value
                    continue
                spec = PARAMETER_REGISTRY[name]
                if spec.distribution == "log" and item.low > 0:
                    row[name] = float(np.exp(rng.triangular(
                        np.log(item.low), np.log(item.value), np.log(item.high)
                    )))
                elif spec.distribution == "log1p":
                    row[name] = float(np.expm1(rng.triangular(
                        np.log1p(item.low), np.log1p(item.value), np.log1p(item.high)
                    )))
                else:
                    row[name] = float(rng.triangular(item.low, item.value, item.high))
            output.append(row)
        return output


def parameter_registry_payload():
    return {
        "version": PARAMETER_REGISTRY_VERSION,
        "parameters": {name: asdict(spec) for name, spec in PARAMETER_REGISTRY.items()},
    }

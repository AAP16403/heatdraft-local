"""Offline bounded inverse calibration for missing RO/NF parameters.

This module is the only supported path that may use measured rejection to infer
parameters.  Runtime prediction must use :mod:`parameter_resolution` instead.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.stats import qmc

from parameter_resolution import PARAMETER_REGISTRY


CONDITION_KEYS = {
    "pore_scale": "inferred_pore_scale",
    "pore_distribution_sigma": "pore_distribution_sigma",
    "defect_fraction": "defect_fraction",
    "donnan_screening": "donnan_screening",
    "polymer_permeability_multiplier": "polymer_permeability_multiplier",
    "concentration_polarization_multiplier": "concentration_polarization_multiplier",
}


@dataclass
class InverseCalibrationResult:
    parameters: dict
    objective: float
    mae: float
    predictions: list
    near_optimal_ranges: dict
    boundary_hits: list
    identifiability: dict
    alternative_count: int
    algorithm: str
    classification: str

    def to_dict(self):
        return {
            "parameters": self.parameters,
            "objective": self.objective,
            "mae": self.mae,
            "predictions": self.predictions,
            "near_optimal_ranges": self.near_optimal_ranges,
            "boundary_hits": self.boundary_hits,
            "identifiability": self.identifiability,
            "alternative_count": self.alternative_count,
            "algorithm": self.algorithm,
            "classification": self.classification,
        }


class BoundedInverseCalibrator:
    """Find closest plausible shared parameters for a group of observations."""

    def __init__(self, simulator, parameter_names=None, seed=20260824):
        self.simulator = simulator
        self.parameter_names = list(parameter_names or CONDITION_KEYS)
        unknown = sorted(set(self.parameter_names) - set(CONDITION_KEYS))
        if unknown:
            raise KeyError("Unsupported inverse parameter(s): " + ", ".join(unknown))
        self.seed = int(seed)
        self.bounds = [
            (PARAMETER_REGISTRY[name].low, PARAMETER_REGISTRY[name].high)
            for name in self.parameter_names
        ]
        self.priors = np.asarray(
            [PARAMETER_REGISTRY[name].default for name in self.parameter_names],
            dtype=float,
        )
        self.spans = np.asarray([high - low for low, high in self.bounds], dtype=float)

    def _predict(self, observations, vector):
        parameter_conditions = {
            CONDITION_KEYS[name]: float(value)
            for name, value in zip(self.parameter_names, vector)
        }
        output = []
        for observation in observations:
            conditions = dict(observation.get("conditions", {}))
            conditions.update(parameter_conditions)
            output.append(self.simulator.simulate_mode_RO(
                observation["smiles"], verbose=False, **conditions
            ))
        return np.asarray(output, dtype=float)

    def fit(self, observations, sobol_candidates=256, starts=8,
            near_tolerance_points=1.0, maxiter=100):
        if not observations:
            raise ValueError("At least one calibration observation is required")
        actual = np.asarray([float(item["actual"]) for item in observations])
        noise = np.asarray([
            max(float(item.get("uncertainty", 5.0)), 1.0) for item in observations
        ])

        def objective(vector):
            prediction = self._predict(observations, vector)
            absolute = np.abs(prediction - actual)
            robust = np.mean(np.where(absolute <= 25, absolute, 25 + 0.25 * (absolute - 25)) / noise)
            prior = 0.25 * np.mean(((vector - self.priors) / self.spans) ** 2)
            edge_distance = np.minimum(
                (vector - np.asarray([b[0] for b in self.bounds])) / self.spans,
                (np.asarray([b[1] for b in self.bounds]) - vector) / self.spans,
            )
            boundary = 0.02 * np.mean(np.exp(-np.maximum(edge_distance, 0.0) / 0.03))
            return float(robust + prior + boundary)

        dimension = len(self.parameter_names)
        power = int(math.ceil(math.log2(max(int(sobol_candidates), 2))))
        unit = qmc.Sobol(d=dimension, scramble=True, seed=self.seed).random_base2(power)
        candidates = qmc.scale(
            unit,
            [bound[0] for bound in self.bounds],
            [bound[1] for bound in self.bounds],
        )[:int(sobol_candidates)]
        scored = sorted(
            ((objective(candidate), candidate) for candidate in candidates),
            key=lambda item: item[0],
        )
        refined = []
        for _, candidate in scored[:max(1, int(starts))]:
            result = minimize(
                objective,
                candidate,
                method="L-BFGS-B",
                bounds=self.bounds,
                options={"maxiter": int(maxiter), "ftol": 1e-9},
            )
            refined.append((float(result.fun), np.asarray(result.x, dtype=float)))

        refined.sort(key=lambda item: item[0])
        best_score, best = refined[0]
        if len(refined) > 1 and np.std([item[0] for item in refined]) > 5.0:
            fallback = differential_evolution(
                objective, self.bounds, seed=self.seed, maxiter=20,
                popsize=6, polish=True,
            )
            if fallback.fun < best_score:
                best_score, best = float(fallback.fun), np.asarray(fallback.x)

        best_prediction = self._predict(observations, best)
        best_mae = float(np.mean(np.abs(best_prediction - actual)))
        # Include raw Sobol candidates whose mean absolute error lies close to
        # the best physical fit, not merely close in regularized objective.
        alternatives = []
        for _, candidate in scored:
            candidate_prediction = self._predict(observations, candidate)
            candidate_mae = float(np.mean(np.abs(candidate_prediction - actual)))
            if candidate_mae <= best_mae + float(near_tolerance_points):
                alternatives.append(candidate)
        alternatives.append(best)
        alternative_array = np.asarray(alternatives)

        ranges = {}
        identifiability = {}
        boundary_hits = []
        for index, name in enumerate(self.parameter_names):
            low, high = self.bounds[index]
            values = alternative_array[:, index]
            near_low, near_high = float(np.min(values)), float(np.max(values))
            ranges[name] = {"low": near_low, "high": near_high}
            relative_width = (near_high - near_low) / max(high - low, 1e-12)
            identifiability[name] = (
                "undetermined" if len(alternatives) < 3
                else "identifiable" if relative_width <= 0.20
                else "weakly_identifiable" if relative_width <= 0.60
                else "non_identifiable"
            )
            value = best[index]
            if (value - low) / (high - low) < 0.05 or (high - value) / (high - low) < 0.05:
                boundary_hits.append(name)

        if best_mae <= 5.0:
            classification = "equation_supported"
        elif best_mae <= 10.0:
            classification = "boundary_limited" if boundary_hits else "directionally_supported"
        else:
            classification = "equation_structure_failure"

        return InverseCalibrationResult(
            parameters=dict(zip(self.parameter_names, map(float, best))),
            objective=float(best_score),
            mae=best_mae,
            predictions=list(map(float, best_prediction)),
            near_optimal_ranges=ranges,
            boundary_hits=boundary_hits,
            identifiability=identifiability,
            alternative_count=int(len(alternatives)),
            algorithm="Sobol multi-start + bounded L-BFGS-B; differential-evolution fallback",
            classification=classification,
        )

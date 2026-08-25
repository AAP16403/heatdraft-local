"""Independent condition-gated RO/NF physics and residual-hybrid runtime.

This module deliberately does not import the legacy simulator.  Every mechanism
returns its gate, confidence, raw passage and applied passage so value lineage is
auditable and parallel paths cannot silently overwrite one another.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors


EPS = 1e-12
R_GAS = 8.314462618
FARADAY = 96485.33212


@dataclass
class GateResult:
    active: bool
    applicability: float
    input_confidence: float
    domain_confidence: float
    weight: float
    reason: str


@dataclass
class MechanismResult:
    name: str
    gate: GateResult
    raw_passage: float
    applied_passage: float
    state: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


@dataclass
class SimulationResult:
    prediction: float
    physics_prediction: float
    total_passage: float
    mechanisms: dict[str, MechanismResult]
    resolved_state: dict[str, Any]
    guards: list[str]
    warnings: list[str]
    equation_status: str

    def to_dict(self):
        output = asdict(self)
        return output


DEFAULT_PARAMETERS = {
    "pore_scale": 1.20,
    "steric_softness": 0.16,
    "steric_exponent": 2.0,
    "pore_diffusion_scale": 0.10,
    "sd_scale": 0.020,
    "sd_logd_slope": 0.55,
    "sd_size_nm": 0.43,
    "hydro_scale": 0.010,
    "hydro_logd_slope": 0.80,
    "hydro_size_nm": 0.50,
    "hydro_aromatic_penalty": 0.35,
    "defect_nf": 0.025,
    "defect_ro": 0.005,
    "donnan_scale": 0.75,
    "dielectric_scale": 0.55,
    "dehydration_scale": 0.55,
    "cp_scale": 0.25,
    "contact_wetting_scale": 0.25,
    "contact_partition_scale": 0.50,
    "high_rejection_scale": 0.75,
    "high_rejection_threshold": 0.48,
    "clash_penalty": 0.65,
    "breakthrough_minutes": 90.0,
}


PARAMETER_BOUNDS = {
    "pore_scale": (0.75, 2.50),
    "steric_softness": (0.04, 0.60),
    "steric_exponent": (1.0, 4.0),
    "pore_diffusion_scale": (0.005, 1.0),
    "sd_scale": (1e-4, 0.30),
    "sd_logd_slope": (0.0, 1.5),
    "sd_size_nm": (0.20, 1.20),
    "hydro_scale": (1e-5, 0.30),
    "hydro_logd_slope": (0.0, 2.0),
    "hydro_size_nm": (0.20, 1.20),
    "hydro_aromatic_penalty": (0.0, 2.0),
    "defect_nf": (0.0, 0.20),
    "defect_ro": (0.0, 0.08),
    "donnan_scale": (0.05, 2.0),
    "dielectric_scale": (0.0, 2.0),
    "dehydration_scale": (0.0, 2.0),
    "cp_scale": (0.0, 1.0),
    "contact_wetting_scale": (0.0, 0.60),
    "contact_partition_scale": (0.0, 2.0),
    "high_rejection_scale": (0.0, 2.5),
    "high_rejection_threshold": (0.20, 0.80),
    "clash_penalty": (0.0, 1.0),
    "breakthrough_minutes": (5.0, 1000.0),
}


def _finite(value, default=None):
    try:
        number = float(value)
        return number if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def _clip01(value):
    return float(np.clip(value, 0.0, 1.0))


def _sigmoid(value):
    value = float(np.clip(value, -50.0, 50.0))
    return 1.0 / (1.0 + math.exp(-value))


def canonical_membrane_name(value):
    text = str(value or "").strip().upper().replace("_", "-")
    aliases = {
        "BW30-RO": "BW30", "BW30RO": "BW30",
        "NF-90": "NF90", "NF-270": "NF270",
    }
    return aliases.get(text, text)


def _gate(applicability, input_confidence, domain_confidence, reason):
    applicability = _clip01(applicability)
    input_confidence = _clip01(input_confidence)
    domain_confidence = _clip01(domain_confidence)
    weight = applicability * input_confidence * domain_confidence
    return GateResult(weight > 1e-8, applicability, input_confidence,
                      domain_confidence, weight, reason)


class GatedTransportSimulator:
    """Standalone equation graph with independent parallel passage paths."""

    def __init__(self, parameters=None, membrane_registry=None):
        self.parameters = dict(DEFAULT_PARAMETERS)
        if parameters:
            for name, value in parameters.items():
                if name not in PARAMETER_BOUNDS:
                    raise ValueError(f"Unknown new-simulator parameter: {name}")
                low, high = PARAMETER_BOUNDS[name]
                number = float(value)
                if not low <= number <= high:
                    raise ValueError(f"{name} outside [{low}, {high}]")
                self.parameters[name] = number
        self._descriptor_cache = {}
        self.membrane_registry = {
            canonical_membrane_name(name): entry
            for name, entry in dict(membrane_registry or {}).items()
        }

    def descriptors(self, smiles):
        if smiles in self._descriptor_cache:
            return self._descriptor_cache[smiles]
        molecule = Chem.MolFromSmiles(str(smiles))
        if molecule is None:
            raise ValueError("IDENTITY_INVALID_SMILES")
        result = {
            "canonical_smiles": Chem.MolToSmiles(molecule),
            "mw": float(Descriptors.MolWt(molecule)),
            "logp": float(Crippen.MolLogP(molecule)),
            "tpsa": float(Descriptors.TPSA(molecule)),
            "hbd": float(Lipinski.NumHDonors(molecule)),
            "hba": float(Lipinski.NumHAcceptors(molecule)),
            "rings": float(Lipinski.RingCount(molecule)),
            "aromatic_rings": float(rdMolDescriptors.CalcNumAromaticRings(molecule)),
            "rotatable_bonds": float(Lipinski.NumRotatableBonds(molecule)),
        }
        # Consistent volume-derived radius; the lower bound prevents singular
        # diffusivity for very small structures without hiding the raw MW.
        molar_volume_cm3 = max(result["mw"] / 1.20, 5.0)
        result["radius_nm"] = float(
            (((3.0 * molar_volume_cm3) / (4.0 * math.pi * 6.02214076e23)) ** (1.0 / 3.0))
            * 1e7
        )
        self._descriptor_cache[smiles] = result
        return result

    @staticmethod
    def _membrane_regime(membrane_type):
        text = str(membrane_type or "").strip().upper()
        if "RO" in text or "BW" in text or "SW" in text:
            return "RO", 0.92
        if "NF" in text:
            return "NF", 0.92
        return "MIXED", 0.45

    @staticmethod
    def _effective_charge(supplied_charge, pka, ph, charge_is_effective):
        charge = _finite(supplied_charge, 0.0)
        if charge_is_effective or pka is None or ph is None or abs(charge) < EPS:
            return charge, "effective_input" if charge_is_effective else "nominal_unresolved"
        if charge < 0:
            fraction = 1.0 / (1.0 + 10.0 ** np.clip(float(pka) - float(ph), -30, 30))
        else:
            fraction = 1.0 / (1.0 + 10.0 ** np.clip(float(ph) - float(pka), -30, 30))
        return float(charge * fraction), "pka_ph_speciation"

    def simulate(self, smiles, **inputs):
        p = dict(self.parameters)
        applied_parameter_overrides = {}
        requested_overrides = inputs.get("equation_parameter_overrides") or {}
        if not isinstance(requested_overrides, dict):
            raise ValueError("equation_parameter_overrides must be a mapping")
        for name, value in requested_overrides.items():
            if name not in PARAMETER_BOUNDS:
                raise ValueError(f"Unknown equation override parameter: {name}")
            number = float(value)
            low, high = PARAMETER_BOUNDS[name]
            if not math.isfinite(number) or not low <= number <= high:
                raise ValueError(f"{name} override outside [{low}, {high}]")
            p[name] = number
            applied_parameter_overrides[name] = number
        guards, warnings = [], []
        descriptor = self.descriptors(smiles)
        supplied_mw = _finite(inputs.get("supplied_mw"))
        if supplied_mw is not None:
            delta = abs(supplied_mw - descriptor["mw"])
            relative = delta / max((supplied_mw + descriptor["mw"]) / 2.0, EPS)
            if delta > 20.0 and relative > 0.10:
                guards.append("IDENTITY_SMILES_MW_MISMATCH")

        pore_nm = _finite(inputs.get("pore_radius_nm"), 0.40)
        pressure_bar = _finite(inputs.get("pressure_bar"), 10.0)
        ph = _finite(inputs.get("pH"), 7.0)
        pka = _finite(inputs.get("pka"))
        contact_angle = _finite(inputs.get("contact_angle_deg"))
        membrane_name = canonical_membrane_name(inputs.get("membrane_name"))
        ionic_strength = _finite(inputs.get("ionic_strength_mM"))
        if ionic_strength is None:
            ionic_strength = 10.0
            warnings.append("IONIC_STRENGTH_INFERRED_LOW_CONFIDENCE")
            ionic_confidence = 0.30
        else:
            ionic_confidence = 1.0
        regime, regime_confidence = self._membrane_regime(inputs.get("membrane_type"))
        charge, charge_source = self._effective_charge(
            inputs.get("solute_charge"), pka, ph,
            bool(inputs.get("solute_charge_is_effective", True)),
        )
        # The workbook charge is generally an already-effective fractional
        # charge. pKa therefore informs sensitivity/confidence without applying
        # Henderson-Hasselbalch a second time.
        pka_proximity = (
            math.exp(-abs(ph - pka) / 1.5) if pka is not None else 0.0
        )
        charge_state_confidence = (
            0.95 - 0.20 * pka_proximity
            if charge_source == "effective_input" else 0.70
        )

        if contact_angle is None:
            contact_angle = 55.0
            contact_confidence = 0.25
            warnings.append("CONTACT_ANGLE_INFERRED_LOW_CONFIDENCE")
        else:
            contact_angle = float(np.clip(contact_angle, 0.0, 120.0))
            contact_confidence = 0.95
        membrane_hydrophobicity = _sigmoid((contact_angle - 55.0) / 10.0)
        logd = _finite(inputs.get("log_d"))
        if logd is None:
            d55 = _finite(inputs.get("log_d_55"))
            d74 = _finite(inputs.get("log_d_74"))
            if d55 is not None and d74 is not None:
                fraction = np.clip((ph - 5.5) / 1.9, 0.0, 1.0)
                logd = float(d55 + fraction * (d74 - d55))
                logd_confidence = 0.85
            else:
                logd = descriptor["logp"]
                logd_confidence = 0.45
                warnings.append("LOGD_MISSING_USING_LOGP")
        else:
            logd_confidence = 1.0

        # Geometry lineage: raw -> scale -> pressure compaction -> gated swelling.
        pore_scaled = pore_nm * p["pore_scale"]
        compaction = min(max(pressure_bar * 1e5 / 20e6, 0.0), 0.20)
        pore_compacted = pore_scaled * (1.0 - compaction)
        neutral_fraction = math.exp(-abs(charge))
        plastic_app = _sigmoid((logd - 1.2) / 0.35) * neutral_fraction
        plastic_conf = logd_confidence * regime_confidence * contact_confidence
        plastic_gate = _gate(plastic_app, plastic_conf, 0.75,
                             "neutral hydrophobic polymer swelling")
        polymer_affinity = math.exp(-2.0 * abs(
            _sigmoid((logd - 1.0) / 0.7) - membrane_hydrophobicity
        ))
        swelling = plastic_gate.weight * polymer_affinity * min(
            0.35 * max(logd - 1.0, 0.0) * math.exp(-descriptor["mw"] / 180.0),
            0.45,
        )
        pore_effective = max(pore_compacted * (1.0 + swelling), 0.03)

        projection = _finite(inputs.get("min_projection_nm"))
        if projection is not None:
            cross_section = max(projection / 2.0, 0.01)
            geometry_confidence = 0.90
        else:
            flexibility = 1.0 + 0.06 * descriptor["rotatable_bonds"]
            cross_section = descriptor["radius_nm"] / min(flexibility, 1.35)
            geometry_confidence = 0.58
            warnings.append("CROSS_SECTION_ESTIMATED")
        size_ratio = cross_section / max(pore_effective, EPS)

        steric_app = 0.70 + 0.30 * regime_confidence
        steric_domain = math.exp(-max(size_ratio - 2.5, 0.0))
        steric_gate = _gate(steric_app, geometry_confidence,
                            steric_domain, "pore/free-volume size exclusion")
        # Smooth entry probability avoids a discontinuous hard closure at lambda=1.
        smooth_entry = _sigmoid((1.0 - size_ratio) / p["steric_softness"])
        phi_steric = smooth_entry ** p["steric_exponent"]
        pore_passage_steric = phi_steric + (1.0 - steric_gate.weight) * (1.0 - phi_steric)

        zeta = _finite(inputs.get("membrane_zeta_mv"))
        donnan_app = _sigmoid((abs(charge) - 0.05) / 0.08)
        if zeta is None:
            donnan_input_conf = 0.20 * ionic_confidence
            zeta = -10.0
            warnings.append("MEMBRANE_CHARGE_INFERRED_LOW_CONFIDENCE")
        else:
            donnan_input_conf = ionic_confidence * charge_state_confidence
        debye_nm = 9.62 / math.sqrt(max(ionic_strength, 1e-6))
        overlap = _sigmoid((debye_nm / max(pore_effective, EPS) - 0.10) / 0.12)
        donnan_gate = _gate(donnan_app * overlap, donnan_input_conf,
                            regime_confidence, "charged co-ion exclusion")
        same_sign = charge * zeta > 0
        rho = p["donnan_scale"] * 0.37 * abs(zeta) / (2.0 * max(ionic_strength, EPS))
        phi_donnan = (
            (math.sqrt(rho * rho + 1.0) - rho) ** abs(charge)
            if same_sign and abs(charge) > EPS else 1.0
        )
        donnan_passage = 1.0 - donnan_gate.weight * (1.0 - phi_donnan)

        polar_density = descriptor["tpsa"] / max(descriptor["mw"], 1.0)
        dielectric_app = _sigmoid((abs(charge) + polar_density - 0.12) / 0.10)
        dielectric_gate = _gate(dielectric_app, 0.65, regime_confidence,
                                "polar solvation penalty in confined water")
        phi_dielectric = math.exp(-p["dielectric_scale"] * (
            charge * charge + 0.35 * polar_density
        ) / max(descriptor["radius_nm"], 0.08))
        dielectric_passage = 1.0 - dielectric_gate.weight * (1.0 - phi_dielectric)

        hydration_index = descriptor["hbd"] + descriptor["hba"] + 2.0 * abs(charge)
        dehydration_app = _sigmoid((size_ratio - 0.60) / 0.15) * _sigmoid(
            (hydration_index - 1.5) / 1.0
        )
        dehydration_gate = _gate(dehydration_app, 0.62, geometry_confidence,
                                 "hydration stripping under confinement")
        phi_dehydration = math.exp(-p["dehydration_scale"] * hydration_index
                                   * max(size_ratio - 0.55, 0.0))
        dehydration_passage = 1.0 - dehydration_gate.weight * (1.0 - phi_dehydration)

        selective_partition = np.clip(
            pore_passage_steric * donnan_passage * dielectric_passage * dehydration_passage,
            0.0, 1.0,
        )
        pressure_drive = pressure_bar / (pressure_bar + 3.0)
        cp_penalty = 1.0 - p["cp_scale"] * _sigmoid(
            (_finite(inputs.get("C_feed"), 0.05) - 1.0) / 1.0
        )
        wetting_factor = 1.0 - (
            p["contact_wetting_scale"] * membrane_hydrophobicity
            * contact_confidence
        )
        pore_raw_base = _clip01(
            selective_partition * p["pore_diffusion_scale"]
            / max(pressure_drive, 0.05) * cp_penalty * wetting_factor
        )
        pore_gate = _gate(1.0, geometry_confidence, steric_domain,
                          "selective aqueous-pore transport")
        sd_app = {"RO": 1.0, "NF": 0.60, "MIXED": 0.75}[regime]
        sd_gate = _gate(sd_app, regime_confidence * logd_confidence, 0.80,
                        "independent dense-polymer solution diffusion")
        sd_raw = _clip01(
            p["sd_scale"] * math.exp(p["sd_logd_slope"] * np.clip(logd, -3, 5))
            * math.exp(-((descriptor["radius_nm"] / p["sd_size_nm"]) ** 2))
            / max(pressure_drive, 0.05)
        )
        sd_applied = sd_gate.weight * sd_raw

        hydro_app = neutral_fraction * _sigmoid((logd - 1.0) / 0.35)
        hydro_domain = math.exp(-max(descriptor["radius_nm"] - 0.9, 0.0) / 0.2)
        hydro_gate = _gate(hydro_app, logd_confidence * regime_confidence,
                           hydro_domain, "neutral hydrophobic polymer partition")
        solute_hydrophobicity = _sigmoid((logd - 1.0) / 0.7)
        contact_affinity = math.exp(-2.0 * abs(
            solute_hydrophobicity - membrane_hydrophobicity
        ))
        contact_partition = 1.0 + (
            p["contact_partition_scale"] * contact_affinity
            * contact_confidence
        )
        hydro_raw = _clip01(
            p["hydro_scale"] * math.exp(p["hydro_logd_slope"] * np.clip(logd, -2, 5))
            * math.exp(-((descriptor["radius_nm"] / p["hydro_size_nm"]) ** 2))
            * math.exp(-p["hydro_aromatic_penalty"] * descriptor["aromatic_rings"])
            / max(pressure_drive, 0.05) * contact_partition
        )

        defect_prior = p["defect_ro"] if regime == "RO" else p["defect_nf"]
        defect_gate = _gate(1.0, 0.35, regime_confidence,
                            "membrane-level defect prior without row evidence")
        defect_raw = defect_prior

        # A high-rejection gate fires only when multiple independent exclusion
        # mechanisms agree. Importance weights are explicit and their effective
        # contribution is reduced by each mechanism's own confidence gate.
        exclusion_values = np.asarray([
            steric_gate.weight * (1.0 - phi_steric),
            donnan_gate.weight * (1.0 - phi_donnan),
            dielectric_gate.weight * (1.0 - phi_dielectric),
            dehydration_gate.weight * (1.0 - phi_dehydration),
        ])
        importance = np.asarray([0.38, 0.27, 0.14, 0.21])
        exclusion_score = float(np.dot(importance, exclusion_values))
        support_count = int(np.sum(exclusion_values >= 0.12))
        multi_support = _sigmoid((support_count - 1.5) / 0.35)
        disagreement = float(np.sqrt(np.dot(
            importance, (exclusion_values - exclusion_score) ** 2
        )))
        agreement = _clip01(1.0 - 1.8 * disagreement)
        alternative_passage = _clip01(
            sd_gate.weight * sd_raw + hydro_gate.weight * hydro_raw
            + defect_gate.weight * defect_raw
        )
        clash_score = (
            _sigmoid((exclusion_score - 0.35) / 0.08)
            * _sigmoid((alternative_passage - 0.025) / 0.015)
        )
        clash_gate = _gate(
            clash_score, min(logd_confidence, geometry_confidence),
            regime_confidence, "exclusion-versus-partition mechanism conflict",
        )
        high_rejection_app = (
            _sigmoid((exclusion_score - p["high_rejection_threshold"]) / 0.08)
            * multi_support
        )
        high_rejection_domain = agreement * (
            1.0 - p["clash_penalty"] * clash_gate.weight
        )
        high_rejection_gate = _gate(
            high_rejection_app,
            float(np.mean([
                geometry_confidence, charge_state_confidence,
                contact_confidence, regime_confidence,
            ])),
            high_rejection_domain,
            "multi-mechanism high-rejection consensus",
        )
        high_rejection_attenuation = math.exp(
            -p["high_rejection_scale"] * high_rejection_gate.weight
            * exclusion_score
        )
        pore_raw = _clip01(pore_raw_base * high_rejection_attenuation)
        pore_applied = pore_gate.weight * pore_raw
        sd_applied = sd_gate.weight * sd_raw
        hydro_applied = hydro_gate.weight * hydro_raw
        defect_applied = defect_gate.weight * defect_raw

        mechanisms = {
            "steric": MechanismResult("steric", steric_gate, 1.0 - phi_steric,
                                       steric_gate.weight * (1.0 - phi_steric),
                                       {"size_ratio": size_ratio, "phi": phi_steric}),
            "donnan": MechanismResult("donnan", donnan_gate, 1.0 - phi_donnan,
                                       donnan_gate.weight * (1.0 - phi_donnan),
                                       {"phi": phi_donnan, "debye_nm": debye_nm}),
            "dielectric": MechanismResult("dielectric", dielectric_gate,
                                           1.0 - phi_dielectric,
                                           dielectric_gate.weight * (1.0 - phi_dielectric),
                                           {"phi": phi_dielectric}),
            "dehydration": MechanismResult("dehydration", dehydration_gate,
                                            1.0 - phi_dehydration,
                                            dehydration_gate.weight * (1.0 - phi_dehydration),
                                            {"phi": phi_dehydration}),
            "pore": MechanismResult("pore", pore_gate, pore_raw, pore_applied),
            "solution_diffusion": MechanismResult("solution_diffusion", sd_gate,
                                                    sd_raw, sd_applied),
            "hydrophobic": MechanismResult("hydrophobic", hydro_gate,
                                            hydro_raw, hydro_applied),
            "defect": MechanismResult("defect", defect_gate,
                                       defect_raw, defect_applied),
            "high_rejection": MechanismResult(
                "high_rejection", high_rejection_gate,
                1.0 - high_rejection_attenuation,
                high_rejection_gate.weight * (1.0 - high_rejection_attenuation),
                {"exclusion_score": exclusion_score,
                 "support_count": float(support_count),
                 "agreement": agreement},
            ),
            "mechanism_clash": MechanismResult(
                "mechanism_clash", clash_gate, clash_score,
                clash_gate.weight * clash_score,
                {"alternative_passage": alternative_passage,
                 "exclusion_score": exclusion_score},
            ),
        }

        # Independent solute passages are additive flux contributions and are
        # bounded only after summation. No path's gate can erase another path.
        total_passage = _clip01(pore_applied + sd_applied + hydro_applied + defect_applied)

        time_min = _finite(inputs.get("measurement_time_min"))
        sorption_gate = _gate(
            _sigmoid((logd - 1.0) / 0.4) * contact_affinity,
            (1.0 if time_min is not None else 0.20) * contact_confidence,
                              regime_confidence, "time-dependent sorption stage")
        if time_min is None:
            warnings.append("MISSING_MEASUREMENT_TIME")
        else:
            saturation = 1.0 - math.exp(-max(time_min, 0.0) /
                                        p["breakthrough_minutes"])
            early_adsorption = sorption_gate.weight * (1.0 - saturation) * 0.35
            total_passage *= 1.0 - early_adsorption
        mechanisms["sorption"] = MechanismResult(
            "sorption", sorption_gate,
            0.0 if time_min is None else 1.0 - saturation,
            0.0 if time_min is None else early_adsorption,
        )

        # Exact-membrane empirical selectivity is learned from training rows
        # only, expressed as a shrunken logit-passage offset, and gated by its
        # support. Unknown membranes receive no correction.
        membrane_entry = self.membrane_registry.get(membrane_name)
        if membrane_entry:
            membrane_offset = float(np.clip(
                membrane_entry.get("passage_logit_offset", 0.0), -2.5, 2.5
            ))
            membrane_support_confidence = _clip01(
                membrane_entry.get("confidence", 0.0)
            )
            membrane_gate = _gate(
                1.0, membrane_support_confidence, regime_confidence,
                "train-only exact-membrane passage calibration",
            )
            passage_before_membrane = float(total_passage)
            bounded_passage = float(np.clip(total_passage, 1e-4, 1.0 - 1e-4))
            passage_logit = math.log(bounded_passage / (1.0 - bounded_passage))
            total_passage = _sigmoid(
                passage_logit + membrane_gate.weight * membrane_offset
            )
        else:
            membrane_offset = 0.0
            membrane_support_confidence = 0.0
            membrane_gate = _gate(
                0.0, 0.0, regime_confidence,
                "no train-supported exact-membrane calibration",
            )
            passage_before_membrane = float(total_passage)
            if membrane_name:
                warnings.append("MEMBRANE_REGISTRY_UNAVAILABLE")
        mechanisms["membrane_selectivity"] = MechanismResult(
            "membrane_selectivity", membrane_gate,
            membrane_offset, float(total_passage - passage_before_membrane),
            {"support_confidence": membrane_support_confidence},
        )

        physics = 100.0 * (1.0 - total_passage)
        saturation_flags = 0
        if phi_steric < 1e-4:
            guards.append("STERIC_PARTITION_SATURATED")
            saturation_flags += 1
        if physics > 99.5:
            guards.append("PREDICTION_SATURATED")
            saturation_flags += 1
        if len(guards) and "IDENTITY_SMILES_MW_MISMATCH" in guards:
            status = "invalid_input"
        elif saturation_flags >= 2:
            status = "structure_limited"
        elif clash_gate.weight >= 0.25:
            status = "mechanism_conflict"
        else:
            status = "ok"

        resolved = {
            **descriptor,
            "pore_raw_nm": pore_nm,
            "pore_scaled_nm": pore_scaled,
            "pore_compacted_nm": pore_compacted,
            "pore_effective_nm": pore_effective,
            "pressure_bar": pressure_bar,
            "pH": ph,
            "pka": pka,
            "pka_proximity": pka_proximity,
            "effective_charge": charge,
            "charge_source": charge_source,
            "charge_state_confidence": charge_state_confidence,
            "ionic_strength_mM": ionic_strength,
            "logd": logd,
            "contact_angle_deg": contact_angle,
            "contact_angle_confidence": contact_confidence,
            "membrane_hydrophobicity": membrane_hydrophobicity,
            "membrane_name": membrane_name,
            "membrane_regime": regime,
            "membrane_regime_confidence": regime_confidence,
            "exclusion_score": exclusion_score,
            "mechanism_clash_score": clash_score,
            "membrane_passage_logit_offset": membrane_offset,
            "equation_parameter_overrides": applied_parameter_overrides,
        }
        return SimulationResult(
            prediction=float(physics), physics_prediction=float(physics),
            total_passage=float(total_passage), mechanisms=mechanisms,
            resolved_state=resolved, guards=guards, warnings=warnings,
            equation_status=status,
        )


HYBRID_FEATURES = [
    "physics", "mw", "radius_nm", "logp", "tpsa", "hbd", "hba",
    "rings", "aromatic_rings", "rotatable_bonds", "pore_effective_nm",
    "pressure_bar", "pH", "pka_proximity", "effective_charge",
    "charge_state_confidence", "ionic_strength_mM", "logd",
    "contact_angle_deg", "membrane_hydrophobicity",
    "regime_ro", "regime_nf", "steric_weight", "donnan_weight",
    "dielectric_weight", "dehydration_weight", "pore_passage", "sd_passage",
    "hydro_passage", "defect_passage", "sorption_weight",
    "exclusion_score", "high_rejection_weight", "mechanism_clash_score",
    "membrane_selectivity_weight", "membrane_passage_logit_offset",
    "structure_limited", "mechanism_conflict",
]


def hybrid_feature_vector(result):
    s = result.resolved_state
    m = result.mechanisms
    regime = s["membrane_regime"]
    values = [
        result.physics_prediction, s["mw"], s["radius_nm"], s["logp"], s["tpsa"],
        s["hbd"], s["hba"], s["rings"], s["aromatic_rings"], s["rotatable_bonds"],
        s["pore_effective_nm"], s["pressure_bar"], s["pH"], s["pka_proximity"],
        s["effective_charge"], s["charge_state_confidence"],
        s["ionic_strength_mM"], s["logd"], s["contact_angle_deg"],
        s["membrane_hydrophobicity"], float(regime == "RO"), float(regime == "NF"),
        m["steric"].gate.weight, m["donnan"].gate.weight,
        m["dielectric"].gate.weight, m["dehydration"].gate.weight,
        m["pore"].applied_passage, m["solution_diffusion"].applied_passage,
        m["hydrophobic"].applied_passage, m["defect"].applied_passage,
        m["sorption"].gate.weight, s["exclusion_score"],
        m["high_rejection"].gate.weight, s["mechanism_clash_score"],
        m["membrane_selectivity"].gate.weight,
        s["membrane_passage_logit_offset"],
        float(result.equation_status == "structure_limited"),
        float(result.equation_status == "mechanism_conflict"),
    ]
    return np.asarray(values, dtype=float)


def upper_tail_physics_support(result):
    """Return equation support for protecting a high rejection from ML reversal."""
    s = result.resolved_state
    m = result.mechanisms
    membrane_selectivity = (
        m["membrane_selectivity"].gate.weight
        * _sigmoid((-s["membrane_passage_logit_offset"] - 0.10) / 0.35)
    )
    mechanistic_support = max(
        m["high_rejection"].gate.weight,
        s["exclusion_score"],
        membrane_selectivity,
    )
    tail_applicability = _sigmoid((result.physics_prediction - 72.0) / 6.0)
    clash_relaxation = 1.0 - 0.50 * m["mechanism_clash"].gate.weight
    return _clip01(
        tail_applicability * mechanistic_support * clash_relaxation
    )


def input_completeness_gate(result):
    """Attenuate ML when critical physical inputs were inferred or unavailable."""
    warning_cost = {
        "IONIC_STRENGTH_INFERRED_LOW_CONFIDENCE": 0.50,
        "LOGD_MISSING_USING_LOGP": 1.00,
        "CROSS_SECTION_ESTIMATED": 1.00,
        "MEMBRANE_CHARGE_INFERRED_LOW_CONFIDENCE": 0.75,
        "MISSING_MEASUREMENT_TIME": 0.50,
        "CONTACT_ANGLE_INFERRED_LOW_CONFIDENCE": 0.75,
        "MEMBRANE_REGISTRY_UNAVAILABLE": 0.75,
    }
    cost = sum(warning_cost.get(warning, 0.0) for warning in result.warnings)
    return float(math.exp(-0.30 * cost))


class IndependentGatedHybrid:
    def __init__(self, payload):
        if payload["feature_names"] != HYBRID_FEATURES:
            raise ValueError("Independent hybrid feature schema mismatch")
        self.payload = payload
        self.simulator = GatedTransportSimulator(
            payload["physics_parameters"], payload.get("membrane_registry", {})
        )
        self.model = payload["model"]
        self.lower = np.asarray(payload["feature_lower"], dtype=float)
        self.upper = np.asarray(payload["feature_upper"], dtype=float)
        self.gate_floor = float(payload.get("residual_gate_floor", 0.25))
        self.cap = float(payload.get("correction_cap", 80.0))
        self.upper_tail_protection = float(
            payload.get("upper_tail_residual_protection", 0.0)
        )

    @classmethod
    def load(cls, path="models/independent_gated_hybrid.joblib"):
        return cls(joblib.load(path))

    def predict(self, smiles, return_details=False, **inputs):
        result = self.simulator.simulate(smiles, **inputs)
        vector = hybrid_feature_vector(result)
        raw_span = self.upper - self.lower
        variable = raw_span > 1e-9
        span = np.where(variable, raw_span, 1.0)
        exceedance = np.where(
            variable,
            np.maximum(self.lower - vector, 0.0) / span
            + np.maximum(vector - self.upper, 0.0) / span,
            (np.abs(vector - self.lower) > 1e-9).astype(float),
        )
        ood = float(np.mean(exceedance))
        domain_gate = math.exp(-2.0 * ood)
        essential_confidences = [
            result.mechanisms[name].gate.input_confidence
            for name in ("pore", "solution_diffusion", "hydrophobic", "defect")
            if result.mechanisms[name].gate.active
        ]
        confidence = float(np.mean(essential_confidences)) if essential_confidences else 0.0
        confidence_gate = self.gate_floor + (1.0 - self.gate_floor) * confidence
        if result.equation_status == "structure_limited":
            structure_gate = 0.75
        elif result.equation_status == "mechanism_conflict":
            structure_gate = 0.60
        else:
            structure_gate = 1.0
        completeness_gate = input_completeness_gate(result)
        residual_gate = float(np.clip(
            domain_gate * confidence_gate * structure_gate * completeness_gate,
            0.0, 1.0,
        ))
        raw = float(np.clip(self.model.predict(vector.reshape(1, -1))[0], -self.cap, self.cap))
        tail_support = upper_tail_physics_support(result)
        if raw < 0.0:
            residual_gate *= 1.0 - self.upper_tail_protection * tail_support
        correction = residual_gate * raw
        prediction = float(np.clip(result.physics_prediction + correction, 0.0, 100.0))
        if not return_details:
            return prediction
        details = result.to_dict()
        details.update({
            "prediction": prediction,
            "raw_residual_correction": raw,
            "applied_correction": correction,
            "residual_gate": residual_gate,
            "domain_gate": domain_gate,
            "confidence_gate": confidence_gate,
            "input_completeness_gate": completeness_gate,
            "ood_distance": ood,
            "upper_tail_physics_support": tail_support,
            "upper_tail_residual_protection": self.upper_tail_protection,
            "model_version": self.payload.get("version", "independent-gated-v1"),
        })
        return details


COUPLED_PARAMETERS = [
    "pore_scale", "pore_diffusion_scale", "donnan_scale",
    "dielectric_scale", "dehydration_scale", "sd_scale", "hydro_scale",
    "defect_nf", "defect_ro", "cp_scale", "contact_wetting_scale",
    "contact_partition_scale", "high_rejection_scale",
]


class CoupledPhysicsHybrid:
    """ML proposes equation modifiers; the final value is always physics output."""

    def __init__(self, payload):
        if payload["feature_names"] != HYBRID_FEATURES:
            raise ValueError("Coupled hybrid feature schema mismatch")
        if payload["coupled_parameters"] != COUPLED_PARAMETERS:
            raise ValueError("Coupled equation parameter schema mismatch")
        self.payload = payload
        self.simulator = GatedTransportSimulator(
            payload["physics_parameters"], payload.get("membrane_registry", {})
        )
        self.model = payload["parameter_model"]
        self.lower = np.asarray(payload["feature_lower"], dtype=float)
        self.upper = np.asarray(payload["feature_upper"], dtype=float)
        self.strength = float(payload.get("coupling_strength", 1.0))
        limits = payload.get("log_delta_limits", {})
        self.log_delta_limits = np.asarray([
            float(limits.get(name, 0.75)) for name in COUPLED_PARAMETERS
        ])

    @classmethod
    def load(cls, path="models/coupled_gated_hybrid.joblib"):
        return cls(joblib.load(path))

    def predict(self, smiles, return_details=False, **inputs):
        base = self.simulator.simulate(smiles, **inputs)
        vector = hybrid_feature_vector(base)
        raw_log_deltas = np.asarray(
            self.model.predict(vector.reshape(1, -1))[0], dtype=float
        )
        return self.predict_from_modifiers(
            smiles, raw_log_deltas, return_details=return_details,
            base_result=base, feature_vector=vector, **inputs,
        )

    def predict_from_modifiers(
        self, smiles, raw_log_deltas, return_details=False,
        base_result=None, feature_vector=None, **inputs,
    ):
        """Apply already-batched ML modifiers and rerun the equation graph."""
        base = base_result or self.simulator.simulate(smiles, **inputs)
        vector = (
            np.asarray(feature_vector, dtype=float)
            if feature_vector is not None else hybrid_feature_vector(base)
        )
        raw_span = self.upper - self.lower
        variable = raw_span > 1e-9
        span = np.where(variable, raw_span, 1.0)
        exceedance = np.where(
            variable,
            np.maximum(self.lower - vector, 0.0) / span
            + np.maximum(vector - self.upper, 0.0) / span,
            (np.abs(vector - self.lower) > 1e-9).astype(float),
        )
        ood = float(np.mean(exceedance))
        domain_gate = math.exp(-2.0 * ood)
        completeness_gate = input_completeness_gate(base)
        clash_gate = (
            0.65 if base.equation_status == "mechanism_conflict" else 1.0
        )
        structure_gate = (
            0.75 if base.equation_status == "structure_limited" else 1.0
        )
        coupling_gate = float(np.clip(
            domain_gate * completeness_gate * clash_gate * structure_gate,
            0.0, 1.0,
        ))
        raw_log_deltas = np.asarray(raw_log_deltas, dtype=float)
        raw_log_deltas = np.clip(
            raw_log_deltas, -self.log_delta_limits, self.log_delta_limits
        )
        applied_log_deltas = (
            self.strength * coupling_gate * raw_log_deltas
        )
        regime = base.resolved_state["membrane_regime"]
        overrides = {}
        for index, name in enumerate(COUPLED_PARAMETERS):
            if name == "defect_nf" and regime == "RO":
                applied_log_deltas[index] = 0.0
            if name == "defect_ro" and regime != "RO":
                applied_log_deltas[index] = 0.0
            low, high = PARAMETER_BOUNDS[name]
            value = self.simulator.parameters[name] * math.exp(
                applied_log_deltas[index]
            )
            overrides[name] = float(np.clip(value, low, high))
        final = self.simulator.simulate(
            smiles, **{**inputs, "equation_parameter_overrides": overrides}
        )
        if not return_details:
            return final.physics_prediction
        details = final.to_dict()
        details.update({
            "prediction": final.physics_prediction,
            "base_physics_prediction": base.physics_prediction,
            "coupled_physics_prediction": final.physics_prediction,
            "coupling_gate": coupling_gate,
            "domain_gate": domain_gate,
            "input_completeness_gate": completeness_gate,
            "raw_log_parameter_modifiers": dict(zip(
                COUPLED_PARAMETERS, raw_log_deltas.tolist()
            )),
            "applied_log_parameter_modifiers": dict(zip(
                COUPLED_PARAMETERS, applied_log_deltas.tolist()
            )),
            "equation_parameter_overrides": overrides,
            "model_version": self.payload.get("version", "coupled-gated-v3"),
            "no_additive_residual": True,
        })
        return details

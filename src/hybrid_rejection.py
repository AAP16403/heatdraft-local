"""Small situation-aware ML correction layered on the RO/NF physics simulator."""

import math

import joblib
import numpy as np

from parameter_resolution import JsonReferenceParameterProvider
from simulate_removal import OmniMembraneSimulator


FEATURE_NAMES = [
    "physics_prediction",
    "mw",
    "stokes_radius_nm",
    "logp",
    "tpsa",
    "hbd",
    "hba",
    "asphericity",
    "eccentricity",
    "aromatic_rings",
    "pore_radius_nm",
    "pressure_bar",
    "zeta_mv",
    "contact_angle_deg",
    "effective_charge",
    "pH",
    "pka",
    "feed_concentration_molm3",
    "membrane_is_ro",
    "radius_to_pore",
    "pressure_to_pore",
    "charge_zeta",
    "logp_wetting",
    "missing_zeta",
    "missing_contact_angle",
    "missing_pH",
    "missing_pka",
    # --- chemical / solubility descriptors ---
    "water_solubility_mg_L",
    "abraham_E",
    "abraham_S",
    "abraham_A",
    "abraham_B",
    "abraham_V",
    "missing_ws",
    "missing_lser",
    # --- Internal Physics States ---
    "phi_steric",
    "phi_donnan",
    "phi_diel",
    "phi_dehyd",
    "S_eff",
    "lser_affinity",
    "dyn_lser_weight",
    # --- New Dataset Features ---
    "membrane_thickness_m",
    "diffusion_coeff_m2s",
    "solute_density_gcm3",
    "log_d_55",
    "log_d_74",
    "delta_gs_m",
    "surface_tension_solute",
    "surface_energy_membrane",
    "rms_roughness_nm",
    "measurement_time_min",
    "mwco_da",
    "flag_donnan_active",
    "flag_xdlvo_active",
    "flag_compaction_active",
    "flag_wenzel_active",
    "flag_steric_breakdown",
]


def _finite(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else np.nan
    except (TypeError, ValueError):
        return np.nan


def _membrane_is_ro(membrane_type):
    if membrane_type is None:
        return np.nan
    text = str(membrane_type).strip().upper()
    if text == "RO" or "BW" in text or "SW" in text:
        return 1.0
    if text == "NF" or "NF" in text:
        return 0.0
    return np.nan


def build_hybrid_features(
    simulator,
    smiles,
    *,
    C_feed=None,
    pore_radius_nm=None,
    pressure_bar=None,
    membrane_zeta_mv=None,
    solute_charge=None,
    contact_angle_deg=None,
    pka=None,
    pH=None,
    membrane_type=None,
    solute_charge_is_effective=True,
    WS_mg_L=None,
    abraham_E=None,
    abraham_S=None,
    abraham_A=None,
    abraham_B=None,
    abraham_V=None,
    # --- New Advanced Physics/Dataset features ---
    membrane_charge_density_molm3=None,
    membrane_thickness_m=None,
    stokes_radius_nm=None,
    diffusion_coeff_m2s=None,
    solute_density_gcm3=None,
    log_d=None,
    log_d_55=None,
    log_d_74=None,
    min_projection_nm=None,
    max_projection_nm=None,
    delta_gs_m=None,
    surface_tension_solute=None,
    surface_energy_membrane=None,
    rms_roughness_nm=None,
    measurement_time_min=None,
    mwco_da=None,
    parameter_context=None,
):
    """Return a physics prediction and compact nonlinear-correction features."""
    mw, radius, estimated_charge, logp, asphericity, hbd, hba, tpsa, ecc, arom = (
        simulator.estimate_molecule(smiles)
    )
    c_feed = simulator.C_feed_default if C_feed is None else float(C_feed)
    pore = pore_radius_nm
    if pore is None:
        pore = simulator.r_p * 1e9
    pressure = pressure_bar
    if pressure is None:
        pressure = simulator.P_0 / 1e5

    if solute_charge is None:
        effective_charge = simulator.effective_ionization(
            estimated_charge, pka, pH
        )
    elif solute_charge_is_effective:
        effective_charge = float(solute_charge)
    else:
        effective_charge = simulator.effective_ionization(
            solute_charge, pka, pH
        )

    physics, internals = simulator.simulate_mode_RO(
        smiles,
        C_feed=c_feed,
        pore_radius_nm=pore_radius_nm,
        pressure_bar=pressure_bar,
        membrane_zeta_mv=membrane_zeta_mv,
        solute_charge=solute_charge,
        contact_angle_deg=contact_angle_deg,
        pka=pka,
        pH=pH,
        WS_mg_L=WS_mg_L,
        abraham_E=abraham_E,
        abraham_S=abraham_S,
        abraham_A=abraham_A,
        abraham_B=abraham_B,
        abraham_V=abraham_V,
        membrane_charge_density_molm3=membrane_charge_density_molm3,
        membrane_thickness_m=membrane_thickness_m,
        stokes_radius_nm=stokes_radius_nm,
        diffusion_coeff_m2s=diffusion_coeff_m2s,
        solute_density_gcm3=solute_density_gcm3,
        log_d=log_d,
        log_d_55=log_d_55,
        log_d_74=log_d_74,
        min_projection_nm=min_projection_nm,
        max_projection_nm=max_projection_nm,
        delta_gs_m=delta_gs_m,
        surface_tension_solute=surface_tension_solute,
        surface_energy_membrane=surface_energy_membrane,
        rms_roughness_nm=rms_roughness_nm,
        measurement_time_min=measurement_time_min,
        mwco_da=mwco_da,
        parameter_context=parameter_context,
        solute_charge_is_effective=solute_charge_is_effective,
        verbose=False,
        return_internals=True,
    )

    zeta = _finite(membrane_zeta_mv)
    angle = _finite(contact_angle_deg)
    pH_value = _finite(pH)
    pka_value = _finite(pka)
    radius_nm = radius * 1e9
    radius_to_pore = radius_nm / max(float(pore), 1e-9)
    pressure_to_pore = float(pressure) / max(float(pore), 1e-9)
    charge_zeta = (
        effective_charge * zeta if math.isfinite(zeta) else np.nan
    )
    logp_wetting = (
        logp
        * (
            angle - simulator.empirical["reference_contact_angle_deg"]
        )
        / simulator.empirical["contact_angle_scale_deg"]
        if math.isfinite(angle)
        else np.nan
    )

    ws_value = _finite(WS_mg_L)
    e_value = _finite(abraham_E)
    s_value = _finite(abraham_S)
    a_value = _finite(abraham_A)
    b_value = _finite(abraham_B)
    v_value = _finite(abraham_V)
    lser_available = all(
        math.isfinite(x) for x in [e_value, s_value, a_value, b_value, v_value]
    )

    features = np.array(
        [
            physics,
            mw,
            radius_nm,
            logp,
            tpsa,
            hbd,
            hba,
            asphericity,
            ecc,
            arom,
            pore,
            pressure,
            zeta,
            angle,
            effective_charge,
            pH_value,
            pka_value,
            c_feed,
            _membrane_is_ro(membrane_type),
            radius_to_pore,
            pressure_to_pore,
            charge_zeta,
            logp_wetting,
            float(not math.isfinite(zeta)),
            float(not math.isfinite(angle)),
            float(not math.isfinite(pH_value)),
            float(not math.isfinite(pka_value)),
            # --- chemical / solubility ---
            ws_value,
            e_value,
            s_value,
            a_value,
            b_value,
            v_value,
            float(not math.isfinite(ws_value)),
            float(not lser_available),
            # --- internal physics states ---
            internals["phi_steric"],
            internals["phi_donnan"],
            internals["phi_diel"],
            internals["phi_dehyd"],
            internals["S_eff"],
            internals["lser_affinity"],
            internals["dyn_lser_weight"],
            # --- New Dataset Features ---
            np.nan_to_num(_finite(membrane_thickness_m), nan=-1.0),
            np.nan_to_num(_finite(diffusion_coeff_m2s), nan=-1.0),
            np.nan_to_num(_finite(solute_density_gcm3), nan=-1.0),
            np.nan_to_num(_finite(log_d_55), nan=-99.0),
            np.nan_to_num(_finite(log_d_74), nan=-99.0),
            np.nan_to_num(_finite(delta_gs_m), nan=0.0),
            np.nan_to_num(_finite(surface_tension_solute), nan=-1.0),
            np.nan_to_num(_finite(surface_energy_membrane), nan=-1.0),
            np.nan_to_num(_finite(rms_roughness_nm), nan=-1.0),
            np.nan_to_num(_finite(measurement_time_min), nan=-1.0),
            np.nan_to_num(_finite(mwco_da), nan=-1.0),
            internals.get("flag_donnan_active", 0.0),
            internals.get("flag_xdlvo_active", 0.0),
            internals.get("flag_compaction_active", 0.0),
            internals.get("flag_wenzel_active", 0.0),
            internals.get("flag_steric_breakdown", 0.0),
        ],
        dtype=float,
    )
    return physics, features


class HybridRejectionPredictor:
    """Physics baseline plus bounded, situation-aware residual correction."""

    def __init__(self, payload):
        self.payload = payload
        self.model = payload["model"]
        self.feature_names = list(payload["feature_names"])
        if self.feature_names != FEATURE_NAMES:
            raise ValueError("Hybrid model feature schema does not match runtime")
        self.simulator = OmniMembraneSimulator(
            learnable_params=payload["physics_params"],
            empirical_conditions=payload["empirical_conditions"],
            missing_parameter_policy=payload.get(
                "missing_parameter_policy", "legacy"
            ),
            parameter_reference_provider=(
                JsonReferenceParameterProvider(payload["parameter_prior_path"])
                if payload.get("parameter_prior_path") else None
            ),
        )
        self.lower = np.asarray(payload["feature_lower"], dtype=float)
        self.upper = np.asarray(payload["feature_upper"], dtype=float)
        self.availability = np.asarray(payload["feature_availability"], dtype=float)
        self.band_edges = np.asarray(payload["band_edges"], dtype=float)
        self.band_gates = np.asarray(payload["band_gates"], dtype=float)
        self.correction_cap = float(payload["correction_cap"])
        self.parameter_gate_floor = float(payload.get("parameter_gate_floor", 1.0))
        self.parameter_gate_power = float(payload.get("parameter_gate_power", 1.0))
        self.confidence_parameters = tuple(payload.get("confidence_parameters", ()))

    def _parameter_confidence_gate(self):
        """Confidence gate for inferred mechanism parameters only.

        Explicit measurements do not penalize the residual.  The floor is
        selected on validation data and prevents an immature parameter model
        from unnecessarily disabling a useful residual correction.
        """
        resolved = getattr(self.simulator, "_last_parameter_resolution", {})
        relevant = [
            resolved[name] for name in self.confidence_parameters
            if name in resolved and resolved[name].inferred
        ]
        if not relevant:
            return 1.0, 1.0
        confidence = float(np.mean([item.confidence for item in relevant]))
        gate = self.parameter_gate_floor + (1.0 - self.parameter_gate_floor) * (
            confidence ** self.parameter_gate_power
        )
        return float(np.clip(gate, 0.0, 1.0)), confidence

    @classmethod
    def load(cls, path="hybrid_residual_model.joblib"):
        return cls(joblib.load(path))

    def _situation_gate(self, features, physics_prediction):
        finite = np.isfinite(features)
        reliable = self.availability >= 0.80
        coverage = (
            float(np.mean(finite[reliable])) if reliable.any() else 1.0
        )

        raw_span = self.upper - self.lower
        variable = raw_span > 1e-9
        safe_span = np.where(variable, raw_span, 1.0)
        below = np.maximum(self.lower - features, 0.0) / safe_span
        above = np.maximum(features - self.upper, 0.0) / safe_span
        # A changed binary/constant training feature is one unit out of domain,
        # not millions of units out due to division by an almost-zero span.
        constant_mismatch = np.where(
            variable,
            0.0,
            (np.abs(features - self.lower) > 1e-9).astype(float),
        )
        exceedance = np.where(
            finite, below + above + constant_mismatch, 0.0
        )
        ood_distance = float(np.mean(exceedance[finite])) if finite.any() else 1.0
        domain_gate = math.exp(-2.0 * ood_distance) * math.sqrt(coverage)

        band_index = int(
            np.clip(
                np.searchsorted(self.band_edges, physics_prediction, side="right")
                - 1,
                0,
                len(self.band_gates) - 1,
            )
        )
        return (
            float(np.clip(self.band_gates[band_index] * domain_gate, 0.0, 1.0)),
            ood_distance,
            coverage,
            band_index,
        )

    def predict(self, smiles, return_details=False, **conditions):
        physics, features = build_hybrid_features(
            self.simulator, smiles, **conditions
        )
        residual = float(self.model.predict(features.reshape(1, -1))[0])
        residual = float(np.clip(
            residual, -self.correction_cap, self.correction_cap
        ))
        gate, ood_distance, coverage, band_index = self._situation_gate(
            features, physics
        )
        parameter_gate, parameter_confidence = self._parameter_confidence_gate()
        gate *= parameter_gate
        correction = gate * residual
        prediction = float(np.clip(physics + correction, 0.0, 100.0))
        if not return_details:
            return prediction
        return {
            "prediction": prediction,
            "physics_prediction": float(physics),
            "raw_residual_correction": residual,
            "applied_correction": correction,
            "applied_ml_correction": correction,
            "situation_gate": gate,
            "domain_regime_gate": gate / max(parameter_gate, 1e-12),
            "parameter_confidence_gate": parameter_gate,
            "parameter_confidence": parameter_confidence,
            "ood_distance": ood_distance,
            "feature_coverage": coverage,
            "regime_index": band_index,
        }

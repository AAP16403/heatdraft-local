import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem import Crippen
import math

from parameter_resolution import JsonReferenceParameterProvider, ParameterResolver

class OmniMembraneSimulator:

    # ------------------------------------------------------------------ #
    #  LEARNABLE PARAMETERS                                              #
    #  Small dimensionless coefficients wired BETWEEN the physics        #
    #  relations.  Defaults reproduce the original hand-tuned engine;    #
    #  calibrate.py fits them to data (bounds keep them physical).       #
    # ------------------------------------------------------------------ #
    DEFAULT_PARAMS = {
        "pore_scale":    1.00,   # effective steric pore radius multiplier (>1 loosens)
        "steric_exp":    2.00,   # exponent in (1 - lambda)^steric_exp
        "align_gain":    1.60,   # shear-alignment strength in the orientation model
        "hydration_k":   0.06,   # bound-water shell per (HBD+HBA)
        "eps_pore":     42.00,   # confined-pore permittivity (dielectric exclusion)
        "dipole_amp":    0.90,   # neutral-polar effective valence amplitude
        "dipole_slope":  1.50,   # tanh slope on polar-surface density
        "donnan_scale":  1.00,   # multiplier on the Donnan charge ratio rho
        "tortuosity":    2.50,   # pore diffusion path factor (P_s_pore denominator)
        "dm_factor":     0.02,   # solution-diffusion base permeability
        "km_base":       0.002,  # solution-diffusion partition prefactor
        "km_logp":       0.50,   # LogP slope in the SD partition
        "hbond_k":       0.20,   # H-bond friction in the SD pathway
        "reject_gain":   1.00,   # global logit gain on final rejection (soft calibration)
        # --- second-wave learnable coefficients (formerly hardcoded constants) ---
        "aspect_gain":   4.00,   # shape anisotropy -> ellipsoid aspect ratio
        "creep_k":       0.20,   # Langmuir loading -> surface-creep probability
        "entangle_gap":  0.28,   # polymer-matrix gap (nm) for SD size cutoff
        "entangle_exp":  8.00,   # steepness of the SD size cutoff
        "swell_a":       0.50,   # Flory-Huggins chi baseline (membrane swelling)
        "swell_b":       0.10,   # Flory-Huggins chi LogP curvature
        "zeta_charge_scale": 0.37,  # membrane |zeta| (mV) -> fixed charge magnitude (mol/m3)
        # --- hydrophobic permeation bypass (parallel to the pore channel) ---
        # Lets small greasy solutes dissolve THROUGH the polymer even when the pore
        # sterically blocks them.  hydro_gain=0 keeps it OFF (engine unchanged) until fitted.
        "hydro_gain":    0.00,   # strength of the hydrophobic dissolution channel
        "hydro_logp":    1.00,   # LogP sensitivity of polymer/water partition
        "hydro_size":    0.50,   # nm scale below which the bypass is easy
        "hydro_arom":    0.00,   # per-aromatic-ring SUPPRESSION of the bypass (rigidity)
        "hydro_wet":     0.00,   # membrane-hydrophobicity (contact-angle) coupling to bypass
        "ion_hydration": 0.00,   # hydrated-radius enlargement per unit ionization (charged solutes)
        # --- thermodynamic chemical bridging ---
        "lser_weight":   0.15,   # blending factor for LSER chemical separation bridge
    }

    # Empirical correlations and numerical assumptions are configurable separately
    # from fitted model parameters. Defaults reproduce the legacy equations exactly.
    # Bounds are deliberately broad enough for RO/NF experiments but prevent silent,
    # non-physical configurations.
    EMPIRICAL_DEFAULTS = {
        # Solvent / descriptor assumptions
        "water_density_kg_m3": 997.0,
        "bulk_dielectric": 80.0,
        "viscosity_ref_pa_s": 0.00089,
        "viscosity_activation_k": 1500.0,
        "tcf_activation_warm_k": 2640.0,
        "tcf_activation_cold_k": 3020.0,
        "solute_density_g_cm3": 1.2,
        "wilke_assoc_factor": 2.6,
        "wilke_prefactor": 7.4e-8,
        "wilke_volume_exponent": 0.6,
        # Shape, adsorption, and thermodynamic correlations
        "shape_eccentricity_weight": 0.6,
        "shape_descriptor_cap": 0.95,
        "rotational_drag_factor": 8.0,
        "creep_alignment_reduction": 0.5,
        "osmotic_sqrt_coeff": 0.35,
        "osmotic_linear_coeff": 0.15,
        "flory_logp_center": 1.5,
        "langmuir_qmax_floor_mg_g": 1.0,
        "langmuir_qmax_logp_scale": 10.0,
        "langmuir_k_floor": 0.01,
        "langmuir_k_logp_scale": 0.5,
        "reference_contact_angle_deg": 60.0,
        "contact_angle_scale_deg": 30.0,
        # Module transport correlations
        "reynolds_transition": 2100.0,
        "sherwood_laminar_coeff": 1.85,
        "sherwood_laminar_exponent": 0.33,
        "sherwood_turbulent_coeff": 0.023,
        "sherwood_reynolds_exponent": 0.8,
        "sherwood_schmidt_exponent": 0.33,
        "friction_laminar_coeff": 96.0,
        "friction_turbulent_coeff": 0.316,
        "friction_turbulent_exponent": 0.25,
        "shear_rate_factor": 8.0,
        # Spatial / nonlinear solver controls
        "module_steps": 10,
        "picard_iterations": 30,
        "picard_relaxation": 0.1,
        "picard_tolerance": 1e-9,
        "concentration_polarization_exp_cap": 50.0,
        "minimum_velocity_m_s": 0.01,
    }

    EMPIRICAL_BOUNDS = {
        "water_density_kg_m3": (950.0, 1200.0),
        "bulk_dielectric": (2.0, 100.0),
        "viscosity_ref_pa_s": (1e-4, 2e-2),
        "viscosity_activation_k": (0.0, 10000.0),
        "tcf_activation_warm_k": (0.0, 10000.0),
        "tcf_activation_cold_k": (0.0, 10000.0),
        "solute_density_g_cm3": (0.5, 3.0),
        "wilke_assoc_factor": (1.0, 4.0),
        "wilke_prefactor": (1e-8, 2e-7),
        "wilke_volume_exponent": (0.4, 0.8),
        "shape_eccentricity_weight": (0.0, 1.0),
        "shape_descriptor_cap": (0.5, 1.0),
        "rotational_drag_factor": (6.0, 12.0),
        "creep_alignment_reduction": (0.0, 1.0),
        "osmotic_sqrt_coeff": (0.0, 1.0),
        "osmotic_linear_coeff": (0.0, 0.5),
        "flory_logp_center": (-1.0, 5.0),
        "langmuir_qmax_floor_mg_g": (0.0, 20.0),
        "langmuir_qmax_logp_scale": (0.0, 50.0),
        "langmuir_k_floor": (1e-4, 1.0),
        "langmuir_k_logp_scale": (0.0, 5.0),
        "reference_contact_angle_deg": (0.0, 180.0),
        "contact_angle_scale_deg": (5.0, 90.0),
        "reynolds_transition": (1800.0, 4000.0),
        "sherwood_laminar_coeff": (0.5, 5.0),
        "sherwood_laminar_exponent": (0.2, 0.5),
        "sherwood_turbulent_coeff": (0.005, 0.1),
        "sherwood_reynolds_exponent": (0.6, 1.0),
        "sherwood_schmidt_exponent": (0.2, 0.5),
        "friction_laminar_coeff": (48.0, 100.0),
        "friction_turbulent_coeff": (0.1, 0.5),
        "friction_turbulent_exponent": (0.15, 0.35),
        "shear_rate_factor": (4.0, 12.0),
        "module_steps": (3, 100),
        "picard_iterations": (5, 200),
        "picard_relaxation": (0.02, 0.8),
        "picard_tolerance": (1e-12, 1e-6),
        "concentration_polarization_exp_cap": (5.0, 50.0),
        "minimum_velocity_m_s": (1e-3, 0.1),
    }
    EMPIRICAL_INTEGER_FIELDS = {"module_steps", "picard_iterations"}

    OPERATING_BOUNDS = {
        "length_m": (0.01, 100.0),
        "width_m": (0.01, 100.0),
        "pore_radius_nm": (0.05, 10.0),
        "membrane_charge_density": (-1000.0, 1000.0),
        "membrane_thickness_m": (1e-9, 1e-3),
        "temperature_k": (273.15, 373.15),
        "feed_velocity_initial": (1e-3, 10.0),
        "feed_pressure_bar": (0.1, 200.0),
        "hydraulic_diameter": (1e-5, 0.5),
        "membrane_resistance_base": (1e10, 1e17),
        "pump_efficiency": (0.1, 1.0),
        "dielectric_pore": (2.0, 100.0),
        "n_quad": (4, 256),
        "feed_concentration_molm3": (1e-6, 1e5),
        "contact_angle_deg": (0.0, 180.0),
        "membrane_zeta_mv": (-500.0, 500.0),
        "solute_charge": (-10.0, 10.0),
        "pH": (0.0, 14.0),
        "stokes_radius_nm": (0.01, 50.0),
        "diffusion_coeff_m2s": (1e-14, 1e-7),
        "solute_density_gcm3": (0.5, 3.0),
        "log_d": (-10.0, 10.0),
        "min_projection_nm": (0.01, 50.0),
        "max_projection_nm": (0.01, 50.0),
        "delta_gs_m_Jm2": (-200.0, 200.0),
        "surface_tension_solute": (1.0, 100.0),
        "surface_energy_membrane": (1.0, 100.0),
        "rms_roughness_nm": (0.0, 1000.0),
        "measurement_time_min": (0.0, 100000.0),
        "mwco_da": (50.0, 500000.0),
        "abraham_E": (-2.0, 8.0),
        "abraham_S": (-2.0, 8.0),
        "abraham_A": (-2.0, 8.0),
        "abraham_B": (-2.0, 8.0),
        "abraham_V": (-2.0, 10.0),
        "pka": (-20.0, 30.0),
    }

    def __init__(self,
                 length_m=1.0,
                 width_m=0.9,
                 pore_radius_nm=0.5,
                 membrane_charge_density=-10.0,
                 membrane_thickness_m=100e-9,
                 temperature_k=298.15,
                 feed_velocity_initial=0.2,
                 feed_pressure_bar=10.0,
                 hydraulic_diameter=0.001,
                 membrane_resistance_base=5e13,
                 pump_efficiency=0.75,
                 dielectric_pore=42.0,
                 learnable_params=None,
                 n_quad=32,
                 feed_concentration_molm3=10.0,
                 empirical_conditions=None,
                 bounds_policy="raise",
                 missing_parameter_policy="legacy",
                 parameter_estimator=None,
                 parameter_reference_provider=None):

        if bounds_policy not in ("raise", "clip"):
            raise ValueError("bounds_policy must be 'raise' or 'clip'")
        self.bounds_policy = bounds_policy
        if parameter_reference_provider is None and missing_parameter_policy == "infer":
            import os
            prior_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "models", "parameter_priors.json",
            )
            if os.path.exists(prior_path):
                parameter_reference_provider = JsonReferenceParameterProvider(prior_path)
        self.missing_parameter_policy = missing_parameter_policy
        self.parameter_resolver = ParameterResolver(
            policy=missing_parameter_policy,
            estimator=parameter_estimator,
            reference_provider=parameter_reference_provider,
        )
        self._last_parameter_resolution = {}
        self.empirical = self._validated_mapping(
            self.EMPIRICAL_DEFAULTS,
            self.EMPIRICAL_BOUNDS,
            empirical_conditions,
            integer_fields=self.EMPIRICAL_INTEGER_FIELDS,
            policy=bounds_policy,
            label="empirical condition",
        )

        operating = self._validated_mapping(
            {
                "length_m": length_m,
                "width_m": width_m,
                "pore_radius_nm": pore_radius_nm,
                "membrane_charge_density": membrane_charge_density,
                "membrane_thickness_m": membrane_thickness_m,
                "temperature_k": temperature_k,
                "feed_velocity_initial": feed_velocity_initial,
                "feed_pressure_bar": feed_pressure_bar,
                "hydraulic_diameter": hydraulic_diameter,
                "membrane_resistance_base": membrane_resistance_base,
                "pump_efficiency": pump_efficiency,
                "dielectric_pore": dielectric_pore,
                "n_quad": n_quad,
                "feed_concentration_molm3": feed_concentration_molm3,
            },
            self.OPERATING_BOUNDS,
            None,
            integer_fields={"n_quad"},
            policy=bounds_policy,
            label="operating condition",
        )

        # Geometry
        self.L, self.W = operating["length_m"], operating["width_m"]
        self.r_p = operating["pore_radius_nm"] * 1e-9
        self.delta_m = operating["membrane_thickness_m"]
        self.d_h = operating["hydraulic_diameter"]
        
        # Calculate actual channel height H from hydraulic diameter and width (assuming rectangular channel)
        if 2 * self.W > self.d_h:
            self.H = (self.W * self.d_h) / (2 * self.W - self.d_h)
        else:
            self.H = self.d_h / 2.0

        # Operating Conditions
        self.X_d = operating["membrane_charge_density"]  # fixed pore charge (mol/m3, signed)
        self.T = operating["temperature_k"]
        self.u_0 = operating["feed_velocity_initial"]
        self.P_0 = operating["feed_pressure_bar"] * 100000
        self.R_m_base = operating["membrane_resistance_base"]
        self.eta_pump = operating["pump_efficiency"]
        self.C_feed_default = operating["feed_concentration_molm3"]

        # Constants
        self.R = 8.314
        self.F = 96485
        self.k_B = 1.38e-23
        self.N_A = 6.022e23
        self.e_charge = 1.602e-19
        self.epsilon_pore = operating["dielectric_pore"]
        self.epsilon_0 = 8.854e-12

        self._refresh_empirical_state()

        # Learnable parameter vector + performance caches
        self.p = dict(self.DEFAULT_PARAMS)
        self.p["eps_pore"] = operating["dielectric_pore"]
        if learnable_params is None:
            learnable_params = self._load_calibration()      # auto-load if present
        if learnable_params:
            self.p.update(learnable_params)
        self.epsilon_pore = self.p["eps_pore"]
        self.n_quad = operating["n_quad"]
        self._desc_cache = {}

    @staticmethod
    def _validated_mapping(defaults, bounds, overrides, integer_fields,
                           policy, label):
        values = dict(defaults)
        if overrides:
            unknown = sorted(set(overrides) - set(bounds))
            if unknown:
                raise KeyError(f"Unknown {label}(s): {', '.join(unknown)}")
            values.update(overrides)

        validated = {}
        for name, value in values.items():
            try:
                number = float(value)
            except (TypeError, ValueError):
                raise TypeError(f"{label} '{name}' must be numeric") from None
            if not math.isfinite(number):
                raise ValueError(f"{label} '{name}' must be finite")
            low, high = bounds[name]
            if number < low or number > high:
                if policy == "clip":
                    number = min(max(number, low), high)
                else:
                    raise ValueError(
                        f"{label} '{name}'={number:g} is outside [{low:g}, {high:g}]"
                    )
            if name in integer_fields:
                if policy == "raise" and not number.is_integer():
                    raise ValueError(f"{label} '{name}' must be an integer")
                number = int(round(number))
            validated[name] = number
        return validated

    def bounded_value(self, name, value):
        """Validate one optional per-call operating condition."""
        if value is None:
            return None
        return self._validated_mapping(
            {name: value},
            self.OPERATING_BOUNDS,
            None,
            integer_fields={"n_quad"} if name == "n_quad" else set(),
            policy=self.bounds_policy,
            label="operating condition",
        )[name]

    def set_empirical_conditions(self, conditions):
        """Update empirical correlations after validating names and bounds."""
        merged = dict(self.empirical)
        merged.update(conditions or {})
        self.empirical = self._validated_mapping(
            self.EMPIRICAL_DEFAULTS,
            self.EMPIRICAL_BOUNDS,
            merged,
            integer_fields=self.EMPIRICAL_INTEGER_FIELDS,
            policy=self.bounds_policy,
            label="empirical condition",
        )
        self._refresh_empirical_state()
        if hasattr(self, "_desc_cache"):
            self._desc_cache.clear()
        return self

    def _refresh_empirical_state(self):
        """Recompute derived solvent state after empirical-condition changes."""
        self.rho_0 = self.empirical["water_density_kg_m3"]
        self.rho = self.rho_0
        self.epsilon = self.empirical["bulk_dielectric"]
        if hasattr(self, "T"):
            k_tcf = (
                self.empirical["tcf_activation_warm_k"]
                if self.T >= 298.15
                else self.empirical["tcf_activation_cold_k"]
            )
            self.TCF = math.exp(k_tcf * (1 / 298.15 - 1 / self.T))
            self.mu = self.empirical["viscosity_ref_pa_s"] * math.exp(
                self.empirical["viscosity_activation_k"]
                * (1 / self.T - 1 / 298.15)
            )

    def set_params(self, params):
        """Update learnable parameters in place (used by the calibrator)."""
        self.p.update(params)
        self.epsilon_pore = self.p["eps_pore"]
        return self

    def _resolve_ro_parameters(self, supplied, parameter_context=None):
        """Resolve missing RO/NF inputs without consulting measured rejection."""
        context = {
            "C_feed": supplied.get("C_feed", self.C_feed_default),
            "default_membrane_thickness_m": self.delta_m,
        }
        context.update(parameter_context or {})
        resolved = self.parameter_resolver.resolve(supplied, context=context)
        self._last_parameter_resolution = resolved
        return resolved

    @staticmethod
    def _load_calibration(path=None):
        """Load fitted parameters from calibrated_params.json next to this module."""
        import os, json
        if path is None:
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "calibrated_params.json")
        try:
            with open(path) as fh:
                data = json.load(fh)
            return data.get("params", data) if isinstance(data, dict) else None
        except Exception:
            return None

    # ------------------------------------------------------------------ #
    #  MOLECULAR DESCRIPTORS                                             #
    # ------------------------------------------------------------------ #
    def estimate_molecule(self, smiles):
        cached = self._desc_cache.get(smiles)
        if cached is not None:
            return cached
        from rdkit.Chem import AllChem, rdMolDescriptors
        mol = Chem.MolFromSmiles(smiles)
        mol = Chem.AddHs(mol)
        mw = Descriptors.MolWt(mol)
        logp = Crippen.MolLogP(mol)
        hbd = Descriptors.NumHDonors(mol)
        hba = Descriptors.NumHAcceptors(mol)
        tpsa = Descriptors.TPSA(mol)

        try:
            AllChem.EmbedMolecule(mol, randomSeed=42)
            molar_volume_cm3 = AllChem.ComputeMolVolume(mol)
            asphericity = rdMolDescriptors.CalcAsphericity(mol)
            ecc = rdMolDescriptors.CalcEccentricity(mol)
        except Exception:
            molar_volume_cm3 = mw / self.empirical["solute_density_g_cm3"]
            asphericity = 0.0
            ecc = 0.0

        r_s_m = (((3 * molar_volume_cm3) / (4 * math.pi * 6.022e23))**(1/3)) / 100

        z = len(mol.GetSubstructMatches(Chem.MolFromSmarts('[N;!H0]'))) - \
            len(mol.GetSubstructMatches(Chem.MolFromSmarts('C(=O)[O-,OH]')))

        # Aromatic-ring count: rigid (fused) aromatics are retained by the dense
        # polymer far more than their size implies, so they must NOT take the
        # dissolution bypass the way small flexible aliphatics do.
        try:
            n_arom = rdMolDescriptors.CalcNumAromaticRings(mol)
        except Exception:
            n_arom = 0

        result = (mw, r_s_m, z, logp, asphericity, hbd, hba, tpsa, ecc, n_arom)
        self._desc_cache[smiles] = result
        return result

    # ------------------------------------------------------------------ #
    #  GEOMETRY & TRANSPORT HELPERS                                      #
    # ------------------------------------------------------------------ #
    def ellipsoid_axes(self, r_s, asphericity, ecc=0.0):
        """Map a Stokes radius + shape anisotropy to a prolate ellipsoid.
        Volume is conserved (a * b^2 = r_s^3).  Aspect ratio p = a/b grows
        with both asphericity (mass distribution) and eccentricity (span)."""
        shape = max(
            asphericity,
            self.empirical["shape_eccentricity_weight"] * ecc,
        )
        p = 1.0 + self.p["aspect_gain"] * min(
            max(shape, 0.0),
            self.empirical["shape_descriptor_cap"],
        )
        b = r_s / (p ** (1.0 / 3.0))                     # semi-minor axis
        a = p * b                                        # semi-major axis
        return a, b, p

    def hindrance_factors(self, lam):
        """Renkin / Bungay-Brenner centreline hindrance factors for hindered
        diffusion (K_d) and convection (K_c) of a sphere in a cylindrical pore."""
        if lam >= 1.0:
            return 0.0, 0.0
        # Diffusive hindrance (Renkin)
        K_d = 1.0 - 2.104 * lam + 2.09 * lam**3 - 0.95 * lam**5
        K_d = max(0.0, K_d)
        # Convective hindrance (steric-hydrodynamic, SHP form)
        K_c = (2.0 - (1 - lam)**2) * (1.0 + 0.054 * lam - 0.988 * lam**2 + 0.441 * lam**3)
        return K_d, K_c

    def wilke_chang_diffusivity(self, mw, r_s):
        """Wilke-Chang estimate as a cross-check on Stokes-Einstein.
        Uses solute molar volume derived from the Stokes radius."""
        V_A = (4.0/3.0) * math.pi * (r_s * 100)**3 * self.N_A   # cm3/mol
        phi_assoc = self.empirical["wilke_assoc_factor"]
        M_B = 18.0
        D_cm2s = (
            self.empirical["wilke_prefactor"]
            * ((phi_assoc * M_B) ** 0.5 * self.T)
            / (
                self.mu
                * 1000
                * V_A ** self.empirical["wilke_volume_exponent"]
            )
        )
        return D_cm2s * 1e-4                                     # m2/s

    # ------------------------------------------------------------------ #
    #  PHASE 1A: PORE CONFINEMENT (VISCOSITY & DIELECTRIC SCALING)       #
    # ------------------------------------------------------------------ #
    def confined_viscosity_dielectric(self, r_p_nm):
        """Scale bulk water properties based on pore radius confinement.
        Returns confined dielectric constant and confined viscosity."""
        r_water_nm = 0.14
        if r_p_nm <= r_water_nm:
            e_pore = self.empirical.get("dielectric_polymer", 4.0)
            mu_pore = self.mu * self.p.get("visc_pore_max", 3.0)
            return e_pore, mu_pore
            
        e_polym = self.empirical.get("dielectric_polymer", 4.0)
        e_bulk = self.epsilon
        lambda_diel = self.p.get("diel_decay_nm", 0.3)
        e_pore = e_polym + (e_bulk - e_polym) * (1.0 - math.exp(-(r_p_nm - r_water_nm) / lambda_diel))
        
        lambda_visc = self.p.get("visc_decay_nm", 0.2)
        visc_max = self.p.get("visc_pore_max", 3.0)
        mu_pore = self.mu * (1.0 + (visc_max - 1.0) * math.exp(-(r_p_nm - r_water_nm) / lambda_visc))
        
        return e_pore, mu_pore

    # ------------------------------------------------------------------ #
    #  PHASE 1B: HYDRATION SHELL DEHYDRATION BARRIER                     #
    # ------------------------------------------------------------------ #
    def dehydration_barrier(self, r_s, r_hyd, r_p, hbd, hba, mw=None):
        """Calculates the probabilistic free-energy penalty for physically 
        stripping a solute's hydration shell to fit into a sub-nm pore.
        Returns Phi_dehyd (0 to 1.0)."""
        if r_hyd <= r_p:
            return 1.0  # Fits perfectly with its hydration shell
        if r_s > r_p:
            return 1.0  # Blocked completely by its bare core (handled by sterics)
            
        # The solute must shed some hydration to fit.
        # The deeper it cuts into the shell, the more H-bonds it must break.
        strip_fraction = (r_hyd - r_p) / max(r_hyd - r_s, 1e-12)
        
        # Energy cost is proportional to the number of H-bonds broken
        h_bonds_total = hbd + hba
        dW_hbond_kT = self.p.get("dehyd_scale", 1.0) * h_bonds_total * strip_fraction
        
        # Tiny Solvent Exemption (Methanol):
        # Tiny molecules < 50 Da are smaller than a hydration cluster and slip through
        if mw is not None and mw < 50.0:
            dW_hbond_kT *= (mw / 50.0)**2
            
        phi_dehyd = math.exp(-min(dW_hbond_kT, 50.0))
        return max(0.0, min(1.0, phi_dehyd))

    # ------------------------------------------------------------------ #
    #  PHASE 1C: TIME-DEPENDENT SORPTION BREAKTHROUGH                    #
    # ------------------------------------------------------------------ #
    def sorption_breakthrough(self, R_steady, measurement_time_min, logp):
        """Models the transient high-rejection phase caused by hydrophobic sorption.
        Hydrophobic molecules adsorb to the membrane initially, causing apparent 
        rejection to be near 100%. Over time, the membrane saturates and 
        rejection drops to the true steady-state (R_steady)."""
        if measurement_time_min is None or measurement_time_min <= 0:
            return R_steady
            
        # Only hydrophobic molecules exhibit strong polymer sorption
        if logp is None or logp < 1.0:
            return R_steady
            
        # Sorption capacity is roughly proportional to LogP
        tau_base = self.p.get("breakthrough_tau", 60.0) 
        tau = tau_base * math.exp(0.5 * (logp - 1.0))
        
        fraction_saturated = 1.0 - math.exp(-measurement_time_min / tau)
        R_obs_transient = 1.0 - (1.0 - R_steady) * fraction_saturated
        
        return min(max(R_obs_transient, 0.0), 1.0)

    # ------------------------------------------------------------------ #
    #  PROBABILISTIC / EXCLUSION PHYSICS                                 #
    # ------------------------------------------------------------------ #
    def orientational_partition(self, a, b, r_p, shear_rate, p_creep, n_quad=None):
        """Boltzmann-weighted orientational partition function for an
        ellipsoid entering a cylindrical pore.

        The molecule tilts at angle theta from the pore axis; its blocking
        radius sweeps from the semi-minor axis b (aligned, theta=0) to the
        semi-major axis a (broadside, theta=pi/2):

            r_eff(theta) = sqrt( (b*cos theta)^2 + (a*sin theta)^2 )

        Shear flow aligns the long axis (Jeffery orbits): the orientation
        energy penalty for tilting is  E(theta)/kT = alpha * sin^2(theta),
        with alpha rising with the rotational Peclet number.  Adsorptive
        "creep" lets a molecule tumble and re-sample orientations, softening
        the alignment.  The steric partition coefficient is the orientation
        average weighted by exp(-E/kT)*sin(theta) (solid-angle measure)."""
        n_quad = self.n_quad if n_quad is None else n_quad
        r_p_eff = r_p * self.p["pore_scale"]                       # learnable pore scaling
        steric_exp = self.p["steric_exp"]
        # Rotational diffusion of the minor axis, then rotational Peclet number
        D_rot = (self.k_B * self.T) / (
            self.empirical["rotational_drag_factor"]
            * math.pi
            * self.mu
            * max(b, 1e-11) ** 3
        )
        Pe_rot = shear_rate / max(D_rot, 1e-30)
        alpha = (
            self.p["align_gain"]
            * math.log1p(Pe_rot)
            * (
                1.0
                - self.empirical["creep_alignment_reduction"] * p_creep
            )
        )

        num_phi, num_lam, denom = 0.0, 0.0, 0.0
        for i in range(n_quad):
            theta = (i + 0.5) * (math.pi / 2.0) / n_quad
            s, c = math.sin(theta), math.cos(theta)
            r_eff = math.sqrt((b * c)**2 + (a * s)**2)
            lam = r_eff / r_p_eff
            phi_st = (1.0 - lam)**steric_exp if lam < 1.0 else 0.0
            w = math.exp(-alpha * s * s) * s          # Boltzmann * solid-angle
            num_phi += phi_st * w
            num_lam += min(lam, 1.0) * w
            denom += w

        if denom <= 0:
            return 0.0, 1.0, Pe_rot
        phi_orient = num_phi / denom
        lam_eff = num_lam / denom
        return phi_orient, lam_eff, Pe_rot

    def dielectric_exclusion(self, z, r_s, tpsa, mw, e_pore, e_bulk):
        """Born solvation-energy (dielectric) exclusion, DSPM-DE.
        Confined pore water has a lower permittivity than bulk, so moving a
        charged/polar solute into the pore costs solvation energy:

            dW_Born = z_eff^2 * e^2 / (8*pi*eps0*r) * (1/eps_pore - 1/eps_bulk)
            Phi_diel = exp(-dW_Born / kT)

        Neutral but polar solutes carry a small effective partial valence
        derived from their polar surface-area density (an image-charge proxy);
        it saturates via tanh so a polar-but-neutral solute is never treated
        as a multivalent ion."""
        polar_density = tpsa / max(mw, 1.0)                        # A^2 per g/mol
        z_dipole = self.p["dipole_amp"] * math.tanh(self.p["dipole_slope"] * polar_density)
        z_eff = math.sqrt(z**2 + z_dipole**2)
        if r_s <= self.r_p:
            dW = (z_eff**2 * self.e_charge**2) / (8.0 * math.pi * self.epsilon_0 * r_s) \
                 * (1.0 / e_pore - 1.0 / e_bulk)
            if r_s < 0.25e-9 and z == 0:
                dW *= 0.0
        else:
            dW = (z_eff**2 * self.e_charge**2) / (8.0 * math.pi * self.epsilon_0 * r_s) \
                 * (1.0 / e_pore - 1.0 / e_bulk)
        phi_diel = math.exp(-min(dW / (self.k_B * self.T), 50.0))
        return phi_diel, z_eff

    def donnan_exclusion(self, z, C_feed_molm3, X_d=None, ionic_strength_mM=None):
        """Donnan equilibrium co-ion exclusion at the membrane/solution
        interface for a fixed-charge membrane:

            rho = |X_d| / (2*C)
            Phi_Donnan = ( sqrt(rho^2 + 1) - rho )^|z|   (co-ion, repelled)

        A counter-ion (opposite sign to the membrane) is not excluded here;
        its paired co-ion still enforces salt rejection, so we cap at 1.

        Uses background ionic_strength_mM to calculate Debye screening,
        preventing massive over-prediction of trace organic rejection."""
        X_d = self.X_d if X_d is None else X_d
        if abs(z) < 1e-6 or abs(X_d) < 1e-9:
            return 1.0
            
        # Use background salt instead of trace organic concentration
        if ionic_strength_mM is not None and ionic_strength_mM > 0:
            C_background = ionic_strength_mM  # mM is equivalent to mol/m3
        else:
            C_background = self.p.get("default_ionic_strength_mM", 10.0)
            
        rho = self.p["donnan_scale"] * abs(X_d) / (2.0 * max(C_background, 1e-6))
        co_ion = (z * X_d) > 0                                     # same sign -> excluded
        if co_ion:
            return (math.sqrt(rho**2 + 1.0) - rho) ** abs(z)
        return 1.0

    def effective_ionization(self, z_nominal, pka, pH):
        """Henderson-Hasselbalch speciation: the ACTUAL (fractional) charge a solute
        carries at the operating pH, which governs electrostatic rejection.

            acid (deprotonates to -1):  f = 1 / (1 + 10^(pKa - pH))
            base (protonates to +1):    f = 1 / (1 + 10^(pH - pKa))
            z(pH) = z_nominal * f

        The sign of the nominal charge selects acid vs base; the pKa/pH pair sets how
        far ionization has proceeded. Multiplying by z_nominal preserves the magnitude
        of multivalent ions. Falls back to the nominal charge when pKa or pH is unknown."""
        if pka is None or pH is None or abs(z_nominal) < 1e-9:
            return float(z_nominal)
        try:
            if z_nominal < 0:                                       # acidic group
                f = 1.0 / (1.0 + 10.0 ** (pka - pH))
                return float(z_nominal) * f
            else:                                                  # basic group
                f = 1.0 / (1.0 + 10.0 ** (pH - pka))
                return float(z_nominal) * f
        except (OverflowError, ValueError):
            return float(z_nominal)

    def osmotic_coefficient(self, C_molm3):
        """Concentration-dependent osmotic non-ideality (Pitzer-lite).
        Deviates from 1.0 as the concentrate becomes crowded at the tail."""
        m = C_molm3 / 1000.0                                       # ~mol/L
        return (
            1.0
            - self.empirical["osmotic_sqrt_coeff"] * math.sqrt(m)
            + self.empirical["osmotic_linear_coeff"] * m
        )

    def calculate_flory_huggins(self, logp):
        chi = (
            self.p["swell_a"]
            + self.p["swell_b"]
            * abs(logp - self.empirical["flory_logp_center"]) ** 2
        )
        return chi, max(0.5, min(1.0, chi))

    def langmuir_adsorption(self, C_b, logp):
        q_max = max(
            self.empirical["langmuir_qmax_floor_mg_g"],
            self.empirical["langmuir_qmax_logp_scale"] * logp,
        )
        K = max(
            self.empirical["langmuir_k_floor"],
            self.empirical["langmuir_k_logp_scale"] * logp,
        )
        return max(0.0, (q_max * K * C_b) / (1 + K * C_b))

    def mass_transfer_correlations(self, velocity, diffusivity):
        """Return Re, Sc, Sh, friction, mass transfer, and wall shear.

        Coefficients are empirical-condition inputs with RO/NF-safe bounds rather
        than literals embedded in both the simulator and feature extractor.
        """
        Re = (self.rho * velocity * self.d_h) / self.mu
        Sc = self.mu / (self.rho * diffusivity)
        transition = self.empirical["reynolds_transition"]
        if Re < transition:
            Sh = self.empirical["sherwood_laminar_coeff"] * (
                (self.d_h / self.L) * Re * Sc
            ) ** self.empirical["sherwood_laminar_exponent"]
            friction = self.empirical["friction_laminar_coeff"] / max(Re, 1e-30)
        else:
            Sh = (
                self.empirical["sherwood_turbulent_coeff"]
                * Re ** self.empirical["sherwood_reynolds_exponent"]
                * Sc ** self.empirical["sherwood_schmidt_exponent"]
            )
            friction = (
                self.empirical["friction_turbulent_coeff"]
                * Re ** (-self.empirical["friction_turbulent_exponent"])
            )
        k_mt = (Sh * diffusivity) / self.d_h
        shear_rate = self.empirical["shear_rate_factor"] * velocity / self.d_h
        return Re, Sc, Sh, friction, k_mt, shear_rate

    def get_antoine_pressure(self, T_kelvin):
        """Antoine Equation for water saturation pressure (Pa)."""
        T_C = T_kelvin - 273.15
        return (10 ** (8.07131 - (1730.63 / (233.426 + T_C)))) * 133.322 # mmHg to Pa

    # ------------------------------------------------------------------ #
    #  SOLUBILITY & CHEMICAL AFFINITY (LSER)                             #
    # ------------------------------------------------------------------ #
    def effective_solubility(self, WS_mg_L, pH, pka, z_est):
        """Calculate pH-adjusted effective solubility."""
        if WS_mg_L is None or WS_mg_L <= 0:
            return None
        S_0 = WS_mg_L 
        if pH is None or pka is None:
            return S_0
        if z_est < 0:
            ratio = 10.0 ** (pH - pka)
        elif z_est > 0:
            ratio = 10.0 ** (pka - pH)
        else:
            ratio = 0.0
        return S_0 * (1.0 + ratio)

    def lser_chemical_affinity(self, E, S, A, B, V):
        """Calculate thermodynamic membrane affinity using Abraham parameters."""
        if any(x is None for x in [E, S, A, B, V]):
            return 1.0 # Neutral multiplier
        log_K = -1.0 + 0.3*E - 0.5*S - 0.8*A - 0.3*B + 1.5*V
        affinity_multiplier = 10.0 ** log_K
        return max(0.1, min(10.0, affinity_multiplier))

    def combine_removal_mechanisms(self, R_steric_donnan, R_precipitation, R_lser, logp, r_s, r_p):
        """Bridge equation to combine distinct physical removal predictions.
        Uses Dynamic Interaction Weighting:
        - Hydrophobicity-Driven: Greasy molecules (LogP > 1) give more weight to LSER chemical affinity.
        - Pore-Size Driven: Large solutes heavily rely on sterics instead of LSER."""
        base_R = max(R_steric_donnan, R_precipitation)
        
        base_weight = self.p.get("lser_weight", 0.15)
        
        # Hydrophobicity scaling: LogP increases LSER importance
        if logp is not None and logp > 1.0:
            hydro_scale = math.exp(0.5 * min(logp - 1.0, 4.0)) # Capped at ~7.4x
        else:
            hydro_scale = 1.0
            
        # Size scaling: If solute is bigger than pore, sterics dominate (LSER drops)
        if r_s is not None and r_p is not None and r_p > 0:
            size_ratio = r_s / (r_p * 1e-9)
            if size_ratio > 1.0:
                # Hydrophobic Matrix Softening: Greasy molecules dissolve into polymer matrix
                # and bypass the aqueous pore size restriction.
                hydro_flexibility = 0.0
                if logp is not None and logp > 1.0:
                    hydro_flexibility = min((logp - 1.0) * 0.5, 1.5)
                
                effective_size_ratio = max(1.0, size_ratio - hydro_flexibility)
                size_scale = math.exp(-2.0 * (effective_size_ratio - 1.0))
            else:
                size_scale = 1.0
        else:
            size_scale = 1.0
            
        # Limit LSER weight, but allow extreme bypass for highly hydrophobic species
        dynamic_lser_weight = min(base_weight * hydro_scale * size_scale, 0.99)
        
        final_R = (1.0 - dynamic_lser_weight) * base_R + dynamic_lser_weight * R_lser
        return min(max(final_R, 0.0), 1.0), dynamic_lser_weight

    # ------------------------------------------------------------------ #
    #  MODE 1 : REVERSE OSMOSIS / NANOFILTRATION                         #
    # ------------------------------------------------------------------ #
    def simulate_mode_RO(self, smiles, C_feed=None,
                         pore_radius_nm=None, pressure_bar=None,
                         membrane_zeta_mv=None, solute_charge=None,
                         contact_angle_deg=None, pka=None, pH=None,
                         WS_mg_L=None, abraham_E=None, abraham_S=None,
                         abraham_A=None, abraham_B=None, abraham_V=None,
                         verbose=True, solute_charge_is_effective=True,
                         return_internals=False, ionic_strength_mM=None,
                         # --- NEW: dataset-extracted overrides ---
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
                         defect_fraction=None,
                         pore_distribution_sigma=None,
                         inferred_pore_scale=None,
                         donnan_screening=None,
                         polymer_permeability_multiplier=None,
                         concentration_polarization_multiplier=None,
                         parameter_context=None,
                         ):
        """Mode 1: RO/NF with transient fouling, orientation-resolved steric
        partitioning, dielectric + Donnan exclusion, and SKK rejection.

        Membrane pore radius, feed pressure, membrane charge sign (from zeta
        potential) and the solute's formal charge are read PER CALL when
        supplied, so a single molecule is simulated against the specific
        membrane/operating point it was measured on rather than one hardcoded
        default.  Any argument left as None falls back to the instance value.

        ``solute_charge`` is treated as the effective charge at the measured pH by
        default because many membrane datasets already report fractional, speciated
        charge. Set ``solute_charge_is_effective=False`` only when supplying a nominal
        integer valence that still needs Henderson-Hasselbalch speciation."""
        # --- Resolve missing parameters before evaluating the equations. ---
        # Legacy mode intentionally preserves the historical None/default path.
        if self.missing_parameter_policy != "legacy":
            resolved = self._resolve_ro_parameters({
                "C_feed": C_feed,
                "pore_radius_nm": pore_radius_nm,
                "pressure_bar": pressure_bar,
                "membrane_zeta_mv": membrane_zeta_mv,
                "contact_angle_deg": contact_angle_deg,
                "pH": pH,
                "pka": pka,
                "ionic_strength_mM": ionic_strength_mM,
                "membrane_thickness_m": membrane_thickness_m,
                "rms_roughness_nm": rms_roughness_nm,
                "measurement_time_min": measurement_time_min,
                "mwco_da": mwco_da,
                "defect_fraction": defect_fraction,
                "pore_scale": inferred_pore_scale,
                "pore_distribution_sigma": pore_distribution_sigma,
                "donnan_screening": donnan_screening,
                "polymer_permeability_multiplier": polymer_permeability_multiplier,
                "concentration_polarization_multiplier": concentration_polarization_multiplier,
            }, parameter_context=parameter_context)
            pore_radius_nm = resolved["pore_radius_nm"].value
            pressure_bar = resolved["pressure_bar"].value
            membrane_zeta_mv = resolved["membrane_zeta_mv"].value
            contact_angle_deg = resolved["contact_angle_deg"].value
            pH = resolved["pH"].value
            pka = resolved["pka"].value
            ionic_strength_mM = resolved["ionic_strength_mM"].value
            membrane_thickness_m = resolved["membrane_thickness_m"].value
            rms_roughness_nm = resolved["rms_roughness_nm"].value
            measurement_time_min = resolved["measurement_time_min"].value
            mwco_da = resolved["mwco_da"].value
            defect_fraction = resolved["defect_fraction"].value
            inferred_pore_scale = resolved["pore_scale"].value
            pore_distribution_sigma = resolved["pore_distribution_sigma"].value
            donnan_screening = resolved["donnan_screening"].value
            polymer_permeability_multiplier = resolved["polymer_permeability_multiplier"].value
            concentration_polarization_multiplier = resolved["concentration_polarization_multiplier"].value

        # --- Per-row operating point (overrides hardcoded defaults) ---
        C_feed = (
            self.C_feed_default
            if C_feed is None
            else self.bounded_value("feed_concentration_molm3", C_feed)
        )
        pore_radius_nm = self.bounded_value("pore_radius_nm", pore_radius_nm)
        pressure_bar = self.bounded_value("feed_pressure_bar", pressure_bar)
        membrane_zeta_mv = self.bounded_value("membrane_zeta_mv", membrane_zeta_mv)
        contact_angle_deg = self.bounded_value("contact_angle_deg", contact_angle_deg)
        solute_charge = self.bounded_value("solute_charge", solute_charge)
        pka_local = self.bounded_value("pka", pka)
        pH_local = self.bounded_value("pH", pH)

        r_p = self.r_p if pore_radius_nm is None else pore_radius_nm * 1e-9
        if inferred_pore_scale is not None:
            r_p *= float(inferred_pore_scale)
        P_0 = self.P_0 if pressure_bar is None else pressure_bar * 1e5
        if membrane_zeta_mv is None:
            X_d = self.X_d
        else:
            # Use the real zeta MAGNITUDE (mV) to set the fixed-charge density,
            # not just its sign: a more negative membrane excludes co-ions harder.
            mag = self.p["zeta_charge_scale"] * abs(membrane_zeta_mv)
            X_d = -mag if membrane_zeta_mv < 0 else mag

        # --- Membrane charge density: use dataset value if provided ---
        if membrane_charge_density_molm3 is not None:
            X_d = self.bounded_value("membrane_charge_density", membrane_charge_density_molm3)
        if donnan_screening is not None:
            X_d *= min(max(float(donnan_screening), 0.0), 1.0)

        # Calculate base molecule properties first to get LogP for flags
        mw, r_s, z_est, logp, asphericity, hbd, hba, tpsa, ecc, n_arom = self.estimate_molecule(smiles)
        
        # Use pH-dependent log D instead of pH-independent LogP
        effective_logp = logp
        log_d_interpolated = self.interpolate_log_d(log_d_55, log_d_74, pH_local)
        if log_d is not None:
            effective_logp = log_d
        elif log_d_interpolated is not None:
            effective_logp = log_d_interpolated

        # --- ROBUST THERMODYNAMIC PHYSICS FLAGS & GATES ---
        
        # 1. Debye Length (Donnan Electrostatics Gate)
        # lambda_D = sqrt( e * e0 * k_B * T / (2 * N_A * e^2 * I) )
        e_charge = 1.602e-19
        eps_0 = 8.854e-12
        N_A = 6.022e23
        I_mol_m3 = max(C_feed, 1e-6) # Ionic strength approx
        debye_length_m = math.sqrt( (self.epsilon * eps_0 * self.k_B * self.T) / (2.0 * N_A * (e_charge**2) * I_mol_m3) )
        flag_donnan_active = 1.0 if (debye_length_m > 0.1 * r_p) else 0.0

        # 2. Thermodynamic Adhesion (XDLVO Fouling Gate)
        # Spontaneous irreversible adhesion occurs when Delta G_s-m < -20 mJ/m^2
        flag_xdlvo_active = 1.0 if (delta_gs_m is not None and delta_gs_m < -20.0) else 0.0

        # 3. Viscoelastic Compaction (Hooke's Law Strain)
        # E_membrane roughly 20 MPa for swollen polyamide
        E_membrane_Pa = 20.0e6
        flag_compaction_active = min(max(P_0 / E_membrane_Pa, 0.0), 0.2) # continuous strain cap at 20%
        r_p = r_p * (1.0 - flag_compaction_active)

        # 4. Wenzel Amplification (Cassie-Baxter Breakthrough Pressure)
        # P_crit ~ -2 * gamma_L * cos(theta) / r_roughness
        flag_wenzel_active = 0.0
        if rms_roughness_nm is not None and rms_roughness_nm > 0 and contact_angle_deg is not None:
            gamma_L = 0.072 # surface tension of water N/m
            theta_rad = math.radians(contact_angle_deg)
            # Breakthrough only relevant if membrane is hydrophobic (theta > 90)
            if contact_angle_deg > 90.0:
                P_crit = (-2.0 * gamma_L * math.cos(theta_rad)) / (rms_roughness_nm * 1e-9)
                flag_wenzel_active = 1.0 if (P_0 > P_crit) else 0.0
            else:
                flag_wenzel_active = 1.0 # Hydrophilic readily enters Wenzel state

        # 5. Steric Assumption Breakdown (False Physics Flag)
        # Triggers when a small, neutral, hydrophobic molecule bypasses the pore via dissolution.
        # This warns the ML model that the Spiegler-Kedem physics equation is hallucinating.
        flag_steric_breakdown = 1.0 if (mw < 250.0 and effective_logp > 1.0) else 0.0

        # --- Membrane thickness & resistance from MWCO ---
        # DISABLED: ablation study showed MWCO correlation adds +1.04 MAE (crude empirical fit).
        # Kept as infrastructure for when a calibrated correlation is available.
        delta_m_local = self.delta_m
        R_m_local = self.R_m_base
        if membrane_thickness_m is not None:
            delta_m_local = membrane_thickness_m

        # --- Wenzel roughness correction on contact angle ---
        if flag_wenzel_active and contact_angle_deg is not None and rms_roughness_nm is not None:
            contact_angle_deg = self.wenzel_contact_angle(contact_angle_deg, rms_roughness_nm)

        if solute_charge is None:
            z = self.effective_ionization(z_est, pka_local, pH_local)
        elif solute_charge_is_effective:
            z = float(solute_charge)
        else:
            z = self.effective_ionization(solute_charge, pka_local, pH_local)

        # 5. Plasticization-Induced Free Volume Expansion (Local Swelling)
        # Small, greasy, neutral molecules dissolve into the polyamide matrix and
        # push polymer chains apart, dynamically expanding the effective pore radius.
        if abs(z) < 0.1 and mw < 250.0 and effective_logp > 1.0:
            # Alpha controls the intensity of the swelling
            alpha_plastic = 0.35
            # Exponential decay based on mass: a massive greasy molecule can't easily push chains apart
            mass_decay = math.exp(-mw / 100.0)
            plastic_strain = alpha_plastic * (effective_logp - 1.0) * mass_decay
            # Cap the maximum local expansion to prevent physically impossible pore blowouts (e.g., +80% max)
            plastic_strain = min(plastic_strain, 0.80)
            r_p = r_p * (1.0 + plastic_strain)

        e_pore, mu_pore = self.confined_viscosity_dielectric(r_p * 1e9)

        # Membrane hydrophobicity from contact angle
        if contact_angle_deg is None:
            G_wet = 1.0
        else:
            mem_hydrophob = (
                contact_angle_deg
                - self.empirical["reference_contact_angle_deg"]
            ) / self.empirical["contact_angle_scale_deg"]
            G_wet = math.exp(self.p["hydro_wet"] * mem_hydrophob)

        if solute_density_gcm3 is not None:
            pass  # density is used downstream in Wilke-Chang

        r_hyd = r_s * (1.0 + self.p["hydration_k"] * (hbd + hba)
                       + self.p["ion_hydration"] * abs(z))
        
        # Bulk diffusivity uses bulk viscosity
        D_i = (self.k_B * self.T) / (6 * math.pi * self.mu * r_hyd)
        # Pore diffusivity uses confined viscosity
        D_i_pore = (self.k_B * self.T) / (6 * math.pi * mu_pore * r_hyd)
        # DISABLED: ablation study showed dataset diffusion coefficients add +6.27 MAE
        # (many values are 0 or unreliable in the reference database).
        # if diffusion_coeff_m2s is not None and diffusion_coeff_m2s > 0:
        #     D_i = diffusion_coeff_m2s

        # Steric radius carries the ionic hydration shell too, so ionized solutes are
        # sieved as if larger (Braeken et al.: charged species show larger hydrated radius).
        r_steric = r_s * (1.0 + self.p["ion_hydration"] * abs(z))

        # Ellipsoidal shape from anisotropy descriptors
        a_ax, b_ax, p_aspect = self.ellipsoid_axes(r_steric, asphericity, ecc)
        # DISABLED: ablation study showed raw projections add +14.03 MAE (CATASTROPHIC).
        # Projections are full molecular extents, not hydrodynamic semi-axes;
        # using them directly bypasses the volume-conserving ellipsoid model.
        # if min_projection_nm is not None and max_projection_nm is not None:
        #     b_ax = min_projection_nm * 1e-9 / 2.0
        #     a_ax = max_projection_nm * 1e-9 / 2.0
        #     p_aspect = a_ax / max(b_ax, 1e-12)

        # Concentration-independent exclusion factor (dielectric / Born)
        phi_diel, z_eff = self.dielectric_exclusion(z, r_steric, tpsa, mw, e_pore, self.epsilon)

        # Hydration stripping exclusion (Dehydration barrier)
        phi_dehyd = self.dehydration_barrier(r_s, r_hyd, r_p, hbd, hba, mw)

        chi, swelling = self.calculate_flory_huggins(effective_logp)
        R_m_swollen = R_m_local * swelling
        q_adsorbed = self.langmuir_adsorption(C_feed, effective_logp)
        P_creep = 1.0 - math.exp(-self.p["creep_k"] * q_adsorbed)

        # Spatial 1D plug-flow ODE for the module
        steps = self.empirical["module_steps"]
        dz = self.L / steps
        u_z, P_z, C_z = self.u_0, P_0, C_feed
        C_f_local = C_feed
        total_permeate = 0.0
        total_solute_passage = 0.0

        for i in range(steps):
            Re, Sc, Sh, f, k_mt, shear_rate = self.mass_transfer_correlations(
                u_z, D_i
            )

            # Orientation-resolved steric partition (probabilistic core)
            phi_orient, lam_eff, Pe_rot = self.orientational_partition(
                a_ax, b_ax, r_p, shear_rate, P_creep)
            K_d, K_c = self.hindrance_factors(lam_eff)

            # Total partition = steric x dielectric x Donnan x dehydration
            phi_donnan = self.donnan_exclusion(z, C_z, X_d, ionic_strength_mM) if flag_donnan_active else 1.0
            Phi_total = phi_orient * phi_diel * phi_donnan * phi_dehyd
            sigma = 1.0 - K_c * Phi_total if lam_eff < 1.0 else 1.0
            sigma = min(max(sigma, 0.0), 1.0)
            if pore_distribution_sigma is not None and float(pore_distribution_sigma) > 1e-9:
                sigma_psd = self.psd_weighted_sigma(
                    r_steric, r_p, sigma_p=float(pore_distribution_sigma)
                )
                # Combine steric PSD reflection with the remaining independent
                # barriers.  Replacing total reflection with sigma_psd would
                # incorrectly erase Donnan, dielectric, and dehydration exclusion.
                nonsteric_partition = phi_diel * phi_donnan * phi_dehyd
                sigma_nonsteric = min(
                    max(1.0 - K_c * nonsteric_partition, 0.0), 1.0
                )
                sigma = 1.0 - (1.0 - sigma_psd) * (1.0 - sigma_nonsteric)

            # Flux loop (Picard with under-relaxation)
            J_w = P_z / (self.mu * R_m_swollen)
            relaxation = self.empirical["picard_relaxation"]
            for _ in range(self.empirical["picard_iterations"]):
                cp_multiplier = 1.0 if concentration_polarization_multiplier is None else float(concentration_polarization_multiplier)
                exp_factor = math.exp(min(
                    cp_multiplier * J_w / k_mt,
                    self.empirical["concentration_polarization_exp_cap"],
                ))
                if C_z < 0.001:
                    # Freundlich Isotherm for trace: non-linear adsorption buildup
                    n_F = 1.5
                    K_F = 0.5
                    C_film = C_z * exp_factor
                    C_m = C_z + K_F * (C_film ** (1.0 / n_F))
                    CP = C_m / max(C_z, 1e-12)
                else:
                    CP = exp_factor
                phi_osm = self.osmotic_coefficient(C_z * CP)
                pi_m = phi_osm * (C_z * CP) * self.R * self.T
                pi_b = self.osmotic_coefficient(C_z) * C_z * self.R * self.T
                NDP = P_z - sigma * (pi_m - pi_b)
                J_w_new = max(0.0, NDP / (self.mu * R_m_swollen))
                J_w = relaxation * J_w_new + (1.0 - relaxation) * J_w
                if abs(J_w_new - J_w) < self.empirical["picard_tolerance"]:
                    break

            if J_w > 1e-10:
                # Hindered pore diffusion permeability (uses confined pore diffusivity)
                P_s_pore = (Phi_total * K_d * D_i_pore) / (delta_m_local * self.p["tortuosity"])

                # Parallel solution-diffusion pathway (dense polyamide)
                K_m = self.p["km_base"] * math.exp(self.p["km_logp"] * max(0, effective_logp))
                r_s_nm = r_s * 1e9
                entanglement_factor = math.exp(-(r_s_nm / self.p["entangle_gap"])**self.p["entangle_exp"])
                h_bond_friction = math.exp(-self.p["hbond_k"] * (hba + hbd))
                D_m = D_i * self.p["dm_factor"] * entanglement_factor * h_bond_friction
                P_SD = (D_m * K_m) / delta_m_local
                if polymer_permeability_multiplier is not None:
                    P_SD *= float(polymer_permeability_multiplier)

                P_s_dynamic = P_s_pore + P_SD

                # 1. Calculate Pore Passage using Spiegler-Kedem
                if P_s_dynamic <= 1e-15 or sigma >= 0.9999:
                    R_pore = 1.0
                else:
                    exponent = -J_w * sigma / P_s_dynamic
                    if exponent < -50.0:
                        R_pore = sigma
                    else:
                        F = math.exp(exponent)
                        R_pore = sigma * (1.0 - F) / (1.0 - sigma * F)
                R_obs = R_pore
            else:
                R_obs = 0.0

            # Hydrophobic permeation bypass (parallel dissolution channel).
            # A small, greasy solute crosses by dissolving into the polymer even when
            # the pore sterically reflects it (sigma -> 1). This channel depends on the
            # water flux (which dilutes it), the solute's LogP and its size -- so it is
            # interdependent with the flux loop, hydration and diffusivity above.
            if self.p["hydro_gain"] > 0.0 and J_w > 1e-12:
                # LogP not clamped: hydrophilic solutes (LogP<0) are suppressed, so
                # only genuinely greasy molecules take the dissolution shortcut.
                K_hydro = math.exp(self.p["hydro_logp"] * effective_logp)
                G_size = math.exp(-((r_s * 1e9) / self.p["hydro_size"])**2)
                # Rigidity gate: fused/aromatic solutes reptate poorly through the dense
                # polymer and are retained, so each aromatic ring suppresses the bypass.
                G_flex = math.exp(-self.p["hydro_arom"] * n_arom)
                P_hydro = self.p["hydro_gain"] * D_i * K_hydro * G_size * G_flex * G_wet / delta_m_local
                passage_hydro = P_hydro / (J_w + P_hydro)      # bounded 0..1
                R_obs = R_obs * (1.0 - passage_hydro)          # relax pore rejection

            local_permeate = J_w * (self.W * dz)
            total_permeate += local_permeate
            total_solute_passage += local_permeate * (C_z * (1 - R_obs))

            P_z += (-f * (self.rho * u_z**2) / (2 * self.d_h)) * dz
            min_velocity = self.empirical["minimum_velocity_m_s"]
            u_z = max(min_velocity, u_z - (J_w / self.H) * dz)
            if u_z > min_velocity:
                C_z = C_z * (1 + (J_w * R_obs * dz) / (u_z * self.H))

        avg_permeate_conc = total_solute_passage / max(total_permeate, 1e-10)
        passage = min(max(avg_permeate_conc / C_feed, 0.0), 1.0)

        # Global soft calibration: a lumped pore-size-distribution / defect-leakage
        # correction on the pass fraction.  reject_gain < 1 lifts passage most where
        # the ideal model rejects hardest (the systematically over-rejected tail).
        # --- XDLVO adhesion fouling correction ---
        # In NF/RO, adsorptive fouling (negative ΔGs-m) typically INCREASES observed
        # rejection by adding a secondary barrier layer on the membrane surface,
        # narrowing effective pore radii.  Only extreme fouling degrades rejection.
        fouling_factor = self.xdlvo_fouling_factor(delta_gs_m, C_feed) if flag_xdlvo_active else 1.0

        # --- Time-dependent fouling ---
        # Longer measurement times allow fouling buildup, which generally increases
        # rejection in NF/RO (cake-enhanced concentration polarization is secondary).
        avg_flux = total_permeate / (self.L * self.W) if (self.L * self.W) > 0 else 0
        time_factor = self.time_fouling_factor(measurement_time_min, avg_flux, delta_gs_m)

        # Apply fouling corrections: multiply passage by factors (reducing it = increasing rejection)
        passage = passage ** self.p["reject_gain"]
        passage = passage * fouling_factor * time_factor
        passage = min(max(passage, 0.0), 1.0)

        # Explicit non-selective defect pathway is combined after selective
        # transport corrections so it cannot be erased by the reject-gain term.
        if defect_fraction is not None:
            defect = min(max(float(defect_fraction), 0.0), 0.20)
            passage = (1.0 - defect) * passage + defect
        overall_rejection = 1.0 - passage

        # --- Phase 1C: Sorption Breakthrough ---
        overall_rejection = self.sorption_breakthrough(overall_rejection, measurement_time_min, effective_logp)

        # Evaluate pure physics rejection based on sterics, electrostatics, and flow
        R_obs_phys = overall_rejection

        # --- Precipitation Override ---
        R_precipitation = 0.0
        S_eff = self.effective_solubility(WS_mg_L, pH_local, pka_local, z_eff)
        if S_eff is not None:
            feed_mg_L = C_feed * mw  # Convert feed from mol/m3 back to mg/L
            if feed_mg_L > S_eff:
                # Capped passage ensures rejection is driven towards 1.0 if it crashes out
                capped_passage = min(1.0 - R_obs_phys, S_eff / feed_mg_L)
                R_precipitation = 1.0 - capped_passage
        
        # --- Chemical Property (LSER) ---
        lser_R = R_obs_phys
        affinity = self.lser_chemical_affinity(abraham_E, abraham_S, abraham_A, abraham_B, abraham_V)
        if affinity != 1.0:
            # High affinity for membrane -> more partition -> higher passage -> lower rejection
            # We scale the passage by the affinity multiplier
            lser_passage = min(1.0, (1.0 - R_obs_phys) * affinity)
            lser_R = 1.0 - lser_passage

        # --- Combining Bridge (Phase 2: Dynamic Weighting) ---
        final_R, dyn_lser_weight = self.combine_removal_mechanisms(R_obs_phys, R_precipitation, lser_R, effective_logp, r_s, r_p)

        # --- Empirical Temperature Correction ---
        T_C = self.T - 273.15
        if T_C != 25.0:
            b_temp = 0.002 # empirical ~0.2% drop in rejection per degree C above 25
            final_R = final_R - b_temp * (T_C - 25.0)
            final_R = min(max(final_R, 0.0), 1.0)

        if verbose:
            flux_lmh = (total_permeate/(self.L*self.W))*3600*1000
            print(f"RO MODE -> Flux: {flux_lmh:.1f} LMH | Rejection: {final_R*100:.1f}%")
            
        if return_internals:
            internals = {
                "phi_steric": phi_orient if 'phi_orient' in locals() else 1.0,
                "phi_donnan": phi_donnan if 'phi_donnan' in locals() else 1.0,
                "phi_diel": phi_diel if 'phi_diel' in locals() else 1.0,
                "phi_dehyd": phi_dehyd if 'phi_dehyd' in locals() else 1.0,
                "S_eff": S_eff if S_eff is not None else -1.0,
                "lser_affinity": affinity if 'affinity' in locals() else 1.0,
                "dyn_lser_weight": dyn_lser_weight,
                "flag_donnan_active": flag_donnan_active,
                "flag_xdlvo_active": flag_xdlvo_active,
                "flag_compaction_active": flag_compaction_active,
                "flag_wenzel_active": flag_wenzel_active,
                "flag_steric_breakdown": flag_steric_breakdown
            }
            if self._last_parameter_resolution:
                internals["parameter_resolution"] = self.parameter_resolver.serialize(
                    self._last_parameter_resolution
                )
            internals["defect_fraction"] = 0.0 if defect_fraction is None else float(defect_fraction)
            internals["pore_distribution_sigma"] = (
                -1.0 if pore_distribution_sigma is None else float(pore_distribution_sigma)
            )
            return final_R * 100, internals
            
        return final_R * 100

    def simulate_mode_RO_distribution(self, smiles, confidence_level=0.80,
                                      samples=32, **conditions):
        """Return central rejection plus uncertainty from missing parameters.

        The measured rejection is never an input.  Explicit values have zero
        sampling width; inferred values are sampled inside their plausible
        bounds and passed through the same RO/NF equations.
        """
        conditions = dict(conditions)
        conditions.pop("verbose", None)
        conditions.pop("return_internals", None)
        if not 0.0 < float(confidence_level) < 1.0:
            raise ValueError("confidence_level must be between 0 and 1")
        if int(samples) < 2:
            raise ValueError("samples must be at least 2")

        registry_inputs = {
            "pore_radius_nm": conditions.get("pore_radius_nm"),
            "pressure_bar": conditions.get("pressure_bar"),
            "membrane_zeta_mv": conditions.get("membrane_zeta_mv"),
            "contact_angle_deg": conditions.get("contact_angle_deg"),
            "pH": conditions.get("pH"),
            "pka": conditions.get("pka"),
            "ionic_strength_mM": conditions.get("ionic_strength_mM"),
            "membrane_thickness_m": conditions.get("membrane_thickness_m"),
            "rms_roughness_nm": conditions.get("rms_roughness_nm"),
            "measurement_time_min": conditions.get("measurement_time_min"),
            "mwco_da": conditions.get("mwco_da"),
            "defect_fraction": conditions.get("defect_fraction"),
            "pore_scale": conditions.get("inferred_pore_scale"),
            "pore_distribution_sigma": conditions.get("pore_distribution_sigma"),
            "donnan_screening": conditions.get("donnan_screening"),
            "polymer_permeability_multiplier": conditions.get("polymer_permeability_multiplier"),
            "concentration_polarization_multiplier": conditions.get("concentration_polarization_multiplier"),
        }
        context = {
            "C_feed": conditions.get("C_feed", self.C_feed_default),
            "default_membrane_thickness_m": self.delta_m,
            "smiles": smiles,
        }
        context.update(conditions.get("parameter_context") or {})
        resolved = self.parameter_resolver.resolve(registry_inputs, context=context)

        central_conditions = dict(conditions)
        key_map = {
            "pore_scale": "inferred_pore_scale",
        }
        for name, item in resolved.items():
            central_conditions[key_map.get(name, name)] = item.value

        central, internals = self.simulate_mode_RO(
            smiles, return_internals=True, verbose=False, **central_conditions
        )
        seed = self.parameter_resolver.deterministic_seed(
            {"smiles": smiles, **central_conditions}
        )
        draws = self.parameter_resolver.sample(resolved, int(samples), seed)
        predictions = []
        sampled_values = {name: [] for name in resolved}
        for draw in draws:
            draw_conditions = dict(conditions)
            for name, value in draw.items():
                draw_conditions[key_map.get(name, name)] = value
                sampled_values[name].append(value)
            predictions.append(self.simulate_mode_RO(
                smiles, verbose=False, **draw_conditions
            ))

        prediction_array = np.asarray(predictions, dtype=float)
        tail = (1.0 - float(confidence_level)) / 2.0
        lower, upper = np.quantile(prediction_array, [tail, 1.0 - tail])
        sensitivity = {}
        for name, values in sampled_values.items():
            x = np.asarray(values, dtype=float)
            if np.ptp(x) <= 1e-15 or np.std(prediction_array) <= 1e-15:
                sensitivity[name] = 0.0
            else:
                sensitivity[name] = float(np.corrcoef(x, prediction_array)[0, 1])

        serialized = self.parameter_resolver.serialize(resolved)
        warnings = []
        inferred = [name for name, item in resolved.items() if item.inferred]
        if inferred:
            warnings.append("Missing parameters were inferred: " + ", ".join(inferred))
        if upper - lower > 20.0:
            warnings.append("Prediction is highly sensitive to missing-parameter uncertainty")
        low_confidence = [
            name for name, item in resolved.items() if item.inferred and item.confidence < 0.4
        ]
        if low_confidence:
            warnings.append("Low-confidence parameter estimates: " + ", ".join(low_confidence))

        return {
            "prediction": float(central),
            "prediction_interval": {
                "lower": float(lower),
                "upper": float(upper),
                "level": float(confidence_level),
                "samples": int(samples),
            },
            "physics_prediction": float(central),
            "resolved_parameters": serialized,
            "parameter_confidences": {
                name: item.confidence for name, item in resolved.items()
            },
            "sensitivity": sensitivity,
            "internals": internals,
            "warnings": warnings,
            "missing_parameter_policy": self.missing_parameter_policy,
            "model_version": "physics-missing-parameter-v1",
        }

    # ------------------------------------------------------------------ #
    #  PINN FEATURE EXTRACTION                                           #
    # ------------------------------------------------------------------ #
    def extract_physics_features(self, smiles, C_feed=None,
                                 pore_radius_nm=None, pressure_bar=None,
                                 membrane_zeta_mv=None, solute_charge=None,
                                 contact_angle_deg=None, pka=None, pH=None,
                                 solute_charge_is_effective=True):
        """Extracts raw physical parameters for Physics-Informed NN integration.

        When the per-row membrane / operating point is supplied, every feature is
        computed against the ACTUAL membrane the row was measured on (molecule x
        membrane x operating point) rather than one default. Arguments left None
        fall back to the instance defaults."""
        try:
            if self.missing_parameter_policy != "legacy":
                resolved = self._resolve_ro_parameters({
                    "C_feed": C_feed,
                    "pore_radius_nm": pore_radius_nm,
                    "pressure_bar": pressure_bar,
                    "membrane_zeta_mv": membrane_zeta_mv,
                    "contact_angle_deg": contact_angle_deg,
                    "pH": pH,
                    "pka": pka,
                })
                pore_radius_nm = resolved["pore_radius_nm"].value
                pressure_bar = resolved["pressure_bar"].value
                membrane_zeta_mv = resolved["membrane_zeta_mv"].value
                contact_angle_deg = resolved["contact_angle_deg"].value
                pH = resolved["pH"].value
                pka = resolved["pka"].value
            # --- per-row operating point (mirrors simulate_mode_RO) ---
            C_feed = (
                self.C_feed_default
                if C_feed is None
                else self.bounded_value("feed_concentration_molm3", C_feed)
            )
            pore_radius_nm = self.bounded_value("pore_radius_nm", pore_radius_nm)
            pressure_bar = self.bounded_value("feed_pressure_bar", pressure_bar)
            membrane_zeta_mv = self.bounded_value("membrane_zeta_mv", membrane_zeta_mv)
            contact_angle_deg = self.bounded_value("contact_angle_deg", contact_angle_deg)
            solute_charge = self.bounded_value("solute_charge", solute_charge)
            pka = self.bounded_value("pka", pka)
            pH = self.bounded_value("pH", pH)

            r_p = self.r_p if pore_radius_nm is None else pore_radius_nm * 1e-9
            P_0 = self.P_0 if pressure_bar is None else pressure_bar * 1e5
            if membrane_zeta_mv is None:
                X_d = self.X_d
            else:
                mag = self.p["zeta_charge_scale"] * abs(membrane_zeta_mv)
                X_d = -mag if membrane_zeta_mv < 0 else mag

            mw, r_s, z_est, logp, asphericity, hbd, hba, tpsa, ecc, n_arom = self.estimate_molecule(smiles)
            if solute_charge is None:
                z = self.effective_ionization(z_est, pka, pH)
            elif solute_charge_is_effective:
                z = float(solute_charge)
            else:
                z = self.effective_ionization(solute_charge, pka, pH)
            chi, swelling = self.calculate_flory_huggins(logp)
            q_adsorbed = self.langmuir_adsorption(C_feed, logp)

            r_hyd = r_s * (1.0 + self.p["hydration_k"] * (hbd + hba)
                           + self.p["ion_hydration"] * abs(z))
            D_i = (self.k_B * self.T) / (6 * math.pi * self.mu * r_hyd)

            r_steric = r_s * (1.0 + self.p["ion_hydration"] * abs(z))
            a_ax, b_ax, p_aspect = self.ellipsoid_axes(r_steric, asphericity, ecc)

            phi_diel, z_eff = self.dielectric_exclusion(
                z, r_steric, tpsa, mw, self.epsilon_pore, self.epsilon
            )
            phi_donnan = self.donnan_exclusion(z, C_feed, X_d)
            phi_dehyd = self.dehydration_barrier(r_s, r_hyd, r_p, hbd, hba, mw)

            P_creep = 1.0 - math.exp(-self.p["creep_k"] * q_adsorbed)
            Re, Sc, Sh, friction, k_mt, shear_rate = (
                self.mass_transfer_correlations(self.u_0, D_i)
            )
            phi_orient, lam_eff, Pe_rot = self.orientational_partition(
                a_ax, b_ax, r_p, shear_rate, P_creep)
            K_d, K_c = self.hindrance_factors(lam_eff)

            Phi_total = phi_orient * phi_diel * phi_donnan
            sigma_dynamic = min(max(1.0 - K_c * Phi_total, 0.0), 1.0) if lam_eff < 1.0 else 1.0

            P_s_pore = (Phi_total * K_d * D_i) / (self.delta_m * self.p["tortuosity"])
            K_m = self.p["km_base"] * math.exp(self.p["km_logp"] * max(0, logp))
            r_s_nm = r_s * 1e9
            entanglement_factor = math.exp(-(r_s_nm / self.p["entangle_gap"])**self.p["entangle_exp"])
            h_bond_friction = math.exp(-self.p["hbond_k"] * (hba + hbd))
            D_m = D_i * self.p["dm_factor"] * entanglement_factor * h_bond_friction
            P_SD = (D_m * K_m) / self.delta_m
            P_s_dynamic = P_s_pore + P_SD

            # Hydrophobic bypass permeance (parallel dissolution channel)
            K_hydro = math.exp(self.p["hydro_logp"] * logp)
            G_size = math.exp(-(r_s_nm / self.p["hydro_size"])**2)
            G_flex = math.exp(-self.p["hydro_arom"] * n_arom)
            if contact_angle_deg is None:
                G_wet = 1.0
            else:
                wetness = (
                    contact_angle_deg
                    - self.empirical["reference_contact_angle_deg"]
                ) / self.empirical["contact_angle_scale_deg"]
                G_wet = math.exp(self.p["hydro_wet"] * wetness)
            P_hydro = self.p["hydro_gain"] * D_i * K_hydro * G_size * G_flex * G_wet / self.delta_m

            # Initial CP modulus
            J_w_est = P_0 / (self.mu * (self.R_m_base * swelling))
            CP_est = math.exp(min(
                J_w_est / k_mt,
                self.empirical["concentration_polarization_exp_cap"],
            ))
            D_WC = self.wilke_chang_diffusivity(mw, r_s)

            # The engine's own end-to-end rejection prediction for this exact
            # molecule x membrane x operating point -- the strongest single PINN feature.
            R_pred = self.simulate_mode_RO(
                smiles, C_feed=C_feed, pore_radius_nm=pore_radius_nm,
                pressure_bar=pressure_bar, membrane_zeta_mv=membrane_zeta_mv,
                solute_charge=solute_charge, contact_angle_deg=contact_angle_deg,
                pka=pka, pH=pH,
                solute_charge_is_effective=solute_charge_is_effective,
                verbose=False)

            return {
                "PHYS_Stokes_Radius_nm": r_s * 1e9,
                "PHYS_Hydrated_Radius_nm": r_hyd * 1e9,
                "PHYS_Asphericity": asphericity,
                "PHYS_Aspect_Ratio": p_aspect,
                "PHYS_Flory_Huggins_Chi": chi,
                "PHYS_Swelling_Factor": swelling,
                "PHYS_Adsorbed_Mass_mg_g": q_adsorbed,
                "PHYS_Solute_Permeability_Ps": P_s_dynamic,
                "PHYS_Solution_Diffusion_Ps": P_SD,
                "PHYS_Steric_Partition_Phi": phi_orient,
                "PHYS_Dielectric_Partition_Phi": phi_diel,
                "PHYS_Donnan_Partition_Phi": phi_donnan,
                "PHYS_Total_Partition_Phi": Phi_total,
                "PHYS_Reflection_Sigma": sigma_dynamic,
                "PHYS_Hindrance_Diffusive_Kd": K_d,
                "PHYS_Hindrance_Convective_Kc": K_c,
                "PHYS_Effective_Valence": z_eff,
                "PHYS_Rotational_Peclet": Pe_rot,
                "PHYS_P_Creep": P_creep,
                "PHYS_WilkeChang_D_m2s": D_WC,
                "PHYS_Hydrophobic_Permeance": P_hydro,
                "PHYS_Initial_CP_Modulus": CP_est,
                "PHYS_Ionized_Charge": z,
                "PHYS_Predicted_Rejection": R_pred
            }
        except Exception:
            return {}

    # ------------------------------------------------------------------ #
    #  XDLVO ADHESION / FOULING MODEL                                    #
    # ------------------------------------------------------------------ #
    def xdlvo_fouling_factor(self, delta_gs_m, C_feed):
        """XDLVO free-energy-of-adhesion correction.
        delta_gs_m < 0: solute attracted to membrane -> adsorptive fouling -> rejection drops.
        delta_gs_m > 0: solute repelled -> membrane stays clean.
        Returns a multiplicative correction on rejection (0.8 to 1.0)."""
        if delta_gs_m is None:
            return 1.0
        # Normalize: strong attraction (-50 J/m2) -> big penalty; repulsion -> no penalty
        affinity = max(0.0, -delta_gs_m)  # positive when attractive
        fouling_strength = 1.0 - 0.004 * min(affinity, 50.0)  # caps at 0.8
        return max(0.8, fouling_strength)

    # ------------------------------------------------------------------ #
    #  WENZEL ROUGHNESS AMPLIFICATION                                    #
    # ------------------------------------------------------------------ #
    def wenzel_contact_angle(self, theta_Y_deg, rms_roughness_nm):
        """Wenzel equation: cos(theta_W) = r * cos(theta_Y).
        Roughness ratio r ≈ 1 + 2*(Rq/Lc)^2 where Lc ~ 200 nm correlation length.
        Amplifies both hydrophilicity and hydrophobicity."""
        if rms_roughness_nm is None or rms_roughness_nm <= 0:
            return theta_Y_deg
        Lc = 200.0  # correlation length nm
        r = 1.0 + 2.0 * (rms_roughness_nm / Lc) ** 2
        cos_Y = math.cos(math.radians(theta_Y_deg))
        cos_W = max(-1.0, min(1.0, r * cos_Y))
        return math.degrees(math.acos(cos_W))

    # ------------------------------------------------------------------ #
    #  TIME-DEPENDENT FOULING (HERMIA CAKE FILTRATION)                   #
    # ------------------------------------------------------------------ #
    def time_fouling_factor(self, measurement_time_min, J_w, delta_gs_m=None):
        """Hermia cake filtration model: J(t)/J(0) = 1/sqrt(1 + Kc*t).
        Fouling rate Kc depends on flux and solute-membrane affinity.
        Returns a flux decline ratio (0 to 1)."""
        if measurement_time_min is None or measurement_time_min <= 0:
            return 1.0
        t_sec = measurement_time_min * 60.0
        # Fouling rate: higher flux and negative ΔGs-m -> faster fouling
        affinity_boost = 1.0
        if delta_gs_m is not None and delta_gs_m < 0:
            affinity_boost = 1.0 + 0.02 * abs(delta_gs_m)
        K_c = 1e-5 * J_w * affinity_boost
        return 1.0 / math.sqrt(1.0 + K_c * t_sec)

    # ------------------------------------------------------------------ #
    #  MWCO-BASED MEMBRANE THICKNESS ESTIMATION                         #
    # ------------------------------------------------------------------ #
    def estimate_from_mwco(self, mwco_da, pore_radius_nm):
        """Estimate membrane active-layer thickness and resistance from MWCO.
        Tighter membranes (lower MWCO) have thicker effective active layers
        and higher hydraulic resistance."""
        if mwco_da is None:
            return self.delta_m, self.R_m_base
        # Empirical: active layer thickness scales inversely with MWCO
        # RO (~100 Da) ≈ 150 nm, loose NF (~400 Da) ≈ 50 nm
        delta_est = max(30e-9, min(300e-9, 150e-9 * (200.0 / max(mwco_da, 50.0)) ** 0.5))
        # Resistance: tighter membrane = higher resistance
        R_m_est = self.R_m_base * (200.0 / max(mwco_da, 50.0)) ** 0.7
        return delta_est, R_m_est

    # ------------------------------------------------------------------ #
    #  LSER REJECTION MODEL (Abraham Parameters)                        #
    # ------------------------------------------------------------------ #
    def lser_rejection(self, E, S, A, B, V):
        """Linear Solvation Energy Relationship (LSER) rejection estimate.
        log(1/R - 1) = c + eE + sS + aA + bB + vV
        Coefficients from typical NF/RO membrane literature.
        Returns rejection percentage (0-100)."""
        if any(x is None for x in [E, S, A, B, V]):
            return None
        # Typical NF/RO LSER coefficients (Nghiem et al. 2004, Kimura et al. 2003)
        c = -1.0
        e_coeff = 0.3    # excess molar refraction -> polarizability interaction
        s_coeff = -0.5   # dipolarity/polarizability -> polar rejection
        a_coeff = -0.8   # H-bond acidity -> water-membrane H-bonding
        b_coeff = -0.3   # H-bond basicity -> membrane affinity
        v_coeff = 1.5    # McGowan volume -> steric exclusion (dominant)
        
        log_passage = c + e_coeff*E + s_coeff*S + a_coeff*A + b_coeff*B + v_coeff*V
        passage = 10.0 ** log_passage
        rejection = 1.0 / (1.0 + passage)
        return max(0.0, min(100.0, rejection * 100.0))

    # ------------------------------------------------------------------ #
    #  LOG D INTERPOLATION                                               #
    # ------------------------------------------------------------------ #
    def interpolate_log_d(self, log_d_55, log_d_74, pH):
        """Interpolate pH-dependent log D between measured values at pH 5.5 and 7.4.
        Falls back to RDKit LogP if both are None."""
        if log_d_55 is None and log_d_74 is None:
            return None
        if log_d_55 is None:
            return log_d_74
        if log_d_74 is None:
            return log_d_55
        if pH is None:
            return (log_d_55 + log_d_74) / 2.0
        # Linear interpolation between pH 5.5 and 7.4
        t = max(0.0, min(1.0, (pH - 5.5) / (7.4 - 5.5)))
        return log_d_55 + t * (log_d_74 - log_d_55)

    # ------------------------------------------------------------------ #
    #  LOG-NORMAL PORE SIZE DISTRIBUTION (PSD) SIGMA INTEGRATION          #
    # ------------------------------------------------------------------ #
    def psd_weighted_sigma(self, r_s, r_p_mean, sigma_p=0.22):
        """Compute flux-weighted average reflection coefficient over a log-normal PSD.

        Because Hagen-Poiseuille flux scales with r^4, a small tail of oversize
        pores carries disproportionate flow and solute, collapsing observed rejection
        far below what single-pore models predict.

        Method: 3-point Gauss-Hermite quadrature over ln(r) ~ N(ln(r_p), sigma_p^2).
        sigma_p: log-normal std dev of pore radii (0.15=sharp RO, 0.25=broad NF).

        Returns: flux-weighted average sigma (reflection coefficient), 0..1.
        """
        # Gauss-Hermite 3-point nodes and weights
        gh_nodes   = [-1.2247448713916, 0.0, 1.2247448713916]
        gh_weights = [ 0.2954089751509, 1.1816359006037, 0.2954089751509]
        ln_rp = math.log(max(r_p_mean, 1e-12))
        flux_total   = 0.0
        sigma_flux   = 0.0
        for xi, wi in zip(gh_nodes, gh_weights):
            r_i = math.exp(ln_rp + math.sqrt(2.0) * sigma_p * xi)
            lam_i = r_s / max(r_i, 1e-12)
            if lam_i >= 1.0:
                # solute larger than this pore: fully reflected
                sigma_i = 1.0
            else:
                Phi_i   = (1.0 - lam_i) ** 2
                sigma_i = 1.0 - Phi_i * (1.0 + 2.0 * lam_i - lam_i ** 2)
                sigma_i = min(max(sigma_i, 0.0), 1.0)
            flux_w = r_i ** 4 * wi          # HP weighting: larger pores carry more flux
            flux_total  += flux_w
            sigma_flux  += sigma_i * flux_w
        return sigma_flux / max(flux_total, 1e-30)

    # ------------------------------------------------------------------ #
    #  MODE 2 : MEMBRANE DISTILLATION                                    #
    # ------------------------------------------------------------------ #
    def simulate_mode_MD(self, T_b_feed, T_b_perm, contact_angle_deg=None, TPC=None, B_m=None, gamma=None):
        """Mode 2: Membrane Distillation (Thermal Phase Change). Uses Antoine and Heat Balances."""
        import itertools
        
        ca_range = [contact_angle_deg] if contact_angle_deg is not None else [90, 110, 130, 150]
        tpc_range = [TPC] if TPC is not None else [0.5, 0.65, 0.8, 0.95]
        bm_range = [B_m] if B_m is not None else [1e-8, 5e-8, 1e-7, 5e-7, 1e-6]
        gamma_range = [gamma] if gamma is not None else [0.05, 0.06, 0.072, 0.08]

        assumed = []
        if contact_angle_deg is None: assumed.append("contact_angle_deg")
        if TPC is None: assumed.append("TPC")
        if B_m is None: assumed.append("B_m")
        if gamma is None: assumed.append("gamma")

        best_flux = -1.0
        best_params = None
        best_stats = None

        for ca, tpc_val, bm_val, g_val in itertools.product(ca_range, tpc_range, bm_range, gamma_range):
            T_m_f = T_b_feed - tpc_val * (T_b_feed - T_b_perm)
            p_sat_f = self.get_antoine_pressure(T_m_f)
            p_sat_p = self.get_antoine_pressure(T_b_perm)
            J_w = bm_val * max(0.0, p_sat_f - p_sat_p)
            
            theta = math.radians(ca)
            Delta_P_bp = (4 * g_val * abs(math.cos(theta))) / (self.r_p * 2)
            wetting_failed = self.P_0 > Delta_P_bp
            
            if not wetting_failed and J_w > best_flux:
                best_flux = J_w
                best_params = (ca, tpc_val, bm_val, g_val)
                best_stats = (p_sat_f, wetting_failed)
                
        if best_params is None:
            best_params = (ca_range[0], tpc_range[0], bm_range[0], gamma_range[0])
            T_m_f = T_b_feed - best_params[1] * (T_b_feed - T_b_perm)
            best_stats = (self.get_antoine_pressure(T_m_f), True)
            best_flux = best_params[2] * max(0.0, best_stats[0] - self.get_antoine_pressure(T_b_perm))

        ca, tpc_val, bm_val, g_val = best_params
        p_sat_f, wetting_failed = best_stats

        msg = f"MD MODE -> Vapor Flux: {best_flux*3600: .3f} kg/m2/h | p_sat_feed: {p_sat_f:.0f} Pa | Wetting Failed: {wetting_failed}"
        if assumed:
            msg += f"\n  [Assumed via Sweep: contact_angle={ca}, TPC={tpc_val}, B_m={bm_val:.1e}, gamma={g_val}]"
        print(msg)

    # ------------------------------------------------------------------ #
    #  MODE 3 : PRESSURE-RETARDED OSMOSIS                                #
    # ------------------------------------------------------------------ #
    def simulate_mode_PRO(self, C_draw=1000.0, C_feed=10.0, tau=None, epsilon=None, D_i=None, k_ext=None, A_w=None):
        """Mode 3: Pressure Retarded Osmosis (FO/PRO). Uses Structural Parameter (S) & Power Density."""
        import itertools
        tau_range = [tau] if tau is not None else [1.5, 2.5, 3.5, 4.0]
        eps_range = [epsilon] if epsilon is not None else [0.05, 0.1, 0.3, 0.5]
        di_range = [D_i] if D_i is not None else [1e-10, 5e-10, 1e-9, 5e-9]
        kext_range = [k_ext] if k_ext is not None else [1e-6, 5e-6, 1e-5, 5e-5]
        aw_range = [A_w] if A_w is not None else [1e-13, 5e-13, 1e-12, 5e-12]

        assumed = []
        if tau is None: assumed.append("tau")
        if epsilon is None: assumed.append("epsilon")
        if D_i is None: assumed.append("D_i")
        if k_ext is None: assumed.append("k_ext")
        if A_w is None: assumed.append("A_w")

        best_power = -1.0
        best_params = None
        best_stats = None

        pi_D_b = C_draw * self.R * self.T
        pi_F_b = C_feed * self.R * self.T
        optimal_P = (pi_D_b - pi_F_b) / 2

        for t_val, e_val, di_val, ke_val, aw_val in itertools.product(tau_range, eps_range, di_range, kext_range, aw_range):
            S = (self.delta_m * t_val) / e_val
            J_w = aw_val * (pi_D_b - pi_F_b - self.P_0)
            if J_w < 0: J_w = 0.0
            
            for _ in range(30):
                effective_pi_D = pi_D_b * math.exp(-J_w * S / di_val)
                effective_pi_F = pi_F_b * math.exp(J_w / ke_val)
                J_w_new = max(0.0, aw_val * (effective_pi_D - effective_pi_F - self.P_0))
                if abs(J_w_new - J_w) < 1e-9: break
                J_w = 0.5 * J_w_new + 0.5 * J_w
                
            Power_Density = J_w * self.P_0
            if Power_Density > best_power:
                best_power = Power_Density
                best_params = (t_val, e_val, di_val, ke_val, aw_val)
                best_stats = J_w

        if best_params is None:
            best_params = (tau_range[0], eps_range[0], di_range[0], kext_range[0], aw_range[0])
            best_stats = 0.0
            best_power = 0.0
            
        t_val, e_val, di_val, ke_val, aw_val = best_params
        msg = f"PRO MODE -> Osmotic Flux: {best_stats*3600*1000:.1f} LMH | Power Density: {best_power:.2f} W/m2 | Optimal P: {optimal_P/100000:.1f} bar"
        if assumed:
            msg += f"\n  [Assumed via Sweep: tau={t_val}, epsilon={e_val}, D_i={di_val:.1e}, k_ext={ke_val:.1e}, A_w={aw_val:.1e}]"
        print(msg)

    # ------------------------------------------------------------------ #
    #  MODE 4 : ELECTRODIALYSIS                                          #
    # ------------------------------------------------------------------ #
    def simulate_mode_ED(self, Current_Amps, C_b=10.0, z=None, D_i=None, k=None, t_m=None, t_s=None, eta_target=None):
        """Mode 4: Electrodialysis. Uses Faraday's Law, Limiting Current Density, and Water Splitting."""
        import itertools
        z_range = [z] if z is not None else [1, 2, 3]
        di_range = [D_i] if D_i is not None else [5e-10, 1e-9, 2e-9]
        k_range = [k] if k is not None else [5e-6, 1e-5, 5e-5]
        tm_range = [t_m] if t_m is not None else [0.8, 0.9, 0.95, 0.99]
        ts_range = [t_s] if t_s is not None else [0.1, 0.3, 0.5]
        eta_range = [eta_target] if eta_target is not None else [0.5, 0.7, 0.9, 1.0]

        assumed = []
        if z is None: assumed.append("z")
        if D_i is None: assumed.append("D_i")
        if k is None: assumed.append("k")
        if t_m is None: assumed.append("t_m")
        if t_s is None: assumed.append("t_s")
        if eta_target is None: assumed.append("eta_target")

        best_eta = -1.0
        best_params = None
        best_stats = None

        Q = self.u_0 * (self.W * self.d_h)
        for z_val, di_val, k_val, tm_val, ts_val, eta_val in itertools.product(z_range, di_range, k_range, tm_range, ts_range, eta_range):
            if ts_val >= tm_val: continue
            
            N_i = Current_Amps / (z_val * self.F)
            delta_boundary = di_val / k_val
            i_lim = (z_val * self.F * di_val * C_b) / (delta_boundary * (tm_val - ts_val))
            water_splitting = Current_Amps > (i_lim * self.L * self.W)
            
            Delta_C_theoretical = (eta_val * Current_Amps) / (z_val * self.F * Q)
            Delta_C = min(Delta_C_theoretical, C_b)
            actual_eta = (z_val * self.F * Q * Delta_C) / Current_Amps
            
            if not water_splitting and actual_eta > best_eta:
                best_eta = actual_eta
                best_params = (z_val, di_val, k_val, tm_val, ts_val, eta_val)
                best_stats = (N_i, i_lim, water_splitting)
                
        if best_params is None:
            best_params = (z_range[0], di_range[0], k_range[0], tm_range[0], ts_range[0], eta_range[0])
            N_i = Current_Amps / (best_params[0] * self.F)
            i_lim = (best_params[0] * self.F * best_params[1] * C_b) / ((best_params[1] / best_params[2]) * (best_params[3] - best_params[4]))
            water_splitting = Current_Amps > (i_lim * self.L * self.W)
            Delta_C_theoretical = (best_params[5] * Current_Amps) / (best_params[0] * self.F * Q)
            Delta_C = min(Delta_C_theoretical, C_b)
            best_eta = (best_params[0] * self.F * Q * Delta_C) / Current_Amps
            best_stats = (N_i, i_lim, water_splitting)

        z_val, di_val, k_val, tm_val, ts_val, eta_val = best_params
        N_i, i_lim, water_splitting = best_stats

        msg = f"ED MODE -> Ion Flux: {N_i:.2e} mol/s | i_lim: {i_lim:.1f} A/m2 | Water Splitting: {water_splitting} | Efficiency: {best_eta*100:.1f}%"
        if assumed:
            msg += f"\n  [Assumed via Sweep: z={z_val}, D_i={di_val:.1e}, k={k_val:.1e}, t_m={tm_val}, t_s={ts_val}, eta_target={eta_val}]"
        print(msg)

if __name__ == "__main__":
    omni = OmniMembraneSimulator(feed_pressure_bar=15.0)

    print("="*60)
    omni.simulate_mode_RO("CC(C)CC1=CC=C(C=C1)C(C)C(=O)O") # Liquid Filtration
    print("-" * 60)
    omni.simulate_mode_MD(T_b_feed=350, T_b_perm=298) # Thermal Distillation
    print("-" * 60)
    omni.simulate_mode_PRO(C_draw=2000.0) # Osmotic Power Generation
    print("-" * 60)
    omni.simulate_mode_ED(Current_Amps=5.0) # Electrodialysis / Faraday
    print("="*60)

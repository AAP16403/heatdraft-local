"""Exact CODATA physical constants and unit-conversion factors (SI units throughout)."""

# Exact 2019 SI CODATA constants
R_GAS: float = 8.314462618          # J / (mol K)
FARADAY: float = 96485.33212        # C / mol
BOLTZMANN: float = 1.380649e-23     # J / K
E_CHARGE: float = 1.602176634e-19   # C
AVOGADRO: float = 6.02214076e23     # 1 / mol
EPSILON_0: float = 8.8541878128e-12 # F / m

# Reference water properties at 298.15 K
T_REF_K: float = 298.15             # K (25 C)
MU_WATER_25: float = 8.90e-4        # Pa s
RHO_WATER_25: float = 997.05        # kg / m^3
EPS_BULK_WATER_25: float = 78.36    # dimensionless
E_MU_WATER: float = 16500.0         # J / mol (Arrhenius viscosity activation energy)
D_WATER_LAYER_M: float = 0.28e-9    # m (Bowen-Welfoot oriented water layer thickness)

# Unit conversion factors -> SI
BAR_TO_PA: float = 1.0e5
KPA_TO_PA: float = 1.0e3
LMH_TO_M_S: float = 1.0 / 3.6e6                 # 1 L/(m^2 h) = 2.77778e-7 m/s
LMH_PER_BAR_TO_SI: float = LMH_TO_M_S / BAR_TO_PA  # 2.77778e-12 m/(Pa s)
NM_TO_M: float = 1.0e-9
ANGSTROM_TO_M: float = 1.0e-10
CM2_S_TO_M2_S: float = 1.0e-4
MV_TO_V: float = 1.0e-3
MJ_M2_TO_J_M2: float = 1.0e-3

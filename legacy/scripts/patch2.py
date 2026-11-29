import os

with open("simulate_removal.py", "r") as f:
    code = f.read()

target = """            P_s = (Phi_total * K_d * D_i) / (self.delta_m * self.p["tortuosity"])

            # Concentration polarization and actual rejection"""

replacement = """            P_s_pore = (Phi_total * K_d * D_i) / (self.delta_m * self.p["tortuosity"])

            # --- SELECTIVE PHYSICS BUFFS (Parallel Permeance Channels) ---
            # 1. Greasy Polymer Bypass (Solution-Diffusion for Hydrophobic Molecules like Carbadox/BPA)
            bypass_hydro = 0.0
            if effective_logp > 1.0:
                # Affinity grows exponentially with LogP, but is hindered by massive size
                K_hydro = math.exp(1.5 * effective_logp)
                G_size = math.exp(-(r_s * 1e9 / 0.4)**2)
                # Cap the bypass multiplier to prevent complete collapse for moderate logp
                bypass_hydro = (D_i * min(K_hydro, 1e4) * G_size) / self.delta_m

            # 2. Free Volume Bypass (For tiny solvents like Methanol)
            # Tiny molecules slip through interstitial polymer gaps, bypassing rigid pore constraints
            bypass_tiny = 0.0
            if mw < 50.0:
                bypass_tiny = (D_i * math.exp(-(mw / 25.0)**2)) / self.delta_m

            # Total solute permeance is the sum of pore flow and matrix bypass channels
            # We scale bypass by the tortuosity to keep it reasonable
            P_s = P_s_pore + (bypass_hydro + bypass_tiny) / self.p["tortuosity"]

            # Concentration polarization and actual rejection"""

if target in code:
    code = code.replace(target, replacement)
    with open("simulate_removal.py", "w") as f:
        f.write(code)
    print("Patch 2 applied successfully.")
else:
    print("Target not found.")

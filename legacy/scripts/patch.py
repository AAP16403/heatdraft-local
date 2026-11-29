import os

with open("simulate_removal.py", "r") as f:
    code = f.read()

bad_chunk = """            chi, swelling = self.calculate_flory_huggins(logp)
            q_adsorbed = self.langmuir_adsorption(C_feed, logp)

            phi_orient, lam_eff, Pe_rot = self.orientational_partition(
                a_ax, b_ax, r_p, shear_rate, P_creep)
            K_d, K_c = self.hindrance_factors(lam_eff)"""

good_chunk = """            chi, swelling = self.calculate_flory_huggins(logp)
            q_adsorbed = self.langmuir_adsorption(C_feed, logp)

            r_hyd = r_s * (1.0 + self.p["hydration_k"] * (hbd + hba)
                           + self.p["ion_hydration"] * abs(z))
            D_i = (self.k_B * self.T) / (6 * math.pi * self.mu * r_hyd)

            r_steric = r_s * (1.0 + self.p["ion_hydration"] * abs(z))
            a_ax, b_ax, p_aspect = self.ellipsoid_axes(r_steric, asphericity, ecc)

            phi_diel, z_eff = self.dielectric_exclusion(z, r_steric, tpsa, mw, self.e_w, self.e_w)
            phi_donnan = self.donnan_exclusion(z, C_feed, X_d)
            phi_dehyd = self.dehydration_barrier(r_s, r_hyd, r_p, hbd, hba, mw)

            P_creep = 1.0 - math.exp(-self.p["creep_k"] * q_adsorbed)
            Re, Sc, Sh, friction, k_mt, shear_rate = (
                self.mass_transfer_correlations(self.u_0, D_i)
            )
            phi_orient, lam_eff, Pe_rot = self.orientational_partition(
                a_ax, b_ax, r_p, shear_rate, P_creep)
            K_d, K_c = self.hindrance_factors(lam_eff)"""

code = code.replace(bad_chunk, good_chunk)

target_dehyd = "        phi_dehyd = self.dehydration_barrier(r_s, r_hyd, r_p, hbd, hba)"
replacement_dehyd = "        phi_dehyd = self.dehydration_barrier(r_s, r_hyd, r_p, hbd, hba, mw)"
code = code.replace(target_dehyd, replacement_dehyd)

with open("simulate_removal.py", "w") as f:
    f.write(code)

print("Patch applied successfully.")

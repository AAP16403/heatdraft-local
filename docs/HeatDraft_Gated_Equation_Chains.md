# HeatDraft: Gated Equation Chains

This document answers, for every equation in the two engines, which gate must pass before it runs, and gives a separate chain for each regime route R0 to R7. It is built from the code inventories and the verified route chains. Source code is ground truth. Where the documentation disagrees with the code, the code wins and the disagreement is recorded in section 6. Neither engine has a route layer today: there is no route selector, no GL-07 route condition and no R0 to R7 chain in code, so none of the route chains in section 4 runs. Section 4.9 gives the as-is chains that do run.

### Legend

Status (exactly as labelled):
- LIVE: implemented in code and executed on the default path of its engine, with no open deviation in the verified notes.
- PARTIAL: implemented, but with a documented deviation, an unresolved unit or default, a dependency on a payload value that was not read, or a path that runs only when an optional input is supplied.
- MISSING: required by the route design or the audit, and absent from code.

The V3 and legacy inventories carry no status field. Equation statuses in sections 2 and 4.9 are assigned here from the inventory notes using the rule above. Route statuses are as verified in the route chain check.

Gate kinds:
- HARD: the equation is skipped when the gate is off.
- SOFT: the gate multiplies a passage or weight. When it is off, the passage fades toward no exclusion (the GP1 problem, Gap Audit H.1, line 771).
- DIAGNOSTIC: flag only, nothing downstream changes.
- ROUTE: selects a chain, or changes the status or engine path a row takes. The verifier reclassified V3-G03, V3-G33 and V3-G34 to ROUTE because they change the status that drives ML attenuation.
- CLIP: bounds a value only.

Route-gate kinds in section 4 are assigned from each gate's stated on-fail behaviour (skip or zero gives HARD, prior or weight gives SOFT, branch selection gives ROUTE, bound gives CLIP). This assignment is made by this document.

Provenance tags:
- [FIX] fixed constant or unit factor.
- [LIT] literature or heuristic constant.
- [FIT] fitted or calibrated value.
- [DATA] supplied row data or workbook value.
- [RDKit] computed by RDKit.
- [ML] learned model or ML feature.

Identifiers:
- GL-01 to GL-07: global gates, shared by every chain.
- R<k>-G<n>: route-specific gates named in the route chains. These names are new. They do not exist in code.
- V3-G.., V3-E.., V3-NEW-x and L-G.., L-E.., L-NEW-x: labels assigned in the two inventories. Each has a file:line. The labels themselves do not appear in repository source; a repository-wide search found no match. They are the code-side ids the brief asked for.
- N1 to N34: equation numbers from Gap Audit section F (lines 587 to 660).
- PROP-R<k>-<n>: route steps that the audit describes without an equation number.
- Line references are file:line in this repository. Gap Audit is docs/HeatDraft_Gap_Audit_and_Improvement_Roadmap.md. Equation sheet is docs/HeatDraft_Equation_Value_and_Range_Reference.md. Error-flow spec is docs/Equation_Error_Flow_and_Gated_Refinement.md.

## 1. Gate-first order

The gate-first rule says each gate is evaluated before the equation it guards. It does not hold in the V3 engine today. The raw passages E18, E27, E31, E34, E37, E39, E44 and E46 are computed ungated, and a SOFT gate weight multiplies them later (src/gated_hybrid_simulator.py:328-329, 356-358, 367-368, 375, 383-386, 392-396, 411-416, 421). Only V3-G01, G02, G06, G16, G27, G29, G48 and G49 skip an equation on the evaluation path. V3-G51 to G53 act at construction time.

The table gives the global sequence GL-01 to GL-07 first, then the engine-level gates.

| Gate | Condition | What happens on failure | Chains that run it |
|---|---|---|---|
| GL-01 identity valid | SMILES parses in RDKit, and any supplied MW agrees with the MW computed from SMILES. V3 MW rule: absolute difference above 20 Da and relative difference above 0.10 (gated_hybrid_simulator.py:237-239). | V3 SMILES fail: V3-G02 (HARD) raises ValueError IDENTITY_INVALID_SMILES before any equation runs, so no value is returned (gated_hybrid_simulator.py:174-176). V3 MW mismatch: V3-G03 (ROUTE) adds guard IDENTITY_SMILES_MW_MISMATCH and sets status invalid_input (gated_hybrid_simulator.py:239-240, 583-584). All equations still run and a point is returned. No abstain, no interval. Legacy: no parse check; AddHs(None) raises (simulate_removal.py:420-421). Served route runs only when SMILES is not null (server.py:97). | C0 (V3-G02, V3-G03). L0 has no GL-01 gate (L-G04 absent). R0 (abstain trigger, not implemented). R1 to R7 list it as an entry gate. |
| GL-02 unit integrity | No double conversion; dimensionally valid ratios. No unit gate exists in either engine. | No gate: unit errors pass silently. Legacy bounds gate L-G07 (HARD, raise) checks numeric ranges only (simulate_removal.py:929-940). Known unit concerns: V3 projection in nm (gated_hybrid_simulator.py:314), zeta in mV combined with I in mM with no conversion (gated_hybrid_simulator.py:345); legacy size ratio divides r_p in metres by 1e-9 again (simulate_removal.py:817, 826, 833). | None enforce it. R1 to R5 list it as an entry gate with reject-row behaviour that is not implemented. |
| GL-03 membrane regime kappa_mem | RO, tight NF (MWCO below 300 Da), loose NF (MWCO 300 Da or more), dense polymer (Gap Audit G.2 line 690). | V3-G05 (ROUTE) classifies RO, NF or MIXED by substring on membrane_type; RO is tested before NF; MIXED or unknown gets c_regime 0.45 (gated_hybrid_simulator.py:199-205). MIXED also takes the NF defect prior and the 0.60 solution-diffusion applicability (gated_hybrid_simulator.py:389, 418). MWCO is not read. Legacy: membrane_type is not passed to the physics call (hybrid_rejection.py:158-194), so RO and NF run the same equations; MWCO thickness correlation is disabled (simulate_removal.py:1010-1011). L-G51 is an ML feature only (hybrid_rejection.py:85-93, 246). | C0 (V3-G05, V3-G21, V3-G22, V3-G23, V3-G31, V3-G48, V3-G49). L0 has no physics gate. R1 to R7 use it as an entry gate. R2 treats tight and loose NF alike. |
| GL-04 charge mode | Effective |z_bar|, z_rms and f_zw. | V3-G06 (HARD, off by default): speciation runs only if solute_charge_is_effective is False (gated_hybrid_simulator.py:256-258; default True at 258). V3-G16 (HARD): co-ion branch only if z and zeta have the same sign (gated_hybrid_simulator.py:344). V3-G14 (SOFT): zeta fallback of -10 mV at confidence 0.20 times ionic confidence (gated_hybrid_simulator.py:332-339). V3-G15, G17, G22 (SOFT) also read charge. Legacy: L-G08 to L-G10 (route and branch for z; simulate_removal.py:1022-1027, 700-708), L-G29 (HARD: counter-ion gives phi = 1; simulate_removal.py:684-687), L-G18 (HARD plasticisation |z| below 0.1; simulate_removal.py:1032). On failure: default V3 keeps the supplied charge with no speciation; z_rms and f_zw are not computed anywhere, so R5 cannot run. | C0, L0, R1 to R6. |
| GL-05 geometry and domain | lambda on the consistent basis (thresholds 0.3, 0.8, 1.2; Gap Audit G.2 line 684), xi = Debye length / r_p (0.1 and 1; line 685), worst-feature OOD (G.6 line 736). | V3: steric exclusion fades toward none for lambda above 2.5 (gated_hybrid_simulator.py:324); V3-G13 (SOFT) has no threshold at 0.8 or 1.2. V3 OOD is the mean over 38 features, not the worst feature, and only scales the ML residual (gated_hybrid_simulator.py:726-735, 749-753). Legacy: lambda_eff reaching 1 gives Phi_s = 0 (simulate_removal.py:477-478, 623) and sigma = 1 (simulate_removal.py:1115), so R_pore = 1 and the solution-diffusion term is dropped (simulate_removal.py:1174-1175). This is full reflection, not zero exclusion. Legacy Donnan flag L-G12 uses trace feed as ionic strength and is effectively always on (simulate_removal.py:978-980). No abstain. | C0 (V3-G10, G11, G12, G13, G18, G20, G33, G34, G35, G37, G39, G43, G45, G46). L0 (L-G07, L-G12, L-G20 to L-G24). R0 (OOD abstain, not implemented). R1 to R7. |
| GL-06 input tier T0 to T3 | Tier T0 to T2 proceeds; T3 (identity only) abstains (G.2 line 692; G.6 line 736). | No tier variable exists in src/ or scripts/. V3 treats it through per-input confidences: V3-G04 (ionic strength fallback 10 mM at 0.30; gated_hybrid_simulator.py:249-254), V3-G07 (contact angle fallback 55 degrees at 0.25; :271-277), V3-G08 (logD from logP at 0.45; :279-292), V3-G12 (cross-section fallback at 0.58; :312-320), V3-G27 (HARD: no sorption if time is missing; :525-526), V3-G28 (sorption weight 0.20 if time missing; :521-524), V3-G36 (SOFT: completeness factor exp(-0.30 * summed cost); :686-698). V3-G38 (SOFT, independent path). Legacy: L-G06 (ROUTE: missing-parameter policy; simulate_removal.py:889-926), L-G02 (ROUTE: infer switch; server.py:130-133), L-G47 and L-G48 (SOFT, ML side only). On failure: no T3 abstain is implemented. Tiers T0 to T2 would widen the interval (H.2 G-unc, audit line 785); not implemented. SOFT gates fade toward no exclusion, which biases predicted rejection low (GP1). | C0, L0, R0 (T3), R1 to R7. |
| GL-07 route condition | Route test for the row: the R0 to R7 conditions in section 3. | No router exists in either engine. V3 has no route logic. Legacy L-G01 (ROUTE) chooses the served hybrid path against the neural fallback (server.py:97, 185-228). That is an engine choice, not a regime route. On failure there is no route to fall back to; the single graph runs for every row. | None run it. Every route chain R0 to R7 lists GL-07 as its final entry gate. |

Engine-level gates (not part of GL-01 to GL-07), with their chain:

| Gate | Kind | Condition and effect | file:line | Chain |
|---|---|---|---|---|
| V3-G01 | HARD | Each override name is in PARAMETER_BOUNDS and finite within bounds; otherwise ValueError before any equation. | gated_hybrid_simulator.py:221-232 | C0 |
| V3-G51 | HARD | Constructor validation of parameter names and bounds (construction time). | gated_hybrid_simulator.py:157-163 | C0 |
| V3-G52 | HARD | Independent payload feature schema must equal HYBRID_FEATURES (construction time). | gated_hybrid_simulator.py:703-704 | C0 (independent path) |
| V3-G53 | HARD | Coupled payload schema check (construction time). | gated_hybrid_simulator.py:791-794 | C0 (coupled path) |
| V3-G09 | CLIP | Compaction strain clipped to [0, 0.20] (cap binds above 40 bar). | gated_hybrid_simulator.py:296 | C0 |
| V3-G11 | CLIP | Effective pore radius floor 0.03 nm. | gated_hybrid_simulator.py:310 | C0 |
| V3-G19 | CLIP | Channel passages clipped to [0,1]; pressure drive floored at 0.05 in three divisors (binds below about 0.16 bar). | gated_hybrid_simulator.py:383-386, 392-396, 411-416, 472 | C0 |
| V3-G26 | CLIP | Sum of channel passages clipped to [0,1]. | gated_hybrid_simulator.py:518 | C0 |
| V3-G30 | CLIP | Membrane passage offset clipped to [-2.5, 2.5]. | gated_hybrid_simulator.py:543-545 | C0 |
| V3-G32 | CLIP | Membrane passage clamped to [1e-4, 1 - 1e-4] before logit; registry branch only. | gated_hybrid_simulator.py:553-554 | C0 |
| V3-G40 | SOFT | Upper-tail protection on negative correction only; payload value 0.0 in recorded run. | gated_hybrid_simulator.py:755-757 | C0 (independent path) |
| V3-G41 | CLIP | Raw ML residual capped (default 80). | gated_hybrid_simulator.py:754, 713 | C0 (independent path) |
| V3-G42 | CLIP | Final independent prediction clipped to [0,100]; no equivalent in coupled path. | gated_hybrid_simulator.py:759 | C0 (independent path) |
| V3-G47 | CLIP | Raw log-modifiers clipped to plus or minus L_j (default 0.75). | gated_hybrid_simulator.py:855-858 | C0 (coupled path) |
| V3-G50 | CLIP | Override values clipped to PARAMETER_BOUNDS. | gated_hybrid_simulator.py:869-873 | C0 (coupled path) |
| L-G07 | HARD | Operating bounds raise ValueError (bounds_policy default raise). | simulate_removal.py:929-940, 202 | L0 |
| L-G14 | CLIP | Compaction strain clip(P/20 MPa, 0, 0.2); always applied; rewrites r_p. | simulate_removal.py:988-990 | L0 |
| L-G31 | CLIP | Spiegler-Kedem exponent guard at -50. | simulate_removal.py:1178-1180 | L0 |
| L-G36 | HARD | Concentration update only above minimum velocity 0.01 m/s. | simulate_removal.py:1204-1212 | L0 |
| L-G46 | CLIP | Residual cap 100 points; cannot bind for physics in [0,100]. | hybrid_rejection.py:394-396 | L0 (served residual) |
| L-G49 | CLIP | Output clipped to [0,100]. | hybrid_rejection.py:403 | L0 (served residual) |
| L-G54 | HARD | Optional per-call multipliers skipped when None. | simulate_removal.py:943, 957, 1134, 1168 | L0 |
| L-G52 | DIAGNOSTIC | Infer warnings only; no change to numbers. | simulate_removal.py:1390-1400 | L0 (infer branch) |
| L-G53 | DIAGNOSTIC | Served confidence label from situation gate. | server.py:174-175 | L0 (served response) |

## 2. Equation inventory

Columns: ID, equation (plain math), file:line, gate IDs, gate kind, status. Gate kinds are the corrected kinds from the inventory verification. "none" means the equation runs ungated.

### 2a. V3 engine (src/gated_hybrid_simulator.py), corrected inventory

| ID | Equation | file:line | Gate IDs | Gate kind | Status |
|---|---|---|---|---|---|
| V3-E01 | RDKit descriptors: MW, Crippen logP, TPSA, HBD, HBA, rings, aromatic rings, rotatable bonds, canonical SMILES [RDKit] | gated_hybrid_simulator.py:177-186 | V3-G02 | HARD | LIVE |
| V3-E02 | Vm = max(MW/1.20, 5.0) cm3/mol; r_s = ((3 Vm)/(4 pi N_A))^(1/3) x 1e7 nm [LIT, FIX] | gated_hybrid_simulator.py:188-194 | V3-G02 | HARD | LIVE |
| V3-E03 | z_eff = z f; f = 1/(1+10^(pKa-pH)) if z<0, 1/(1+10^(pH-pKa)) if z>0; exponent clipped to plus or minus 30 [LIT] | gated_hybrid_simulator.py:208-216 (branch 256-258) | V3-G06; V3-NEW-a | HARD; CLIP | PARTIAL (off by default; sign convention in equation sheet is inverted) |
| V3-E04 | pKa proximity = exp(-abs(pH-pKa)/1.5), 0 if pKa absent [LIT] | gated_hybrid_simulator.py:263-265 | none (V3-NEW-e silent branch) | none | LIVE |
| V3-E05 | c_charge = 0.95 - 0.20 p_prox if effective input, else 0.70 [LIT] | gated_hybrid_simulator.py:266-269 | V3-G06 | HARD | LIVE |
| V3-E06 | h_m = sigmoid((theta_c - 55)/10) [LIT] | gated_hybrid_simulator.py:278 | V3-G07 | SOFT | LIVE |
| V3-E07 | logD: measured; else d55 + clip((pH-5.5)/1.9,0,1)(d74-d55); else Crippen logP [DATA, RDKit] | gated_hybrid_simulator.py:279-292 | V3-G08 | SOFT | LIVE |
| V3-E08 | r_p,scaled = r_p,raw x pore_scale (default 0.40 nm, silent) [FIT, LIT] | gated_hybrid_simulator.py:295 (default 242) | none | none | PARTIAL (silent default) |
| V3-E09 | compaction = clip(P x 1e5/20e6, 0, 0.20); r_p,compacted = r_p,scaled (1 - compaction) [LIT] | gated_hybrid_simulator.py:296-297 | V3-G09 | CLIP | LIVE |
| V3-E10 | f_neutral = exp(-abs(z)) [LIT] | gated_hybrid_simulator.py:298 | none | none | LIVE |
| V3-E11 | a_plastic = sigmoid((logD-1.2)/0.35) f_neutral; c_plastic = c_logD c_regime c_contact [LIT] | gated_hybrid_simulator.py:299-300 | none (inputs to V3-G10) | none | LIVE |
| V3-E12 | polymer affinity = exp(-2 abs(sigmoid((logD-1.0)/0.7) - h_m)) [LIT] | gated_hybrid_simulator.py:303-305 | none | none | LIVE |
| V3-E13 | swelling = w_plastic aff min(0.35 max(logD-1,0) exp(-MW/180), 0.45) [LIT] | gated_hybrid_simulator.py:306-309 | V3-G10 | SOFT | LIVE |
| V3-E14 | r_p,eff = max(r_p,compacted (1 + swelling), 0.03) [LIT] | gated_hybrid_simulator.py:310 | V3-G10, V3-G11 | SOFT; CLIP | LIVE |
| V3-E15 | cross-section: if projection, s = max(P_min/2, 0.01) (conf 0.90); else s = r_s / min(1 + 0.06 n_rot, 1.35) (conf 0.58) [DATA, RDKit, LIT] | gated_hybrid_simulator.py:312-320 | V3-G12; V3-NEW-d | SOFT; CLIP | PARTIAL (projection unit nm vs Angstrom unresolved) |
| V3-E16 | lambda = s / max(r_p,eff, EPS) [derived] | gated_hybrid_simulator.py:321 | none | none | LIVE |
| V3-E17 | a_steric = 0.70 + 0.30 c_regime; d_steric = exp(-max(lambda-2.5, 0)) [LIT] | gated_hybrid_simulator.py:323-324 | none (inputs to V3-G13) | none | LIVE |
| V3-E18 | phi_s = sigmoid((1-lambda)/s_soft)^n, s_soft 0.16, n 2.0 [FIT]. Ungated; the gate acts on E19 | gated_hybrid_simulator.py:328-329 | none | none | LIVE |
| V3-E19 | P_steric = phi_s + (1 - w_steric)(1 - phi_s) [FIT] | gated_hybrid_simulator.py:330 | V3-G13 | SOFT | LIVE |
| V3-E20 | zeta = supplied, else -10 mV; c_D = 0.20 c_ionic if zeta missing, else c_ionic c_charge [DATA, LIT] | gated_hybrid_simulator.py:332-339 | V3-G14 | SOFT | LIVE |
| V3-E21 | a_D = sigmoid((abs(z)-0.05)/0.08) [LIT] | gated_hybrid_simulator.py:333 | none (input to V3-G15) | none | LIVE |
| V3-E22 | kappa^-1 = 9.62/sqrt(max(I_mM, 1e-6)) nm; overlap = sigmoid((kappa^-1/max(r_p,eff, EPS) - 0.10)/0.12) [FIX, LIT] | gated_hybrid_simulator.py:340-341 | V3-G04 | SOFT | LIVE |
| V3-E23 | same_sign = (z zeta > 0); rho = donnan_scale 0.37 abs(zeta)/(2 max(I, EPS)) [FIT, LIT]. zeta mV and I mM with no conversion | gated_hybrid_simulator.py:344-345 | none | none | PARTIAL (units unresolved) |
| V3-E24 | phi_D = (sqrt(rho^2+1) - rho)^abs(z) if same_sign and abs(z) > EPS; else 1 [LIT] | gated_hybrid_simulator.py:346-349 | V3-G16 | HARD | LIVE |
| V3-E25 | P_D = 1 - w_D (1 - phi_D) [FIT, LIT] | gated_hybrid_simulator.py:350 | V3-G15 | SOFT | LIVE |
| V3-E26 | polar = TPSA/max(MW,1); a_die = sigmoid((abs(z) + polar - 0.12)/0.10) [RDKit, LIT] | gated_hybrid_simulator.py:352-353 | none (input to V3-G17) | none | LIVE |
| V3-E27 | phi_die = exp(-s_die (z^2 + 0.35 polar)/max(r_s, 0.08)), s_die 0.55 [FIT, LIT]. Heuristic in place of Born | gated_hybrid_simulator.py:356-358 | none (ungated; the gate acts on E28); V3-NEW-d | none; CLIP | PARTIAL (heuristic substitute for Born) |
| V3-E28 | P_die = 1 - w_die (1 - phi_die) [FIT] | gated_hybrid_simulator.py:359 | V3-G17 | SOFT | LIVE |
| V3-E29 | H = HBD + HBA + 2 abs(z) [RDKit] | gated_hybrid_simulator.py:361 | none | none | LIVE |
| V3-E30 | a_deh = sigmoid((lambda-0.60)/0.15) sigmoid((H-1.5)/1.0) [LIT] | gated_hybrid_simulator.py:362-364 | none (input to V3-G18) | none | LIVE |
| V3-E31 | phi_deh = exp(-d_scale H max(lambda-0.55, 0)), d_scale 0.55 [FIT, LIT]. Ungated | gated_hybrid_simulator.py:367-368 | none | none | LIVE |
| V3-E32 | P_deh = 1 - w_deh (1 - phi_deh) [FIT] | gated_hybrid_simulator.py:369 | V3-G18 | SOFT | LIVE |
| V3-E33 | S = clip01(P_steric P_D P_die P_deh) [derived] | gated_hybrid_simulator.py:371-374 | V3-G13, V3-G15, V3-G17, V3-G18 | SOFT (all four) | LIVE |
| V3-E34 | pd = P/(P+3), 3 bar knee [LIT]. Ungated; floored at 0.05 in E37, E39, E44 | gated_hybrid_simulator.py:375 | none (floor in V3-G19) | none | LIVE |
| V3-E35 | cp = 1 - cp_scale sigmoid((C_feed-1)/1), cp_scale 0.25 [FIT, LIT]. C_feed unit not stated; default 0.05 silent (line 377) | gated_hybrid_simulator.py:376-378 | none | none | PARTIAL (C_feed unit and silent default) |
| V3-E36 | wet = 1 - wet_scale h_m c_contact [FIT] | gated_hybrid_simulator.py:379-382 | V3-G07 | SOFT | LIVE |
| V3-E37 | pore_raw_base = clip01(S pore_diffusion_scale/max(pd,0.05) cp wet) [FIT]. Ungated; G20 at E58, G25 at E57 | gated_hybrid_simulator.py:383-386 | V3-G19 | CLIP | LIVE |
| V3-E38 | a_sd = {RO: 1.0, NF: 0.60, MIXED: 0.75} [LIT] | gated_hybrid_simulator.py:389 | V3-G05 | ROUTE | PARTIAL (NF 0.60 conflicts with route R1, which is RO-only) |
| V3-E39 | sd_raw = clip01(sd_scale exp(sd_slope clip(logD,-3,5)) exp(-(r_s/sd_size)^2)/max(pd,0.05)) [FIT]. Ungated | gated_hybrid_simulator.py:392-396 | V3-G19 | CLIP | LIVE |
| V3-E40 | sd_applied = w_sd sd_raw; repeated identically at line 474 (no-op) [FIT] | gated_hybrid_simulator.py:397, 474 | V3-G21 | SOFT | LIVE |
| V3-E41 | a_hyd = f_neutral sigmoid((logD-1)/0.35); d_hyd = exp(-max(r_s-0.9,0)/0.2) [LIT] | gated_hybrid_simulator.py:399-400 | none (inputs to V3-G22) | none | LIVE |
| V3-E42 | h_s = sigmoid((logD-1)/0.7); aff_c = exp(-2 abs(h_s - h_m)) [LIT] | gated_hybrid_simulator.py:403-406 | none | none | LIVE |
| V3-E43 | cp_part = 1 + cps aff_c c_contact, cps 0.50 [FIT] | gated_hybrid_simulator.py:407-410 | V3-G07 | SOFT | LIVE |
| V3-E44 | hydro_raw = clip01(hydro_scale exp(hydro_slope clip(logD,-2,5)) exp(-(r_s/hydro_size)^2) exp(-aro_pen n_arom)/max(pd,0.05) cp_part) [FIT]. Ungated | gated_hybrid_simulator.py:411-416 | V3-G19 | CLIP | LIVE |
| V3-E45 | defect_prior = defect_ro if RO else defect_nf [FIT] | gated_hybrid_simulator.py:418 | V3-G05 | ROUTE | LIVE |
| V3-E46 | defect_raw = defect_prior (constant per regime). Ungated; gate acts at E60 [FIT] | gated_hybrid_simulator.py:421 | none | none | LIVE |
| V3-E47 | ev = [w_steric (1-phi_s), w_D (1-phi_D), w_die (1-phi_die), w_deh (1-phi_deh)] [derived] | gated_hybrid_simulator.py:426-431 | V3-G13, V3-G15, V3-G17, V3-G18 | SOFT (all four) | LIVE |
| V3-E48 | score = 0.38 ev_s + 0.27 ev_D + 0.14 ev_die + 0.21 ev_deh [LIT] | gated_hybrid_simulator.py:432-433 | V3-G13, V3-G15, V3-G17, V3-G18 | SOFT (all four) | LIVE |
| V3-E49 | n = count(ev >= 0.12); multi = sigmoid((n-1.5)/0.35) [LIT] | gated_hybrid_simulator.py:434-435 | V3-G13, V3-G15, V3-G17, V3-G18 | SOFT (all four) | LIVE |
| V3-E50 | dis = sqrt(sum imp_i (ev_i - score)^2); agree = clip01(1 - 1.8 dis) [LIT] | gated_hybrid_simulator.py:436-439 | V3-G13, V3-G15, V3-G17, V3-G18 | SOFT (all four) | LIVE |
| V3-E51 | alt = clip01(w_sd sd_raw + w_hyd hydro_raw + w_def defect_raw) [derived] | gated_hybrid_simulator.py:440-443 | V3-G21, V3-G22, V3-G23 | SOFT (all three) | LIVE |
| V3-E52 | clash = sigmoid((score-0.35)/0.08) sigmoid((alt-0.025)/0.015) [LIT] | gated_hybrid_simulator.py:444-447 | V3-G13, V3-G15, V3-G17, V3-G18, V3-G21, V3-G22, V3-G23 | SOFT | LIVE |
| V3-E53 | a_hr = sigmoid((score - 0.48)/0.08) multi; threshold 0.48 [FIT, LIT] | gated_hybrid_simulator.py:452-455 | V3-G13, V3-G15, V3-G17, V3-G18 | SOFT | LIVE |
| V3-E54 | d_hr = agree (1 - clash_penalty w_clash), clash_penalty 0.65 [FIT] | gated_hybrid_simulator.py:456-458 | V3-G24 | SOFT | LIVE |
| V3-E55 | c_hr = mean(c_geometry, c_charge_state, c_contact, c_regime) [LIT] | gated_hybrid_simulator.py:459-464 | V3-G05, V3-G06, V3-G07, V3-G12 | ROUTE; HARD; SOFT; SOFT | LIVE |
| V3-E56 | att = exp(-hr_scale w_hr score), hr_scale 0.75 [FIT] | gated_hybrid_simulator.py:468-471 | V3-G25 | SOFT | LIVE |
| V3-E57 | pore_raw = clip01(pore_raw_base att) [FIT] | gated_hybrid_simulator.py:472 | V3-G19, V3-G25 | CLIP; SOFT | LIVE |
| V3-E58 | pore_applied = w_pore pore_raw; w_pore = geometry_confidence steric_domain [derived] | gated_hybrid_simulator.py:473 | V3-G20 | SOFT | LIVE |
| V3-E59 | hydro_applied = w_hyd hydro_raw [FIT] | gated_hybrid_simulator.py:475 | V3-G22 | SOFT | LIVE |
| V3-E60 | defect_applied = w_def defect_raw; w_def = 0.35 c_regime [LIT, FIT] | gated_hybrid_simulator.py:476 | V3-G23 | SOFT | LIVE |
| V3-E61 | P_total = clip01(pore_applied + sd_applied + hydro_applied + defect_applied) [derived] | gated_hybrid_simulator.py:518 | V3-G20, V3-G21, V3-G22, V3-G23, V3-G26 | SOFT (four); CLIP | LIVE |
| V3-E62 | a_sorb = sigmoid((logD-1)/0.4) aff_c [LIT] | gated_hybrid_simulator.py:522 | none (inside V3-G28) | none | LIVE |
| V3-E63 | sat = 1 - exp(-max(t_min,0)/tau), tau 90 min [FIT] | gated_hybrid_simulator.py:528-529 | V3-G27 | HARD | LIVE |
| V3-E64 | early = w_sorb (1 - sat) 0.35 [LIT] | gated_hybrid_simulator.py:530 | V3-G27, V3-G28 | HARD; SOFT | LIVE |
| V3-E65 | P_total <- P_total (1 - early) [derived] | gated_hybrid_simulator.py:531 | V3-G27, V3-G28 | HARD; SOFT | LIVE |
| V3-E66 | offset = clip(passage_logit_offset, -2.5, 2.5); c_mem = clip01(confidence) [FIT]. Registry build outside this file | gated_hybrid_simulator.py:543-548 | V3-G29, V3-G30 | HARD; CLIP | PARTIAL (registry not read) |
| V3-E67 | P <- sigmoid(logit(clip(P, 1e-4, 1-1e-4)) + w_mem offset) [FIT] | gated_hybrid_simulator.py:553-558 | V3-G29, V3-G31, V3-G32 | HARD; SOFT; CLIP | PARTIAL (registry entry not read) |
| V3-E68 | R_phys = 100 (1 - P_total) [FIX]; feature 0 of ML vector | gated_hybrid_simulator.py:575 | none | none | LIVE |
| V3-E69 | hybrid feature vector x (38 features: physics, mw, radius, logp, tpsa, hbd, hba, rings, aromatic rings, rotatable bonds, pore_effective, pressure, pH, pka_proximity, effective_charge, charge_state_conf, ionic_strength, logd, contact_angle, h_m, regime one-hots, w_steric, w_donnan, w_dielectric, w_dehydration, pore_applied, sd_applied, hydro_applied, defect_applied, w_sorption, exclusion_score, w_high_rejection, clash_score, w_membrane, membrane_offset, structure_limited, mechanism_conflict) [ML] | gated_hybrid_simulator.py:626-638 (names), 641-663 (values) | V3-G05, V3-G13, V3-G15, V3-G17, V3-G18, V3-G20, V3-G21, V3-G22, V3-G23, V3-G25, V3-G28, V3-G31, V3-G35 | mixed (SOFT weights; ROUTE status) | LIVE |
| V3-E70 | ood = mean over 38 features of normalised exceedance outside the 1st to 99th percentile band; constant features use an indicator [ML] | gated_hybrid_simulator.py:725-734 | V3-G37 | SOFT | LIVE (bounds from payload not read) |
| V3-E71 | d = exp(-2 ood) [LIT] | gated_hybrid_simulator.py:735 | V3-G37 | SOFT | LIVE |
| V3-E72 | conf = mean input confidence over active essential mechanisms (0 if none); c_gate = floor + (1 - floor) conf [ML] | gated_hybrid_simulator.py:736-742 | V3-G38 | SOFT | PARTIAL (recorded run floor 1.0 makes factor identically 1.0; deployed value unresolved) |
| V3-E73 | s = 0.75 if structure_limited; 0.60 if mechanism_conflict; else 1.0 [LIT] | gated_hybrid_simulator.py:743-748 | V3-G39 | SOFT | LIVE |
| V3-E74 | c_complete = exp(-0.30 sum cost(w)) over warnings [LIT] | gated_hybrid_simulator.py:686-698 (called 749) | V3-G36 | SOFT | LIVE |
| V3-E75 | g_res = clip01(d c_gate s c_complete) [derived] | gated_hybrid_simulator.py:750-753 | V3-G36, V3-G37, V3-G38, V3-G39 | SOFT (four) | LIVE |
| V3-E76 | raw = clip(ML_residual(x), -cap, +cap), cap default 80 [ML] | gated_hybrid_simulator.py:754 (cap 713) | V3-G41 | CLIP | PARTIAL (model object and algorithm not read) |
| V3-E77 | tail = sigmoid((R_phys-72)/6); mem_sel = w_mem sigmoid((-offset-0.10)/0.35); mech = max(w_hr, score, mem_sel); support = clip01(tail mech clash_relax) [LIT] | gated_hybrid_simulator.py:666-683 (called 755) | V3-G24, V3-G25, V3-G31 | SOFT | LIVE |
| V3-E78 | if raw < 0: g_res <- g_res (1 - protection support) [FIT] | gated_hybrid_simulator.py:756-757 | V3-G40 | SOFT | PARTIAL (protection 0.0 in recorded run; inactive) |
| V3-E79 | corr = g_res raw [ML] | gated_hybrid_simulator.py:758 | V3-G36, V3-G37, V3-G38, V3-G39, V3-G40, V3-G41 | SOFT; CLIP | LIVE |
| V3-E80 | P_pred = clip(R_phys + corr, 0, 100) [FIX] | gated_hybrid_simulator.py:759 | V3-G42 | CLIP | LIVE |
| V3-E81 | raw log-modifiers delta_raw = ML_params(x) in R^13 [ML] | gated_hybrid_simulator.py:815-817 (in predict, 812-821) | none | none | PARTIAL (deployed model not read) |
| V3-E82 | coupled OOD distance (same formula as V3-E70 on base vector) [ML] | gated_hybrid_simulator.py:833-842 | V3-G43 | SOFT | LIVE |
| V3-E83 | d = exp(-2 ood) [LIT] | gated_hybrid_simulator.py:843 | V3-G43 | SOFT | LIVE |
| V3-E84 | clash_c = 0.65 if mechanism_conflict else 1.0; struct_c = 0.75 if structure_limited else 1.0 [LIT] | gated_hybrid_simulator.py:845-850 | V3-G44, V3-G45 | SOFT; SOFT | LIVE |
| V3-E85 | c_couple = clip01(d c_complete clash_c struct_c) [derived] | gated_hybrid_simulator.py:851-854 | V3-G36, V3-G43, V3-G44, V3-G45, V3-G46 | SOFT | LIVE |
| V3-E86 | delta_raw_j <- clip(delta_raw_j, -L_j, +L_j), L_j default 0.75 [FIT] | gated_hybrid_simulator.py:855-858 | V3-G47 | CLIP | PARTIAL (chosen payload L_j not read) |
| V3-E87 | delta_applied = strength c_couple delta_raw; strength default 1.0 [FIT] | gated_hybrid_simulator.py:859-861 | V3-G46, V3-G47 | SOFT; CLIP | LIVE |
| V3-E88 | per-parameter override: delta = 0 for defect_nf if RO; delta = 0 for defect_ro if not RO; theta_j = base_j exp(delta_j), clipped to bounds [FIT] | gated_hybrid_simulator.py:863-873 | V3-G48, V3-G49, V3-G50 | HARD; HARD; CLIP | LIVE |
| V3-E89 | coupled final physics: V3-E01 to V3-E68 re-evaluated with overrides; physics only, no additive residual [FIX] | gated_hybrid_simulator.py:874-878 (flag 895) | V3-G01 to V3-G35 (all) | mixed | LIVE |

Notes on the V3 rows. V3-E06 and V3-E07 use contact angle and logD fallbacks; a missing contact angle, not a missing membrane identity, maps h_m to 0.5 (gated_hybrid_simulator.py:271-278). V3-E74 is the only attenuation path for missing inputs, but the fallback values themselves still reach the ML vector as features (gated_hybrid_simulator.py:646-650). V3-E89 reruns the whole physics graph, and its output is not clipped at the end; it stays in [0,100] because the total passage is clipped and the membrane step is a sigmoid.

### 2b. Legacy engine (src/simulate_removal.py via src/hybrid_rejection.py), corrected inventory

This is the engine the served point route uses (server.py:16-17, 97, 171-183). Served inputs omit log_d, log_d_55, log_d_74, WS, Abraham descriptors, time, rms roughness, projections, membrane thickness and membrane charge density (server.py:102-129). Several rows below are therefore inert on the served route, as the status notes say.

| ID | Equation | file:line | Gate IDs | Gate kind | Status |
|---|---|---|---|---|---|
| L-E01 | C_feed [mol/m3] = max(C_mgL / MW, 1e-3); defaults MW 200, C 10 mg/L [DATA] | server.py:98-103 | none (silent defaults) | none | LIVE |
| L-E02 | pressure_bar = Pressure_kPa / 100 [DATA, FIX] | server.py:105 | none | none | LIVE |
| L-E03 | MW, logP (Crippen), HBD, HBA, TPSA from AddHs(MolFromSmiles) [RDKit] | simulate_removal.py:420-426 (call 961; cache 416, 452) | L-G04 | HARD (absent) | PARTIAL (no None check) |
| L-E04 | conformer: V = ComputeMolVolume; asphericity; eccentricity. Fallback V = MW/1.2 cm3/mol [RDKit, LIT] | simulate_removal.py:428-436 | L-G05 | HARD | PARTIAL (RDKit volume unit unverified, U2) |
| L-E05 | r_s [m] = ((3V/(4 pi N_A))^(1/3))/100 [LIT, FIX] | simulate_removal.py:438 | L-G05 | HARD | PARTIAL (depends on L-E04 unit) |
| L-E06 | z_est = count([N;!H0]) - count(C(=O)[O-,OH]); n_arom [LIT, RDKit] | simulate_removal.py:440-449 | none | none | LIVE |
| L-E07 | r_p [m] = pore_radius_nm 1e-9 x inferred_pore_scale (default 0.5 nm); P_0 [Pa] = bar 1e5 (default 10 bar) [DATA, FIT] | simulate_removal.py:942-945 | L-G06, L-G07, L-G54 | ROUTE; HARD; HARD | PARTIAL (instance defaults unverified) |
| L-E08 | X_d = -zeta_charge_scale abs(zeta) (sign by zeta); X_d = membrane_charge_density if given; X_d x clip(donnan_screening,0,1) [FIT, LIT] | simulate_removal.py:946-958 | L-G54; L-NEW-f | HARD; CLIP | PARTIAL (default -10 mol/m3 unverified) |
| L-E09 | logD(pH) = log55 + t(log74 - log55); effective_logp = log_d, else interpolated, else Crippen logP [DATA, LIT] | simulate_removal.py:965-969; 1668-1681 | L-G11 | ROUTE | LIVE (served path uses Crippen logP) |
| L-E10 | lambda_D = sqrt(eps eps0 kB T/(2 N_A e^2 I)), I = max(C_feed, 1e-6) mol/m3; eps 80, T 298.15 K [FIX, LIT] | simulate_removal.py:973-979 | none | none | PARTIAL (trace C_feed as ionic strength; GP7) |
| L-E11 | strain = clip(P_0/20e6, 0, 0.2); r_p <- r_p (1 - strain) [LIT] | simulate_removal.py:988-990 | L-G14 | CLIP | LIVE |
| L-E12 | cos(theta_W) = r cos(theta_Y), r = 1 + 2 (Rq/200 nm)^2; applied only if flag_wenzel_active [LIT] | simulate_removal.py:1019-1020; 1597-1607 | L-G15, L-G16 | HARD; HARD | PARTIAL (inactive on served path; infer default only) |
| L-E13 | z_nom = solute_charge or z_est; if not effective: z = z_nom f(pKa, pH) [LIT, DATA] | simulate_removal.py:1022-1027; 689-710 | L-G08, L-G09, L-G10 | ROUTE; HARD; ROUTE | LIVE (served path passes effective charge, so pKa has no effect) |
| L-E14 | strain_p = min(0.35 (logD - 1) exp(-mw/100), 0.80); r_p <- r_p (1 + strain_p) [LIT] | simulate_removal.py:1032-1040 | L-G18 | HARD | LIVE |
| L-E15 | e_pore: 4.0 if r_nm <= 0.14, else 4 + 76 (1 - exp(-(r_nm - 0.14)/0.3)); mu_pore = mu (1 + 2 exp(-(r_nm-0.14)/0.2)) [LIT] | simulate_removal.py:1042; 506-524 | L-G20 | HARD | PARTIAL (hidden constants, U7) |
| L-E16 | G_wet = exp(hydro_wet (theta - 60)/30); G_wet = 1 if theta None [FIT, LIT] | simulate_removal.py:1045-1052 | L-G19 | SOFT | PARTIAL (identity when hydro_wet = 0) |
| L-E17 | r_hyd = r_s (1 + hydration_k (HBD+HBA) + ion_hydration abs(z)); D_i = kT/(6 pi mu r_hyd); D_i_pore; r_steric = r_s (1 + ion_hydration abs(z)) [FIT] | simulate_removal.py:1057-1071 | none | none | PARTIAL (calibrated hydration_k not loaded) |
| L-E18 | prolate axes: p = 1 + aspect_gain min(max(shape,0), 0.95); b = r_steric/p^(1/3); a = p b [FIT, LIT] | simulate_removal.py:1074; 458-472 | none | none | LIVE |
| L-E19 | Born: z_dip = dipole_amp tanh(dipole_slope TPSA/max(mw,1)); z_eff = sqrt(z^2 + z_dip^2); dW = z_eff^2 e^2/(8 pi eps0 r_steric)(1/eps_pore - 1/eps_bulk); phi = exp(-min(dW/kT, 50)) [FIX, FIT] | simulate_removal.py:1084; 635-659 | L-G21 | HARD | LIVE |
| L-E20 | dehydration barrier: phi = 1 if r_hyd <= r_p or r_s > r_p; else dW = dehyd_scale (HBD+HBA) strip, scaled by (mw/50)^2 if mw < 50 [LIT] | simulate_removal.py:1087; 529-552 | L-G22, L-G23 | HARD; HARD | PARTIAL (dehyd_scale absent from registry, U7) |
| L-E21 | chi = swell_a + swell_b abs(logD-1.5)^2; swelling = clip(chi, 0.5, 1.0); R_m_swollen = R_m swelling [FIT, LIT] | simulate_removal.py:1089-1090; 722-728 | L-NEW-b | CLIP | PARTIAL (silent clip of chi) |
| L-E22 | q = max(0, q_max K C/(1 + K C)); q_max = max(1, 10 logD); K = max(0.01, 0.5 logD); P_creep = 1 - exp(-creep_k q) [LIT, FIT] | simulate_removal.py:1091-1092; 730-739 | none | none | PARTIAL (units unresolved, U5) |
| L-E23 | Re = rho u d_h/mu; Sc = mu/(rho D); Re < 2100: Sh = 1.85 ((d_h/L) Re Sc)^0.33, f = 96/Re; else Sh = 0.023 Re^0.8 Sc^0.33 [LIT] | simulate_removal.py:1103-1105; 741-767 | L-G25 | ROUTE | LIVE |
| L-E24 | orientation-resolved steric: r_p_eff = r_p pore_scale; D_rot; Pe; alpha = align_gain ln(1+Pe)(1 - 0.5 P_creep); phi_i = (1 - lam_i)^steric_exp if lam < 1; weighted average [FIT, LIT] | simulate_removal.py:1108-1109; 581-633 | L-G24 | HARD | LIVE (alpha numerically inert, ED-7) |
| L-E25 | K_d = max(0, 1 - 2.104 lam + 2.09 lam^3 - 0.95 lam^5); K_c = (2 - (1-lam)^2)(1 + 0.054 lam - 0.988 lam^2 + 0.441 lam^3); both 0 if lam >= 1 [LIT] | simulate_removal.py:1110; 474-484 | L-G24 | HARD | LIVE |
| L-E26 | rho = donnan_scale abs(X_d)/(2 C_bg); phi_D = (sqrt(rho^2+1) - rho)^abs(z) if z X_d > 0, else 1; C_bg 10 mM default [FIT, LIT] | simulate_removal.py:1113; 661-687 | L-G12, L-G29 | HARD; HARD | LIVE (C_bg is trace C_feed in infer mode) |
| L-E27 | Phi_tot = phi_orient phi_diel phi_donnan phi_dehyd; sigma = 1 - K_c Phi_tot if lam_eff < 1 else 1; sigma clipped to [0,1] [LIT] | simulate_removal.py:1114-1116 | L-G24 | HARD | LIVE |
| L-E28 | PSD Gauss-Hermite over ln r ~ N(ln r_p, sigma_p^2); nodes -1.2247, 0, 1.2247; weights 0.2954, 1.1816, 0.2954; sigma_psd; sigma = 1 - (1 - sigma_psd)(1 - sigma_nonsteric) [LIT] | simulate_removal.py:1117-1128; 1686-1717 | L-G28 | HARD | PARTIAL (off on served path; weight r^4 vs N7 r^2) |
| L-E29 | exp_f = exp(min(cp_mult J_w/k_mt, 50)); trace (C_z < 1e-3): C_film = C_z exp_f; C_m = C_z + 0.5 C_film^(1/1.5); CP = C_m/C_z [LIT] | simulate_removal.py:1134-1147 | L-G26, L-G54 | ROUTE; HARD | PARTIAL (Freundlich constants unsourced, U6) |
| L-E30 | phi(C) = 1 - 0.35 sqrt(C/1000) + 0.15 C/1000; NDP = P_z - sigma (pi_m - pi_b); J_new = max(0, NDP/(mu R_m_swollen)); relaxed 0.1 J_new + 0.9 J [LIT] | simulate_removal.py:1131-1155; 712-720 | L-NEW-e | CLIP | LIVE |
| L-E31 | K_m = km_base exp(km_logp max(0, logD)); D_m = D_i dm_factor exp(-(r_s_nm/entangle_gap)^entangle_exp) exp(-hbond_k(HBA+HBD)); P_SD = D_m K_m/delta_m [FIT, LIT] | simulate_removal.py:1162-1169 | L-G27, L-G54; L-NEW-g | HARD; HARD; CLIP | LIVE (evaluated after E32; no value effect) |
| L-E32 | P_s,pore = Phi_tot K_d D_i_pore/(delta_m tortuosity), tortuosity 2.5 [FIT] | simulate_removal.py:1159 | L-G27 | HARD | LIVE (evaluated before E31) |
| L-E33 | P_dyn = P_s,pore + P_SD; if P_dyn <= 1e-15 or sigma >= 0.9999: R_pore = 1; exponent = -J_w sigma/P_dyn (code); F = exp; R_pore = sigma (1-F)/(1 - sigma F) [LIT] | simulate_removal.py:1171-1183 | L-G27, L-G30, L-G31 | HARD; HARD; CLIP | PARTIAL (exponent uses sigma; docs use (1 - sigma), ED-1) |
| L-E34 | K_hyd = exp(hydro_logp logD); G_size, G_flex, G_wet; P_hyd = hydro_gain D_i K_hyd G_size G_flex G_wet/delta_m; passage_hyd = P_hyd/(J_w + P_hyd); R_obs <- R_obs (1 - passage_hyd) [FIT] | simulate_removal.py:1192-1202 | L-G32, L-G33, L-G34, L-G35, L-G19 | HARD; SOFT; SOFT; SOFT; SOFT | PARTIAL (off when hydro_gain = 0.0; payload unverified) |
| L-E35 | local_perm = J_w W dz; total_perm += local_perm; total_solute += local_perm C_z (1 - R_obs); P_z, u_z, C_z updated [LIT, FIX] | simulate_removal.py:1204-1212 | L-G36 | HARD | LIVE (gate list corrected: only L-G36) |
| L-E36 | avg = total_solute_passage/max(total_permeate, 1e-10); passage = clip(avg/C_feed, 0, 1) [FIX] | simulate_removal.py:1214-1215 | none | none | LIVE |
| L-E37 | affinity = max(0, -dG); fouling = max(0.8, 1 - 0.004 min(affinity, 50)) [LIT] | simulate_removal.py:1224; 1582-1592 | L-G13 | HARD | PARTIAL (delta_gs units unresolved, U4; off on served path) |
| L-E38 | K_c = 1e-5 J_w (1 + 0.02 abs(dG) if dG < 0 else 1); f_t = 1/sqrt(1 + K_c t_s), t_s = 60 t_min [LIT] | simulate_removal.py:1230; 1612-1624 | L-G37 | HARD | PARTIAL (served path off; docstring calls it a flux ratio but it multiplies passage) |
| L-E39 | passage <- passage^reject_gain; passage <- passage fouling time; clip to [0,1] [FIT] | simulate_removal.py:1233-1235 | none | none | LIVE (reject_gain default 1.0; calibrated 0.813 not loaded) |
| L-E40 | d = clip(defect_fraction, 0, 0.20); passage <- (1-d) passage + d [DATA] | simulate_removal.py:1239-1241 | L-G38 | HARD | PARTIAL (defect_fraction None on served path) |
| L-E41 | R = 1 - passage; if measurement_time > 0 and logD >= 1: tau = 60 exp(0.5 (logD-1)); R(t) = 1 - (1-R)(1 - exp(-t/tau)) [LIT] | simulate_removal.py:1242-1245; 557-576 | L-G39 | HARD | PARTIAL (no time on served path; tau thresholds differ from G.3 R4) |
| L-E42 | if WS None or <= 0: S_eff = None; ratio = 10^(pH-pKa) if z_est < 0; 10^(pKa-pH) if z_est > 0; S_eff = WS (1 + ratio) [LIT] | simulate_removal.py:777-790 (call 1252) | L-G40, L-G41, L-NEW-a | HARD; ROUTE; HARD | PARTIAL (bug: z passed is z_eff >= 0, so acids take the base ratio; inert on served path) |
| L-E43 | feed_mg_L = C_feed MW; if feed > S_eff: R_prec = 1 - min(1 - R_obs, S_eff/feed); else 0 [FIX] | simulate_removal.py:1251-1258 | L-G40 | HARD | PARTIAL (inactive without WS; no warning) |
| L-E44 | logK = -1 + 0.3E - 0.5S - 0.8A - 0.3B + 1.5V; affinity = clip(10^logK, 0.1, 10); if affinity != 1.0: lser_R = 1 - min(1, (1-R_obs) affinity) [LIT] | simulate_removal.py:1261-1267; 792-798 | L-G42, L-NEW-c | HARD; CLIP | PARTIAL (inert on served path; sentinel test fragile) |
| L-E45 | base_R = max(R_obs, R_prec); w0 = 0.15; hydro_scale; size_ratio = r_s/(r_p 1e-9) (unit error); size_scale; w = min(w0 hydro_scale size_scale, 0.99); R = clip((1-w) base_R + w lser_R) [FIT, LIT] | simulate_removal.py:1270; 800-836 | L-G43, L-G44, L-NEW-d | SOFT; SOFT; CLIP | PARTIAL (unit error gives dyn weight 0 for every input) |
| L-E46 | if T_C != 25: R <- clip(R - 0.002 (T_C - 25), 0, 1) [LIT] | simulate_removal.py:1273-1277 | L-G45 | HARD | LIVE (numerically zero at default) |
| L-E47 | R_percent = final_R 100 [FIX] | simulate_removal.py:1306, 1308 | none | none | LIVE |
| L-E48 | feature vector for ML residual: physics, mw, r_s, logp, tpsa, hbd, hba, asph, ecc, n_arom, pore_nm, pressure_bar, zeta, angle, z_eff, pH, pka, C_feed, membrane_is_ro, r_s/r_p, P/r_p, z zeta, logp (angle-60)/30, missing indicators, WS, Abraham, phi and lser internals, dataset sentinels, flags [ML] | hybrid_rejection.py:196-291 (names 12-74) | L-G50, L-G51 | SOFT; SOFT | PARTIAL (line-level feature list not re-read) |
| L-E49 | r_hat = HistGradientBoostingRegressor (absolute error, learning rate 0.05, 220 iterations, 15 leaves, l2 5.0) on features, clipped to plus or minus 100 [ML] | hybrid_rejection.py:393-396; scripts/train_hybrid_residual.py:84-93, 353-356 | L-G46 | CLIP | PARTIAL (fitted object in models/hybrid_residual_model.joblib not opened) |
| L-E50 | gate = situation_gate parameter_gate; correction = gate r_hat; y_hat = clip(physics + correction, 0, 100) [ML, LIT] | hybrid_rejection.py:397-403 | L-G47, L-G48, L-G49 | SOFT; SOFT; CLIP | LIVE (served point route) |
| L-E51 | infer interval: 32 draws from resolver; lower/upper quantiles at 10th and 90th percentiles (c = 0.80); sensitivity = corr(x_k, y) [LIT] | simulate_removal.py:1351-1420 (quantiles 1378-1380; correlation 1381-1387) | L-G52 | DIAGNOSTIC | PARTIAL (infer branch only; line-level not re-read) |

Notes on the legacy rows. L-E33 (Spiegler-Kedem): code exponent uses sigma (simulate_removal.py:1177); the Engine doc and audit ED-1 use (1 - sigma) (docs/Engine_Equations_Calibrated.md:240; Gap Audit line 73). A hand check at sigma 0.8, J/P 1 gives 0.688 in code and 0.420 in the documented form. L-E45 is inert because r_p is already in metres at the call site (simulate_removal.py:942, 1270) and line 817 divides by r_p times 1e-9 again. L-E19 zero-out sits only in the branch r_s <= self.r_p (simulate_removal.py:650-657), so it is not redundant.

## 3. Route selector

No route selector exists in either engine. The rule below is the designed assignment, taken from the audit (G.2 to G.6). It is not implemented, and none of it runs today.

### 3a. Assignment rule

1. Evaluate GL-01 (identity). On failure, assign R0.
2. Evaluate GL-06 (input tier). At tier T3, assign R0.
3. Evaluate GL-05 (worst-feature OOD). Above OOD_MAX, assign R0. G.3 and G.6 use the symbol OOD_MAX without a value. The H.2 abstain row uses worst-feature OOD above 1 and a conformal interval width above 40 percentage points (Gap Audit line 791).
4. Otherwise test each route condition in G.3 (lines 699 to 705). A row can satisfy several routes.
5. Route weights are soft. G.5 (audit lines 721 to 729) defines them as softmax weights over route logits. The logit definitions are not restated in the audit text used for this document, so they are an open item. Passages combine as P = sum(w_k P_k)/sum(w_k) (G.6 line 749), not as rejection averages. A route whose weight is below 0.02 is pruned (G.6 line 743).
6. If no route condition holds, assign R0. The route verifier notes that a charged solute with xi at or below 0.1 has no G.3 route; assigning R0 there is a default that the spec does not state.

### 3b. Thresholds used by the route tests

| Quantity | Threshold(s) | Source |
|---|---|---|
| lambda = r_s / r_p | 0.3, 0.8, 1.2 (G.2); R1 uses 0.8, R7 uses 1.2; 0.3 is used by no route | Gap Audit G.2 line 684; G.3 lines 699, 705 |
| xi = kappa^-1 / r_p | 0.1 (screened), 1 (overlapping) | G.2 line 685 |
| abs(zbar) | 0.1 (R1, R2, R3); 0.3 (R4 only, not in G.2); 0.5 (G.2 only) | G.2 line 686; G.3 lines 699 to 702 |
| f_zw (zwitterion fraction) | 0.5 | G.2 line 686; G.3 line 703 |
| pH distance to membrane IEP | 1.5 (R3 and R6 IEP window) | G.2 line 687 |
| logD | 1.0, 2.5 (G.2); 2.0 (R4 only, G.3 line 702) | G.2 line 688; G.3 line 702 |
| tau = t_meas / t_bt | 1, 5 | G.2 line 689 |
| kappa_mem (membrane class) | NF tight below MWCO 300 Da; loose at 300 Da or more | G.2 line 690 |
| PFAS | at least 3 contiguous CF2 groups | G.2 line 691; G.3 line 704 |
| Input tier | T0 to T3 (no code tier exists) | G.2 line 692 |

Code thresholds that differ from the route thresholds are recorded in section 6. The legacy transient starts at logD 1.0 (simulate_removal.py:566-567), not 2.0. The V3 solution-diffusion applicability gives NF a weight of 0.60 (gated_hybrid_simulator.py:389), while route R1 is RO only (G.3 line 699).

### 3c. Route conditions summary

| Route | Condition | Route chain | file:line of the designed condition |
|---|---|---|---|
| R0 | GL-01 fails, or GL-05 OOD above OOD_MAX, or GL-06 tier T3 (interval only, no point) | section 4.1 | G.3 line 698; G.6 lines 736 to 737 |
| R1 | kappa_mem = RO, abs(zbar) < 0.1, lambda < 0.8 | section 4.2 | G.3 line 699 |
| R2 | kappa_mem = NF (tight or loose), abs(zbar) < 0.1, logD < 2.5 | section 4.3 | G.3 line 700 |
| R3 | abs(zbar) >= 0.1 and xi > 0.1 | section 4.4 | G.3 line 701 |
| R4 | abs(zbar) < 0.3, logD > 2.0, tau < 5; base chain R1 (RO) or R2 (NF) | section 4.5 | G.3 line 702 |
| R5 | f_zw > 0.5 | section 4.6 | G.3 line 703 |
| R6 | PFAS; governing chain R3 plus micelle guard | section 4.7 | G.3 line 704 |
| R7 | lambda > 1.2 after PSD; defect-only passage | section 4.8 | G.3 line 705 |

### 3d. Overlaps and priority

G.3 gives no priority rule. The overlaps below are resolved only by the soft weights in 3a step 5, and that resolution is not specified.

- R2 and R5: a zwitterion with abs(zbar) < 0.1 in an NF membrane with logD < 2.5 meets both R2 (G.3 line 700) and R5 (G.3 line 703).
- R2 and R4: NF rows with 2.0 < logD < 2.5 and tau < 5 meet R2 and R4.
- R3 and R4: abs(zbar) between 0.1 and 0.3 with logD > 2 and tau < 5 meet R3 and R4.
- R3 and R5: a zwitterion with abs(zbar) >= 0.1 and f_zw > 0.5 meets R3 and R5.
- R3 and R7: charged solutes with lambda > 1.2 meet R3 and R7.
- R1 and R7: RO rows with lambda > 1.2 meet R7 only; R1 requires lambda < 0.8, so RO rows with lambda between 0.8 and 1.2 have no route (G.3 gap, open).
- R5 and RO: G.3 row R5 has no kappa_mem term, so R5 applies to RO membranes as written (open).

### 3e. Abstain path R0

- Triggers: GL-01 failure (SMILES does not parse, or a supplied MW disagrees beyond tolerance), GL-06 at tier T3, GL-05 worst-feature OOD above OOD_MAX, and no route condition holding (3a step 6).
- Output: an interval only, with no point estimate, built from membrane-class priors (G.3 line 698; H.2 G-abstain line 791). Interval propagation over inputs is the audit's G-unc item (line 785).
- Implemented today: no. The V3 engine returns a point for every row. Its MW mismatch is a status label (gated_hybrid_simulator.py:239-240, 583-584). The legacy engine returns a point on the default served route. Only the infer branch returns a prediction_interval (server.py:130-169), and that interval is built from resolver draws (simulate_removal.py:1351-1420), not from an abstain rule.
- Membrane-class input priors do exist: models/parameter_priors.json has a membrane_type lane with NF and RO entries for nine inputs (value, low, high, confidence). These are input-level priors, not a rejection interval.

## 4. Separate chains

Each chain lists its route condition, entry gates (each with kind, on-failure behaviour and code location), numbered steps (each gate line before its equation line), contributes_to, combination, free parameters, live status and open questions. Equation numbers are from Gap Audit section F. Step gates use the gate names defined in section 1 or the R<k>-G<n> names defined here. Gate kinds for route gates are assigned from their on-failure behaviour (see the legend).

### 4.1 R0 Abstain

**Route condition.** GL-01 fails, or GL-05 worst-feature OOD is above OOD_MAX, or GL-06 is at tier T3 (G.3 line 698; G.6 lines 736 to 737). OOD_MAX has no value in G.3 or G.6. H.2 G-abstain (audit line 791) uses OOD above 1 and interval width above 40 percentage points, which G.3 does not state.

**Entry gates.**
- GL-01 [HARD]. SMILES parses and supplied MW agrees with computed MW. On failure, R0. Code: V3 raises for a bad SMILES (gated_hybrid_simulator.py:174-176) and flags a MW mismatch (:238-240); legacy has no parse check and AddHs(None) raises (simulate_removal.py:420-421). The served MW fallback applies only when the key is absent or falsy (server.py:98); a pandas NaN is truthy, so a missing MW passes through as NaN and makes C_feed NaN (server.py:102-103).
- GL-05 [HARD at OOD_MAX; SOFT in code]. Worst-feature exceedance over lambda, pore radius, pH, abs(z), logD, pressure and delta_m is at most OOD_MAX (H.2 line 787). Code uses the mean exceedance over 38 features (gated_hybrid_simulator.py:726-734) and only scales the residual (:735, :751-753).
- GL-06 [SOFT in code; no tier]. Tier T0 to T2 proceeds; T3 abstains (G.2 line 692; G.6 line 736). No tier is defined in code (gated_hybrid_simulator.py:686-698 is a continuous completeness factor, not a tier; parameter_resolution.py:222-249 has provenance tags that could seed tiers).
- GL-07 [ROUTE]. Any of the three triggers above assigns R0 (G.6 lines 736 to 737). No router exists (gated_hybrid_simulator.py:218-623; simulate_removal.py:841-1308).

**Steps.**
1. GL-07 (R0 triggers evaluated; no gate in code). Equation PROP-R0-1: abstain output is an interval only, from membrane-class input priors, with no point estimate (G.3 line 698; H.2 line 791). Status PARTIAL. Code: distribution sampling over resolved inputs returns quantiles (simulate_removal.py:1374-1380); the infer branch returns prediction_interval with a point (server.py:150-169); reference lanes supply input intervals (parameter_resolution.py:222-224); membrane-class priors in models/parameter_priors.json. Missing: gate-triggered abstention, point suppression and an output-only interval.

**contributes_to.** Interval only (G.3 line 698). Adds no passage. Nothing in code suppresses the point.

**combination.** None.

**Free parameters.** OOD_MAX (undefined in G.3 and G.6). Interval-width cut of 40 percentage points (H.2 line 791). Tier cut-offs T0 to T3 (not in code). Membrane-class input priors (models/parameter_priors.json). Verified constants: MW tolerance 20 Da and 10 percent (gated_hybrid_simulator.py:239); OOD scale exp(-2 ood) (:735); completeness costs 0.50, 1.00, 1.00, 0.75, 0.50, 0.75, 0.75 with factor exp(-0.30 cost) (:688-698).

**Live status.** R0 does not run. No gate is tested and no output is suppressed. The served point route cannot start from this checkout: heatdraft_reference_database.csv is absent (checked with ls and find). server.py:33 reads it inside a try block, so ref_df is undefined and predict() fails at server.py:72. The infer branch (server.py:130-169) returns a point with an interval when requested.

**Open questions.**
- Set OOD_MAX. G.3 and G.6 use the symbol without a value. H.2 line 791 gives OOD above 1 and a 40-point width cut, which G.3 does not state. Decide whether width belongs in R0.
- G.3 specifies worst-feature OOD. The code uses the mean over 38 features (gated_hybrid_simulator.py:734), which is gap GP6 (Gap Audit line 776).
- Tier T0 to T3 is undefined in code. Resolver provenance tags (parameter_resolution.py:222-249) could seed it.
- Should a GL-01 MW mismatch abstain or only flag? The error-flow spec (Equation_Error_Flow line 447) says quarantine; the code flags only (gated_hybrid_simulator.py:239-240, 583-584).
- The output form of an abstain (HTTP error, interval payload or null) is not defined in G or H.
- Interval propagation over inputs (H.2 G-unc, audit line 785) runs only on the infer branch.

### 4.2 R1 Dense solution-diffusion

**Route condition.** kappa_mem = RO AND abs(zbar) < 0.1 AND lambda < 0.8 (G.3 line 699). kappa_mem classes: RO; tight NF (MWCO below 300 Da); loose NF (MWCO 300 Da or more); dense polymer (G.2 line 690). Thresholds 0.1 and 0.8 are from G.2 lines 684 and 686. Governing chain: solution-diffusion, LSER partition and film concentration polarisation (N1, N3, N22 to N25).

**Entry gates.**
- GL-01 [HARD]. SMILES parses and MW agrees. On failure, not R1; the row goes to R0 (G.6 line 737). Code: gated_hybrid_simulator.py:174-176, 237-240; simulate_removal.py:420-421.
- GL-02 [none in code]. Units converted once at the boundary: pore radius nm to m once; D in m2/s (times 1e-4 from cm2/s); molecular to pore radius ratio dimensionless on the same units (Equation_Error_Flow lines 514 to 520). Failure rejects the row. Code has no unit gate. Legacy size ratio at simulate_removal.py:817 divides r_p (already in m, line 942) by 1e-9 again, so it is about 1e9 too large; the LSER weight becomes 0 (line 833).
- GL-06 [SOFT in code]. Tier T0 to T2, not T3 (G.6 line 736). Code has no tier (no tier concept in src/*.py).
- GL-03 [ROUTE]. kappa_mem = RO: membrane text classed as RO (contains RO, BW or SW; G.2 line 690). NF goes to R2 (G.3 line 700). MIXED or unknown has no route. Code: gated_hybrid_simulator.py:198-205 (substring test, RO first, no MWCO split). Legacy has no regime in physics (hybrid_rejection.py:158-194).
- GL-04 [ROUTE]. abs(zbar) < 0.1 on the effective charge (G.2 line 686). The multiprotic zbar and z_rms of N18 are not computed. Code: charge taken as given (gated_hybrid_simulator.py:256-259; simulate_removal.py:1022-1027). The only 0.1 cut in code is the legacy plasticisation test abs(z) < 0.1 (simulate_removal.py:1032), which is not the route test.
- GL-05 [SOFT in code]. lambda < 0.8 with lambda = r_s/r_p on a consistent basis after the N33 re-fit (G.2 line 684), and worst-feature OOD at most OOD_MAX (H.2 line 787). Code: V3 lambda = cross_section/pore_effective (gated_hybrid_simulator.py:314-321); no 0.8 test. Legacy steric lambda uses r_p times pore_scale (simulate_removal.py:597); sigma = 1 when lam_eff >= 1 (simulate_removal.py:1115) is the only steric cut.
- R1-G1 [HARD]. LSER descriptors E, S, A, B, V are complete and in domain (error-flow 8.10 line 747). On failure, gate to zero; do not fabricate. Code: lser_chemical_affinity returns 1.0 when any descriptor is None (simulate_removal.py:794-795), which skips the branch (:1263).
- R1-G2 [SOFT]. A (N1 pure-water permeability) from the registry; otherwise the class prior for J_w at confidence 0.4 (audit line 587). Code: one R_m = 5e13 m^-1 for every membrane (simulate_removal.py:195, 275; ED-9).
- R1-G3 [HARD]. Cell type known (dead-end, flat crossflow or spiral); a cell_type column must be added (G.4 line 715). No fallback in the docs. Code has no cell_type; one Sherwood branch for every cell (simulate_removal.py:749-765).
- R1-G4 [no gate]. Always on for R1 (audit line 589). Code applies CP to the osmotic term only (simulate_removal.py:1134-1151).
- GL-07 [ROUTE]. GL-03, GL-04 and GL-05 all hold (G.3 line 699). No router (gated_hybrid_simulator.py:218-623; simulate_removal.py:841-1308).

**Steps.**
1. R1-G2 [SOFT] then N1 (water flux). J_w = A (dP - sigma_salt dPi); code J_w = NDP/(mu R_m_swollen), NDP = P - sigma (pi_m - pi_b), so A = 1/(mu R_m). Status PARTIAL. Code: simulate_removal.py:1131-1152 (flux solve), :1090 (R_m_swollen = R_m times swelling), :195 and :275 (R_m = 5e13). Sigma in NDP is the solute reflection (line 1151), not the salt reflection. The osmotic term uses trace solute only (lines 1148-1151; ED-3). The N2 background-electrolyte osmotic term is absent. V3 pressure drive (gated_hybrid_simulator.py:375) is a heuristic, not N1 (ED-13).
2. GL-02 [none] then N25 (diffusivity). D_inf = 13.26e-5/(mu^1.14 V_b^0.589) cm2/s (Hayduk-Laudie) or Wilke-Chang (audit line 631). Status MISSING. Code: physics uses Stokes-Einstein on the hydrated radius (simulate_removal.py:1057-1063); Wilke-Chang helper at :486-498 has one caller, extract_physics_features (:1538), not the physics path. No D > 1e-7 cm2/s guard and no N34 3x check (audit line 660). Workbook D column disabled (simulate_removal.py:1066-1067).
3. GL-03 [ROUTE] then N24 (free-volume diffusivity). D_m = D_inf exp(-beta V_mol^(2/3)) or D_0 exp(-gamma V*/V_f) (audit line 630). Status PARTIAL. Code: D_m = D_i dm_factor exp(-(r_s_nm/entangle_gap)^entangle_exp) exp(-hbond_k (HBA+HBD)) (simulate_removal.py:1163-1166), defaults 27, 30, 35, 36. No volume term. The GL-03 check is not made; D_m is computed in the flux-positive block (line 1157). The McGowan helper (lser_rejection, simulate_removal.py:1645-1661) has zero callers.
4. R1-G1 [HARD] then N23 (LSER membrane partition). log K_m = c + eE + sS + aA + bB + vV (audit line 629). Status PARTIAL. Code: simulate_removal.py:792-798 (logK = -1 + 0.3E - 0.5S - 0.8A - 0.3B + 1.5V; affinity = clip(10^logK, 0.1, 10)); :794-795 (returns 1.0 if any descriptor is None); :1261-1267 (use; sentinel test at :1263); :810-836 (bridge). Effectively zero: the served route passes no Abraham values (server.py:102-129), and the bridge weight is zeroed by the unit error (lines 817, 833). The K_m that enters B is the logD exponential (line 1162), not N23.
5. GL-03 [ROUTE] then N22 (solute permeability form). R_int = J_w/(J_w + B), B = D_m K_m/delta_m (audit line 628); passage = B/(J_w + B). Status PARTIAL. Code: B = P_SD (simulate_removal.py:1167); P_dyn = P_pore + P_SD (:1171); sigma >= 0.9999 gives R_pore = 1 (:1174-1175); R_pore = sigma(1-F)/(1-sigma F), F = exp(-J_w sigma/P_dyn) (:1177-1182). The B term matches N22; the rejection form does not. The exponent uses sigma; the documented form is (1 - sigma) (ED-1, audit line 228). V3 sd_raw (gated_hybrid_simulator.py:390-397) is an additive passage clipped at 1; the gate multiplies it at line 397, whereas the error-flow spec (8.12 line 785) skips the equation when the gate is off. That is a SOFT versus HARD divergence, not an ordering error.
6. R1-G3 [HARD] then N4 (Sherwood). Laminar Leveque Sh = 1.85 (Re Sc d_h/L)^(1/3); Schock-Miquel Sh = 0.065 Re^0.875 Sc^0.25 (audit line 590). Status PARTIAL. Code: simulate_removal.py:749-760 (Reynolds switch and Sh), :765 (k_mt = Sh D_i/d_h), coefficients :84-89. Laminar term matches N4 (1.85, exponent 0.33). Schock-Miquel is absent. No cell-type branch, so R1-G3 cannot be evaluated.
7. R1-G4 [no gate] then N3 (film concentration polarisation). c_m/c_b = exp(J_w/k); R_obs = R_int exp(-J_w/k)/(1 - R_int(1 - exp(-J_w/k))) (audit line 589). Status PARTIAL. Code: simulate_removal.py:1134-1151 (CP = exp(cp_multiplier J_w/k_mt), capped; used in the osmotic term only); :1139-1145 (trace Freundlich branch for C_z < 1e-3, K_F 0.5, n_F 1.5); :1183 (R_obs = R_pore, no CP correction). The rejection correction is absent (ED-2, audit line 229). The e^(+J/k) form in ED-2 equals N3 algebraically. V3 cp_penalty (gated_hybrid_simulator.py:376-378) is a concentration sigmoid, not N3.

**contributes_to.** Solution-diffusion. Route passage P_R1 = 1 - R_obs (N22, then N3). Docs B.10.1 (equation sheet line 131) and V3 (gated_hybrid_simulator.py:518) add passages. G.5 and G.6 mix passages with softmax weights (audit lines 721 to 729, 749). Legacy places P_SD inside the Spiegler-Kedem permeability (simulate_removal.py:1171), so it is not an additive passage.

**combination.** Passages add in V3 and in the docs. The legacy engine uses a single Spiegler-Kedem permeability. The two are not consistent.

**Free parameters.** LSER constants c = -1, e = 0.3, s = -0.5, a = -0.8, b = -0.3, v = 1.5, hard-coded (simulate_removal.py:796). N24: dm_factor 0.02 (simulate_removal.py:27; equation sheet C.1 line 176 lists a fitted 0.185, not the runtime default); km_base 0.002 (:28); km_logp 0.5 (:29); hbond_k 0.2 (:30); entangle_gap 0.28 nm (:35); entangle_exp 8 (:36). Default membrane thickness 100 nm (:190). R_m 5e13 (:195). V3: sd_scale 0.020 (gated_hybrid_simulator.py:67), sd_logd_slope 0.55 (:68), sd_size_nm 0.43 (:69), NF weight 0.60 (:389), cp_scale 0.25 (:79).

**Live status.** R1 does not run as a route. No RO, abs(zbar) or lambda gate is evaluated in either engine. The legacy engine computes the solution-diffusion permeability and the film term for every row with positive flux (simulate_removal.py:1157), regardless of membrane class, because membrane_type is not passed to physics (hybrid_rejection.py:158-194). server.py imports only the legacy wrapper. The V3 class IndependentGatedHybrid (gated_hybrid_simulator.py:701) has no caller in src/. The served route cannot run from this checkout (see 4.1).

**Open questions.**
- Lambda basis. G.2 line 684 defines lambda = r_s/r_p on a consistent basis after the N33 re-fit, which is absent. V3 uses cross_section/pore_effective (gated_hybrid_simulator.py:321). Legacy uses ellipsoid axes over r_p times pore_scale (simulate_removal.py:597). The legacy size ratio is about 1e9 too large (line 817).
- kappa_mem tight versus loose NF needs MWCO (G.2 line 690). V3 does not read MWCO. Legacy MWCO is disabled (simulate_removal.py:1011). The membrane_type priors have NF mwco_da 300 and RO mwco_da 100 (models/parameter_priors.json), but no tight or loose split.
- RO rows with 0.8 <= lambda <= 1.2 have no route in G.3. R1 needs lambda < 0.8 and R7 needs lambda > 1.2 after PSD (G.3 line 705).
- The mixing rule is unresolved: docs B.10.1 add passages; G.5 and G.6 mix them with softmax weights; the legacy engine uses a parallel permeability.
- N2 background-electrolyte osmotic pressure (audit line 628 and F.1; I above 5 mM) is absent. Legacy uses trace-solute osmotic pressure only (ED-3) and assumes 10 mM background when ionic strength is missing (simulate_removal.py:681).
- N1 has no registry: one R_m = 5e13 m^-1 for every membrane (simulate_removal.py:195, 275; ED-9).
- Solution-diffusion in the legacy engine runs for NF and RO alike, because membrane class is absent from physics (hybrid_rejection.py:158-194).
- The served point route passes no Abraham descriptors (server.py:102-129), so N23 cannot run on served rows until they are added.
- N25 needs the workbook D column, which the legacy engine disables (simulate_removal.py:1066-1067). N34 unit harmonisation (audit line 660) is not implemented.
- N4 needs a cell_type column that is not in the workbook (G.4 line 715). R1-G3 has no fallback in the docs.

### 4.3 R2 Steric NF (DSPM steric, Hagen-Poiseuille, PSD, film CP)

**Route condition.** kappa_mem = NF AND abs(zbar) < 0.1 AND logD < 2.5 (G.3 line 700). NF covers tight NF and loose NF; a missing MWCO does not block R2 (G.2 line 690). Thresholds: abs(zbar) 0.1 (G.2 line 686), logD 2.5 (G.2 line 688). Route equations per G.3 line 700: N1, N3 to N8, N14. N33 (r_p re-fit) and the N13 neutral closure are flagged prerequisites or additions. D_inf (N25, N34) is an input to Sc and P_s and is added as a flagged prerequisite.

**Entry gates.**
- GL-01 [HARD]. SMILES parses and any supplied MW agrees (V3 rule: abs(dMW) > 20 Da and relative > 10 percent, gated_hybrid_simulator.py:238-240). On failure, R0. Code: V3 raises on an unparseable SMILES (:174-176); legacy has no parse check (simulate_removal.py:420-421); a MW mismatch sets guard IDENTITY_SMILES_MW_MISMATCH and status invalid_input (gated_hybrid_simulator.py:240, 583-584), and the point is still returned (:619).
- GL-02 [none in code]. Each length in lambda, xi and the Born term is in one unit basis (m in legacy, nm in V3); mg/L to mol/m3 converted once (server.py:103); zeta (mV) and I (mM) converted once before Donnan use; projection units resolved before steric lambda. On failure, the lambda-gated steps are not evaluated (R0 until the basis is fixed, N33). Code: legacy steric lambda is unit-consistent (simulate_removal.py:598, 622); the LSER bridge divides r_p by 1e-9 again (:817, 826, 833). V3 does not convert zeta or I (gated_hybrid_simulator.py:345); projection units are unresolved (:312-314).
- GL-05 [SOFT in code; HARD in spec]. Worst-feature OOD at most 1 and interval width at most 40 percentage points (H.2 line 791; G.6 line 736). lambda on the N33 basis (G.2 line 684). Per-step windows: N5 lambda < 1 (F.2 line 596); N6 lambda < 0.95 (line 597); N7 0.6 < lambda < 1.3 (line 598). lambda > 1.2 belongs to R7 (G.3 line 705). Code: no abstain path. Legacy full reflection at lam_eff >= 1 (simulate_removal.py:477-478, 623, 1115, 1174-1175). Legacy situation gate is a mean over finite features and scales only the residual (hybrid_rejection.py:349-372, 397-403). V3 OOD is a mean over 38 features (gated_hybrid_simulator.py:626-638, 734). V3 steric exclusion fades for lambda above 2.5 (:324).
- GL-06 [SOFT in code]. Input tier T0 to T2 versus T3 (identity only). No tier is computed in src/ or scripts/. Nearest code: V3 input_completeness_gate (gated_hybrid_simulator.py:686-698). Legacy served path passes no ionic strength, membrane thickness, time or rms (server.py:102-129), so these take silent defaults (simulate_removal.py:190, 195, 681). Infer path: ionic_strength_mM is derived from C_feed, the trace concentration (parameter_resolution.py:199-207, confidence 0.55), and becomes C_background in the Donnan term (simulate_removal.py:678-683, 1113).
- GL-03 [ROUTE]. Membrane class NF: type text contains NF and not RO, BW or SW (gated_hybrid_simulator.py:199-205). Other classes: RO goes to R1 (G.3 line 699); dense polymer goes to R1 or R4; unknown goes to R0. Code: V3 tests RO substrings first and never reads MWCO. Legacy physics has no class switch (hybrid_rejection.py:158-194; the class is an ML feature only, :85-93, 246). MWCO is disabled (simulate_removal.py:1010-1011; estimate_from_mwco at :1629 is never called). parameter_resolution.py:57 gives an MWCO prior of 200 Da, which would read as tight NF if used.
- GL-04 [ROUTE]. zbar = sum_j z_j alpha_j from pKa1 (and pKa2 when present, N18). abs(zbar) at or above 0.1 means R2 is not selected (R3 is considered when xi > 0.1). No charge and no pKa: route undefined, R0. Code: the served route passes the workbook charge with solute_charge_is_effective = True (server.py:111-115, 128), so no Henderson-Hasselbalch step runs (simulate_removal.py:1024-1025). pKa is passed (server.py:121-125) and acts only when the charge is missing (simulate_removal.py:1022-1023, 440-449). V3 speciation is off by default (gated_hybrid_simulator.py:256-258). pKa2 is ML-only (heatdraft_pipeline.py:601-611; server.py:191-196).
- GL-07 [ROUTE]. Route condition: kappa_mem NF AND abs(zbar) < 0.1 AND logD < 2.5 (G.3 line 700). logD at operating pH; else interpolated between pH 5.5 and 7.4 (G.2 line 688); else Crippen logP. On failure, R2 is not selected; its softmax weight is pruned below 0.02 (G.6 line 743). Code: no router in either engine. Legacy interpolate_log_d returns None when both inputs are None (simulate_removal.py:1671-1672), so effective_logp = Crippen logP (:964-969). The served route passes no log_d or log_d_55 or log_d_74 (server.py:102-129).

**Steps.**
1. GL-06 [SOFT] then D_inf prerequisite (N25 and N34, flagged). D_inf = kT/(6 pi mu r_hyd) (Stokes-Einstein with hydration radius); workbook diffusivity not used. Status PARTIAL. Code: simulate_removal.py:1057-1063 (r_hyd at :1057-1058; D_i at :1061; D_i_pore at :1063); workbook D disabled (:1064-1067). hydration_k 0.06 (:21). Hayduk-Laudie (N25) is only in the starter code (docs/next_phase_code/transport_equations.py:32-34) and is not wired. The N25 guard D > 1e-7 cm2/s (Gap Audit F.5 line 631) is absent.
2. R2-G3 [SOFT: shrink to class value below 8 rows] then N33 (per-membrane pore fit). r_p,m = argmin over neutral training rows of sum_i (R_i - R_DSPM(r_s,i, r_p, J_w))^2, training folds only. Status MISSING. Code: none; global scalars only (simulate_removal.py:18, pore_scale 1.00; gated_hybrid_simulator.py:63, pore_scale 1.20). Depends on J_w (step 9), so it is an outer iteration, not a single pass. parameter_resolution.py:60 governs pore_distribution_sigma only.
3. GL-06 [SOFT] then N14 (Hagen-Poiseuille effective thickness). Dx/eps = r_p^2/(8 mu L_p). Status MISSING. Code: constant delta_m (simulate_removal.py:190, default 100 nm; :261, :1013-1016), used at :1159 (P_s,pore) and :1167 (P_SD). Gate per Gap Audit F.3 line 610 is "always when A is known" (registry L_p, G.7 step 2 at line 758); GL-06 is the input-provenance proxy here. The same gap applies to R3 and R5.
4. R2-G1 [HARD] then N8 (ellipsoid axes, shape input). p = 1 + aspect_gain min(max(shape,0), 0.95), shape = max(asphericity, 0.6 ecc); b = r_s/p^(1/3); a = p b (a b^2 = r_s^3). R2-G1 = asphericity above 1.5 (Gap Audit F.2 line 599). Status PARTIAL. Code: simulate_removal.py:458-472; :70-71 (0.6, 0.95); :33 (aspect_gain 4.00); called at :1074 with no gate, so the ellipsoid runs on every row. Projections are disabled (:1075-1080). V3 analogue: gated_hybrid_simulator.py:312-318 (projection/2, or radius/min(1 + 0.06 n_rot, 1.35)).
5. GL-05 [SOFT] then N5 (steric partition). Phi_s(theta) = (1 - lambda(theta))^steric_exp for lambda(theta) < 1, else 0; lambda(theta) = sqrt((b cos theta)^2 + (a sin theta)^2)/r_p; Phi_steric = sum(Phi_s w)/sum(w), w = sin(theta) exp(-alpha sin^2 theta); Ferry form at steric_exp = 2. Status PARTIAL. Code: simulate_removal.py:598-633 (r_p_eff :598; steric_exp :599; phi :623; weight :624; average :631); defaults :18-19; call :1108-1109. Exact at steric_exp 2.00 and pore_scale 1.00 (both FIT). lambda uses the compacted and swollen r_p (:990, :1040), not the N33 basis. alpha is numerically inert (ED-7): Pe_rot about 2.4e-7 for b = 0.3 nm, so alpha is about 4e-7. The hard cut at lambda >= 1 is at :623. V3 uses a smoothed entry (gated_hybrid_simulator.py:328-329) with steric gate weight (:325-326). No route-level window in code.
6. GL-05 [SOFT] then N6 (Dechadilok-Deen H, K_c, reflection). H = Phi K_d; K_c = (1 + 3.867 lambda - 1.907 lambda^2 - 0.834 lambda^3)/(1 + 1.867 lambda - 0.741 lambda^2); sigma = 1 - Phi_s K_c. Status PARTIAL. Code substitutes Renkin K_d = 1 - 2.104 lambda + 2.09 lambda^3 - 0.95 lambda^5 (simulate_removal.py:480) and K_c = (2 - (1 - lambda)^2)(1 + 0.054 lambda - 0.988 lambda^2 + 0.441 lambda^3) (:483), zero for lambda >= 1 (:477-478). A different correlation in the same slot. No lambda < 0.95 cut-off. Called at :1110, sigma at :1115. Starter Dechadilok-Deen code (docs/next_phase_code/transport_equations.py:49-65) is not imported by src/.
7. R2-G4 [HARD] then N7 (PSD-weighted reflection). Three-point Gauss-Hermite over ln r with nodes -1.2247, 0, 1.2247 and weights 0.2954, 1.1816, 0.2954; sigma_psd = sum(w_i sigma_i)/sum(w_i); density J_v proportional to r^2 as written (F.2 line 598). R2-G4 = 0.6 < lambda < 1.3 (F.2 line 598). Status PARTIAL. Code: simulate_removal.py:1117-1128 (gate pore_distribution_sigma > 1e-9 at :1117, no lambda window; non-steric barriers kept at :1121-1128); :1686-1717 (nodes :1699-1700; sigma_i :1711-1713; weight r^4 at :1714). Code weights r^4 where N7 says r^2 (open). pore_distribution_sigma defaults to 0.0 (parameter_resolution.py:60) and the served route does not pass it, so PSD is present but off on served predictions. V3 has no PSD (MISSING).
8. R2-G2 [ROUTE] then N4 (Sherwood, spacer and laminar). Laminar Sh = 1.85((d_h/L) Re Sc)^(1/3) (Leveque); turbulent in code Sh = 0.023 Re^0.8 Sc^0.33; spacer form Sh = 0.065 Re^0.875 Sc^0.25 not implemented; k = Sh D/d_h. R2-G2 = cell type known (G.4 lines 707 to 715; cell_type column needed, not present). Status PARTIAL. Code selects laminar or turbulent by Re against 2100 (simulate_removal.py:750), not by cell type (coefficients :84-89; k at :765; geometry :741-767). Unknown cell type: Leveque with a confidence penalty is a route choice not in G.3. V3: MISSING (cp_penalty at gated_hybrid_simulator.py:376-378 is not a mass-transfer coefficient).
9. GL-06 [SOFT] then N1 (water flux). J_w = A (dP - sigma_salt dPi) (F.1 line 587). Status PARTIAL. Code: J_w = (P - sigma(pi_m - pi_b))/(mu R_m_swollen) with the solute reflection sigma (:1151) and trace-solute osmotic pressure. Must follow steps 5 to 7 and the sigma terms (sigma is computed at :1114-1116 before the flux loop). One R_m = 5e13 (:195) for every membrane, but R_m_swollen = R_m times swelling with swelling in [0.5, 1] from logP (:728, :1090), so A varies by solute by up to 2x. V3: MISSING (P/(P+3) at gated_hybrid_simulator.py:375 is the replaced heuristic).
10. GL-04 [ROUTE] then N13 (neutral limit, flagged addition). R_int = sigma(1 - F)/(1 - sigma F), F = exp(-(1 - sigma) J_w/P_s), P_s = Phi K_d D_inf/(Dx/eps); equals the N13 closed form R = 1 - K_c Phi/(1 - (1 - K_c Phi) exp(-Pe')) with K_c Phi = 1 - sigma and Pe' = (1 - sigma) J_w/P_s (F.3 line 609). Gate: abs(zbar) < 0.1 after speciation, so electromigration is negligible. Status PARTIAL. Code: simulate_removal.py:1159 (P_s,pore), :1167 (P_SD), :1171 (P_s,dynamic), :1174-1175 (sigma >= 0.9999 gives R = 1), :1177 (exponent uses sigma), :1180-1182 (R_pore). The code exponent uses sigma, not (1 - sigma) (ED-1, audit line 228): tight membranes are over-rejected. The code adds P_SD to P_s (:1171), which the closed form does not. Algebra checked.
11. GL-02 [none] then N3 (film CP on observed rejection). R_obs = R_int exp(-J_w/k)/(1 - R_int(1 - exp(-J_w/k))) = R_int/(R_int + (1 - R_int) exp(+J_w/k)); k from step 8. N3 is always on for R2 to R5 (F.1 line 589). Status PARTIAL. Code: simulate_removal.py:1134-1147 (CP factor; trace Freundlich branch at C_z < 0.001 with n_F 1.5 and K_F 0.5 at :1139, :1141-1142); :1148-1151 (CP used only in pi); :1183 (R_obs = R_pore, no CP). The observed-rejection correction is absent (ED-2, audit line 229). Freundlich constants are hard-coded and unsourced (Gap Audit line 254 lists the Freundlich hack as ad hoc). Use exp(+J_w/k): ED-14 (line 241) records the handbook sign as wrong. V3: MISSING (cp_penalty is concentration-driven).

**contributes_to.** Pore channel. P_R2 = 1 - R_obs (step 11). Inside the pore channel only the steric partition belongs to R2 (route definition, G.3 line 700): Phi_tot = Phi_steric. The live legacy graph multiplies Phi_steric, Phi_die, Phi_D and Phi_dehyd (simulate_removal.py:1114) and adds P_SD to P_s (:1171), so the R2 passage differs whenever those factors are not 1. No solution-diffusion, hydrophobic or defect channel belongs to R2 (G.3 lines 699 to 705). Across routes, passages are mixed with G.5 softmax weights as P = sum(w_k P_k)/sum(w_k) (G.6 line 749), not as rejections.

**combination.** Single pore-channel passage. Route-level mixing per 3a step 5.

**Free parameters.** sigma* per membrane (N7; registry); Dx/eps or L_p per membrane (N14); A per membrane (N1); r_p per membrane (N33). Ferry and Dechadilok-Deen carry no fitted constants. Legacy parameters touching R2: steric_exp (default 2.00; simulate_removal.py:19; FIT), pore_scale (1.00; :18; FIT), tortuosity (2.50; :26; live in the legacy SKK denominator at :1159, not in N13), align_gain (1.60; :20) and creep_k (0.20; :34), both numerically inert (ED-7). Unsourced Freundlich n_F 1.5 and K_F 0.5 (:1141-1142).

**Live status.** No route selector exists in either engine. gated_hybrid_simulator.py is imported only from scripts/, not from src/server.py or src/hybrid_rejection.py. The served predictor is HybridRejectionPredictor (server.py:16-17), which calls the legacy simulate_mode_RO (hybrid_rejection.py:158). That function applies steric, Born, Donnan and dehydration factors to every row, so R2 does not run as its own chain anywhere. The served route cannot run from this checkout (no heatdraft_reference_database CSV; see 4.1), so this describes code paths, not a measured run. Status is PARTIAL at step level and no step is LIVE at route level.

**Open questions.**
- G.3 R2 has no closure from sigma and K_d to R_int. Step 10 uses the N13 neutral limit as a flagged addition. Confirm or replace.
- N7 density: F.2 line 598 says J_v proportional to r^2; the code weights r^4 (simulate_removal.py:1714). Decide which applies.
- Plasticisation (simulate_removal.py:1032-1040; abs(z) < 0.1, MW below 250, logD above 1) enlarges r_p for neutral small solutes on every row. It uses the same charge test as R2 but is outside the G.3 R2 list. Include or exclude?
- Overlaps: R2 with R4 (abs(zbar) < 0.3, logD > 2), R2 with R7 (lambda > 1.2; R2 has no lambda term) and R2 with R5 (zwitterion near pI). G.5 and G.6 weights mix them; no priority rule is given.
- Served inputs: membrane thickness, MWCO, projections, ionic strength, time, rms and logD(pH) are not passed (server.py:102-129), so R2's delta_m, PSD and logD tests run on defaults or Crippen logP. In infer mode, ionic strength is derived from trace C_feed (parameter_resolution.py:199-207), and the Donnan term then applies to any solute with abs(z) > 1e-6 (simulate_removal.py:673-685).
- Spec tension: Equation_Error_Flow section 8.12 (line 773) evaluates steric for every row, while G.3 gates R2 by route. Decide whether steric stays ungated (spec) or is route-gated (G.3).

### 4.4 R3 Charged NF (DSPM-DE: steric, Donnan, Born, electromigration)

**Route condition.** abs(zbar) >= 0.1 AND xi > 0.1, with xi = kappa^-1/r_p and kappa^-1 = 0.304/sqrt(I[M]) nm = 9.62/sqrt(I[mM]) nm (N17). Thresholds: abs(zbar) 0.1 (G.2 line 686); xi 0.1 (G.2 line 685). G.3 row R3 (line 701) has no kappa_mem term. Route equations per G.3 line 701: N5, N6, N9 to N17. N1, N3 (not added; see open questions), N8 and N33 and D_inf are flagged prerequisites.

**Entry gates.**
- GL-01 [HARD]. As R2. On failure, R0 with membrane-class prior interval (G.6 lines 736 to 737; H.2 line 791). Code as R2 (gated_hybrid_simulator.py:174-176, 238-240, 583-584, 743-748; simulate_removal.py:420-421; server.py:98).
- GL-02 [HARD in spec; none in code]. zeta (mV) and I (mM) converted once before the Donnan ratio; X_d in mol/m3; r_p and kappa^-1 in one length unit for xi. On failure, xi, Donnan and Born are not evaluated; R0 until units are fixed. Code: legacy xi is unit-consistent (simulate_removal.py:973-980); legacy Donnan ratio is dimensionless with X_d in mol/m3 over C_bg in mM (:683; 1 mM = 1 mol/m3). V3 forms 0.37 abs(zeta)/(2 I) with zeta in mV and I in mM and no conversion (gated_hybrid_simulator.py:345). The audit treats the 0.37 as a free factor (Gap Audit F.3 line 605).
- GL-05 [SOFT in code]. Worst-feature OOD at most 1 and width at most 40 points (H.2 line 791). Per-step windows as R2. If xi <= 0.1 with abs(zbar) >= 0.1 and no other route holds, no G.3 route covers the row (R0 by default; not in spec). Code: no abstain path (V3 OOD mean at gated_hybrid_simulator.py:626-638, 734; legacy situation gate mean at hybrid_rejection.py:349-403).
- GL-06 [SOFT in code]. Tier T0 to T2 versus T3. I provenance: measured, else the 10 mM prior, which makes xi provisional. Code: V3 flags low-confidence I (gated_hybrid_simulator.py:249-252) and has input_completeness_gate (:686-698). Legacy served path uses 10 mM silently (simulate_removal.py:681; parameter_resolution.py:53). Infer path derives ionic strength from trace C_feed (parameter_resolution.py:199-207, confidence 0.55), which becomes C_background (simulate_removal.py:678-683, 1113). Legacy Debye flag uses trace C_feed (:978; ED-6, audit line 233).
- GL-03 [ROUTE]. Membrane charge data present: zeta (server.py:106-110) or delta_m (N9); membrane class recorded. G.3 row R3 (line 701) applies without a kappa_mem test. Without zeta and delta_m, N9 and N10 are unavailable and R3 is not selected. Code: V3 class by substring (gated_hybrid_simulator.py:199-205); legacy has no class switch (hybrid_rejection.py:158-194); the served route passes zeta (server.py:106-110) but not delta_m (server.py:102-129).
- GL-04 [ROUTE]. abs(zbar) >= 0.1 from N18 (single or multiprotic pKa); sign of zbar known (decides co-ion or counter-ion branch, N12). z_rms not needed. Sign uncertain (abs(z) < 0.05, or no charge and no pKa): Donnan gate off, R3 not selected. Code: served route passes the workbook charge with effective = True (server.py:111-115, 128; simulate_removal.py:1024-1025); pKa has effect only when the workbook charge is missing (:1022-1023); V3 speciation off by default (gated_hybrid_simulator.py:256-258).
- GL-07 [ROUTE]. R3 condition: abs(zbar) >= 0.1 AND xi > 0.1 (G.3 line 701; G.2 lines 685 to 686). On failure, the row goes to other routes whose conditions hold through the G.5 softmax: R2 for NF with abs(zbar) < 0.1; R4 for abs(zbar) < 0.3 with logD > 2 and tau < 5; R5 when f_zw > 0.5; R7 when lambda > 1.2; R0 if none holds. Code: no router. Closest analogues: legacy flag_donnan_active (simulate_removal.py:978-980) tests Debye length > 0.1 r_p with trace C_feed and is effectively always on (ED-6); V3 overlap sigmoid is centred at xi = 0.10 with the 10 mM prior (gated_hybrid_simulator.py:340-341).

**Steps.**
1. GL-06 [SOFT] then N17 (Debye length and xi). kappa^-1 = 0.304/sqrt(I[M]) nm = 9.62/sqrt(I[mM]) nm; xi = kappa^-1/r_p. Status PARTIAL. Code: simulate_removal.py:973-980 (trace C_feed as I at :978; flag at :980); gated_hybrid_simulator.py:340-341 (9.62 at :340; overlap sigmoid at 0.10 at :341). Legacy uses bulk dielectric 80 (simulate_removal.py:60, :368), giving 9.71 nm/sqrt(mM) at 25 C against 9.62 in V3 and 9.61 from 0.304 (about 1 percent, immaterial). V3 uses the 10 mM prior (gated_hybrid_simulator.py:249-252), so V3 xi is provisional. Served route passes no I (server.py:102-129).
2. GL-06 [SOFT] then N18 (charge speciation). Single site: alpha_acid = 1/(1 + 10^(pKa - pH)), alpha_base = 1/(1 + 10^(pH - pKa)); zbar = z_nom alpha. Full N18: zbar = sum_j z_j alpha_j; z_rms^2 = sum_j z_j^2 alpha_j (F.4 line 619). Status PARTIAL. Code: simulate_removal.py:689-710 (Henderson-Hasselbalch); :1022-1027 (applied only when the workbook charge is missing or not effective). Single site only; no pKa2; no z_rms. Served route bypasses speciation when a workbook charge exists (server.py:128; simulate_removal.py:1024-1025). V3 has the single-site form (gated_hybrid_simulator.py:208-216), off by default (:258).
3. GL-06 [SOFT] then D_inf prerequisite (N25 and N34, flagged). D_inf = kT/(6 pi mu r_hyd). Status PARTIAL. Code: simulate_removal.py:1057-1063; workbook D disabled (:1064-1067). Needed by N13 (Pe' and P_s). Same as R2 step 1.
4. R3-G4 [SOFT: shrink below 8 rows] then N33 (per-membrane pore fit). Same definition as R2 step 2. Status MISSING. Code: simulate_removal.py:18; gated_hybrid_simulator.py:63 (pore_scale 1.20). Depends on J_w (step 15), so it is an outer iteration.
5. GL-05 [SOFT] then N8 (ellipsoid, flagged prerequisite). Same as R2 step 4. Status PARTIAL. Code: simulate_removal.py:458-472; :70-71; :33; called at :1074 with no gate. N8's asphericity condition (F.2 line 599) is not applied. V3 analogue: gated_hybrid_simulator.py:312-318.
6. GL-05 [SOFT] then N5 (steric partition). Same as R2 step 5. Status PARTIAL. Code: simulate_removal.py:598-633 (phi :623; call :1108-1109). Legacy cut at lambda >= 1 (:477-478, :623). V3 steric gate applicability times confidence times domain (gated_hybrid_simulator.py:325-330), smoothed entry (:328-329); fades for lambda above 2.5 (:324). N33 basis not applied; alpha numerically inert (ED-7).
7. GL-05 [SOFT] then N6 (Dechadilok-Deen K_d, K_c, sigma). Same as R2 step 6. Status PARTIAL. Code: simulate_removal.py:474-484 (called at :1110). Renkin K_d and a Bungay-Brenner-type K_c are used, with no 0.95 cut-off. V3: MISSING (no K_c or K_d).
8. R3-G1 [ROUTE] then N11 (pH-dependent amphoteric X_d). X_d(pH) = X_COOH/(1 + 10^(pK_COOH - pH)) - X_NH2/(1 + 10^(pH - pK_NH2)); X_d = 0 at the IEP (F.3 line 607). R3-G1 = abs(pH - IEP) < 1.5 (F.3 line 607; G.2 line 687). If true, N11 overrides N9 and N10, so it must be evaluated before steps 9 and 10. Status MISSING. Code: no IEP or site parameters (parameter_resolution.py:46-64); single pH-independent X_d at simulate_removal.py:946-956.
9. GL-04 [ROUTE] then N9 (membrane charge density). X_d = delta_m (mol/m3, signed) when abs(z) > 0.05 and delta_m is present (F.3 line 605). Status PARTIAL. Code: simulate_removal.py:955-956 (override); :957-958 (donnan_screening scales X_d); :946-952 (zeta path); scripts/train_hybrid_residual.py:183 (training passes membrane_charge_density_molm3). The served route does not pass it (server.py:102-129), so N9 is not reached in served predictions. The code gate is abs(z) < 1e-6 (simulate_removal.py:674), not abs(z) > 0.05. V3: MISSING (delta_m unused).
10. R3-G5 [ROUTE] then N10 (Grahame fallback). sigma_s = sqrt(8 eps eps0 R T I) sinh(F zeta/(2 R T)); X_d = 2 sigma_s/(F r_p) (F.3 line 606). Applies when delta_m is missing. Status MISSING. Code: none; replaced heuristic X_d = +/- 0.37 abs(zeta) mol/m3 (simulate_removal.py:951-952; zeta_charge_scale 0.37 at :39; V3 at gated_hybrid_simulator.py:345). Starter Grahame code at docs/next_phase_code/transport_equations.py:79-90 is not wired. Needs I and zeta with explicit conversion (mV to V; mM to mol/m3). Applies when membrane_zeta_mv is supplied (server.py:106-110).
11. R3-G2 [HARD] then N12 (Donnan partition). Co-ion (z X_d > 0): Phi_D = ((sqrt(X_d^2 + 4 c^2) - abs(X_d))/(2c))^abs(z), equal to (sqrt(rho^2 + 1) - rho)^abs(z) with rho = abs(X_d)/(2c). Counter-ion (z X_d < 0): Phi_D^-1 (F.3 line 608). Status PARTIAL. Code: simulate_removal.py:661-687 (rho at :683; co-ion return :685-686; counter-ion returns 1 at :687); call at :1113; default c = 10 mM at :681. The co-ion branch matches N12 at donnan_scale = 1.00 (:25); donnan_scale is an extra multiplier on rho that N12 lacks. Counter-ion enrichment is not modelled. V3: co-ion form at gated_hybrid_simulator.py:345-349 with rho from 0.37 abs(zeta) (:345) and donnan_scale 0.75 (:76).
12. GL-04 [ROUTE] then N15 (Born). DW_B = z^2 e^2/(8 pi eps0 r_s)(1/eps_p - 1/eps_b); Phi_die = exp(-DW_B/kT); Bowen eps_p = 80 - 2(80 - eps*)(d/r_p) + (80 - eps*)(d/r_p)^2 (F.3 line 611). Gate abs(z) >= 0.3. Status PARTIAL. Code: simulate_removal.py:635-659 (Born at :651-652; identical branches at :650-657); z_eff with dipole proxy at :648-649; eps_p heuristic at :506-524 (e_polym 4.0 at :511); call at :1084 with no gate. The gate abs(z) >= 0.3 is absent. eps_pore (:22) does not reach this path (ED-4). V3: heuristic exp(-s(z^2 + 0.35 TPSA/MW)/r) at gated_hybrid_simulator.py:356-358, gate at :352-355.
13. R3-G3 [HARD] then N16 (image force). DW_im = z^2 e^2/(8 pi eps0 eps_b r_p) alpha ln(1 - exp(-kappa r_p)) (F.3 line 612; alpha undefined in the audit). R3-G3 = background I measured and below 10 mM. On the 10 mM prior the test is not met, so N16 stays off unless I is measured. Status MISSING. Code: none (the only "image" text is a comment at simulate_removal.py:644).
14. GL-06 [SOFT] then N14 (Hagen-Poiseuille). Same as R2 step 3. Status MISSING. Needed by N13 (Pe').
15. GL-06 [SOFT] then N1 (water flux, flagged addition). Needed for J_v in N13 (F.3 line 609); G.3 R3 does not list N1. Must follow the Phi and sigma terms (steps 5 to 13). Same deviations as R2 step 9. Status PARTIAL. Code: simulate_removal.py:1131, 1151-1152; R_m_swollen at :1089-1090.
16. GL-04 [ROUTE] then N13 (DSPM-DE, extended Nernst-Planck). j = -K_d D_inf dc/dx - z c K_d D_inf F/(RT) dpsi/dx + K_c c J_v; closed form R = 1 - K_c Phi/(1 - (1 - K_c Phi) exp(-Pe')), Pe' = K_c J_v Dx/(K_d D_inf eps) (F.3 line 609). Gate: abs(zbar) >= 0.1 turns electromigration on. Status PARTIAL. Code: neutral closed form only (simulate_removal.py:1159, 1171-1183; exponent at :1177; sigma short-circuit at :1174-1175). Electromigration is absent in both engines, so the charged part is MISSING. Live Phi_total at :1114 includes dehydration, which R3 excludes by definition. V3: MISSING (passage products only, gated_hybrid_simulator.py:371-374).

**contributes_to.** Pore channel. Inside the pore channel the partitions multiply: Phi_tot = Phi_steric times Phi_D times Phi_die times Phi_image (N5 and N6, N12, N15, N16). Then sigma = 1 - K_c Phi_tot (the DSPM-DE closure, N13) gives R, and P_R3 = 1 - R. Legacy clips sigma to [0,1] (simulate_removal.py:1116). Counter-ion enrichment could push Phi_D above 1, so a bound on Phi_tot is needed (spec question; not live). Live dehydration (:1114) is not part of the R3 product. Across routes, P is the G.5 and G.6 softmax-weighted passage average (G.6 line 749), not a rejection average.

**combination.** Single pore-channel passage with partitions multiplied inside the pore path. Route-level mixing per 3a step 5.

**Free parameters.** eps* (pore dielectric, N15; no live parameter on the R3 path); pK_COOH (G.3 line 701); X_COOH, X_NH2, pK_NH2 and IEP (N11; registry, absent); sigma* and r_p (N7, N33); delta_m or L_p (N14); alpha (N16, undefined). Legacy parameters in scope: donnan_scale (default 1.00; simulate_removal.py:25; FIT), dipole_amp 0.90 and dipole_slope 1.50 (:23-24), zeta_charge_scale 0.37 (:39; FIT; reference range 0.05 to 2.00 in the equation sheet line 186). eps_pore (:22) is dead on the RO path (ED-4).

**Live status.** No zwitterion or charge route exists in either engine, so R3 does not run as a chain anywhere. The closest live behaviour is the single legacy graph (simulate_removal.py), where Donnan (:1113), Born (:1084) and dehydration (:1087) run for every row. The Donnan trigger tests xi with trace C_feed and is effectively always on (ED-6). The served route passes no ionic strength (server.py:102-129), so the Donnan ratio uses the 10 mM default (:681) in legacy mode, and the trace-C_feed value in infer mode (parameter_resolution.py:199-207).

**Open questions.**
- Infer mode: ionic strength derived from trace C_feed becomes C_background (simulate_removal.py:683). Example: zeta -10 mV gives X_d = 0.37 times 10 = 3.7 mol/m3; with C_feed = 5e-3 mol/m3, rho = 3.7/(2 times 0.005) is about 370, and Phi_D is about 1.4e-3 for abs(z) = 1 (co-ion exclusion near total). Fix before R3 runs in infer mode.
- G.3 R3 has no kappa_mem term, so RO membranes with charged solutes route to R3 as written. Add an NF restriction, or accept the RO case?
- G.3 R3 omits N1, N3 and N4. N1 is added as a flagged step because N13 needs J_v. Should CP (N3, N4) apply to R3 as it does to R2?
- Counter-ion enrichment (N12) can make Phi_D greater than 1 in the spec. Code returns 1 at simulate_removal.py:687, so this is a spec issue. Define a bound before the closure.
- N9 versus N11 precedence: N9 applies when abs(z) > 0.05 (F.3 line 605); N11 applies when abs(pH - IEP) < 1.5 (line 607). Define that N11 overrides N9 inside that window. The IEP registry does not exist (parameter_resolution.py:46-64).
- xi <= 0.1 with abs(zbar) >= 0.1: no G.3 route covers a charged solute in a screened pore. The R0 default in this chain is not in the spec; decide.
- Route overlaps: R3 with R5, R4 and R7 (section 3d). G.5 and G.6 weights mix them; G.3 gives no priority rule.
- N16 coefficient alpha is not defined in F.3 (line 612).
- Served route cannot pass ionic strength (server.py:102-129), so served R3 runs with I = 10 mM in legacy mode. Flag this, or add I to the served inputs.
- Units: zeta (mV) and I (mM) in V3 rho (gated_hybrid_simulator.py:345) are not converted. The audit treats the 0.37 as a free factor (F.3 line 605).
- Donnan scale: the code default is 1.00 (simulate_removal.py:25), but the equation sheet lists a fitted 2.801 (docs/HeatDraft_Equation_Value_and_Range_Reference.md:174). Gap Audit B.10 item 7 (line 305) and ED-5 (line 232) say the calibration auto-load is broken. Which value is live is not established here.
- Which pore dielectric eps* does the route use? Legacy eps_pore (:22) does not reach the RO path (ED-4, audit B.6 line 231).

### 4.5 R4 Hydrophobic sorption (time-dependent)

**Route condition.** abs(zbar) < 0.3 AND logD > 2.0 AND tau < 5, where tau = t_meas/t_bt and t_bt comes from N27 (G.3 line 702; tau defined at G.2 line 689). Base chain R1 (RO) or R2 (NF). G.2 gives logD thresholds 1.0 and 2.5 (line 688) and abs(zbar) thresholds 0.1 and 0.5 (line 686). The values 0.3 and 2.0 appear only in G.3 line 702. Chain: N26 to N28 on top of the base.

**Entry gates.**
- GL-01 [HARD]. As R1. On failure, R0 (G.6 line 737). Code: gated_hybrid_simulator.py:174-176, 237-240; simulate_removal.py:420-421.
- GL-02 [none in code]. Concentration in mol/m3 with a verified MW (Equation_Error_Flow line 517); D in m2/s (line 516). The error-flow spec has no time-unit rule. Code has no unit gate. The server writes the request time into the row (server.py:89-90), but the physics call never receives it (server.py:102-129).
- GL-06 [SOFT in code]. Tier not T3, AND measurement time present (error-flow 8.7, Equation_Error_Flow line 724: require time or return an interval spanning early adsorption and steady breakthrough). On failure the spec requires an interval. Code returns the steady value: V3 skips the discount (gated_hybrid_simulator.py:525-526); legacy returns R_steady (simulate_removal.py:562-563). The served point route never passes time (server.py:102-129; hybrid_rejection.py:188 passes None). On the infer branch, time comes from the reference lanes, not the 60-minute theory prior: parameter_resolution.py:222-224 checks the reference lanes before the theory prior (:245-249). The membrane_type lane gives NF 10.0 min and RO 51.71 min (models/parameter_priors.json), used as a class median value. Error-flow 7.6 (line 605) requires separating row-measured from filled values.
- GL-03 [ROUTE]. kappa_mem = RO (base R1) or NF (base R2) (G.2 line 690). On failure no base, so R4 is not entered (G.3 line 702). Code: gated_hybrid_simulator.py:198-205 (substring test); hybrid_rejection.py:158-194 (no regime in legacy physics).
- GL-04 [ROUTE]. abs(zbar) < 0.3 (G.3 line 702). G.2 gives 0.1 and 0.5, so 0.3 is a new threshold. Rows with 0.1 <= abs(zbar) < 0.3 have no base: R1 and R2 both require abs(zbar) < 0.1 (G.3 lines 699 to 700). Code: charge taken as given (gated_hybrid_simulator.py:256-259; simulate_removal.py:1022-1027); no 0.3 test.
- GL-05 [SOFT in code]. Worst-feature OOD at most OOD_MAX (H.2 line 787; G.6 line 736). On failure, R0. Code: mean exceedance over 38 features (gated_hybrid_simulator.py:726-734).
- R4-G1 [HARD]. logD > 2.0 (G.3 line 702). Code tests effective logP against 1.0 at simulate_removal.py:566-567. effective_logp equals logD only when log_d is supplied; otherwise it is interpolated logD, else Crippen logP (simulate_removal.py:964-969). V3 sorption applicability is sigmoid((logD-1)/0.4) times contact affinity (gated_hybrid_simulator.py:521-523). On failure, R4 is not entered; the base chain runs alone with no transient. Code applies the transient at any positive time with effective logP at or above 1.0 (simulate_removal.py:562-571), so the 2.0 cut is not implemented.
- R4-G2 [HARD]. t_bt computable from N27 inputs (A_m, feed volume, m_mem, q_max). Absent. On failure, R4 is not entered and tau cannot be evaluated. Code: global 90 min (gated_hybrid_simulator.py:85) or 60 min base tau (simulate_removal.py:570), neither computed from N27.
- R4-G3 [HARD]. tau < 5, with tau = t_meas/t_bt (G.3 line 702; G.2 line 689 gives 1 and 5). On failure, not R4. If tau is at or above 5, breakthrough is complete and the base steady passage is used (natural reading; the docs do not state it). Not tested anywhere in code (simulate_removal.py:562-576 has no tau test).
- GL-07 [ROUTE]. R4-G1, R4-G3, GL-04 and GL-03 all hold (G.3 line 702). On failure, the base chain alone. Code: no router (gated_hybrid_simulator.py:218-623; simulate_removal.py:841-1308).

**Steps.**
1. R4-G2 [HARD] then N27 (breakthrough time). t_bt ~ q_max m_mem/(J_w A_m c_f) (audit line 638). Status MISSING. Code: none. Global constant in V3: breakthrough_minutes = 90 (gated_hybrid_simulator.py:85, 528-529). Legacy: tau_base 60 min via dict default (simulate_removal.py:570) is an exponential time constant, not t_bt. A_m and feed volume are absent (audit line 637); m_mem and q_max are named in N27 (line 638). grep finds no A_m, m_mem, t_bt or N27 q_max in src/ or scripts/ (langmuir_qmax is a different quantity). Without t_bt, tau < 5 cannot be evaluated.
2. R4-G1 and R4-G3 [HARD] then N26 (membrane mass balance). V dc_f/dt = -J_w A_m c_p - m_mem dq/dt, with q = q_max K_L c_m/(1 + K_L c_m) and log K_mw = a log D + b (audit line 637). Status PARTIAL. Code: simulate_removal.py:557-576 (transient at :570-574; call at :1245); :725-739 (Langmuir q = q_max K C/(1 + K C), with q_max and K from logP, used only for creep at :1091-1092). Present: the Langmuir form. Absent: mass balance, A_m, m_mem, and K from log K_mw = a logD + b. The exponential transient at :570-574 is the form N26 replaces (audit line 637, Replaces column), so it does not count toward N26. Gate in code is effective logP >= 1 (lines 566-567); tau < 5 is absent.
3. GL-06 [SOFT] then N28 (apparent rejection). R_app(t) = 1 - c_p(t)/c_f(t), with a measurement_regime flag in {pre-saturation, steady} (audit line 639; Replaces column: none). Status PARTIAL. Code: simulate_removal.py:574 (R_obs_transient expression); :562-563 (time gate). Expression matches N28. No measurement_regime flag. The served route never reaches this (time not passed). On the infer branch the value is the membrane-class median time, with no flag. V3 with time missing: sorption weight 0.20 (gated_hybrid_simulator.py:523), but the discount is skipped (:525-526), so the output is steady.

**contributes_to.** Time-present path only. V3 multiplies the summed passage by (1 - early_adsorption) (gated_hybrid_simulator.py:530-531). Legacy relaxes base rejection to R_obs(t) (simulate_removal.py:574). Time-missing path: the code returns the steady base with warning MISSING_MEASUREMENT_TIME (gated_hybrid_simulator.py:525-526); the spec (8.7) requires an interval, which the code does not produce. R4 adds no separate passage of its own. The hydrophobic bypass (legacy :1192-1202; V3 gated_hybrid_simulator.py:401-416) is a different channel and is off by default in legacy (simulate_removal.py:43, hydro_gain 0.0).

**combination.** V3: multiply the summed base passage by (1 - early). Legacy: relax base rejection. N26 is implemented in neither engine, so one target form must be chosen before wiring.

**Free parameters.** a and b in log K_mw = a logD + b (N26), absent; q_max scale (N26), absent. Code stand-ins: legacy tau_base 60 (simulate_removal.py:570, dict default) and logD exponent 0.5 (:571). V3 breakthrough_minutes 90 (gated_hybrid_simulator.py:85; bounds 5 to 1000 at :112) and maximum discount 0.35 (:530). V3 logD confidence fallback 0.45 with warning (:287-290).

**Live status.** R4 does not run as a route: there is no router, and the tau and logD gates are never tested. On the default served payload the legacy transient is inactive because no time reaches physics. hybrid_residual_model.joblib is written without a missing_parameter_policy key (scripts/train_hybrid_residual.py), so the loader defaults to legacy (hybrid_rejection.py:307-308), and resolution is skipped under legacy (simulate_removal.py:889). The infer branch differs: it sets policy infer (server.py:138) and resolves measurement_time_min through the reference lanes (parameter_resolution.py:222-224; provider attached at server.py:17-22). So the transient runs there on a membrane-class median. scripts/train_merged_hybrid.py:75 writes policy infer, but server.py loads only hybrid_residual_model.joblib by default (hybrid_rejection.py:346, relative path).

**Open questions.**
- tau < 5 needs t_bt, which needs A_m, feed volume, m_mem and q_max. The audit (line 637) names A_m and feed volume as absent; m_mem and q_max are named in N27 (line 638). grep finds none of them in src/ or scripts/.
- logD > 2.0 (G.3 line 702) is not a G.2 threshold (G.2 line 688 gives 1.0 and 2.5). Code transient starts at effective logP 1.0 (simulate_removal.py:566-567).
- abs(zbar) < 0.3 (G.3 line 702) is not a G.2 threshold (G.2 line 686 gives 0.1 and 0.5). Rows with 0.1 <= abs(zbar) < 0.3 have no base route.
- NF rows: the R2 base needs logD < 2.5 (G.3 line 700), so R4 applies to NF only for 2.0 < logD < 2.5. RO rows: R1 needs lambda < 0.8 (G.3 line 699), so RO rows with lambda >= 0.8 have no base.
- The served logD is Crippen logP when log_d is absent (simulate_removal.py:964-969; server.py:102-129 passes no log_d). Error-flow 7.6 (line 612) says not to substitute logP without a confidence penalty. V3 applies 0.45 confidence (gated_hybrid_simulator.py:287-290); legacy applies no penalty.
- Missing time: the spec (8.7, line 724) requires an interval; the code returns steady (gated_hybrid_simulator.py:525-526; simulate_removal.py:562-563). On the infer branch a membrane-class median time is used as a value with stored confidence 0.95 (models/parameter_priors.json), which is not row evidence (error-flow 7.6 line 605).
- The hydrophobic channel overlaps R4's target. The V3 gate is active whenever its weight exceeds 1e-8 (gated_hybrid_simulator.py:147, 401-402), while error-flow 8.10 (line 743) says default off with low confidence. Legacy bypass is off by default (simulate_removal.py:43). The docs do not say which channel R4 aromatics should use.
- The two time forms differ. V3 uses a fixed 0.35 discount on passage (gated_hybrid_simulator.py:530-531). Legacy uses R_obs(t) with a logD-scaled tau (simulate_removal.py:570-574). N26 is implemented in neither, so one target form must be chosen before wiring.
- Symbol clash: legacy tau (simulate_removal.py:570-571) is an exponential time constant; the route tau is t_meas/t_bt (G.2 line 689). Keep them separate.
- The R2 base steps are not analysed here. R2 covers NF rows and sits under R4 only for logD in (2.0, 2.5).

### 4.6 R5 Zwitterion (steric and dielectric on z_rms; no co-ion Donnan)

**Route condition.** f_zw > 0.5, where f_zw = alpha(+,-) is the zwitterion microspecies fraction from two pKa values (N19; Gap Audit F.4 line 620). Threshold f_zw 0.5 (G.2 line 686). Route equations per G.3 line 703: N5, N6, N15, N18, N19. The route is evaluated only where two pKa values bracket pH (F.4 line 619; gate R5-G1). N1, N14, N33, N8 (ellipsoid) and the N13 neutral closure are flagged additions; D_inf is a prerequisite.

**Entry gates.**
- GL-01 [HARD]. SMILES parses and MW agrees. On failure, R0 with membrane-class prior interval (G.6 lines 736 to 737; H.2 line 791). Code: gated_hybrid_simulator.py:174-176, 238-240; simulate_removal.py:420-421; server.py:98.
- GL-02 [HARD in spec; none in code]. pKa1 and pKa2 in pH units with pKa1 < pKa2 (ordering check, proposed here); z_rms in charge units; lambda and Born radius in one unit basis. Code has no ordering or unit check on pKa2. pKa2 is not read by physics (heatdraft_pipeline.py:601-611; server.py:191-196 are ML-only).
- GL-05 [SOFT in code; HARD in spec]. Worst-feature OOD at most 1 and width at most 40 points (H.2 line 791). Lambda on the N33 basis (G.2 line 684). N5 needs lambda < 1 and N6 needs lambda < 0.95 (F.2 lines 596 to 597). Code: no abstain path (V3 mean OOD at gated_hybrid_simulator.py:626-638, 734; legacy situation gate scales only the residual, hybrid_rejection.py:349-403).
- GL-06 [SOFT in code]. Tier T0 to T2 versus T3 (identity only). pKa2 provenance: present for 30.1 percent of rows (G.2 line 686; F.4 line 619; G.7 step 4 at line 760). On failure, pKa2 absent: f_zw cannot be computed; R5 is not selectable; the row falls to R2 or R3 with single-pKa z and a widened interval. Code: pKa2 is not used by physics. Infer mode fills pKa with the registry default 7.0 as a theory prior (parameter_resolution.py:52; interval 3.5 to 14 at :245-250). Legacy mode leaves pKa None (simulate_removal.py:889). Infer-mode pKa 7.0 would fabricate a bracket for R5-G1, so R5 should be blocked in infer mode until pKa is measured.
- GL-03 [ROUTE]. R5 has no kappa_mem test in G.3 (line 703). R5 assumes a pore-flow path (steric and Born act in the pore channel). Dense polymer or unknown class: R5 not selected. Open: RO membranes (dense, route R1 at G.3 line 699) are not excluded by the G.3 R5 row, so R5 would apply to RO as written. Code: V3 class by substring (gated_hybrid_simulator.py:199-205); legacy has no class switch (hybrid_rejection.py:158-194).
- R5-G1 [ROUTE]. pKa1 < pH < pKa2 (two pKa values bracket the operating pH; F.4 line 619). If true, compute N18 zbar and z_rms and N19 f_zw. On failure, N19 is not computed and R5 is not selected; zbar from N18 decides R2 or R3. Code: no bracket test anywhere. Legacy z_est counts basic N and acidic COOH, so an amino acid's +1 and -1 cancel to net 0 (simulate_removal.py:440-441). The served route passes the workbook charge with effective = True (server.py:111-115, 128), so no speciation runs (simulate_removal.py:1024-1025).
- GL-07 [ROUTE]. R5 route condition: f_zw > 0.5 (G.3 line 703; G.2 line 686). On failure, R5 is not selected and the row is evaluated against other routes through the G.5 softmax; R0 if none holds. Code: no zwitterion flag or route anywhere in src/ (no zwitterion, z_rms or f_zw identifiers). Born's dipole proxy (simulate_removal.py:648-649) gives non-zero dielectric exclusion at z = 0 but is not a zwitterion test.

**Steps.**
1. R5-G1 [ROUTE] then N18 (charge speciation; single site special case). alpha_acid = 1/(1 + 10^(pKa - pH)); zbar = z_nom alpha. Full N18: zbar = sum_j z_j alpha_j; z_rms^2 = sum_j z_j^2 alpha_j (F.4 line 619). Status PARTIAL. Code: simulate_removal.py:689-710 (Henderson-Hasselbalch); :1022-1027 (applied only when the workbook charge is missing). Single site only; no pKa2 and no z_rms. Served route bypasses speciation (server.py:128; simulate_removal.py:1024-1025). V3 has the same single-site form (gated_hybrid_simulator.py:208-216), off by default (:258).
2. GL-07 [ROUTE] then N19 (zwitterion fraction). f_zw = [1 - prod over acid sites (1 - alpha_a)] times [1 - prod over base sites (1 - alpha_b)] (independent-site approximation of a microspecies fraction). This is the R5 route test (f_zw > 0.5, G.3 line 703). Status MISSING. Code: none. Starter form at docs/next_phase_code/transport_equations.py:101-120 (f_zwitterion at :119). Needs pKa2 (30.1 percent coverage). Legacy z_est cancels +1 and -1 sites to net 0 (simulate_removal.py:440-441), the collapse that F.4 line 620 describes. Validate on a known zwitterion before use.
3. GL-06 [SOFT] then D_inf prerequisite (N25 and N34, flagged). Same as R2 step 1. Status PARTIAL. Code: simulate_removal.py:1057-1063; workbook D disabled (:1064-1067). Needed by the N13 neutral closure (step 11).
4. R5-G3 [SOFT: shrink below 8 rows] then N33 (per-membrane pore fit). Same as R2 step 2. Status MISSING. Depends on J_w (step 10), so it is an outer iteration.
5. GL-05 [SOFT] then N8 (ellipsoid, flagged prerequisite). Same as R2 step 4. Status PARTIAL. The code applies the orientation average to zwitterions too (simulate_removal.py:1074, no condition); whether R5 should use N8 is open.
6. GL-05 [SOFT] then N5 (steric partition). Same as R2 step 5. Status PARTIAL. Code: simulate_removal.py:598-633 (phi :623; call :1108-1109). Legacy cut at lambda >= 1 (:477-478, :623). V3 steric gate at gated_hybrid_simulator.py:325-330.
7. GL-05 [SOFT] then N6 (Dechadilok-Deen K_d, K_c, sigma). Same as R2 step 6. Status PARTIAL. Code: simulate_removal.py:474-484 (called at :1110). V3: MISSING.
8. R5-G2 [HARD] then N15 (Born on z_rms). DW_B = z_rms^2 e^2/(8 pi eps0 r_s)(1/eps_p - 1/eps_b); Phi_die = exp(-DW_B/kT); Bowen eps_p (F.3 line 611). R5-G2 = z_rms >= 0.3, borrowed from the N15 gate (G.2 gives no z_rms threshold). Status PARTIAL. Code: simulate_removal.py:635-659 (Born at :651-652); z_eff with dipole proxy at :648-649; eps_p heuristic at :506-524; call at :1084 with no gate. The code uses z_eff from the workbook net charge plus the dipole proxy, not z_rms, so the separated charge of a zwitterion is not represented. z_rms is absent from src/. V3: MISSING (heuristic at gated_hybrid_simulator.py:356-358).
9. GL-06 [SOFT] then N14 (Hagen-Poiseuille). Same as R2 step 3. Status MISSING. Needed by the N13 closure.
10. GL-06 [SOFT] then N1 (water flux, flagged addition). Needed for J_v in the N13 closure (F.3 line 609); not in the G.3 R5 list. Must follow steps 5 to 8, since sigma needs Phi. Same deviations as R2 step 9. Status PARTIAL. Code: simulate_removal.py:1131, 1151-1152; R_m_swollen at :1089-1090. V3: MISSING.
11. GL-04 [ROUTE] then N13 (neutral limit, flagged addition). R_int = sigma(1 - F)/(1 - sigma F), F = exp(-(1 - sigma) J_w/P_s), P_s = Phi K_d D_inf/(Dx/eps); equals the N13 closed form with K_c Phi = 1 - sigma (F.3 line 609). Gate: zbar near 0 after speciation, so electromigration is negligible. Status PARTIAL. Code: simulate_removal.py:1159, 1171-1183 (exponent at :1177; sigma short-circuit at :1174-1175). G.3 R5 lists no closure from sigma and K_d to R_int. Code adds P_SD to P_s (:1171) and drops it at sigma >= 0.9999 (:1174-1175). V3: MISSING (passage sums, gated_hybrid_simulator.py:371-374).

**contributes_to.** Pore channel. Inside the pore channel only the steric and dielectric factors multiply: Phi_tot = Phi_steric times Phi_die(z_rms). There is no co-ion Donnan term (route definition, G.3 line 703) and no image term. sigma = 1 - K_c Phi_tot; the neutral closure gives R_int; P_R5 = 1 - R_int. Live-graph Donnan (simulate_removal.py:1113) and dehydration (:1114) are excluded from R5 by definition. Mixed across routes with G.5 and G.6 passage weights (G.6 line 749), not as rejections.

**combination.** Single pore-channel passage, as above.

**Free parameters.** The hydration-shell factor (G.3 line 703) has no defining equation. Code candidates: hydration_k 0.06 (simulate_removal.py:21; live in r_hyd at :1057-1058); ion_hydration 0.00 (:48; enlarges r_s with abs(z), not z_rms, at :1071); dehyd_scale (hidden default 1.0 at :544; not in DEFAULT_PARAMS; Gap Audit B.7 line 255). Also pKa1 and pKa2 per solute (measured; G.2 line 686) and eps* (N15).

**Live status.** No zwitterion route or zwitterion gate exists in either engine. Nothing in src/ uses pKa2, z_rms or f_zw (grep). Zwitterions run through the single legacy graph with the workbook net charge. When the charge is absent, the z_est heuristic cancels +1 and -1 sites to zero (simulate_removal.py:440-441). R5 therefore does not run anywhere today. In infer mode pKa defaults to the 7.0 theory prior (parameter_resolution.py:52).

**Open questions.**
- G.2 gives no z_rms threshold. R5-G2 borrows the N15 gate abs(z) >= 0.3 (F.3 line 611). Confirm.
- R5 is selectable on at most 30.1 percent of rows (pKa2 coverage; G.2 line 686; G.7 line 760). Decide the fallback for other rows. This chain uses R2 or R3 with single-pKa z.
- G.3 R5 has no closure, flux or N14. The neutral closure (N13), N1, N14, N33 and N8 are added as flagged steps. Confirm or drop.
- The hydration-shell factor has no defining equation. Choose hydration_k (simulate_removal.py:21, r_hyd), dehyd_scale (:544), or a new N-equation.
- Error-flow 8.9 (lines 730 to 732) requires a categorical zwitterion flag with dedicated calibration, and 8.10 (lines 734 to 747) has no zwitterion row. Add one.
- N8 orientation (asphericity) is not in the R5 list (G.3 line 703), yet the code applies the orientation average to zwitterions too. Decide whether R5 uses N8.
- Infer mode: pKa defaults to 7.0 (parameter_resolution.py:52; theory prior at :245-250). R5-G1 on that default would fabricate a bracket. Block R5 in infer mode until pKa is measured.
- Independent-site speciation (starter at docs/next_phase_code/transport_equations.py:119) approximates N19 as a microspecies fraction. Validate on a known zwitterion before use.
- Overlap with R2: a zwitterion with abs(zbar) < 0.1 in an NF membrane with logD < 2.5 satisfies both R2 (G.3 line 700) and R5 (G.3 line 703). G.3 gives no priority rule.
- RO membranes: the G.3 R5 row (line 703) has no kappa_mem term, so R5 applies to RO as written. Decide whether RO (dense, R1 at line 699) may select R5.

### 4.7 R6 PFAS surfactant

**Route condition.** PFAS = true: at least 3 contiguous CF2 groups in the SMILES (G.2 line 691; G.3 row R6 at line 704 uses the same test). Governing chain per G.3 line 704: R3 charged NF (steric, Donnan, Born and electromigration) with head-group charge and chain-length size, plus a micelle guard. Inherited R3 test (G.3 line 701): abs(zbar) >= 0.1 AND xi > 0.1 (G.2 lines 685 to 686). Micelle guard (N30, Gap Audit line 646): route R6 when c_f > 0.1 times CMC. Ca2+ bridging (N31, line 647) applies only if Ca2+ is known. Not implemented anywhere in src/ (see live status).

**Entry gates.**
- GL-01 [HARD for an unparseable SMILES; DIAGNOSTIC-to-ROUTE for MW mismatch]. The SMILES must parse. V3-G02 raises (gated_hybrid_simulator.py:174-176) before any equation runs; V3-G03 flags a MW mismatch (:235-240) and sets status invalid_input (:583-584). Nothing downstream reads invalid_input (:743-749 and :845-850 read only structure_limited and mechanism_conflict). Legacy has no None check (simulate_removal.py:420-421). For null SMILES the served route never reaches the legacy engine: server.py:97 skips the physics branch and falls to the neural path (:185 onward). The R0 abstain (Gap Audit lines 736 to 737) is not implemented.
- GL-02 [none in code]. Bounds only. V3 projection in nm (gated_hybrid_simulator.py:314) and zeta mV with I mM (:345) have no unit conversion. Legacy enforces numeric bounds (simulate_removal.py:929-940; bounds at :146-154; policy default raise at :202). Volume unit ambiguous (RDKit ComputeMolVolume labelled cm3/mol at :430-438; RDKit documents A^3 per molecule, not executed here). Legacy size ratio at :816-817 is about 1e9 too large.
- GL-03 [ROUTE]. Membrane regime kappa_mem: RO, tight NF, loose NF, dense polymer (G.2 line 690). V3-G05 classifies RO, NF or MIXED from membrane_type (gated_hybrid_simulator.py:199-205; c_regime 0.92 for RO and NF at :202 and :204, 0.45 for MIXED at :205). MWCO is not read by V3. No dense-polymer class. Legacy: membrane_type is not in the simulate_mode_RO call (hybrid_rejection.py:158-194); membrane_is_ro is an ML feature only (:85-93, :246). The MWCO thickness correlation is disabled (simulate_removal.py:1010-1014).
- GL-04 [HARD branch, off by default]. Charge mode: abs(zbar), z_rms, f_zw (G.2 line 686). The V3 speciation branch (V3-G06) runs only when solute_charge_is_effective is False; the default is True (gated_hybrid_simulator.py:258). z_rms and f_zw are not computed anywhere in src/. Served path passes the effective charge with solute_charge_is_effective = True (server.py:111-115, 128; legacy branch at simulate_removal.py:1022-1027).
- GL-05 [SOFT for steric and Donnan; no threshold]. lambda on the consistent basis (after the N33 re-fit; G.2 line 684; thresholds 0.3, 0.8, 1.2), xi = Debye length / r_p (screened 0.1, overlapping 1; G.2 line 685), worst-feature OOD (G.6 line 736). V3 lambda is cross_section/pore_eff (gated_hybrid_simulator.py:312-321), not r_s/r_p. No threshold at 0.3, 0.8 or 1.2 exists in code. The steric domain fades only above lambda 2.5 (:324). The xi test is a soft sigmoid (:341), so the Donnan overlap fades rather than switching off. OOD only scales the ML residual (:735, :750-753); there is no abstain. A single extrapolated critical feature is diluted by the other 37 (GP6, Gap Audit H.1 line 776).
- GL-06 [SOFT through input confidence; no tier variable]. Tier T0 to T3 (G.2 line 692). No tier variable in code. Fallback confidences in V3: ionic strength 10 mM at 0.30 (V3-G04, :249-252); contact angle 55 degrees at 0.25 (V3-G07, :271-277); logD from logP at 0.45 (V3-G08, :279-292); cross-section at 0.58 (V3-G12, :312-320); zeta fallback (V3-G14, :332-339); missing measurement time (V3-G27, :525-526); completeness exp(-0.30 times cost) (V3-G36, :686-698). Missing inputs lower gate weights, and SOFT gates then fade, biasing predicted rejection low (GP1; Gap Audit H.1 line 771). No abstain at T3 (G.6 lines 736 to 737). Legacy parameter_resolution.py:5 attaches provenance and confidence that V3 does not read (GP3).
- GL-07 [ROUTE]. Route condition PFAS = true (G.2 line 691; G.3 line 704). No route selector exists in V3 or in the served legacy path. The V3 saturation status (:576-590) is a diagnostic, not a route. No CF2, PFAS, CMC or micelle match in src/. The name-to-SMILES map is in scripts/benchmark_pfas_external.py:53-61; the benchmark runs the generic predictor (:307, :336, :350). On failure, R6 is not selected and the row falls to the next route by G.3 (R3 if charged with xi > 0.1; R2 or R1 otherwise). The single V3 graph (gated_hybrid_simulator.py:218-589) and the legacy graph run for every row, so PFAS molecules get no head-group, chain-length or micelle physics (equation sheet Part F, line 263).

**Steps.**
1. GL-07 (route test, evaluated first) then PROP-R6-1 (head-group class and CF2 run). n_CF2 = length of the contiguous CF2 run; head-group class in {carboxylate, sulfonate, sulfonamide, ether} from SMILES substructure matches (N29, Gap Audit line 645). Status MISSING. Code: none; SMILES and descriptors exist (gated_hybrid_simulator.py:177-186; canonical SMILES at :178), but there is no CF2 or head-group count. SMILES is 100 percent filled (G.2 line 691). Needed: a SMARTS count for contiguous CF2 and head-group patterns, feeding R6-G1.
2. R6-G1 [ROUTE] then V3-E03 (charge speciation; analogue of N18). Target N18 (Gap Audit line 619): zbar = sum_j z_j alpha_j and z_rms^2 = sum_j z_j^2 alpha_j. Code: single-pKa Henderson-Hasselbalch, z_eff = z f with f = 1/(1 + 10^(pKa - pH)) for z < 0 and f = 1/(1 + 10^(pH - pKa)) for z > 0 (gated_hybrid_simulator.py:212-215). Branch at :256-258; default True, so it is not run. The code sign convention is the physically correct one for both acid and base; the equation sheet has it inverted (docs/HeatDraft_Equation_Value_and_Range_Reference.md:60, B.1.1). Status PARTIAL. N18 needs pKa2 (present for 30.1 percent of rows, unused; Gap Audit F.4 line 619). If the head-group class is absent, use the generic R3 charge and widen the interval (not coded). The head-group pKa source is not named in the docs.
3. GL-05 and GL-06 (no gate in code) then V3-E22 (Debye length, xi and overlap). kappa^-1 = 9.62/sqrt(I_mM) nm (equal to N17: 0.304/sqrt(I[M]) nm); xi = kappa^-1/r_p,eff; overlap = sigmoid((xi - 0.10)/0.12). Status LIVE. Code: gated_hybrid_simulator.py:340-341; fallback I at :249-252 (V3-G04, SOFT, input confidence 0.30 only). The formula runs ungated. xi is computed from pore_effective, which includes pore_scale 1.20 (:63) and swelling (:310). Legacy L-E10 (simulate_removal.py:973-980) uses trace C_feed as the ionic strength (GP7, Gap Audit H.1 line 777), so the legacy Donnan flag is effectively always on.
4. R6-G2 [ROUTE, inherited R3 base: abs(zbar) >= 0.1 AND xi > 0.1] then V3-E18 (smooth steric partition; analogue of N5). Code: phi_s = sigmoid((1 - lambda)/0.16)^2 (gated_hybrid_simulator.py:328-329); passage = phi_s + (1 - w_s)(1 - phi_s) (:330), with the steric gate weight at :323-326. Target N5 (Gap Audit line 596): Phi_s = (1 - lambda)^2 for lambda < 1. Status PARTIAL. N5 needs lambda on the N33 basis; V3 lambda is not r_s/r_p (:321). At lambda = 0.5, V3 phi = 0.918 against (1 - lambda)^2 = 0.25. The gate is SOFT: phi is evaluated regardless and the gate enters only at :330. The legacy L-E24 (simulate_removal.py:581-633; (1 - lam)^steric_exp at :623; called at :1108-1109) equals N5 at exponent 2 (steric_exp 2.00 at :19).
5. R6-G2 with L-G24 [HARD cliff] then L-E25 (hindrance K_d and K_c; target N6). Code: K_d = max(0, 1 - 2.104 lambda + 2.09 lambda^3 - 0.95 lambda^5); K_c = (2 - (1 - lambda)^2)(1 + 0.054 lambda - 0.988 lambda^2 + 0.441 lambda^3); both 0 for lambda >= 1 (simulate_removal.py:474-484; cliff at :477-478; called at :1110; sigma = 1 at :1115). Target N6 (Gap Audit line 597): Dechadilok-Deen H and K_c, reflection sigma = 1 - Phi_s K_c. Status PARTIAL. Legacy only (served path: hybrid_rejection.py:9, :304). The docstring says Renkin and Bungay-Brenner (:475-476); the Gap Audit (F.2 line 597) calls it Renkin plus Bowen SHP. The lambda >= 1 branch is HARD and sets reflection to 1: a cliff, not a fade. V3 has no K_c or K_d.
6. GL-03 (NF c_regime at gated_hybrid_simulator.py:204) and GL-04 applicability (abs(z) > 0.05 at :333; SOFT) then V3-E20 with V3-E23 (membrane zeta and charge proxy; target N9). Target N9 (Gap Audit line 605): X_d = delta_m (measured volume charge density). Code: zeta from input or -10 mV; Donnan input confidence = ionic confidence times charge-state confidence (0.20 times ionic confidence when zeta is missing); charge proxy rho = donnan_scale 0.37 abs(zeta)/(2 I) (:345). Status PARTIAL. delta_m is 100 percent filled but not wired into V3. Legacy L-E08 (simulate_removal.py:946-958; :955-956) uses membrane_charge_density when supplied, but the served path does not pass it (server.py:102-129). N10 (Grahame fallback) is not implemented.
7. R6-G5 [HARD: pH within 1.5 of membrane IEP; G.2 line 687, N11 gate F.3 line 607] then PROP-R6-2 (amphoteric X_d(pH); target N11). X_d(pH) = X_COOH/(1 + 10^(pK_COOH - pH)) - X_NH2/(1 + 10^(pH - pK_NH2)); X_d = 0 at the IEP. Status MISSING. Code: none; V3 uses one zeta-derived X_d at all pH (gated_hybrid_simulator.py:332-345). The membrane registry holds passage offsets only (:541-548). IEP per membrane is absent from the workbook (Gap Audit C.2 line 363; IEP 0 percent) and from models/parameter_priors.json (no IEP key; the joblib membrane_registry was not inspected). The gate fires only when the charge sign is uncertain. Replaces the step 6 X_d when R6 is active.
8. R6-G4 [HARD: Ca2+ concentration known] then PROP-R6-3 (Ca2+ bridging; target N31). X_d,eff = X_d (1 - theta_Ca); theta_Ca = K_Ca [Ca] / (1 + K_Ca [Ca]) (Gap Audit line 647). Status MISSING. Code: none in src/ (no Ca2+ match). Ca2+ is 0 percent in the primary workbook (Gap Audit C.2 line 363). The Tomsovic PFAS corpus row (C.9 line 437) reports "cations 96-97 percent" without naming Ca2+, so Ca2+ availability there is unverified. If Ca2+ is unknown, the term is skipped and no warning is raised in code. Must run before step 9 because it changes X_d.
9. V3-G16 same-sign test [HARD: phi_D = 1 when false, :344] and V3-G15 magnitude gate [SOFT: w_D = sigmoid((abs(z) - 0.05)/0.08) times overlap times donnan_input_conf times c_regime, :333, :341-343], then V3-E24 (co-ion Donnan partition; target N12). Code: phi_D = (sqrt(rho^2 + 1) - rho)^abs(z) if z zeta > 0 and abs(z) > EPS, else 1 (gated_hybrid_simulator.py:344-349); passage P_D = 1 - w_D (1 - phi_D) (:350). Target N12 (Gap Audit line 608): Phi_D = ((sqrt(X_d^2 + 4 c_s^2) - abs(X_d))/(2 c_s))^abs(z) for co-ions. Status PARTIAL. The co-ion closed form equals N12 with X_d/c_s = 2 rho. The X_d proxy is 0.37 donnan_scale abs(zeta) (not delta_m; see step 6). Counter-ion enrichment (Phi_D^-1) is absent (equation sheet B.5.3 line 93; N12 line 608). Legacy L-E26 (simulate_removal.py:661-687; rho at :683; C_bg = 10 mM default at :681; called at :1113) has the same co-ion form, and its flag gate is effectively always on (:978-980).
10. R6-G2 (R3 route) with L_p from the membrane registry, then PROP-R6-4 (Hagen-Poiseuille thickness; target N14). Dx/eps = r_p^2/(8 mu L_p) (Gap Audit line 610). Status MISSING. Code: none; legacy uses constant membrane thickness delta_m (simulate_removal.py:261, :1013); V3 has no thickness term. L_p is absent: no L_p key in models/parameter_priors.json. The registry build is G.7 step 2 (Gap Audit line 758).
11. R6-G2 (R3 route) with Dx/eps from step 10, then PROP-R6-5 (extended Nernst-Planck closure; target N13). R = 1 - K_c Phi/(1 - (1 - K_c Phi) exp(-Pe')), Pe' = K_c J_v Dx/(K_d D_inf eps) (Gap Audit line 609). Status MISSING. Code: none; V3 has no transport equation (gated_hybrid_simulator.py:218-589 is algebraic); legacy Spiegler-Kedem at simulate_removal.py:1171-1183 is not ENP. D_inf needs unit-consistent diffusivity (N34, Gap Audit line 660); the workbook D column mixes units by 1e3 to 1e4.
12. V3-G17 [SOFT: w_die = sigmoid((abs(z) + TPSA/MW - 0.12)/0.10) times 0.65 times c_regime; :352-355] and GL-05, with the N15 gate abs(z) >= 0.3 absent, then V3-E27 (dielectric exclusion; target N15). Code heuristic: phi_die = exp(-0.55 (z^2 + 0.35 TPSA/MW)/max(r_s, 0.08)) (gated_hybrid_simulator.py:356-358); passage P_die = 1 - w_die (1 - phi_die) (:359). Target N15 (Gap Audit line 611): dW = z^2 e^2/(8 pi eps0 r_s)(1/eps_p - 1/eps_b) with Bowen eps_p. Status PARTIAL. V3-E27 is a heuristic substitute (equation sheet B.6.1). The 0.65 input confidence is a constant (GP3, Gap Audit H.1 line 773). Legacy L-E19 (simulate_removal.py:635-659; called at :1084) uses the Born form with the confined eps_pore heuristic and is the served path.
13. V3 dehydration gate [SOFT: applicability sigmoid((size_ratio - 0.60)/0.15) times sigmoid((H - 1.5)/1.0), input confidence 0.62 times geometry confidence; :362-366; no chain label] then V3-E28 (dehydration passage; no N-number). H = HBD + HBA + 2 abs(z); phi_deh = exp(-0.55 H max(lambda - 0.55, 0)); passage P_deh = 1 - w_deh (1 - phi_deh) (gated_hybrid_simulator.py:361-369). Status PARTIAL. Legacy dehydration_barrier at simulate_removal.py:529 (called at :1087). No N-number in the Gap Audit; the equation sheet (B.6.2, line 100) calls it the most ad hoc exclusion term. Gap Audit B.10 item 5 notes that the equation sheet's Phi_total omits Phi_dehyd. With geometry confidence 0.58, w_deh is at most 0.36, so P_deh is at least 0.64.
14. I below 10 mM [N16 gate, Gap Audit F.3 line 612] and R6-G2, then PROP-R6-6 (image-force exclusion; target N16). Delta_W_im = z^2 e^2/(8 pi eps0 eps_b r_p) alpha ln(1 - exp(-kappa r_p))-type correction. Status MISSING. Code: none in src/. At the V3 default fallback I = 10 mM (gated_hybrid_simulator.py:250), the gate is false, so this term would not act on default inputs.
15. R6-G3 [HARD: route-specific micelle guard, c_f > 0.1 CMC; otherwise f_mono = 1; no code gate] then PROP-R6-7 (micelle factor; target N30). f_mono = min(1, CMC/c_f); log10 CMC = a - b n_CF2; micelle radius r_mic = 1.5 l_tail, l_tail = 0.154 + 0.1265 n_C nm (Tanford) (Gap Audit line 646). Status MISSING. Code: none in src/. The handbook-coverage table (Gap Audit B.8 row 14, line 275) marks micelles "partial" as handbook coverage, but no code implements them. The coefficients a and b do not appear in any docs/ file or in src/. The docs give no rule for how f_mono enters the passage (open question). The guard is skip-or-apply: when it is off, f_mono = 1.
16. GL-07 (route R6 selected) for the R6 factor; the V3 product has no route gate, then V3-E33 (selective partition) and the summed pore channel. S = clip01(P_steric P_D P_die P_deh) (gated_hybrid_simulator.py:371-374). Summed pore channel: pore_applied = w_pore pore_raw; pore_raw = clip01(pore_raw_base times high_rejection_attenuation); pore_raw_base = clip01(S pore_diffusion_scale/max(pressure_drive, 0.05) cp_penalty wetting_factor) (:383-386, :468-473). R6 target: f_mono times S (not coded). Status PARTIAL. S is only one factor of the summed pore term: pore_diffusion_scale (0.10 default at :66; 0.99 in the trained run, results JSON line 23), the pressure drive P/(P+3) (:375), CP (:376-378), wetting (:379-382) and high-rejection attenuation (:468-472) also act. The R6 f_mono is not coded and the docs give no combination rule. Consistent with passages multiplying inside the pore path and adding across channels (equation sheet B.10, line 127).

**contributes_to.** Pore channel only. P_pore(R6) = f_mono times S, where S = P_steric times P_D times P_die times P_deh (gated_hybrid_simulator.py:371-374). In code the summed pore term also carries pore_diffusion_scale, pressure drive, CP, wetting and high-rejection attenuation (:383-386, :468-473). R6 adds no alternative channel. The pore term then sums with the solution-diffusion, hydrophobic and defect terms (:518) with no R6 weighting. G.3 does not say whether R6 suppresses those channels for PFAS (open question).

**combination.** Inside the pore path only. The docs give no combination rule for f_mono.

**Free parameters.** Head-group-specific eps* (G.3 line 704). CMC intercept a and slope b in log10 CMC = a - b n_CF2 (N30, Gap Audit line 646; not in docs or code). Head-group pKa (source not named in the docs; N18 needs pKa2, present for 30.1 percent of rows, F.4 line 619). K_Ca (N31, only if Ca2+ is known). R3 base set: eps* and pK_COOH (G.3 line 701); X_COOH, X_NH2, pK_NH2 (N11, line 607); L_p (N14, line 610). Nearest code constants: steric_softness 0.16 (gated_hybrid_simulator.py:64; results/independent_gated_hybrid_results.json line 22 records 0.560); steric_exponent 2.0 (:65; not recorded in the results JSON); pore_diffusion_scale 0.10 (:66; JSON line 23 records 0.990); donnan_scale 0.75 (:76; JSON line 32 records 1.121); dielectric_scale 0.55 (:77; JSON line 33 records 0.403).

**Live status.** R6 runs nowhere today: no PFAS test, head-group class, n_CF2, CMC or Ca2+ term exists in src/. Neither the V3 graph (gated_hybrid_simulator.py:218-589) nor the served legacy path (server.py:16-17 loads HybridRejectionPredictor; :97 is the physics-branch check) has a regime router. PFAS molecules run the generic steric, Donnan, dielectric and dehydration terms. The only LIVE step is the Debye and overlap calculation (step 3), which is not PFAS-specific. The PFAS benchmark maps names to SMILES only (scripts/benchmark_pfas_external.py:53-61) and runs the generic legacy predictor (:307, :336, :350).

**Open questions.**
- Head-group pKa source: N18 needs head-group pKa values and pKa2, and the docs do not name a source. Decide whether sulfonate and carboxylate head groups are taken as fully ionised (zbar about -1) without pKa.
- N30 values and rule: the CMC coefficients a and b are not given in docs or code, and the docs do not say how f_mono enters the passage (multiply the pore passage, or weight micelle rejection?).
- Inherited R3 tests: G.3 line 704 says "R3 with head-group charge" but does not say whether R3's abs(zbar) >= 0.1 and xi > 0.1 tests are part of the R6 condition. This chain inherits them as R6-G2.
- Ca2+ data: Ca2+ is absent from the primary workbook (Gap Audit C.2 line 363). The Tomsovic corpus row (C.9 line 437) gives "cations 96-97 percent" without naming Ca2+. G.7 step 5 (line 761) says the PFAS corpus should be an external test, so confirm whether Ca2+ is in that corpus before N31 is scoped.
- Membrane X_d source for R6: V3-E20 uses zeta with a 0.37 factor (gated_hybrid_simulator.py:345), while N9 says delta_m (100 percent filled) should be used. Which X_d does R6 use?
- Doc-code threshold mismatch: G.3 sets R3 at abs(zbar) >= 0.1, but V3's Donnan applicability sigmoid is centred at abs(z) = 0.05 (gated_hybrid_simulator.py:333) and the dielectric gate at about 0.12 with polar density (:353).
- Doc drift (code wins): equation sheet B.13 (docs/HeatDraft_Equation_Value_and_Range_Reference.md:147) says the SMILES/MW guard sets invalid_input; the code raises for an invalid SMILES (gated_hybrid_simulator.py:174-176) and only flags MW mismatch (:235-240). The HH sign convention is inverted in the equation sheet at B.1.1 (line 60), not B.3 to B.5.
- Dehydration (step 13) is in the V3 product (gated_hybrid_simulator.py:371-374) but was missing from the earlier chain. Decide whether R6 keeps it.
- Gate kind: the V3 steric (:330), Donnan (:350) and dielectric (:359) gates are SOFT, so the team's HARD rule (equation skipped when the gate is off) is not met. Decide whether R6 steps 4, 9 and 12 must become HARD.

### 4.8 R7 Structure-limited (defect-only passage)

**Route condition.** lambda > 1.2 after PSD (G.3 row R7, Gap Audit line 705). lambda = r_s/r_p on the consistent basis after the N33 re-fit (G.2 line 684; thresholds 0.3, 0.8, 1.2). Evaluation order: the route test must come before the PSD tail (step 1), so the test uses pre-PSD lambda unless the docs define it otherwise (open question). Governing passage per G.3: defect-only, R = 1 - f_def, with f_def per membrane class. A separate status trigger is in the error-flow spec 8.11 (Equation_Error_Flow lines 749 to 766): structure_limited when two or more of phi_steric < 1e-4, sigma > 0.9999, R_physics > 99.5 and parameter insensitivity below 2 points hold. 8.11 is a diagnostic status, not a route test. V3 implements two of the four tests (gated_hybrid_simulator.py:577-586).

**Entry gates.**
- GL-01 [HARD for unparseable SMILES; ROUTE for MW mismatch]. SMILES parses. V3-G02 raises (gated_hybrid_simulator.py:174-176); V3-G03 flags a MW mismatch (:235-240) and sets status invalid_input (:583-584). Legacy has no None check (simulate_removal.py:420-421). Null SMILES goes to the neural path (server.py:97). On failure: V3 raises before any equation runs; a MW mismatch sets status invalid_input and does not stop the physics or attenuate the residual. The R0 abstain is not implemented. Legacy: the request fails with an exception.
- GL-02 [none in code]. Bounds only. No unit gate in V3; legacy enforces numeric bounds only (gated_hybrid_simulator.py:314, :345; simulate_removal.py:929-940, :430-438, :816-817). The legacy lambda at simulate_removal.py:817 is about 1e9 too large, so any lambda gate built on it fires on every row. Do not use it until fixed.
- GL-03 [ROUTE]. Membrane regime kappa_mem (G.2 line 690). V3-G05 (gated_hybrid_simulator.py:199-205) classifies RO, NF or MIXED from membrane_type; MWCO is not read by V3. The defect prior is per regime (gated_hybrid_simulator.py:418: RO gets defect_ro, every other label gets defect_nf), while G.3 defines R7 per membrane class. A membrane not labelled RO or NF is classed MIXED (c_regime 0.45, :205) and takes the NF defect prior. The tight and loose NF split is absent, so R7 cannot use a per-membrane f_def.
- GL-04 [none]. Not a condition of R7: G.3 row R7 (line 705) has no charge term, and nothing is tested. A charged solute still reaches the defect path, but V3 keeps the Donnan and dielectric terms for the same row (gated_hybrid_simulator.py:346-359). R7 proceeds regardless of charge. The disagreement is open.
- GL-05 [SOFT for steric; DIAGNOSTIC for saturation]. Lambda on the N33 basis (route trigger, G.2 line 684); worst-feature OOD (G.6 line 736). V3 lambda is cross_section/pore_eff, not r_s/r_p (gated_hybrid_simulator.py:312-321). Steric gate, domain and passage at :323-330; saturation flag on the ungated phi_steric at :576-579; mean OOD at :728-735. If lambda is not above 1.2, R7 is not selected and the row falls to R2 or R3 (G.3). V3 has no 1.2 threshold, so steric exclusion fades smoothly with lambda (:323-330). Mean OOD only scales the residual (:735). No abstain.
- GL-06 [SOFT through input confidence; no tier variable]. Input tier T0 to T3. Fallback confidences: I 0.30 (V3-G04), contact angle 0.25 (V3-G07), logD 0.45 (V3-G08), cross-section 0.58 (V3-G12), zeta fallback (V3-G14), missing time (V3-G27); completeness exp(-0.30 times cost) (V3-G36). No abstain at T3. Missing inputs lower gate weights; SOFT gates fade, biasing predicted rejection in the GP1 direction (Gap Audit H.1 line 771). The ML residual is damped by V3-G36 (gated_hybrid_simulator.py:749). The legacy infer branch (server.py:130-161) is the only path that returns an interval.
- R7-G1 [HARD for the PSD tail; route-specific]. sigma* present in the membrane registry, so the PSD tail is defined (N7, Gap Audit line 598; literature 1.2 to 1.4 for NF270 and NF90 per F.2). Absent from models/parameter_priors.json (no sigma key; the joblib membrane_registry was not inspected). PSD runs only if pore_distribution_sigma > 1e-9 (simulate_removal.py:1117). On failure, R7 cannot be confirmed and the row should take the R0 membrane-class interval (G.6 line 737). Not coded: the PSD is simply not called and no interval path exists.
- R7-G2 [SOFT; constant evidence]. Defect evidence. Error-flow 8.8 (lines 726 to 728) requires membrane evidence; 8.10 (line 745) asks for a hierarchical prior. Code uses the regime prior with constant input confidence 0.35 (V3-G23; gated_hybrid_simulator.py:418-421).
- GL-07 [ROUTE]. Route condition lambda > 1.2 after PSD (G.3 line 705). No route selector exists in V3 or in the served legacy path. The V3 saturation status (:576-590) is a diagnostic, not a route. On failure, R7 is not selected; the row falls to R2 (NF, 0.6 < lambda < 1.3; N7, Gap Audit F.2 line 598) or R3 (charged), per G.3. V3 keeps the steric fade and the parallel defect term unchanged; no defect-only passage is produced.

**Steps.**
1. GL-07 (route test on pre-PSD lambda, evaluated first), then R7-G1 (sigma* present); the PSD runs only if both pass. PROP-R7-1 (PSD tail; target N7): R_PSD = 1 - [int (1 - sigma(r)) J_v(r) f(r) dr]/[int J_v(r) f(r) dr], with f lognormal with median r_bar and log-width sigma*, and J_v proportional to r^2 as written. The tail share (pores with r > r_s) is not defined in the doc. Status PARTIAL. Code: simulate_removal.py:1686-1717 (psd_weighted_sigma: three-point Gauss-Hermite over ln r at :1699-1705; sigma_i Ferry form at :1711-1712; weight r^4 at :1714; return at :1716-1717); called only inside the gate at :1117-1120. The function returns N7's own expression. Deviations from N7: weight r^4 (:1714) instead of r^2, and sigma_i = 1 - Phi(1 + 2 lambda - lambda^2) with Phi = (1 - lambda)^2 (:1711-1712). The served path never passes pore_distribution_sigma (server.py:102-129), so the step is dead on served rows. V3 has no PSD. Using this output in the route test would be circular unless the doc defines the test on pre-PSD lambda (open question).
2. DIAGNOSTIC 8.11 guard (evaluated on base V3 physics; not a route gate), then PROP-R7-2 (structure-limited tests; error-flow 8.11). steric_saturation = phi_steric < 1e-4; reflection_saturation = sigma > 0.9999; prediction_saturation = R_physics > 99.5; parameter_insensitivity = max sweep delta below 2 points (offline). Two or more true gives structure_limited (Equation_Error_Flow lines 754 to 760). Status PARTIAL. Code: gated_hybrid_simulator.py:576-590 (flags :577-582; status :583-590; two-flag rule :585; ML damping :743-744; coupled constant :848-850). Legacy sigma short-circuit at simulate_removal.py:1174-1175 has no status output. Cutoffs 1e-4 and 99.5 are in code (:577, :580). V3 does not compute sigma, so the 0.9999 test is absent. Parameter insensitivity is offline only. Status feeds only the ML residual (:743-744), the coupled constant (:848-850) and feature bits (:660-661); it never changes the passage. The spec's step "evaluate independent bypass pathways" (line 766) is not triggered: V3 always sums every channel (:518).
3. R7-G2 [SOFT; route-specific defect evidence] then V3-E46 (defect prior by regime). f_def = defect_ro if membrane regime is RO, else defect_nf; defect_raw = f_def. Status PARTIAL. Code: gated_hybrid_simulator.py:418 (prior by regime), :421 (defect_raw). Per regime, not per membrane class (G.3 line 705 asks per membrane). MIXED membranes take the NF prior. Defaults defect_ro 0.005 (:75) and defect_nf 0.025 (:74). The trained-run file records defect_ro 0.0496 (results JSON line 31) and defect_nf 0.1568 (line 30); which set is deployed was not verified (joblib not read). Equation sheet B.8.3 (line 117) already flags this against R7.
4. V3-G23 [SOFT; w_def = 0.35 times c_regime, which is 0.322 for RO or NF and 0.158 for MIXED; :419-420] then V3-E60 (defect applied passage). defect_applied = w_def f_def; enters the alternative passage (V3-E51) and the total passage (V3-E61). Status PARTIAL. Code: gated_hybrid_simulator.py:419-420 (gate), :476 (applied), :442 (alternative passage), :518 (total sum); gate active test at :147. The defect passage is 0.322 times f_def, not f_def, so R = 1 - f_def is not reproduced. With the trained NF value, 0.322 times 0.1568 = 0.0505, so R is about 94.9 percent for the defect term alone. The gate is active on every row (weight at least 0.158 > 1e-8), so it does not switch off in practice. Error-flow 8.8 (lines 726 to 728) requires membrane evidence and 8.10 (line 745) asks for a hierarchical prior; the constant 0.35 at :419 is neither.
5. GL-07 (route R7 selected, after steps 1 to 4 pass); the defect-only rule replaces the channel sum. PROP-R7-3: R = 1 - f_def (defect-only passage); pore, solution-diffusion and hydrophobic passages are removed from the sum, so P_total = f_def. Status MISSING. Code: none in V3; all channels are summed (gated_hybrid_simulator.py:518). Legacy analogue at simulate_removal.py:1239-1241 blends passage = (1 - d) times passage + d with d = defect_fraction clipped to [0, 0.20]; that keeps the selective passage and is not defect-only, and it is off on served rows (server.py:102-129). G.3 line 705 says defect-only. Error-flow 8.11 (line 766) says evaluate independent bypass pathways instead; the two conflict (open question). Legacy at full sigma saturation gives R = 100 percent (simulate_removal.py:1174-1175, :1183, :1242) unless defect_fraction is supplied.

**contributes_to.** Defect channel only. Single passage R = 1 - f_def, with no sum over channels (G.3 line 705). The N7 tail is a route-evaluation input, not a passage term, because G.3 lists only the defect term. V3 instead computes P_total = clip01(pore_applied + sd_applied + hydro_applied + 0.322 f_def) (gated_hybrid_simulator.py:518), then applies the sorption discount (:530-531) and the membrane logit offset (:553-558). The pore term does not vanish at saturation: pore_applied = w_pore pore_raw with w_pore = 1.0 times geometry_confidence times steric_domain (:387-388, :322-326), and pore_raw still contains the steric passage 1 - w_s (:330). Hand estimate for a neutral solute on trained parameters: roughly 0.1 to 0.2 (not executed). The trained sd and hydro terms are near zero (sd_scale 0.0003, hydro_scale 0.0004; results JSON lines 24 and 27).

**combination.** Single passage, with no channel sum in the route definition.

**Free parameters.** f_def per membrane class (G.3 line 705). sigma* per membrane (N7, line 598; literature 1.2 to 1.4 for NF270 and NF90 per F.2; absent from models/parameter_priors.json). N33 re-fit r_p per membrane, with at least 8 neutral training rows per membrane (F.9 line 659). 8.11 cut-offs 1e-4, 99.5 and 0.9999 (Equation_Error_Flow lines 754 to 757). Code: defect_ro and defect_nf (defaults 0.005 and 0.025 at gated_hybrid_simulator.py:74-75; trained run 0.0496 and 0.1568 at results JSON lines 30-31). steric_softness (default 0.16 at :64; trained 0.560 at JSON line 22). steric_exponent (default 2.0 at :65; not recorded in the results JSON). pore_scale (default 1.20 at :63; trained 0.787 at JSON line 21, which moves lambda and therefore the R7 test).

**Live status.** R7 runs nowhere today. Neither engine has a route or a defect-only passage. In V3 the structure_limited status (gated_hybrid_simulator.py:583-590) only damps the ML residual (:743-744) and the coupled constants (:848-850); it never changes the passage. Stored outputs contain no structure_limited (repo search over results/: 0 matches), while mechanism_conflict appears in results/coupled_gated_holdout_predictions.csv (81 matches) and results/independent_gated_holdout_predictions.csv (108 matches). The status needs phi_steric < 1e-4 (lambda about 1.74 on defaults at :64-65; about 3.57 on the trained softness 0.56) and R_physics > 99.5 at the same time. At those lambdas the pore term keeps passage (see contributes_to), so the prediction test needs the pore term below about 0.005, which requires strong Donnan or dielectric exclusion to coincide with steric saturation. Hand estimate, not executed: NF with the trained defect value would need a membrane logit shift of about -1.9 (with the maximum 35 percent sorption discount at :530-531) to -2.4 (without); RO needs about -0.7 to -1.2. The shift is membrane_gate.weight times offset (:549-552, :556-557), with weight at most 0.92 and offset clipped to 2.5. In the served legacy engine there is no status output, and R = 100 percent at full steric or sigma saturation (simulate_removal.py:1115, :1174-1175, :1183, :1242) unless defect_fraction is supplied, which the served path does not do (server.py:102-129).

**Open questions.**
- Three different triggers: G.3 (line 705) uses lambda > 1.2 after PSD; 8.11 (line 760) uses two or more of four saturation tests; the V3 status uses phi_steric < 1e-4 plus R_physics > 99.5 (gated_hybrid_simulator.py:577-585). On V3 defaults the steric test needs lambda about 1.74 (1 + 0.16 times ln 99, exponent 2.0). On the trained softness 0.560 it needs about 3.57, assuming exponent 2.0, which the results JSON does not record. The team must pick one trigger.
- V3 lambda is cross_section/pore_eff (gated_hybrid_simulator.py:312-321), not r_s/r_p (G.2 line 684). The cross-section divides r_s by at most 1.35 (:317-318), so V3 lambda is at most r_s/r_p,eff.
- Flag and physics disagree: the steric saturation flag reads the ungated phi_steric (:577), but the physics uses phi + (1 - w)(1 - phi) (:330). With the 0.58 geometry fallback, the steric passage is at least 0.43 whenever the flag fires (0.12 with a projection supplied), so the flag can fire while the physics is far from saturated. This is the GP1 fade (Gap Audit H.1 line 771).
- N7 weighting: as written, J_v proportional to r^2 with f(r) dr gives weight r^2 on the lognormal measure. The code uses r^4 (simulate_removal.py:1714). If f(r) is a number density, Hagen-Poiseuille per-pore flow scales as r^4, so the code may be right and the doc wrong. The doc must state which.
- The N7 "tail" is undefined in the doc: N7 as written is the full PSD integral, which equals the flux-weighted mean reflection that the code returns. Define the tail share (r > r_s) and say whether it adds to passage or only gates the route.
- "After PSD" is undefined. This chain uses pre-PSD lambda on the N33 basis as the route test and treats N7 as the evaluator. Confirm, because a route test that uses the PSD output would be circular with the gate order the team requires.
- Defect prior values disagree: code defaults 0.005 and 0.025 (gated_hybrid_simulator.py:74-75) against the trained run 0.0496 and 0.1568 (results JSON lines 30-31). The deployed value was not verified because the joblib was not read.
- Defect gate evidence: 8.8 (lines 726 to 728) requires membrane evidence and 8.10 (line 745) requires a hierarchical prior. V3-G23 uses a constant 0.35 confidence (:419) with no membrane evidence, and it is never off in practice.
- MIXED membranes (c_regime 0.45) take the NF defect prior (:418), but G.3 defines R7 per membrane class and gives no MIXED class.
- Channel suppression: should R7 remove the pore, solution-diffusion and hydrophobic channels entirely? G.3 says defect-only; 8.11 says evaluate independent bypass pathways. These are different instructions. The code's pore term does not vanish at saturation (see contributes_to), so a defect-only rule would be a change of model, not a correction.
- GL-04: R7 has no charge test, yet V3 keeps Donnan and dielectric terms for charged solutes in the pore channel (gated_hybrid_simulator.py:346-359). Decide whether R7 drops them.
- Doc drift (code wins): scripts/build_thesis_deck.py:1756-1757 lists REFLECTION_SATURATED and PARALLEL_PATH_SUPPRESSED, which no file in src/ emits. The code emits STERIC_PARTITION_SATURATED (gated_hybrid_simulator.py:578) and PREDICTION_SATURATED (:581). Equation sheet B.13 (line 147) says the SMILES/MW guard sets invalid_input; the code raises (:174-176).

### 4.9 As-is chains (what runs today)

**No router exists in code today, so none of the route chains R0 to R7 runs.** Neither engine selects a route, evaluates GL-07, produces a route-level interval or mixes route passages with softmax weights. gated_hybrid_simulator.py is imported only from scripts/, not by src/server.py or src/hybrid_rejection.py. The served predictor is HybridRejectionPredictor (server.py:16-17), which calls the legacy simulate_mode_RO (hybrid_rejection.py:158). The two as-is chains below are therefore the only chains that run. Gates marked SOFT are the ones whose fade direction is noted in section 6.

**C0: V3 graph (src/gated_hybrid_simulator.py), run on every row, in V3 inventory order.** Each numbered line is an equation; the gate written before it, if any, is evaluated first. Physics steps E01 to E68 run for every row. The ML residual path (E69 to E80) and the coupled path (E81 to E89) are separate evaluation paths and are listed after the physics.

1. [V3-G02 HARD, raise] V3-E01 RDKit descriptors (gated_hybrid_simulator.py:177-186).
2. [V3-G02 HARD] V3-E02 volume-equivalent radius r_s (:188-194).
3. [V3-G06 HARD, off by default] V3-E03 charge speciation (:208-216, branch :256-258); [V3-NEW-a CLIP] exponent clipped to plus or minus 30.
4. V3-E04 pKa proximity (:263-265), ungated; silent branch V3-NEW-e (pKa absent gives 0, no confidence penalty).
5. [V3-G06 HARD] V3-E05 charge-state confidence (:266-269).
6. [V3-G07 SOFT] V3-E06 membrane hydrophobicity h_m (:278); measured angle clipped to [0, 120] by V3-NEW-b (:276).
7. [V3-G08 SOFT] V3-E07 logD (:279-292).
8. V3-E08 scaled pore radius (:295); default 0.40 nm silent (:242).
9. [V3-G09 CLIP] V3-E09 compaction and compacted pore (:296-297).
10. V3-E10 neutral fraction (:298).
11. V3-E11 plasticisation applicability and confidence (:299-300); input to V3-G10.
12. V3-E12 polymer affinity (:303-305).
13. [V3-G10 SOFT] V3-E13 plasticisation swelling (:306-309).
14. [V3-G10 SOFT; V3-G11 CLIP] V3-E14 effective pore radius (:310).
15. [V3-G12 SOFT; V3-NEW-d CLIP] V3-E15 solute cross-section (:312-320).
16. V3-E16 size ratio lambda (:321).
17. V3-E17 steric applicability and domain (:323-324).
18. V3-E18 smooth steric partition, ungated (:328-329).
19. [V3-G13 SOFT] V3-E19 steric passage after gate (:330).
20. [V3-G14 SOFT] V3-E20 membrane zeta and Donnan input confidence (:332-339).
21. V3-E21 Donnan applicability (:333).
22. [V3-G04 SOFT] V3-E22 Debye length and overlap (:340-341).
23. V3-E23 same-sign test and rho (:344-345), no gate; units unresolved.
24. [V3-G16 HARD] V3-E24 Donnan co-ion partition (:346-349).
25. [V3-G15 SOFT] V3-E25 Donnan passage (:350).
26. V3-E26 polar density and dielectric applicability (:352-353).
27. V3-E27 dielectric exclusion, ungated heuristic (:356-358); [V3-NEW-d CLIP] radius floor 0.08 nm.
28. [V3-G17 SOFT] V3-E28 dielectric passage (:359).
29. V3-E29 hydration index (:361).
30. V3-E30 dehydration applicability (:362-364).
31. V3-E31 dehydration exclusion, ungated (:367-368).
32. [V3-G18 SOFT] V3-E32 dehydration passage (:369).
33. [V3-G13, V3-G15, V3-G17, V3-G18 SOFT] V3-E33 selective partition product (:371-374).
34. V3-E34 pressure drive (:375); floored at 0.05 in E37, E39, E44.
35. V3-E35 concentration-polarisation penalty (:376-378); C_feed default 0.05 silent (:377).
36. [V3-G07 SOFT] V3-E36 wetting factor (:379-382).
37. [V3-G19 CLIP] V3-E37 pore-path raw passage, ungated; G20 at E58 and G25 at E57.
38. [V3-G05 ROUTE] V3-E38 solution-diffusion regime applicability (:389).
39. [V3-G19 CLIP; V3-NEW-c CLIP logD in [-3,5]] V3-E39 solution-diffusion raw passage, ungated (:392-396).
40. [V3-G21 SOFT] V3-E40 solution-diffusion applied passage (:397; repeated at :474).
41. V3-E41 hydrophobic applicability and domain (:399-400).
42. V3-E42 solute hydrophobicity and contact affinity (:403-406).
43. [V3-G07 SOFT] V3-E43 contact partition multiplier (:407-410).
44. [V3-G19 CLIP; V3-NEW-c CLIP logD in [-2,5]] V3-E44 hydrophobic-bypass raw passage, ungated (:411-416).
45. [V3-G05 ROUTE] V3-E45 defect prior by regime (:418).
46. V3-E46 defect raw passage, ungated constant (:421).
47. [V3-G13, V3-G15, V3-G17, V3-G18 SOFT] V3-E47 exclusion values (:426-431).
48. [V3-G13, V3-G15, V3-G17, V3-G18 SOFT] V3-E48 exclusion score (:432-433).
49. [V3-G13, V3-G15, V3-G17, V3-G18 SOFT] V3-E49 support count and multi-support (:434-435).
50. [V3-G13, V3-G15, V3-G17, V3-G18 SOFT] V3-E50 disagreement and agreement (:436-439).
51. [V3-G21, V3-G22, V3-G23 SOFT] V3-E51 alternative passage (:440-443).
52. [V3-G13, V3-G15, V3-G17, V3-G18, V3-G21, V3-G22, V3-G23 SOFT] V3-E52 mechanism clash score (:444-447).
53. [V3-G13, V3-G15, V3-G17, V3-G18 SOFT] V3-E53 high-rejection applicability (:452-455).
54. [V3-G24 SOFT] V3-E54 high-rejection domain (:456-458).
55. [V3-G05 ROUTE, V3-G06 HARD, V3-G07 SOFT, V3-G12 SOFT] V3-E55 high-rejection input confidence (:459-464).
56. [V3-G25 SOFT] V3-E56 high-rejection attenuation (:468-471).
57. [V3-G19 CLIP; V3-G25 SOFT] V3-E57 pore raw passage after consensus (:472).
58. [V3-G20 SOFT] V3-E58 pore channel applied passage (:473).
59. [V3-G22 SOFT] V3-E59 hydrophobic applied passage (:475).
60. [V3-G23 SOFT] V3-E60 defect applied passage (:476).
61. [V3-G20, V3-G21, V3-G22, V3-G23 SOFT; V3-G26 CLIP] V3-E61 parallel passage sum (:518).
62. V3-E62 sorption applicability (inside G28) (:522).
63. [V3-G27 HARD] V3-E63 breakthrough saturation (:528-529); skipped when time is missing.
64. [V3-G27 HARD; V3-G28 SOFT] V3-E64 early adsorption discount (:530).
65. [V3-G27 HARD; V3-G28 SOFT] V3-E65 apply sorption discount (:531).
66. [V3-G29 HARD (registry presence); V3-G30 CLIP] V3-E66 membrane offset and support (:543-548).
67. [V3-G29 HARD; V3-G31 SOFT; V3-G32 CLIP] V3-E67 membrane logit correction (:553-558).
68. V3-E68 physics prediction R_phys = 100 (1 - P_total) (:575). Saturation flags V3-G33 and V3-G34 (:577-582) run here and feed the status.

ML residual path (independent engine; a separate call after E68):

69. V3-E69 hybrid feature vector (:626-663); status routing V3-G35 (:583-590) runs before this.
70. [V3-G37 SOFT] V3-E70 worst-mean OOD exceedance (:725-734); mean, not worst feature.
71. [V3-G37 SOFT] V3-E71 domain factor exp(-2 ood) (:735).
72. [V3-G38 SOFT] V3-E72 confidence factor (:736-742).
73. [V3-G39 SOFT] V3-E73 structure factor (:743-748).
74. [V3-G36 SOFT] V3-E74 input completeness factor (:686-698; called at :749).
75. [V3-G36, V3-G37, V3-G38, V3-G39 SOFT] V3-E75 residual gate product (:750-753).
76. [V3-G41 CLIP] V3-E76 raw ML residual, capped (:754; cap at :713).
77. [V3-G24, V3-G25, V3-G31 SOFT] V3-E77 upper-tail physics support (:666-683; called at :755).
78. [V3-G40 SOFT] V3-E78 upper-tail residual protection (:756-757).
79. [V3-G36 to V3-G41 SOFT or CLIP] V3-E79 applied residual correction (:758).
80. [V3-G42 CLIP] V3-E80 independent final prediction (:759).

Coupled path (separate `CoupledPhysicsHybrid` call; re-runs the physics with overrides):

81. V3-E81 raw log-parameter modifiers (:815-817; ML, no gate).
82. [V3-G43 SOFT] V3-E82 OOD on the base vector (:833-842).
83. [V3-G43 SOFT] V3-E83 domain factor (:843).
84. [V3-G44 SOFT; V3-G45 SOFT] V3-E84 clash and structure constants (:845-850); clash constant 0.65 is hard-coded.
85. [V3-G36, V3-G43, V3-G44, V3-G45, V3-G46 SOFT] V3-E85 coupling gate (:851-854).
86. [V3-G47 CLIP] V3-E86 raw modifier clip (:855-858).
87. [V3-G46 SOFT; V3-G47 CLIP] V3-E87 applied log-modifiers (:859-861).
88. [V3-G48 HARD; V3-G49 HARD; V3-G50 CLIP] V3-E88 per-parameter override values (:863-873).
89. [V3-G01 HARD, V3-G02 to V3-G35 as in steps 1 to 68] V3-E89 coupled final physics: full physics rerun with the overrides (:874-878).

**L0: legacy served path (src/simulate_removal.py via src/hybrid_rejection.py), in legacy inventory order.** The served point route runs this chain when hybrid_predictor is loaded and SMILES is present (server.py:97, 171-183). The infer branch (server.py:130-169) runs the same physics with policy infer and returns no residual. The neural fallback (server.py:185-228) is separate. Gates are written before their equations as in C0.

1. [L-G04 HARD, absent] L-E03 RDKit descriptors (simulate_removal.py:420-426). No None check.
2. [L-G05 HARD] L-E04 conformer shape and molar volume (:428-436); fallback MW/density.
3. [L-G05 HARD] L-E05 Stokes radius (:438).
4. L-E06 nominal charge proxy and aromatic count (:440-449).
5. [L-G06 ROUTE, L-G07 HARD, L-G54 HARD] L-E07 pore radius and pressure in SI (:942-945).
6. [L-G54 HARD] L-E08 membrane fixed charge (:946-958).
7. [L-G11 ROUTE] L-E09 logD interpolation and lipophilicity selection (:965-969; :1668-1681). Served path uses Crippen logP.
8. L-E10 Debye length (:973-979); trace C_feed as ionic strength.
9. [L-G14 CLIP] L-E11 viscoelastic compaction (:988-990).
10. [L-G15 HARD, L-G16 HARD] L-E12 Wenzel correction (:1019-1020; :1597-1607); off on served path.
11. [L-G08 ROUTE, L-G09 HARD, L-G10 ROUTE] L-E13 Henderson-Hasselbalch speciation (:1022-1027; :689-710).
12. [L-G18 HARD] L-E14 plasticisation swelling (:1032-1040).
13. [L-G20 HARD] L-E15 confined-pore dielectric and viscosity (:1042; :506-524).
14. [L-G19 SOFT] L-E16 membrane hydrophobicity weight G_wet (:1045-1052).
15. L-E17 hydrated radius, bulk and pore diffusivities, steric radius (:1057-1071).
16. L-E18 prolate ellipsoid axes (:1074; :458-472).
17. [L-G21 HARD] L-E19 dielectric (Born) exclusion (:1084; :635-659).
18. [L-G22 HARD, L-G23 HARD] L-E20 dehydration barrier (:1087; :529-552).
19. [L-NEW-b CLIP] L-E21 Flory-Huggins swelling of membrane resistance (:1089-1090; :722-728).
20. L-E22 Langmuir adsorption and creep (:1091-1092; :730-739).
21. [L-G25 ROUTE] L-E23 mass-transfer correlations (:1103-1105; :741-767).
22. [L-G24 HARD] L-E24 orientation-resolved steric partition (:1108-1109; :581-633).
23. [L-G24 HARD] L-E25 hindrance factors K_d, K_c (:1110; :474-484).
24. [L-G12 HARD, L-G29 HARD] L-E26 Donnan co-ion exclusion (:1113; :661-687).
25. [L-G24 HARD] L-E27 total partition and sieving coefficient sigma (:1114-1116).
26. [L-G28 HARD] L-E28 PSD-weighted reflection; off on served path (:1117-1128).
27. [L-G26 ROUTE, L-G54 HARD] L-E29 concentration polarisation (:1134-1147).
28. [L-NEW-e CLIP] L-E30 osmotic pressure and flux solve (:1131-1155).
29. [L-G27 HARD, L-G54 HARD, L-NEW-g CLIP] L-E31 solution-diffusion parallel pathway (:1162-1169).
30. [L-G27 HARD] L-E32 hindered pore permeability (:1159).
31. [L-G27 HARD, L-G30 HARD, L-G31 CLIP] L-E33 Spiegler-Kedem pore reflection (:1171-1183).
32. [L-G32 HARD, L-G33 SOFT, L-G34 SOFT, L-G35 SOFT, L-G19 SOFT] L-E34 hydrophobic dissolution bypass (:1192-1202); off when hydro_gain = 0.
33. [L-G36 HARD] L-E35 module step update (:1204-1212).
34. L-E36 permeate-averaged passage (:1214-1215).
35. [L-G13 HARD] L-E37 XDLVO adhesion fouling factor (:1224; :1582-1592); off on served path.
36. [L-G37 HARD] L-E38 Hermia cake-filtration time factor (:1230; :1612-1624); off on served path.
37. L-E39 reject gain and fouling multipliers (:1233-1235).
38. [L-G38 HARD] L-E40 defect pathway mixing (:1239-1241); off on served path.
39. [L-G39 HARD] L-E41 overall rejection and sorption breakthrough (:1242-1245; :557-576); off on served path.
40. [L-G40 HARD, L-G41 ROUTE, L-NEW-a HARD] L-E42 effective solubility (:777-790; call :1252); inert on served path.
41. [L-G40 HARD] L-E43 precipitation override (:1251-1258); inert without WS.
42. [L-G42 HARD, L-NEW-c CLIP] L-E44 LSER affinity and passage (:1261-1267; :792-798); inert on served path.
43. [L-G43 SOFT, L-G44 SOFT, L-NEW-d CLIP] L-E45 mechanism bridge and combination (:1270; :800-836); weight 0 for every input (unit error).
44. [L-G45 HARD] L-E46 temperature correction (:1273-1277); numerically zero at default.
45. L-E47 physics output conversion (:1306, :1308).
46. [L-G50 SOFT, L-G51 SOFT] served residual input: L-E48 feature vector (hybrid_rejection.py:196-291).
47. [L-G46 CLIP] L-E49 residual model prediction (hybrid_rejection.py:393-396).
48. [L-G47 SOFT, L-G48 SOFT, L-G49 CLIP] L-E50 gated correction and final clip (hybrid_rejection.py:397-403); returned as prediction with applied_ml_correction, situation_gate and ood_distance (server.py:171-183).

Branches of L0 that are not on the default served point route: the infer branch (server.py:130-169) runs L-E01 to L-E47 with policy infer and returns physics only, plus L-E51 (interval; L-G52 DIAGNOSTIC); the neural branch (server.py:185-228) replaces the whole chain when the hybrid predictor is missing or SMILES is null.

## 5. Gate to equation matrix

Each row is one gate (corrected kind). "Guards" lists the equations whose execution or passage the gate controls. "Routes" lists the route chains in section 4 that cite the gate or its analogue; "C0" and "L0" mean the as-is chains only. Gates named R<k>-G<n> appear in the route sections only, and are not repeated here.

### 5a. V3 gates

| Gate | Kind | Guards (equations) | Routes |
|---|---|---|---|
| V3-G01 | HARD | All of E01 to E89 (override validation, before any equation) | C0 |
| V3-G02 | HARD | E01, E02 and all later equations (identity; GL-01) | R0 to R7 (GL-01); C0 |
| V3-G03 | ROUTE | Status invalid_input, which feeds E69, E73, E84 (GL-01 flag) | R0, R2, R3, R5, R6, R7 (GL-01 entry); C0 |
| V3-G04 | SOFT | E22, E23 and E20 (through ionic confidence) | R2, R3, R6 (GL-06); C0 |
| V3-G05 | ROUTE | E38, E45, E55, E69; coupled zeroing via V3-G48 and V3-G49 (GL-03) | R1 to R7 (GL-03); C0 |
| V3-G06 | HARD | E03 (branch), E05, E55 (GL-04) | R6 step 2 (analogue of R6-G1); C0 |
| V3-G07 | SOFT | E06, E36, E43, E55, and E11 through plastic confidence (GL-06) | R0 to R7 (GL-06); C0 |
| V3-G08 | SOFT | E07, E11; feeds V3-G21, V3-G22 and V3-G24 weights (GL-06) | R0 to R7 (GL-06); C0 |
| V3-G09 | CLIP | E09 | C0 |
| V3-G10 | SOFT | E13, E14 (swelling; fades toward higher predicted rejection) | C0 |
| V3-G11 | CLIP | E14 (pore floor 0.03 nm) | C0 |
| V3-G12 | SOFT | E15, E55; feeds V3-G13, V3-G18, V3-G20, V3-G24 (GL-05) | R1 to R7 (GL-05); C0 |
| V3-G13 | SOFT | E19, E33, E47 to E50, E52, E53, E69 (steric, GL-05 and GL-04) | R2 step 5; R3 step 6; R5 step 6; R6 step 4 (V3-E18); R7 (GL-05); C0 |
| V3-G14 | SOFT | E20 (zeta fallback) | R3 step 9; R6 step 6; C0 |
| V3-G15 | SOFT | E25, E33, E47 to E50, E52, E53 (Donnan magnitude) | R3 step 11; R6 step 9; C0 |
| V3-G16 | HARD | E24 (co-ion branch) | R3 step 11; R6 step 9; C0 |
| V3-G17 | SOFT | E28, E33, E47 to E53 (dielectric) | R3 step 12; R5 step 8 (analogue); R6 step 12; C0 |
| V3-G18 | SOFT | E32, E33, E47 to E53 (dehydration; R3 excludes it) | R6 step 13; C0 |
| V3-G19 | CLIP | E37, E39, E44, E57 (channel bounds, pressure floor) | C0 |
| V3-G20 | SOFT | E58, E61, E69 (pore channel; fades toward higher predicted rejection) | R6 step 16; R7 (pore term); C0 |
| V3-G21 | SOFT | E40, E51, E52, E61, E69 (solution-diffusion) | R1 step 5 (analogue of N22); C0 |
| V3-G22 | SOFT | E51, E52, E59, E69 (hydrophobic bypass; overlap with R4 open) | R4 (channel overlap, open); C0 |
| V3-G23 | SOFT | E51, E52, E60, E69 (defect; never off in practice) | R7 step 4; C0 |
| V3-G24 | SOFT | E54, E77 (clash; upper-tail relaxation) | C0 |
| V3-G25 | SOFT | E56, E57, E69, E77 (consensus attenuation; fades toward lower predicted rejection) | C0 |
| V3-G26 | CLIP | E61 (sum clip) | C0 |
| V3-G27 | HARD | E63, E64, E65 (time branch) | R4 step 3 and R4 GL-06 entry; C0 |
| V3-G28 | SOFT | E64, E65, E69 (sorption; weight 0.20 without time) | R4 step 3 (analogue); C0 |
| V3-G29 | HARD | E66, E67 (registry branch) | C0 |
| V3-G30 | CLIP | E66 (offset clip) | C0 |
| V3-G31 | SOFT | E67, E69, E77 (membrane correction weight) | C0 |
| V3-G32 | CLIP | E67 (passage clamp) | C0 |
| V3-G33 | ROUTE | Status structure_limited via V3-G35, which feeds E69, E73, E84 | R7 step 2 (8.11 guard); C0 |
| V3-G34 | ROUTE | Status structure_limited via V3-G35, which feeds E69, E73, E84 | R7 step 2 (8.11 guard); C0 |
| V3-G35 | SOFT | E69, E73, E84 (status routing: structure factor 0.75; conflict factor 0.60 or 0.65) | R7 step 2; C0 |
| V3-G36 | SOFT | E74, E75, E79, E85 (input completeness; GL-06) | R0 to R7 (GL-06); C0 |
| V3-G37 | SOFT | E70, E71, E75, E79 (OOD; GL-05; mean over 38 features) | R0 to R7 (GL-05); C0 |
| V3-G38 | SOFT | E72, E75 (essential confidence; factor identically 1.0 when floor = 1.0) | R0 to R7 (GL-06); C0 |
| V3-G39 | SOFT | E73, E75 (structure factor) | R7 (GL-05); C0 |
| V3-G40 | SOFT | E78, E79 (upper-tail protection; 0.0 in recorded run) | C0 |
| V3-G41 | CLIP | E76, E79 (raw residual cap) | C0 |
| V3-G42 | CLIP | E80 (final clip; independent path only) | C0 |
| V3-G43 | SOFT | E82, E83, E85 (coupled OOD) | C0 |
| V3-G44 | SOFT | E84, E85 (coupled clash constant 0.65) | C0 |
| V3-G45 | SOFT | E84, E85 (coupled structure constant 0.75) | C0 |
| V3-G46 | SOFT | E85, E87 (coupling strength) | C0 |
| V3-G47 | CLIP | E86, E87 (log-delta limits) | C0 |
| V3-G48 | HARD | E88 (defect_nf zeroed for RO; GL-03) | C0 |
| V3-G49 | HARD | E88 (defect_ro zeroed for non-RO; GL-03) | C0 |
| V3-G50 | CLIP | E88 (override bounds) | C0 |
| V3-G51 | HARD | Construction only (parameter names and bounds) | C0 |
| V3-G52 | HARD | Construction only (independent payload schema) | C0 (independent path) |
| V3-G53 | HARD | Construction only (coupled payload schema) | C0 (coupled path) |
| V3-NEW-a | CLIP | E03 (HH exponent clip at plus or minus 30) | C0 |
| V3-NEW-b | CLIP | E06, E36, E43 (measured contact angle clip to [0,120]) | C0 |
| V3-NEW-c | CLIP | E39 (logD clip at [-3,5]); E44 (logD clip at [-2,5]) | C0 |
| V3-NEW-d | CLIP | E15 (cross-section floor 0.01 nm); E27 (radius floor 0.08 nm) | C0 |
| V3-NEW-e | SOFT | E04, E05, E55 (silent pKa-absent branch; no confidence penalty) | C0 |

### 5b. Legacy gates

| Gate | Kind | Guards (equations) | Routes |
|---|---|---|---|
| L-G01 | ROUTE | Whole L0 chain against the neural fallback (server.py:97, 185-228) | R0 to R7 (GL-07); L0 |
| L-G02 | ROUTE | Infer branch: L-E01 to L-E47 with policy infer, plus L-E51 | L0 (infer branch) |
| L-G03 | HARD | All predict branches (400 on unknown pair; NameError when reference CSV is absent) | L0 |
| L-G04 | HARD | L-E03 onward (identity; absent) | R0 to R7 (GL-01); L0 (absent) |
| L-G05 | HARD | L-E04, L-E05 (volume fallback; unit basis) | R1 to R5 (GL-02); L0 |
| L-G06 | ROUTE | Every None-able input in L-E07 onward (missing-parameter policy) | R0 to R7 (GL-06); L0 |
| L-G07 | HARD | L-E07 to L-E13 (operating bounds raise) | R1 to R5 (GL-02, GL-05); L0 |
| L-G08 | ROUTE | L-E13 (charge source) | R1 to R7 (GL-04); L0 |
| L-G09 | HARD | L-E13 (speciation guard) | R1 to R7 (GL-04); L0 |
| L-G10 | ROUTE | L-E13 (acid or base branch) | R6 step 2 (analogue); L0 |
| L-G11 | ROUTE | L-E09 (lipophilicity source); feeds L-E14, L-E21, L-E22, L-E31, L-E34, L-G17, L-G18 | R2 (logD test); R4 (logD test); L0 |
| L-G12 | HARD | L-E26 (Donnan activation; effectively always on) | R3 (GL-05 xi, GL-04); L0 |
| L-G13 | HARD | L-E37 (XDLVO adhesion; off on served path) | L0 |
| L-G14 | CLIP | L-E11 (compaction; rewrites r_p) | L0 |
| L-G15 | HARD | L-E12 (Wenzel activation; off on served path) | L0 |
| L-G16 | HARD | L-E12 (Wenzel application) | L0 |
| L-G17 | SOFT | L-E48 (ML feature; changes residual) | L0 |
| L-G18 | HARD | L-E14 (plasticisation swelling; GL-04, GL-05) | L0 |
| L-G19 | SOFT | L-E16, L-E34 (membrane hydrophobicity weight; identity at hydro_wet 0) | L0 |
| L-G20 | HARD | L-E15 (confined-pore branch) | L0 |
| L-G21 | HARD | L-E19 (dielectric zero-out; only in the r_s <= self.r_p branch) | R3 step 12 (analogue); L0 |
| L-G22 | HARD | L-E20 (dehydration fit) | L0 |
| L-G23 | HARD | L-E20 (tiny-solvent exemption) | L0 |
| L-G24 | HARD | L-E24, L-E25, L-E27 (steric full exclusion at lambda >= 1) | R2 step 5; R3 step 6; R5 step 6; R6 step 5; L0 |
| L-G25 | ROUTE | L-E23 (Reynolds regime) | L0 |
| L-G26 | ROUTE | L-E29 (trace Freundlich branch) | R2 step 11 (analogue); L0 |
| L-G27 | HARD | L-E31, L-E32, L-E33 (flux threshold) | R1 step 3 (analogue); R2 step 10; L0 |
| L-G28 | HARD | L-E28 (PSD activation; off on served path) | R2 step 7; R7 step 1; L0 |
| L-G29 | HARD | L-E26 (Donnan per-call guards; counter-ion gives 1) | R3 step 11; L0 |
| L-G30 | HARD | L-E33 (sigma short-circuit at 0.9999) | L0 |
| L-G31 | CLIP | L-E33 (exponent overflow guard) | L0 |
| L-G32 | HARD | L-E34 (bypass activation) | L0 |
| L-G33 | SOFT | L-E34 (rigidity gate) | L0 |
| L-G34 | SOFT | L-E34 (size gate) | L0 |
| L-G35 | SOFT | L-E34 (bypass passage weight) | L0 |
| L-G36 | HARD | L-E35 (velocity floor; only gate on the update) | L0 |
| L-G37 | HARD | L-E38 (Hermia time gate) | L0 |
| L-G38 | HARD | L-E40 (defect gate) | L0 |
| L-G39 | HARD | L-E41 (sorption breakthrough gates) | R4 step 2 (analogue); L0 |
| L-G40 | HARD | L-E42, L-E43 (solubility and precipitation activation) | L0 |
| L-G41 | ROUTE | L-E42 (solubility sign branch; acid branch unreachable) | L0 |
| L-G42 | HARD | L-E44 (LSER activation; sentinel test fragile) | R1 step 4 (analogue); L0 |
| L-G43 | SOFT | L-E45 (bridge hydrophobicity scaling) | L0 |
| L-G44 | SOFT | L-E45 (bridge size scaling; unit error gives hard zero) | R1 GL-02 (analogue); L0 |
| L-G45 | HARD | L-E46 (temperature; identity at default) | L0 |
| L-G46 | CLIP | L-E49 (residual cap; inactive) | L0 |
| L-G47 | SOFT | L-E50 (situation gate; GL-05 and GL-06) | L0 |
| L-G48 | SOFT | L-E50 (parameter-confidence gate; inactive in current payload) | L0 |
| L-G49 | CLIP | L-E50 (output clip [0,100]) | L0 |
| L-G50 | SOFT | L-E48 (missing indicators; ML input only) | L0 |
| L-G51 | SOFT | L-E48 (membrane regime feature; ML input only) | R0 to R7 (GL-03 analogue); L0 |
| L-G52 | DIAGNOSTIC | L-E51 (infer warnings; no change to numbers) | L0 (infer branch) |
| L-G53 | DIAGNOSTIC | Served confidence label only (server.py:174-175) | L0 |
| L-G54 | HARD | L-E07, L-E08, L-E29, L-E31 (optional multipliers; identity when None) | L0 |
| L-NEW-a | HARD | L-E42 (S_eff = WS when pH or pKa is None) | L0 |
| L-NEW-b | CLIP | L-E21 (chi clip [0.5, 1.0]) | L0 |
| L-NEW-c | CLIP | L-E44 (affinity clip [0.1, 10]) | L0 |
| L-NEW-d | CLIP | L-E45 (dynamic LSER weight cap 0.99) | L0 |
| L-NEW-e | CLIP | L-E30 (flux floor at zero) | L0 |
| L-NEW-f | CLIP | L-E08 (donnan_screening clip [0,1]) | L0 |
| L-NEW-g | CLIP | L-E31 (logD floored at 0 in K_m) | L0 |

## 6. Code and documentation disagreements, and unresolved items

Code wins in every row of 6a. The disagreement is recorded, not corrected, because this document edits no source or doc.

### 6a. Code versus documentation

| # | Topic | Documentation says | Code does | Where |
|---|---|---|---|---|
| D1 | V3-E03 Henderson-Hasselbalch sign | Equation sheet B.1.1 writes z_eff = z/(1 + 10^(sign(z)(pKa - pH))), whose sign is reversed. For pKa 4, pH 7, z = -1 the sheet gives 0.001 and the code gives 0.999. | HH-consistent form (acid 1/(1 + 10^(pKa-pH)); base 1/(1 + 10^(pH-pKa))). | Equation sheet docs/HeatDraft_Equation_Value_and_Range_Reference.md:60; gated_hybrid_simulator.py:212-215 |
| D2 | SMILES and MW guard outcome | Equation sheet B.13 says the guard sets invalid_input. | V3 raises for an invalid SMILES (gated_hybrid_simulator.py:174-176) and only flags MW mismatch (:235-240, :583-584). | Equation sheet line 147; code as stated |
| D3 | Projection unit | Equation sheet B.4.1 says the workbook column is in Angstrom. | Treated as nm (gated_hybrid_simulator.py:314). Caller-side conversion is outside this file. | Equation sheet; code as stated |
| D4 | Solution-diffusion regime | Route R1 is RO only (G.3 line 699). | NF applicability 0.60 (gated_hybrid_simulator.py:389); MIXED 0.75. | Gap Audit line 699 |
| D5 | Hydrophobic channel default | Error-flow 8.10 (line 743) says default off with low confidence for strongly ionised or large solutes. | V3-G22 is on whenever its weight exceeds 1e-8 (gated_hybrid_simulator.py:147, 401-402). Legacy bypass is off by default (simulate_removal.py:43). | Error-flow line 743 |
| D6 | Fade direction of gates | Gap Audit G.1 and H.1 (GP1, line 771) say low confidence lowers rejection. | V3-G10 and V3-G20 to V3-G23 fade toward higher predicted rejection (zero flux through the channel). V3-G13, G15, G17, G18 and G25 fade toward lower rejection. | Gap Audit line 771; code as stated |
| D7 | Spiegler-Kedem exponent | Engine_Equations_Calibrated (docs/Engine_Equations_Calibrated.md:240) and audit ED-1 (line 73, 228): exponent -(1 - sigma) J/P. | Exponent uses sigma (simulate_removal.py:1177). Hand check at sigma 0.8, J/P 1: code 0.688, documented form 0.420. | simulate_removal.py:1177 |
| D8 | Sigma short-circuit | Equation_Error_Flow section 5.1 (docs/Equation_Error_Flow_and_Gated_Refinement.md): the solution-diffusion path should survive near-unity reflection. | P_SD dropped and R = 1 when sigma >= 0.9999 (simulate_removal.py:1174-1175). | Equation_Error_Flow section 5.1 |
| D9 | Film concentration polarisation | ED-2 (audit line 229): observed-rejection correction with exp(+J/k). | CP applied to the osmotic term only (simulate_removal.py:1148-1151); observed rejection uses R_pore with no CP (:1183). | Gap Audit line 229 |
| D10 | Donnan activation background | ED-6 and GP7 (audit line 233; H.1 line 777): trace feed should not be used as background ionic strength. | Legacy Debye flag uses trace C_feed as I (simulate_removal.py:978-980); infer mode sets C_background = trace C_feed (parameter_resolution.py:199-207; simulate_removal.py:678-683). | Gap Audit lines 233, 777 |
| D11 | Stokes radius basis | Equation sheet B.0.2: r_s from MW/1.20 cm3/mol. | RDKit volume first; MW/density only as fallback (simulate_removal.py:428-438). | Equation sheet B.0.2 |
| D12 | LSER size ratio | Equation_Error_Flow section 5.3 (lines 237 to 251): unit-consistent size ratio. | r_s/(r_p 1e-9) with r_p already in metres (simulate_removal.py:817; r_p at :942). LSER weight is 0 for every input (:833). | Equation_Error_Flow lines 237 to 251 |
| D13 | Calibration file | Docs cite models/calibrated_params.json values (hydro_gain 1.71e-5; hydration_k 0.0332; reject_gain 0.813). | Runtime loads src/calibrated_params.json (simulate_removal.py:403-404), which does not exist, so none of these load. psd_sigma_p and nf_hydro_scale are read by no code. | simulate_removal.py:403-404 |
| D14 | Donnan scale | Equation sheet (docs/HeatDraft_Equation_Value_and_Range_Reference.md:174) lists fitted 2.801. | Default 1.00 (simulate_removal.py:25); V3 0.75 (gated_hybrid_simulator.py:76). Audit B.10 item 7 (line 305) and ED-5 (line 232) say the auto-load is broken. | Equation sheet line 174 |
| D15 | Legacy charge at acids | Henderson-Hasselbalch for acids: ratio 10^(pH - pKa) for z < 0. | z_eff from L-E19 is always at or above 0 (simulate_removal.py:648-649), so acids take the base ratio. Neutral solutes with TPSA above 0 also take it. | simulate_removal.py:648-649, 777-790 |
| D16 | Route R4 logD and tau thresholds | G.3 line 702: logD above 2.0; tau below 5. | Legacy transient starts at effective logP 1.0 and any positive time (simulate_removal.py:562-571). | Gap Audit line 702 |
| D17 | Route R1 vs solution-diffusion gate | G.3 line 699: R1 is RO only. | See D4. | Gap Audit line 699 |
| D18 | Steric saturation status names | scripts/build_thesis_deck.py:1741-1757 lists out_of_domain, REFLECTION_SATURATED, PARALLEL_PATH_SUPPRESSED and other flag names. | None of these is emitted by src/. The code emits STERIC_PARTITION_SATURATED (gated_hybrid_simulator.py:578) and PREDICTION_SATURATED (:581). | scripts/build_thesis_deck.py:1741-1757 |
| D19 | Interval for missing time | Error-flow 8.7 (line 724) requires time, or an interval spanning early adsorption and steady breakthrough. | Steady value returned with a warning (gated_hybrid_simulator.py:525-526; simulate_removal.py:562-563). | Error-flow line 724 |
| D20 | Membrane registry shrinkage | Equation sheet B.12.1 claims shrinkage n/(n + 18). | Not visible in gated_hybrid_simulator.py; the registry is built outside this file. | Equation sheet B.12.1 |
| D21 | Defect evidence | Error-flow 8.8 (lines 726 to 728) requires membrane evidence; 8.10 (line 745) asks for a hierarchical prior. | Constant 0.35 confidence (gated_hybrid_simulator.py:419). | Error-flow lines 726 to 728, 745 |
| D22 | N7 density weight | F.2 line 598: J_v proportional to r^2. | Weight r^4 (simulate_removal.py:1714). | Gap Audit line 598 |
| D23 | N6 hindrance correlation | F.2 line 597: Dechadilok-Deen H and K_c, Renkin and Bowen SHP. | Renkin K_d and Bungay-Brenner-type K_c (simulate_removal.py:480, 483); docstring at :475-476. | Gap Audit line 597 |
| D24 | Wenzel-corrected angle | Physics uses the corrected angle. | ML features use the raw angle (hybrid_rejection.py:197, 241). The two paths disagree. | hybrid_rejection.py:197, 241 |
| D25 | Trainer versus simulator gate | scripts/train_independent_gated_hybrid.py:227-258 re-implements the residual gate. | Trainer takes an unguarded mean of essential confidences (:239-243), giving NaN when none is active; the simulator returns 0.0 (gated_hybrid_simulator.py:741). Other terms match. | Trainer lines as stated |
| D26 | Served versus training inputs | Training passes about 20 more inputs (scripts/train_hybrid_residual.py:150-190). | Served point route passes 10 conditions (server.py:102-129). The residual was trained with sorption, time, Wenzel, XDLVO, precipitation, LSER and logD gates live, which are off in the served point prediction. | server.py:102-129 |
| D27 | Hydrophobic gate and bypass default | Equation_Error_Flow section 5.2: bypass default off. | Off only if the payload sets hydro_gain to 0. | simulate_removal.py:43 |
| D28 | Legacy L-E19 zero-out | Inventory said both branches were identical and redundant. | Zero-out sits only in the r_s <= self.r_p branch (simulate_removal.py:650-657); not redundant. | simulate_removal.py:650-657 |
| D29 | Route R7 trigger | G.3 line 705: lambda above 1.2 after PSD. Error-flow 8.11 (line 760): two of four saturation tests. | V3 status uses phi_steric below 1e-4 and R_physics above 99.5 (gated_hybrid_simulator.py:577-585). Three different triggers. | Gap Audit line 705; error-flow line 760 |
| D30 | Route R2 and R3 steric application | Error-flow 8.12 (line 773) applies steric for every row. | G.3 gates R2 by route. | Error-flow line 773; Gap Audit line 700 |
| D31 | Solution-diffusion gate form | Error-flow 8.12 (line 785) skips the equation when the gate is off. | V3 computes sd_raw and multiplies by the gate weight at line 397. | Error-flow line 785; gated_hybrid_simulator.py:392-397 |
| D32 | Citation of the 8.11 cut-offs | An earlier draft cited the 8.11 cut-offs to equation sheet line 147 (B.13). | That line gives 1e-4, 99.5 and 0.25 only, as the route verifier read it. The 0.9999 sigma test and the two-of-four rule are at Equation_Error_Flow lines 754 to 760. | Equation sheet line 147; Equation_Error_Flow lines 754 to 760 |

### 6b. Unresolved items

These are open. Each one either blocks a gate from being evaluated or changes a value the chains depend on. Items labelled U1 to U10 are the legacy inventory's own unresolved list, not Gap Audit sections.

1. Payload values not read (U1). The joblib files (models/independent_gated_hybrid.joblib, models/coupled_gated_hybrid.joblib, models/hybrid_residual_model.joblib) were not opened. Gate behaviour depends on residual_gate_floor, correction_cap, upper_tail_residual_protection, residual_algorithm, coupling_strength, log_delta_limits, feature bounds, physics_parameters and membrane_registry. The recorded run records floor 1.0 (results/independent_gated_hybrid_results.json:323), protection 0.0 (:325) and cap 60.0 (:326). Whether the deployed payloads match is not verified.
2. ML model class. Deployed model classes are not visible in source. Only trainer candidates are readable (scripts/train_independent_gated_hybrid.py:208-215; scripts/train_coupled_gated_hybrid.py:36). The equation sheet B.14.1 says Extra-Trees; not verified.
3. Units. min_projection_nm is treated as nm (E15), while the equation sheet says Angstrom (B.4.1). zeta (mV) and I (mM) enter rho (E23) with no conversion, and the origin of the 0.37 factor is not stated in the code. C_feed has no stated unit (E35). Legacy U2: RDKit ComputeMolVolume units are unverified (believed A^3 per molecule); if so, simulate_removal.py:438 gives r_s about 1.18 times the geometric value. U4: units of delta_gs_m are inconsistent (simulate_removal.py:983, 1589, 1591; training column in J m-2). U5: Langmuir units (simulate_removal.py:730-739) are mol/m3 for C and mg/g for q_max. U6: Freundlich constants n_F 1.5 and K_F 0.5 (simulate_removal.py:1141-1142) have no stated units or source.
4. Silent defaults with no warning or confidence term: V3 pore radius 0.40 nm (gated_hybrid_simulator.py:242), pressure 10 bar (:243), pH 7.0 (:244), C_feed 0.05 (:377), solute_charge_is_effective True (:258). Legacy instance defaults for r_p, P_0 and X_d come from an operating dict (:260, :271, :274) that was not inspected. U7: hidden defaults read through dict.get outside DEFAULT_PARAMS and the bounds tables: dielectric_polymer 4.0 (simulate_removal.py:511, 515), visc_pore_max 3.0 (:512, 521), diel_decay_nm 0.3 (:517), visc_decay_nm 0.2 (:520), dehyd_scale 1.0 (:544), breakthrough_tau 60 (:570), default_ionic_strength_mM 10 (:681).
5. Coupled caller overrides. The base run (gated_hybrid_simulator.py:828) uses caller equation_parameter_overrides, but the final run (:875) replaces them with the coupled overrides. Whether that is intended is not settled.
6. Trainer copy. Equivalence checked for ood, structure factor, completeness, tail protection and raw cap; the NaN branch differs (D25). Full equivalence not confirmed.
7. Route layer. No R0 to R7 selector, no GL-07 route condition, no R<k>-G<n> gate ids and no softmax exist in code. Only V3-G05 and L-G01, L-G02 and L-G06 approximate routing. The G.5 logit definitions are not restated in the audit text used here.
8. Gate IDs for gates with no GL match: V3-G10, G22, G23, G24, G25, G29 to G32, G40, G44, G45 are assigned to GL-03, GL-05 or GL-06 by this document. These mappings are the team's decision.
9. GL-01 intent versus code. V3-G03 flags a MW mismatch and status invalid_input is not read by any ML factor, so a mismatched row is neither blocked nor attenuated. Whether it should be HARD, or attenuated, is a team decision.
10. Served route. The served point route cannot run from this checkout: heatdraft_reference_database CSV, power_transformer.pkl, label_encoders.pkl, feature_names.pkl, best_final_model.pth and optuna_tuning_history.db are absent (repo-wide find; server.py:33-36 fail, so ref_df is unbound and server.py:72 raises NameError). The hybrid loader path is CWD-relative (hybrid_rejection.py:346) while the joblib is under models/. Live behaviour in deployment is unverified (U3).
11. Infer-branch resolver internals (U9) were not read: _reference_value and _estimated (parameter_resolution.py:221-226), the priors in models/parameter_priors.json beyond the membrane_type lane, and sample(). Which infer defaults become active depends on them.
12. Numerical behaviour not executed (U10). RDKit is not installed in the inventory environment, so the RDKit-dependent values and the LSER unit error were derived by reading arithmetic. The train and serve input skew is established by reading source only.
13. Lines not verified at line level in the legacy inventory: L-E48 feature list (hybrid_rejection.py:196-291), L-E49 hyperparameters, L-E51 interval (simulate_removal.py:1351-1420), and the feature line references for L-G50 and L-G51.
14. Latent state. hybrid_rejection's parameter-confidence gate reads simulator._last_parameter_resolution, which infer calls set (simulate_removal.py:395) and only init resets (:224). A later legacy predict could read stale inferred values if confidence_parameters is set. Inactive in the current training payload.
15. Route thresholds not in source: OOD_MAX, the 40-point width cut, the tier cut-offs T0 to T3, and the route logits (G.5).
16. Route priority. No priority rule for the overlaps in section 3d.
17. Membrane registry. The V3 registry is not read. No sigma* (N7), IEP (N11) or L_p (N14) keys exist in models/parameter_priors.json. Pore dielectric eps* for R3 and R6 is not established (legacy eps_pore at simulate_removal.py:22 does not reach the RO path, ED-4).
18. PFAS. Head-group pKa source, the CMC coefficients a and b (N30), whether Ca2+ is in any PFAS corpus (N31), and how f_mono enters the passage.
19. NF split. MWCO is not read by V3; legacy MWCO correlation is disabled (simulate_removal.py:1010-1011). The tight and loose NF split cannot be applied.
20. Infer-mode C_background. Trace-feed ionic strength in infer mode (parameter_resolution.py:199-207) over-excludes co-ions (R3 open question example: rho about 370, Phi_D about 1.4e-3 for abs(z) = 1).
21. Sorption time forms. V3 uses a fixed 0.35 discount; legacy uses R_obs(t) with a logD-scaled tau; N26 is implemented in neither.
22. Hydrophobic channel overlap with R4 (section 4.5) and whether R4 uses the V3 hydrophobic gate or the legacy bypass.
23. Defect-only versus bypass pathways in R7 (section 4.8, step 5).
24. Served status. The served route returns no status; V3 status is not part of the served output.

## 7. Verification log

### 7a. Verifiers

- Inventory verifier: present. It checked 247 items and confirmed 228. Items it did not confirm at line level: legacy L-E48 feature list, L-E49 hyperparameters, L-E51 interval, and the feature line references for L-G50 and L-G51. Those rows keep their PARTIAL status in section 2b. The tier-concept absence was not grepped by the inventory verifier; the route verifier confirmed that no "tier" appears in src/*.py, and this document relies on that.
- Route verifier: present for all three groups (3 of 3). Group 1 covers R0, R1 and R4. Group 2 covers R2, R3 and R5. Group 3 covers R6 and R7. No verifier was missing.
- Not verified by any check: the deployed joblib payloads (section 6b item 1); RDKit-dependent numbers, because RDKit was not importable in the verification environment; and the served legacy numeric behaviour, which was derived by reading arithmetic.

### 7b. Inventory corrections applied

Each correction below is applied in sections 1, 2 and 5. Kind counts for V3 after correction, as stated by the inventory verifier: HARD 11, ROUTE 4 (V3-G03, V3-G05, V3-G33, V3-G34), SOFT 28, CLIP 10, DIAGNOSTIC 0. The new V3 gates add four CLIP and one SOFT (V3-NEW-e).

| # | ID | Field | Was | Now | Evidence |
|---|---|---|---|---|---|
| 1 | V3-G03 | kind | DIAGNOSTIC | ROUTE (status override removing ML attenuation for rows that would be structure_limited or mechanism_conflict) | gated_hybrid_simulator.py:239-240, 583-584, 743-748, 845-850, 660-661 |
| 2 | V3-G33 | kind | DIAGNOSTIC | ROUTE (status contributor; with G34 sets structure_limited, factor 0.75) | :577-579, :585-586, :743-744, :848-849 |
| 3 | V3-G34 | kind | DIAGNOSTIC | ROUTE (status contributor; with G33) | :580-582, :585-586 |
| 4 | V3-E74 | notes | only path for missing inputs to reach ML | only attenuation path; fallback values still reach ML directly | :646-650, :686-698 |
| 5 | V3-E06 | notes | unknown membrane maps to 0.5 | missing contact angle (any membrane) maps to 0.5 | :271-278 |
| 6 | V3-G12 | controls | feeds G13, G18, G20, E55 | also feeds the clash gate V3-G24 (min of logD and geometry confidence) | :448-451, :325, :365, :387, :462 |
| 7 | V3-G44 | inactive behaviour | conflict row that is also structure_limited gets 1.0 | status is single-valued; structure_limited outranks, so clash_c 1.0 and struct_c 0.75; 0.65 applies only to pure mechanism_conflict | :583-588, :845-850 |
| 8 | V3-NEW-a | gate | not inventoried | CLIP in E03: HH exponent clipped to plus or minus 30 | :212-215 |
| 9 | V3-NEW-b | gate | in G07 text only | CLIP: measured contact angle clipped to [0, 120] degrees | :276 |
| 10 | V3-NEW-c | gate | not inventoried | CLIP: logD clipped to [-3, 5] in E39 and [-2, 5] in E44 (asymmetry is in the code) | :393, :412 |
| 11 | V3-NEW-d | gate | not inventoried | CLIP floors: cross-section 0.01 nm (E15); radius 0.08 nm in dielectric denominator (E27) | :314, :357-358 |
| 12 | V3-NEW-e | gate | not inventoried | SOFT silent branch: pKa absent gives pka_proximity 0; no confidence penalty | :263-269 |
| 13 | L-E19 and L-G21 | notes and condition | both branches identical; redundant | zero-out sits only in the r_s <= self.r_p branch; L-G21 condition is r_s < 0.25 nm AND z = 0 AND r_s <= self.r_p | simulate_removal.py:650-657 |
| 14 | L-E31, L-E32 | evaluation order | E31 before E32 | E32 (:1159) before E31 (:1162-1169); no value effect | :1159, :1162-1171 |
| 15 | L-E35 | gate IDs | [L-G27, L-G36] | [L-G36] only; the update runs for every step outside the J_w branch | :1157, :1204-1212 |
| 16 | L-E42 | formula and notes | acid branch unreachable | bug is wider: z_eff is above 0 for any TPSA above 0, so neutral solutes also take the base ratio; missing pH or pKa returns WS (not in the earlier inventory) | :648-649, :777-790, :782-783 |
| 17 | L-G17 | kind | DIAGNOSTIC | SOFT (ML input; changes the residual and so the output) | :1008, :1296; hybrid_rejection.py:288, :393-403 |
| 18 | L-G21 | condition | r_s < 0.25 nm and z = 0 | see row 13 | :650-654 |
| 19 | L-G50 | kind | DIAGNOSTIC | SOFT (ML input only; acts through residual) | hybrid_rejection.py:251-254, 262-263, :393-403 |
| 20 | L-G51 | kind | DIAGNOSTIC | SOFT (ML input; membrane_is_ro feature acts through residual) | hybrid_rejection.py:85-93, 246, :393-403 |
| 21 | L-NEW-a | gate | not inventoried | HARD: if pH or pKa is None, S_eff = WS | :782-783 |
| 22 | L-NEW-b | gate | notes only | CLIP: swelling = clip(chi, 0.5, 1.0) | :728 |
| 23 | L-NEW-c | gate | not given | CLIP: affinity clipped to [0.1, 10] | :798 |
| 24 | L-NEW-d | gate | not given | CLIP: dynamic LSER weight capped at 0.99 | :833 |
| 25 | L-NEW-e | gate | not listed | CLIP: J_w = max(0, NDP/(mu R_m)) | :1152 |
| 26 | L-NEW-f | gate | not given | CLIP: donnan_screening clipped to [0,1] before scaling X_d | :957-958 |
| 27 | L-NEW-g | gate | not given | CLIP: logD floored at 0 in K_m | :1162 |

### 7c. Route-check issues and resolutions

Issues are grouped by route group. "Applied" means the correction is already in sections 2 to 6 of this document. "Open" means the issue is carried to section 6b.

Group 1: R0, R1, R4

| Issue | Resolution |
|---|---|
| Gate and equation ids such as V3-G02, V3-G13, L-G26, L-E17, PROP-R4-1 do not exist in the repo. | The inventory labels are used as code-side ids and named as inventory labels. R<k>-G<n> names and audit N-numbers are used for route gates and equations. Code locations stay in the notes. Applied. |
| R0 step 1 said membrane-class prior values are not in the repo. | Refuted. models/parameter_priors.json has a membrane_type lane with NF and RO entries. Status changed from MISSING to PARTIAL: interval machinery exists, but there is no gate-triggered abstention. Applied. |
| R0 GL-01 cited error-flow line 445 for MW tolerances. | That line gives no numbers. The only numbers are in code (20 Da and 10 percent, gated_hybrid_simulator.py:239). Applied. |
| "Chem.AddHs(None) raises" (simulate_removal.py:420-421). | Confirmed by running RDKit in the verifier environment (ArgumentError). Applied. |
| Reference CSV absent, so ref_df is undefined at server.py:72. | Confirmed by ls and find over the repo. Applied. |
| Mean (not worst-feature) OOD. | Confirmed (gated_hybrid_simulator.py:734, over 38 features). Applied. |
| No tier in code. | Confirmed (no "tier" in src/*.py). Applied. |
| R1 step 5 said V3 computes sd_raw before the gate, so gate order is violated. | Refuted as an ordering claim: the sd gate weight is computed at line 390, before sd_raw at 392. The real divergence is SOFT versus HARD (line 397 multiplies the output; error-flow 8.12 line 785 skips the equation). Applied. |
| N25 status PARTIAL. | Changed to MISSING: physics uses Stokes-Einstein (simulate_removal.py:1057-1063), which the audit lists as what N25 replaces. Wilke-Chang helper has one caller, not on the physics path. Applied. |
| McGowan helper cited at simulate_removal.py:1658. | Corrected: line 1658 is inside lser_rejection (defined at 1645-1661), which has zero callers. Applied. |
| CP penalty cited to equation sheet B.5. | Corrected: B.5 is Donnan; the CP penalty is B.7.2 (equation sheet line 107). Applied. |
| ED-1 defect row cited at audit line 299. | Both 228 and 299 are valid; 228 is the defect row. Applied. |
| Osmotic term uses trace solute only (simulate_removal.py:1149-1150). | Confirmed. Added: the sigma in NDP is the solute reflection (:1151), not the salt reflection. Applied. |
| Spiegler-Kedem hand checks. | Confirmed: sigma 0.8, J/P 1 gives 0.688 (code) and 0.420 (documented). ED-1 example gives 0.92 and 0.48. Applied. |
| Legacy size ratio double conversion. | Confirmed (simulate_removal.py:438, 942, 817); about 1e9 too large; LSER weight 0. Applied. |
| 0.1 cut appears only in the legacy plasticisation test. | Confirmed (simulate_removal.py:1032). Applied. |
| V3-G13 at line 324 and V3-G18 at line 362 do not exist as gates. | Those lines are the steric and dehydration applicability terms. Replaced by a description. Applied. |
| Substring regime test (RO before NF). | Confirmed (gated_hybrid_simulator.py:198-205). A weakness, not a refutation. Applied. |
| N23 coefficients, clip and sentinel. | Confirmed (simulate_removal.py:796, 798, 794-795, 1263). Applied. |
| Constants for N4, N24, N3 and V3 defaults. | Verified at the stated lines. ED-2 sign: the e^(+J/k) form equals N3. Applied. |
| R4 GL-06 infer-path claim that the resolver fills 60 minutes at confidence 0.20. | Refuted for this checkout: reference lanes run before the theory prior (parameter_resolution.py:222-224), and the membrane_type lane gives 10.0 min (NF) and 51.71 min (RO). Applied. |
| Served route never passes time. | Confirmed (server.py:102-129; hybrid_rejection.py:188). Added: merged_hybrid_model.joblib has policy infer (scripts/train_merged_hybrid.py:75) but is not loaded by default (hybrid_rejection.py:346). Applied. |
| R4 "interval only" for contributes_to. | Refuted for the time-present path, which produces a point. Only the time-missing path is an interval case in the spec. Applied. |
| R4 step 2 "no Langmuir q". | Refuted: Langmuir form at simulate_removal.py:725-739. N26 stays PARTIAL. Applied. |
| R4 GL-02 cited a time-unit rule in error-flow 7.2. | Error-flow 7.2 covers D and concentration only. Applied. |
| R4-G1 names the parameter logp. | The gate tests effective_logp, which equals logD only when log_d is supplied (simulate_removal.py:964-969). Applied. |
| N27 missing inputs: "F.6 line 637 names all". | Line 637 names only A_m and feed volume. m_mem and q_max are named at line 638. Applied. |
| Legacy tau conflated with t_bt. | Separated: legacy tau is an exponential time constant (simulate_removal.py:570-571). Applied. |
| V3 breakthrough 90, bounds 5 to 1000, discount 0.35. | Confirmed (gated_hybrid_simulator.py:85, 112, 530). V3 sorption also multiplies contact affinity (:522). Applied. |
| V3 hydrophobic gate on above 1e-8; legacy bypass off by default. | Confirmed (gated_hybrid_simulator.py:147, 401-402; simulate_removal.py:43). Applied (D5). |
| Engine scope: server imports only the legacy wrapper; V3 class has no caller in src. | Confirmed. Applied in sections 4.2 and 4.9. |
| Default served loader path is relative. | Noted (hybrid_rejection.py:346). Applied (6b item 10). |

Group 2: R2, R3, R5

| Issue | Resolution |
|---|---|
| V3 gate ids cited (V3-G06, G08, G13, G16, G17) not in repo; L-G24, L-G25, L-G26, L-G28 likewise. | Chain gate ids use inventory labels with file:line (steric_gate at gated_hybrid_simulator.py:325; donnan_gate :342; dielectric_gate :354; dehydration_gate :365; same_sign :344; speciation default :258; legacy flag_donnan_active simulate_removal.py:980; lambda cut :477-478; Re regime :750; C_z < 1e-3 :1139; sigma_p > 1e-9 :1117). Applied. |
| Equation labels E03, E08, E18 and others not defined in repo or docs. | Chain-local. Replaced by Gap Audit N-numbers (F.1 to F.9) and file:line. Applied. |
| Gap Audit citations U3, U6, U7, U8 do not exist (the audit has no U-section). | Audit cites replaced: U7 maps to Gap Audit B.7 line 255 for dehyd_scale; U6 maps to B.7 line 254 and the #77 row at line 98; U8 maps to G.2 line 692 and Appendix 2 line 1029; U3 is supported by Glob (no reference CSV), cited as that check. The legacy U1 to U10 items used in section 6b are the legacy inventory's own list. Applied. |
| Counter-ion enrichment cited to B.5 at Gap Audit line 216 (the CP row). | Corrected: statement is at F.3 N12, Gap Audit line 608; code at simulate_removal.py:684-687. Applied. |
| N18 at Gap Audit line 618. | Line 618 is the table separator; the row is at 619. Applied. |
| R2 route condition cited :688 and :690 as the abs(zbar) and logD thresholds. | abs(zbar) 0.1 is at :686, logD 2.5 at :688, and :690 is the NF split. Applied. |
| server.py:98 fills a missing MW with 200 Da silently. | Conditional: returns 200 only when the key is missing or the value is falsy. A NaN passes through, so C_feed is NaN (server.py:102-103). Applied. |
| pKa "passed but has no effect" too strong. | With the workbook charge present, pKa is inert (simulate_removal.py:1024-1025); with the charge missing, Henderson-Hasselbalch applies (:1022-1023). Applied. |
| Infer mode derives ionic strength from trace C_feed (ED-6 returns). | Confirmed (parameter_resolution.py:199-207; simulate_removal.py:678-683). The 10 mM prior statements hold for legacy mode only. Quantified in section 4.4. Applied. |
| V3 MW mismatch described as diagnostic-only. | Named: guard at gated_hybrid_simulator.py:240, status invalid_input at :583-584; structure gate 1.0 and the number is still returned (:619). Applied. |
| V3 input_completeness_gate not listed as GL-06 evidence. | Added (gated_hybrid_simulator.py:686-698, applied at :749-751). Applied. |
| R2 GL-05 said lambda >= 1 is a hard cut to zero exclusion. | Inverted. Lambda reaching 1 gives Phi_s = 0 and sigma = 1, so R_pore = 1 (full reflection). V3 fades steric exclusion for lambda above 2.5. Applied. |
| N1 step order and sigma. | sigma is computed at simulate_removal.py:1114-1116 before the Picard loop (:1151). The sigma_salt versus solute deviation is recorded. Applied. |
| N33 is circular with J_w. | Recorded as an outer iteration. Applied. |
| No diffusivity step in any route. | D_inf added as a flagged prerequisite (N25 and N34; F.5 line 631; F.9 line 660). Applied. |
| R2 step 4 gate was GL-05. | Changed to R2-G1 (asphericity above 1.5, F.2 line 599). Applied. |
| R2 step 3 gate was GL-06. | Changed to R2-G3 (at least 8 neutral rows per membrane, F.9 line 659; shrink to class value). Applied. |
| N1 A "cannot differ by membrane". | Stated correctly: R_m is one value, but R_m_swollen varies with logP by up to 2x (simulate_removal.py:728, 1089-1090). Applied. |
| ED-7 alpha and creep inert. | Confirmed (Pe_rot about 2.4e-7 at b = 0.3 nm). Applied. |
| Tortuosity "not used by N13". | True only for the closure; tortuosity is live in the legacy SKK denominator (simulate_removal.py:1159). Applied. |
| Debye constant 9.62 "matches N17". | Immaterial difference (9.71 legacy, 9.61 from 0.304); stated. Applied. |
| R3 steps 8 to 10 order: N10 before N9. | Reordered: N9 first (its existence decides whether N10 runs). Applied. |
| donnan_scale 2.801 in docs versus 1.00 in code. | Open (section 6a D14; section 4.4 open questions). |
| R3 counter-ion Phi_D^-1 above 1 pushes Phi_tot above 1. | Spec issue, not live: code returns 1 (simulate_removal.py:687). Applied. |
| "0.37 is unresolved" in the audit. | Wording corrected: the audit calls it a free factor (F.3 line 605). Applied. |
| N6 status. | PARTIAL kept: Renkin and Bungay-Brenner substitute in the same slot; no 0.95 cut. Applied. |
| N9 gate. | Code gate is abs(z) below 1e-6 (simulate_removal.py:674), not abs(z) above 0.05. Served path does not pass delta_m. Applied. |
| N15 status. | PARTIAL kept; V3 heuristic substitute; z_rms not represented for R5. Applied. |
| N7 served status. | Present but off on served path (parameter_resolution.py:60; server.py:102-129). Applied. |
| N13 algebra. | Verified: with K_c Phi = 1 - sigma, N13 reduces to the R_int form. Applied. |
| R5 GL-03 treats RO as allowed. | Open (section 4.6 open questions). |
| R2 and R5 overlap omitted. | Added to both chains and section 3d. Applied. |
| Gate kinds missing for most gates. | Added: V3 steric, Donnan, dielectric and dehydration gates are SOFT; V3-G03 MW guard is ROUTE after correction; legacy sigma clip is CLIP; flag_steric_breakdown is DIAGNOSTIC in the flag sense but feeds the ML residual (see row 17 of 7b); GL-06 at T0 to T2 widens, never multiplies. Applied. |
| R5 step 2 gate was GL-04. | Changed to GL-07 (f_zw is the route condition). Applied. |
| Verified and kept: LSER bridge inert; V3 mean OOD over 38 features; legacy situation gate mean and residual-only; served predictor is legacy; no router or abstain code; gated_hybrid_simulator.py imported only from scripts/; pKa2 is ML-only; membrane_type not passed to physics; MWCO disabled; Gauss-Hermite nodes and weights; Sherwood coefficients; V3 constants. | Kept as stated in sections 1 to 4. |

Group 3: R6, R7

| Issue | Resolution |
|---|---|
| Gate ids V3-G06 and similar not in repo; equation ids E03, E08 and others chain-local. | Inventory labels and file:line used; N-numbers used for route equations. Applied (same as group 1). |
| R6 step 10 cited G.7 step 3 at line 760. | Corrected: the registry step is G.7 step 2 at line 758. Applied. |
| HH sign formula cited to B.3 to B.5. | Corrected: equation sheet line 60 (B.1.1); sign inverted in the sheet, correct in code. Applied (D1). |
| 8.11 cut-offs cited to equation sheet line 147. | Corrected: error-flow lines 754 to 760 (D32). Applied. |
| R7 "84.3 percent" recovery figure. | Unsourced; removed. Arithmetic: 0.322 times 0.1568 = 0.0505, so about 94.9 percent for the defect term alone. Applied. |
| Ca2+ present at 96 to 97 percent in the Tomsovic corpus. | Overstated: Gap Audit line 437 reports "cations 96-97 percent" without naming Ca2+. Applied (section 4.7 open questions). |
| Null SMILES on_fail. | For null SMILES the served route never reaches the legacy engine (server.py:97, 185). Applied. |
| R6 GL-04 pH-missing branch. | Removed: pH defaults to 7.0 (gated_hybrid_simulator.py:244), so it cannot be missing. Only a missing pKa triggers nominal_unresolved (:210). Applied. |
| R6 step 3 gate named as a tier gate. | Corrected: the Debye and overlap step runs ungated; the 0.30 fallback is an input confidence. Applied. |
| R6 steps 15 and 16 used S as the pore term. | Corrected: pore_raw_base also has pressure drive, CP and wetting, and high-rejection attenuation applies (gated_hybrid_simulator.py:383-386, :468-473). Applied. |
| Dehydration missing from the R6 product. | Added as step 13 (gated_hybrid_simulator.py:371-374). Applied. |
| Micelle "partial" label. | Clarified: handbook-coverage label at Gap Audit B.8 row 14 (line 275); no code implements micelles. Applied. |
| MWCO read by V3. | Not read; legacy MWCO correlation disabled (simulate_removal.py:1010-1011). Applied. |
| R7 step 1 gate order: PSD before route test. | Reordered: GL-07 first, then R7-G1, then the PSD. Applied. |
| R7 step 1: legacy psd_weighted_sigma described as a simplified N7. | Corrected: it returns N7's own expression; deviations are the r^4 weight and the Ferry sigma_i. Applied. |
| R7 step 5 as PARTIAL (legacy blend). | Changed to MISSING: the blend keeps the selective passage and is off on served rows; no defect-only rule exists in either engine. Applied. |
| R7 combination claims saturation leaves essentially the 0.322 f_def term. | Refuted: pore_applied keeps geometry confidence and steric domain (gated_hybrid_simulator.py:387-388, :322-326); steric passage is at least 0.43 with the 0.58 fallback. Applied. |
| R7 live status incomplete (pore term sets a floor; two flags needed; stored outputs). | Expanded. Stored outputs: 0 structure_limited rows; 81 and 108 mechanism_conflict rows. Applied. |
| R7 threshold arithmetic and the membrane logit shifts. | Threshold arithmetic confirmed (1.74 and 3.57). Logit shifts are hand calculations from :549-558 and :530-531, not executed; stated as such. Applied. |
| Steric exponent 2.0 assumed in the R7 threshold. | Not recorded in the results JSON; flagged. Open. |
| R7 GL-04 and GL-07 statements; status-as-diagnostic. | Confirmed. Applied. |
| R7 step 4: 0.322 and gate-active test. | Confirmed (gated_hybrid_simulator.py:147, 419-420). Applied. |
| Trained-run values quoted in R6 and R7. | Confirmed at results JSON lines 21 to 33. Applied. |
| Thesis deck status names. | Confirmed (D18). Applied. |
| N29, N30, N31 absent; N30 coefficients absent; no sigma, IEP or L_p keys. | Confirmed. Applied (section 6b item 17 and 18). |
| Legacy hindrance, Born, Donnan, PSD nodes and defect blend. | Confirmed at the stated lines. Applied. |

### 7d. Notes on IDs and citations

- The V3-G and L-G labels in sections 1 to 5 are inventory labels. They are not present in repository source, and the verifier searched for them and found no match. Every label is paired with a file:line.
- Route gate kinds (R<k>-G<n>) are assigned in section 4 from each gate's on-failure behaviour, as the legend states.
- Route equation statuses are as verified. Inventory equation statuses are assigned by this document, as the legend states.
- Equation sheet and Gap Audit line numbers are those verified in the route check. Where the check corrected a citation, the corrected citation is used.

# HeatDraft — Master Technical Report

### Automated Contaminant Removal-Rate Prediction for Nanofiltration and Reverse-Osmosis Membranes
### A Complete Account of the Data Audit, Four Modelling Architectures, the Failures Between Them, and the Validated Result

---

**Document type:** Consolidated end-to-end project report (thesis-grade)
**Project codename:** HeatDraft
**Workspace:** `F:\heatdraft local`
**Repository:** `https://github.com/AAP16403/heatdraft-local`
**Report compiled:** 22 September 2026
**Development window covered:** 19 February 2026 to 25 August 2026 (22 commits)
**Status of the science:** research architecture accepted; statistical promotion to production **false**

---

## How to defend this — anticipated questions from the committee

The questions below are not softballs. They are drawn directly from the numbers and admissions
already in this report — a skeptical committee member reading closely would ask exactly these.
Each answer is honest: where the true answer is a limitation rather than a clean rebuttal, the
answer says so plainly, because a rehearsed non-answer will be caught immediately in a defense.

### Movement I — Foundations

**Q1. The contradiction scrubber deleted 383 rows (25.5% of the workbook) using only SMILES and
rounded pore radius. The corrected rule holds nine fields constant instead of two. How do you know
the *new* rule isn't hiding its own, more subtle blind spot?**
You don't know that with certainty, and the report doesn't claim otherwise. The condition-aware
rule only controls for the fields the audit thought to check — membrane identity/type, pore
radius, pressure, pH, concentration, time, temperature, reference. If some other uncontrolled
variable (e.g. undocumented ionic strength, or a stirring/cross-flow difference the workbook never
recorded) is producing apparent contradictions, the new rule would treat that variation as
"legitimate" when it might not be. This is exactly why §5.2 flags that 16 compound names still map
to multiple structures and the full entity-resolution contract is *specified but not implemented*
(§22.1, limitation 2). See §5.3, §5.7.

**Q2. Fifty-nine rows were quarantined for MW mismatch, using a tolerance of >5 g/mol and >5%
relative difference. Couldn't a wrong-structure row that happens to have a similar molecular
weight to the correct compound pass straight through this guard?**
Yes. The identity guard only catches gross errors — it cannot distinguish a correct structure from
an incorrect one of near-identical mass (e.g. a positional isomer, or the wrong member of a
homolog series). The 16-name/multiple-structure finding in §5.2 is direct evidence that this class
of error exists in the workbook; the guard as built cannot fully close it, and the report says the
entity layer that would close it is not fully implemented (§22.1, limitation 2).

**Q3. Ionic strength isn't even a column in either dataset — you fill it with a flat 10 mM prior
everywhere. How physically meaningful can Donnan exclusion be under that assumption?**
Limited, and the report says so directly (§22.1, limitation 3; §22.2). The honest complication is
that this weakness is partly *masked* rather than fully testable: §13.5 shows that reducing Donnan
strength by 90% changes failed-cohort MAE by only 0.003 points, because the steric term has
already collapsed the total partition factor near zero. That means the current data can't cleanly
show how much the ionic-strength assumption actually costs — the multiplicative structure hides it
behind a bigger, unrelated defect. This is stated as an open problem, not a solved one.

**Q4. Why should band-stratified MAE (§2.4, §20.2) be trusted over the aggregate number — isn't
splitting into bands just a way to keep the story favorable once the aggregate MAE stopped looking
good?**
The banding is not introduced after the fact to rescue a bad number — it originates in §2.4/§7.3,
before any gated architecture existed, because the very first ML pipeline (Architecture 1a) scored
1.31 MAE in the high band while being wrong in the dangerous direction 57% of the time on the low
band. That said, the honest caveat cuts both ways: band-stratification also happens to be the
frame that makes the coupled V3 architecture look best (§20.2), and the saved legacy hybrid looks
worst by that same frame despite having the best aggregate MAE and within-±20 share (§20.1). Both
framings are reported side by side specifically so neither can be presented as the whole truth.

### Movement II — The four architectures

**Q5. `hydro_gain` sat at exactly 0.00 for the entire life of the legacy physics engine (§9.2, row
22). If the hydrophobic bypass pathway was multiplied by zero the whole time, how do you know it
matters at all rather than being dead code retroactively justified after the fact?**
This is a fair challenge, and the honest answer has two parts. First: as shipped, the pathway
*never* affected a single legacy prediction — it is factually dead code in that model. Second: the
counterfactual sweep in §13.5 (Defect 2) shows that setting `hydro_gain = 0.001` post hoc improves
MAE on the 34 failed rows from 72.63 to 49.12 — a 23.51-point swing — which is evidence the
mechanism *could* matter. But the report is explicit that this counterfactual is a diagnostic, "not
a validated production value," and must not be promoted without training-only fitting and
molecule-disjoint validation (§13.5, §22.3 limitation 22). No such validated fit exists yet.

**Q6. In V2 the hydrophobic scale calibrated to 0.000376 — independently arriving back near zero.
Doesn't that suggest the pathway really is unimportant, contradicting the Movement III
counterfactual story?**
Yes — this is a genuine, unresolved tension in the report, not something explained away. §12.8.6
states the caution plainly: the near-zero fitted value could mean the mechanism is irrelevant, *or*
the equation for it is misspecified in a way that makes the optimiser unable to use it. §22.2
(limitation 12) lists this as open. The report does not pick a side.

**Q7. The coupled V3 architecture loses to the saved legacy hybrid on aggregate holdout MAE (12.29
vs 10.55, §20.1) — why isn't that just a straightforward regression, and why is V3 still written up
as "the resolution"?**
On pure aggregate MAE it is a regression, and the report says so without hedging (§12.9.15,
§21.8: "PROMOTION: FALSE"). "Resolution" refers to the architecture — no additive residual, every
learned change traveling through a named physical parameter, unbiased at −0.15 versus the legacy
model's +7.03 — not to the score. This is a values trade explicitly stated as such (§1.5, §20.5):
accuracy against transparency and safety in the low/mid bands. A reader is free to disagree with
that trade; the report does not disguise that it made one.

**Q8. The comparison against the "saved legacy production hybrid" throughout Movement II and V
isn't even a clean contest — §20.1 admits its historical training split may include holdout
molecules. So is 10.55 a real number to lose against?**
No, not as an independent benchmark. §20.1 states this caveat directly: the legacy artifact is
retained "as an *operational baseline*, not as an unbiased estimate of legacy generalisation." Its
10.55 MAE may be inflated by leakage the newer molecule-disjoint architectures don't get the
benefit of. This makes V3's 12.29 look worse than a fully fair comparison might show it to be — but
the report does not use that fact to excuse the gap; it simply flags the asymmetry.

**Q9. The merged parameter-informed hybrid variant (§11.6) had validation MAE monotonically
improve as the confidence-attenuation floor was pushed to 1.0 — i.e., "never attenuate." Doesn't
that just prove that when the underlying physics is bad, the validation procedure will always
reward giving the ML model more freedom, regardless of whether that freedom is used well?**
Yes, and the report states exactly that as the takeaway, not as a validation success: "when the
underlying physics is this biased, validation will always reward more ML" (§11.6). That
observation is precisely why the completeness gate in V2 (§12.8.5) was later placed *outside* the
optimiser's reach — a direct architectural response to this exact failure mode.

### Movement III — The autopsies

**Q10. Only 13 of the 34 large-error rows were even flagged by the (flawed) contradiction rule.
Doesn't that undercut the "bad data caused the failures" narrative from Movement I?**
It doesn't undercut Movement I's findings about the scrubber — those are independently verified —
but it does mean bad data is not the dominant explanation for the *physics* catastrophe. §13.2
states this directly: data ambiguity explains "part of the failure but not the majority." The
majority is the equation-structure defects catalogued in §13.5 (saturation, the disabled
hydrophobic bypass, the LSER unit error, and the bounded defect term) — a second, distinct problem
layered on top of, not caused by, the data problem.

**Q11. The Shapley attribution found that removing all four barriers brings mean physics rejection
from ~100% to 27.65%, versus mean measured rejection of ~27.35% on the same 34 rows — a suspiciously
neat 0.30-point agreement. Isn't that circular, since it's the same failure cohort you used to find
the defects in the first place?**
It is not an independent validation, and the report is careful to say so: §13.4 calls this "an
aggregate diagnostic, not evidence that every physical barrier should be removed." It demonstrates
internal consistency of the attribution method on the cohort where the problem was discovered — it
does not prove the barrier-free model would generalize, and no such claim is made.

**Q12. External validation is described elsewhere as "uncensored," and there's a separate
"censoring-aware evaluation" section (§18.7–18.8). What exactly is being censored, and does treating
it separately quietly favor the model?**
"Censored" refers to 306 PFAS rows reported only as "at or above a detection limit" rather than an
exact measured percentage — a real property of the source data, not something HeatDraft introduced
(§18.3). Both evaluations are reported, and the censoring-aware version does *not* uniformly favor
the hybrid: under one-sided scoring, physics actually beats the hybrid (10.16 vs 10.33 MAE, §18.8),
which is the opposite of cherry-picking. The report keeps both numbers rather than reporting only
the one that flatters either model.

**Q13. The mechanism-conflict attenuation factor (0.65) is shown in §12.9.9 to be "measurably too
permissive" — conflict rows get *worse* under coupling (9.06 → 9.25 MAE). Why ship a model with a
parameter you already know is wrong?**
Because the diagnosis came from analyzing the shipped V3 model itself, and fixing it requires a new
validation search that has not yet been run — it is listed as forward work (§23.7), not silently
deferred. The alternative — hiding the finding until the fix exists — would have been the
dishonest choice. The report explicitly prioritizes surfacing a known-bad parameter over concealing
it while a better one is developed.

### Movement IV — Validation and delivery

**Q14. Six of the 34 resolved PFAS molecules overlap the Nature training chemistry, accounting for
1,394 of the 2,170 "external" rows. Is the 2,170-row external test actually independent, or is most
of its apparent success driven by chemistry the model already knows?**
Substantially the latter, and the report says exactly this: "the unseen-molecule subset (933 rows)
is the scientifically meaningful number, and it is reported separately everywhere" (§18.6). That
933-row subset performs measurably worse than the full 2,170-row headline (11.83 vs 10.58 MAE,
§18.7) — confirming that molecule overlap does inflate the aggregate external number, exactly as
the skeptical framing of this question predicts.

**Q15. The 16-row Radjenović/WATRES external check has 5 of 16 compounds overlapping training
chemistry, and every single model — physics, hybrid, V1 through V3 — has *negative* R² on it. What
does this test actually prove?**
Almost nothing about generalization by itself, and §17.2 says so under an explicit "cannot
establish" heading: no model-selection conclusion can be drawn, molecule-independent
generalization cannot be claimed, and no family-specific claim can be made since 12 of 16 rows sit
in one rejection band. It is retained only because omitting an inconvenient result would be
dishonest, and because it caught one real regression: an unguarded V2 external hybrid MAE of 18.86
that a completeness gate later reduced to 15.81 (§17.2).

**Q16. Two other public PFAS benchmarks (NF-10K, the Jeong archive) were examined and not scored
(§18.2). Was that a principled decision, or did they simply not favor the model?**
Principled, and the reasons are structural rather than about scores: NF-10K's public repository
contains trained models and their *predictions*, not the underlying 9,921 measured training rows,
so scoring against it would measure agreement between models, not agreement with reality. The
Jeong archive's notebooks reference a source file that is absent from its own Zenodo record. Both
would have been large apparent benchmarks (§18.2 states this cost the project "two large apparent
benchmarks"), so declining them was a real forgone opportunity, not a costless choice.

**Q17. If the data audit (§5) found that a contradiction scrubber was silently destroying a
quarter of the workbook, how confident can anyone be that the current PFAS external-corpus cleaning
pipeline doesn't have an analogous undiscovered failure mode?**
Not fully confident, and the report doesn't claim to be. It does show its work: a 164-row
discrepancy between the PFAS workbook (2,517 rows) and the source paper's claimed count (2,353) was
found and is explicitly flagged as unreconciled (§18.3, §22.1 limitation 4) rather than silently
absorbed. That is the same discipline that caught the original scrubber problem — but a discrepancy
being *found* this time is not proof that every such discrepancy would be found next time.

### Movement V — Judgement

**Q18. Coupled V3 improves 210 of 369 holdout rows and worsens 159, and high-band degradation is
shown to offset roughly 79% of the net low/mid-band gain (§12.9.8). Is "net positive" really the
right way to characterize this model?**
The report itself pushes back on that framing: "the aggregate improvement is therefore explicitly
*not* evidence that high-rejection behaviour is solved" (§12.9.8). The correct characterization is
narrower — V3 trades a small amount of high-band accuracy for a larger, unevenly distributed gain
elsewhere, and the promotion gate in §21 was built precisely so this kind of net-positive-but-uneven
result would not be mistaken for a clean win.

**Q19. The promotion gate's criteria (band improvement, no material high-band degradation, bias)
look tailored to a model exactly like V3. Isn't the gate just favorable rules dressed up as rigor?**
The strongest evidence against that reading is that the gate still fails V3 (§21.8): two hard
criteria — holdout MAE and external MAE, both benchmarked against the legacy hybrid — are failed
outright, and the formal verdict is "PROMOTION: FALSE." A rigged gate would have been tuned to pass
its own preferred architecture; this one wasn't. The honest remaining caveat is that some criteria
(e.g. "no material degradation," graded "Marginal" in §21.8) retain a degree of qualitative
judgment rather than being purely mechanical thresholds.

**Q20. In a defense setting, isn't "architecture accepted, statistics not yet promoted" just a
polite way of saying four months of gated rewrite (V1→V2→V3) didn't beat the old model?**
On the single number a supervisor is most likely to ask about first — aggregate holdout MAE — yes:
10.55 (legacy) beats 12.29 (V3). The counter-argument the report makes is not that the score doesn't
matter, but that the legacy number is bought with a +7.03 bias and near-total blindness below 60%
rejection (§20.2), while V3 is unbiased (−0.15) and improves every low/mid band over base physics.
Whether that trade is worth four months of work is a judgment call the report deliberately leaves
to the reader rather than asserting a win (§1.5, §20.5).

**Q21. Section 15.5 lists "no membrane-disjoint validation" as the single most serious outstanding
gap. Doesn't that mean every generalization claim in this report is conditional on the membranes
already having been seen during training?**
Yes, and this is stated as plainly as any finding in the report: §15.5 calls it "the most serious
outstanding methodological gap in the entire project," repeated in §22.3 (limitation 16). The
molecule-disjoint protocol (§16) guarantees new chemistry in the holdout, but membranes are shared
across training, validation and holdout cohorts — so every "unseen-molecule" result could still be
partly explained by the membrane being familiar rather than the chemistry being generalizable. No
number in this report should be read as membrane-independent evidence.

---

## How to read this document

This report is deliberately exhaustive. It is written so that a reader who has never opened the
repository can reconstruct every decision, every number, every failure, and every piece of code
that produced them.

It is organised in five movements:

| Movement | Chapters | Question it answers |
|---|---|---|
| **I — Foundations** | 1–5 | What was the problem, what data existed, and was that data trustworthy? |
| **II — The four architectures** | 6–12 | What was built, in what order, and what did each one actually achieve? |
| **III — The autopsies** | 13–15 | Why did each architecture fail, mechanism by mechanism? |
| **IV — Validation and delivery** | 16–19 | How was it tested against data it had never seen, and how is it served? |
| **V — Judgement** | 20–24 | What is proven, what is not, what comes next, and how to reproduce all of it |

Every quantitative claim in this report is traceable to a named artifact in `results/`,
`models/`, or `docs/`. Where a number is an *effective fitted parameter* rather than a measured
physical property, the text says so explicitly. Where a result is a **warning** rather than a
**proof**, the text says that too. This discipline is the single most important output of the
project.

---

## Table of contents

**MOVEMENT I — FOUNDATIONS**
1. Executive summary
2. The problem: why membrane rejection prediction is hard
3. Project objective, scope, and explicit non-goals
4. The data foundation: the Nature workbook
5. Data-quality forensics: the audit that changed the project

**MOVEMENT II — THE FOUR ARCHITECTURES**
6. Chronology of the build — the turmoil, commit by commit
7. Architecture 1a: the legacy tabular machine-learning pipeline
8. Architecture 1b: the PyTorch tabular self-attention network
9. Architecture 2: the first-principles RO/NF transport engine
10. Supporting subsystems: empirical bounds, parameter resolution, inverse calibration
11. Architecture 3: the situation-aware residual hybrid
12. Architecture 4: the independent condition-gated simulator (V1, V2, coupled V3)

**MOVEMENT III — THE AUTOPSIES**
13. Autopsy I: the saturation catastrophe and the four equation defects
14. Autopsy II: flags are not gates — the root-cause taxonomy
15. Autopsy III: where the gated architectures still fail

**MOVEMENT IV — VALIDATION AND DELIVERY**
16. Internal validation: molecule-disjoint evaluation protocol
17. External validation I: the Radjenović/WATRES 16-row transfer check
18. External validation II: the 2,449-row PFAS corpus stress test
19. Delivery: Flask inference server, web dashboard, runtime contract

**MOVEMENT V — JUDGEMENT**
20. Consolidated results: every model on every cohort
21. Verification, testing, and the promotion gate
22. Limitations — stated without softening
23. Forward research programme
24. Reproducibility, artifact map, and glossary

**APPENDICES**
- A. Complete learnable-parameter tables
- B. Complete calibrated-parameter tables (V2 and coupled V3)
- C. Guard-code and gate registries
- D. Repository file map after reorganisation
- E. Command reference

---
---

# MOVEMENT I — FOUNDATIONS

---

## 1. Executive summary

### 1.1 What the project set out to do

HeatDraft began as a question about a dataset, not a question about a model. A published
membrane-rejection workbook containing 1,501 compound–membrane–condition observations was
available. The original intent was to fit a predictive model for the percentage of a contaminant
removed by a nanofiltration (NF) or reverse-osmosis (RO) membrane. The question that actually
drove the project became sharper and harder:

> *Can this dataset support a model that is simultaneously accurate, physically interpretable,
> honest about its own uncertainty, and safe to use on chemistry it has never seen?*

The answer, established over seven months and four complete architectural rewrites, is
**partially — and the boundaries of that "partially" are now precisely mapped.**

### 1.2 What was built

Four complete modelling architectures were implemented, each one a response to a specific,
diagnosed failure of its predecessor:

| # | Architecture | Core idea | Fatal flaw discovered |
|---|---|---|---|
| 1 | **Pure ML** (gradient boosting + PyTorch tabular self-attention) | Learn rejection directly from 49 engineered features | Memorised the dominant high-rejection regime; 28.17 pp MAE and 57% false-high rate on the 149 low-rejection test rows |
| 2 | **Pure physics** (`OmniMembraneSimulator`, DSPM-DE) | Solve steric, Donnan, dielectric, dehydration, solution–diffusion and module mass-balance equations from first principles | Steric saturation closed the pore and *erased* parallel transport paths; 72.63 pp MAE on the large-error cohort |
| 3 | **Residual hybrid** (physics + gated ML error correction) | Let a small model predict the physics error | Numerically better, physically ungrounded — it could correct an answer without identifying the responsible mechanism |
| 4 | **Coupled gated hybrid** (ML moves 13 *named* physical parameters, physics graph reruns) | No direct path from ML to the output; every learned change travels through a named equation parameter | Still loses to the operational baseline on aggregate MAE; high-rejection band regresses |

### 1.3 The headline numbers

On the **369-row molecule-disjoint internal holdout** (36 molecules absent from all fitting):

| Model | MAE (pp) | RMSE | Bias | R² | Within ±20 pp |
|---|---:|---:|---:|---:|---:|
| Legacy pure-physics engine (full Nature set, n=1,501) | 13.92 | 23.87 | +4.32 | 0.212 | 78.0% |
| Gated physics V1 | 15.69 | 20.78 | −3.94 | 0.274 | 66.67% |
| Gated physics V2 (base) | 13.20 | 19.59 | +2.86 | 0.355 | 78.05% |
| Gated hybrid V1 (residual) | 11.71 | 17.36 | −0.51 | 0.493 | 83.47% |
| Gated hybrid V2 (residual) | 12.68 | 17.26 | −5.19 | **0.499** | 76.42% |
| **Coupled physics–ML V3** | **12.29** | 17.40 | **−0.15** | 0.491 | 78.05% |
| Saved legacy production hybrid | **10.55** | 18.53 | +7.03 | 0.423 | **84.55%** |

On the **2,170-row uncensored external PFAS corpus** (Tomsovic et al., ES&T 2026, 62 references,
never used in fitting):

| Model | MAE (pp) | RMSE | Bias | Within ±20 pp |
|---|---:|---:|---:|---:|
| Physics only | 10.70 | 17.92 | +2.02 | 84.19% |
| Production hybrid | **10.58** | **17.03** | **−1.15** | **85.76%** |
| — restricted to 933 rows of molecules unseen in training | 11.83 | 18.24 | +0.72 | 82.53% |
| — restricted to 1,423 complete-condition rows | 9.92 | 16.41 | — | 86.23% |

### 1.4 The three findings that matter more than the metrics

**Finding 1 — The data-cleaning rule was destroying the science.**
The original contradiction scrubber compared only SMILES and rounded pore radius. It flagged 67
groups and deleted **383 rows — 25.5% of the entire workbook**. Re-running the same comparison
with membrane identity, pore radius, pressure, pH, concentration, measurement time and reference
held constant left **one** genuinely contradictory group containing **two** rows. The coarse rule
was therefore removing legitimate cross-membrane, cross-condition and cross-study variation — a
**99.478% false-positive rate** — and in doing so was preferentially deleting the difficult,
membrane-dependent rows that the model most needed to learn from.

**Finding 2 — A diagnostic flag is not a mechanism gate.**
The physics engine correctly *detected* that its steric assumptions had broken down
(`flag_steric_breakdown = 1`) and then did nothing about it: the flag was consumed only as an ML
feature. Simultaneously, a `sigma >= 0.9999` shortcut forced rejection to exactly 1.0, erasing a
solution–diffusion pathway that the code described as "parallel". A tenfold increase in polymer
permeability produced *zero* aggregate change. This is the defining engineering lesson of the
project: **if changing a gate changes no downstream value, it is observability metadata, not
physics.**

**Finding 3 — Machine learning must be allowed to move parameters, not answers.**
In the coupled V3 architecture, ML predicts bounded log-scale modifiers for 13 named physical
parameters; those modifiers are attenuated by domain, completeness, mechanism-clash and structure
gates; and the *complete equation graph is then rerun*. The runtime asserts
`no_additive_residual = true`. This costs roughly 0.4 MAE points versus an unconstrained residual
on the low bands — and buys back the ability to state, for every single prediction, which
physical mechanism produced the error. The learned movement is dominated by pore-diffusion scale
(mean |Δlog θ| = 0.3410) and pore scale (0.1952), with every other parameter an order of magnitude
smaller. That distribution is itself a scientific result.

### 1.5 The honest verdict

- The **architecture** is accepted: it is auditable, bounded, and fails closed.
- The **statistics** do not yet justify promotion: coupled V3 is 12.29 MAE against the saved
  legacy hybrid's 10.55 internally, and 14.12 against 13.37 on the 16-row external check.
- The **binding constraint is no longer the model** — it is membrane-specific state, zwitterionic
  and multi-site charge representation, molecular orientation, and the absence of
  membrane-disjoint validation.

The project therefore delivers a *validated negative result about promotion* alongside a
*validated positive result about architecture*. Both are stated here without softening.

---

## 2. The problem: why membrane rejection prediction is hard

### 2.1 The physical question

A pressure-driven membrane separates a feed stream into a permeate (product water) and a
concentrate. For a dissolved organic contaminant, **rejection** (equivalently, removal rate) is

```
R = 100 * (1 - C_permeate / C_feed)     [percentage points]
```

Predicting `R` for an arbitrary (contaminant, membrane, operating condition) triple requires
simultaneously resolving at least nine coupled physical effects:

| # | Mechanism | Governing physics | Primary inputs |
|---|---|---|---|
| 1 | **Steric / size exclusion** | Ferry–Renkin partitioning, hindered transport | solute radius, pore radius, molecular shape |
| 2 | **Orientational exclusion** | Boltzmann-weighted solid-angle average over ellipsoid tilt | asphericity, eccentricity, shear rate |
| 3 | **Donnan (electrostatic) exclusion** | Fixed membrane charge repelling co-ions | effective solute charge, zeta potential, ionic strength |
| 4 | **Dielectric (Born) exclusion** | Solvation-energy penalty in low-permittivity confined water | charge, solute radius, pore permittivity |
| 5 | **Dehydration** | Energy cost of stripping the hydration shell to enter the pore | HBD/HBA counts, confinement ratio |
| 6 | **Solution–diffusion** | Dissolution and diffusion through dense polymer | LogP/LogD, polymer thickness, diffusivity |
| 7 | **Hydrophobic partition** | Greasy solutes dissolving into the polymer matrix | LogD at experimental pH, contact angle |
| 8 | **Defect / non-selective passage** | Imperfections in the selective layer | membrane integrity evidence |
| 9 | **Sorption and breakthrough** | Time-dependent adsorption then saturation | measurement time, affinity, surface area |

and then layering on **concentration polarization**, **module-scale mass balance**, **pressure
drop**, and **membrane compaction/plasticization**.

### 2.2 Why this defeats naive machine learning

The mechanisms above interact **multiplicatively**, not additively. The total partition
coefficient is

```
Φ_total = Φ_steric · Φ_dielectric · Φ_Donnan · Φ_dehydration
```

When any single factor approaches zero, the product approaches zero and **downstream sensitivity
to every other parameter collapses**. This has two consequences that shaped the entire project:

1. **One-at-a-time ablation is invalid.** Perturbing Donnan strength when the steric factor is
   already 0.000556 produces a measured MAE change of 0.003 points. The mechanism is not
   unimportant; it is *masked*. Interaction-aware attribution (Shapley over all 2⁴ = 16
   mechanism on/off combinations) was required instead.
2. **Feature importance from a black-box model is misleading.** A learner trained on this data
   will report the features that correlate with the dominant regime, not the features that
   govern the physics.

### 2.3 Why this also defeats naive physics

Every mechanism in the table above depends on a quantity that is frequently **missing, inferred,
or ambiguous** in real literature data:

- **pKa** — missing for 218 of 1,501 rows (14.524%)
- **LogD at pH 7.4** — missing for 180 rows (11.992%)
- **Water solubility** — missing for 9 rows (0.600%)
- **Ionic strength** — not reported at all; the workbook contains only trace solute concentration
- **Pore radius** — present in the Nature workbook but **absent entirely** from the external PFAS
  corpus, requiring a bounded permeance-percentile proxy
- **Molecular cross-section** — almost always estimated from spherical volume rather than measured
  minimum projection
- **Membrane internal charge** — proxied by surface zeta potential, which is not the same quantity
- **Measurement time / sorption stage** — reported, but frequently uninformative about whether the
  system had reached steady breakthrough

A physics engine that treats an inferred value identically to a measured value produces confident
nonsense. This observation drove the **provenance-aware parameter resolution** subsystem
(Chapter 10) and the **confidence gating** that defines the final architecture.

### 2.4 The regime-imbalance trap

The single most dangerous property of the dataset is its distribution:

| Measured rejection band | Rows (Nature, n=1,501) | Share | Physics MAE | Physics bias |
|---|---:|---:|---:|---:|
| 0–20% | 107 | 7.1% | 38.44 | +37.43 |
| 20–40% | 99 | 6.6% | 35.53 | +29.88 |
| 40–60% | 115 | 7.7% | 25.95 | +16.45 |
| 60–80% | 202 | 13.5% | 20.48 | +4.86 |
| **80–100%** | **978** | **65.2%** | **6.28** | −3.43 |

In the 369-row molecule-disjoint holdout the concentration is even more extreme: **260 of 369 rows
(70.5%)** sit in the 80–100% band.

A model that simply predicts "high rejection" scores well on aggregate MAE. It is also useless for
the purpose that matters — screening which contaminants will *not* be removed. Every evaluation in
this project therefore reports **band-stratified metrics**, and the promotion gate (Chapter 21)
explicitly blocks any model that improves aggregate MAE while degrading the low-rejection bands.

### 2.5 Error structure by chemistry and size

The same stratification applied to charge class and solute size shows where the engine was
structurally weakest before the gating rewrite:

| Charge class | Rows | MAE | RMSE | Bias | R² | Within ±20 pp |
|---|---:|---:|---:|---:|---:|---:|
| Neutral | 749 | 16.49 | 26.44 | +1.63 | 0.223 | 72.8% |
| Negative | 581 | 12.30 | 22.52 | +8.15 | −0.014 | 82.3% |
| Positive | 171 | 8.14 | 14.73 | +3.04 | 0.443 | 86.5% |

Neutral solutes are the worst-served class. This is exactly the population for which Donnan
exclusion is inactive and the model must rely on steric, dielectric, dehydration and hydrophobic
terms — the terms most affected by the saturation defect described in Chapter 13.

---

## 3. Project objective, scope, and explicit non-goals

### 3.1 Research objective

> Automate the complete process of predicting contaminant removal rate for NF and RO membranes,
> from user input to the final percentage result, such that every prediction is traceable to named
> physical mechanisms and carries an explicit statement of the confidence of its inputs.

### 3.2 What the system automates

| Stage | Automated behaviour |
|---|---|
| **1. Input collection** | User supplies contaminant (name or SMILES), membrane identity, and any known operating conditions (pressure, pH, concentration, measurement time) |
| **2. Identity validation** | SMILES parsed and canonicalised; molecular weight recomputed from structure and compared to supplied MW under absolute and relative tolerances; mismatches quarantined |
| **3. Descriptor generation** | MW, LogP, TPSA, HBD, HBA, aromatic rings, rotatable bonds, asphericity, eccentricity, volume-equivalent radius computed deterministically via RDKit |
| **4. Missing-parameter resolution** | Four-tier resolution: explicit measured → deterministic physical derivation → fitted/ML estimator → bounded theory prior, each carrying provenance and confidence |
| **5. Unit normalisation** | Single conversion boundary; nm→m, kPa/bar→Pa, cm²/s→m²/s, mg/L→mol/m³ each applied exactly once, with a unit-integrity guard |
| **6. Gated physics evaluation** | Ten mechanism gates evaluated; four independent passage paths computed; parallel reconciliation |
| **7. Coupled ML parameter movement** | 13 bounded log-modifiers predicted, attenuated by four confidence gates, applied within original physical bounds |
| **8. Equation rerun and reporting** | Full graph rerun; prediction returned with mechanism contributions, gate values, resolved parameters, guard codes and warnings |

### 3.3 Explicit non-goals

These were declared out of scope and remain out of scope. Stating them protects the reader from
over-reading the results:

- **Membrane design or manufacturing** — the system predicts performance of existing membranes
- **Long-term fouling and membrane ageing** — a time-dependent sorption term exists, but
  irreversible fouling, biofouling and cleaning cycles are not modelled
- **Treatment cost or plant-level optimisation** — no economic objective function
- **Guaranteed accuracy for arbitrary water matrices** — dissolved organic matter, competing
  solutes and complex background electrolytes are not represented
- **Causal recovery of physical membrane properties** — the calibrated parameters are *effective
  fitted values for this dataset*, explicitly not independently measured membrane properties

### 3.4 Operating boundary of the confidence output

This deserves its own subsection because it is the most easily misread number the system emits.

> The confidence gate `g = A · C · D` (applicability × input confidence × domain confidence) is
> **not a calibrated probability that the prediction is correct.** A gate of 0.9 means the inputs
> are near the fitted feature domain and the mechanisms have usable inputs. It does not mean there
> is a 90% chance the answer is right.

Treating the gate as a probability would be a category error, and the runtime documentation says
so at every level.

---

## 4. The data foundation: the Nature workbook

### 4.1 Provenance and grain

| Property | Value |
|---|---|
| Source file | `data/Nature paper.xlsx` |
| Grain | one compound–membrane–condition–reference rejection observation |
| Source rows | 1,501 |
| Model-eligible rows | 1,501 |
| Columns | 47 |
| Unique compound names | 176 |
| Unique raw SMILES | 191 |
| Unique canonical SMILES | 191 |
| Exact duplicate rows | 0 (0.000%) |
| Invalid SMILES rows | 0 |

The grain assumption matters: a "row" is not a molecule and not an experiment campaign. It is one
reported rejection measurement under one stated condition from one reference. Any aggregation
that ignores membrane, pressure, pH or reference is therefore aggregating across incomparable
physics — a fact that the original cleaning rule violated and the audit corrected (Chapter 5).

### 4.2 Field inventory and routing

Every dataset field was eventually given an explicit destination in the equation graph. The V2
wiring table is the canonical statement of that routing:

| Dataset field | Equation destination | Fallback / confidence behaviour |
|---|---|---|
| SMILES | identity, MW, LogP, TPSA, HBD/HBA, ring count, flexibility, volume radius | invalid structure halts evaluation |
| Supplied MW | identity guard and concentration conversion | material SMILES/MW conflict → quarantine |
| Exact membrane name | train-only, support-shrunk passage-logit offset | unknown membrane → zero offset plus warning |
| RO/NF type | regime applicability for dense, pore, charge and defect paths | unknown type → lower-confidence `MIXED` |
| Pore radius `r_p` | scale → pressure compaction → swelling → steric ratio | bounded positive effective pore enforced |
| Pressure | compaction and pressure driving force | bounded default when absent |
| Zeta potential | Donnan sign and magnitude | inferred zeta → low confidence |
| Contact angle | aqueous wetting, polymer affinity, hydrophobic passage, sorption | 55° fallback → low confidence |
| Effective fractional charge | Donnan, dielectric, dehydration | never speciated twice |
| pKa and pH | charge-state sensitivity/confidence; nominal-charge speciation only | pKa never overwrites a supplied effective charge |
| Concentration | molar feed concentration and CP penalty | unit path mg/L ÷ g/mol = mmol/L |
| Measurement time | sorption saturation / breakthrough | missing → time correction disabled, ML completeness reduced |
| LogD 5.5 / LogD 7.4 | pH interpolation for swelling, dense diffusion, hydrophobic passage, sorption | LogP fallback → lower confidence |
| Minimum projection | molecular cross-section and size ratio | volume/flexibility estimate → lower confidence |
| Reference | condition-matched contradiction grouping | **never** a predictive feature |
| Removal rate | calibration and residual target only | **never** used at inference |

The final two rows are load-bearing. `Reference` is a study identifier; using it as a feature
would let the model learn "this paper reports high numbers", which is publication-fitting, not
physics. `Removal rate` is the target; the only component in the entire codebase permitted to see
it at fit time is the offline `BoundedInverseCalibrator` (Chapter 10.3).

### 4.3 Missingness profile

Measured over all 1,501 model-eligible rows:

| Field | Missing rows | Missing rate | Mechanism at risk | Required runtime behaviour |
|---|---:|---:|---|---|
| `pKa1` | 218 | 14.524% | ionization / Donnan | use supplied effective charge only, or return charge uncertainty |
| `log D (pH=7.4)` | 180 | 11.992% | hydrophobic partition at experimental pH | do not substitute LogP without a confidence penalty |
| `WS (mg/L)` | 9 | 0.600% | precipitation override | disable precipitation and disclose missing evidence |
| Stokes radius, charge, LogKow, LSER E/S/A/B/V, pore radius, contact angle, zeta, pressure, time, concentration, pH, reference | 0 | 0.000% | — | — |
| *Ionic strength* | **not a column** | **100%** | Donnan / Debye length | bounded background-electrolyte prior (10 mM), **never** trace solute concentration |

**The apparent completeness of the zero-missing fields must not be read as measurement
completeness.** Repeated membrane and compound values may have been propagated from reference
tables or defaults during the workbook's own construction. This is precisely why the parameter
resolver distinguishes a genuinely row-measured value from a filled value, and why "measured"
is a provenance tier rather than an assumption.

### 4.4 Range validity

All basic physical range assertions pass:

| Check | Violations |
|---|---:|
| Rejection outside 0–100% | 0 |
| Non-positive pore radius | 0 |
| Non-positive pressure | 0 |
| pH outside 0–14 | 0 |
| Contact angle outside 0–180° | 0 |
| Exact duplicate full rows | 0 |

Range validity is necessary but nowhere near sufficient. Every row in the workbook is
*numerically plausible*; Chapter 5 shows that a significant fraction is *chemically wrong*.

---

## 5. Data-quality forensics: the audit that changed the project

This chapter describes the work that reoriented the entire project. It is the reason HeatDraft
became a study of *whether the data supports a model* rather than a study of *which model fits
the data*.

Artifacts: `scripts/deep_data_quality_audit.py` → `results/deep_data_quality_audit.json`,
`results/chemical_identity_anomalies.csv`, `results/condition_aware_contradictions.csv`,
`results/molecule_anomaly_report.md`.

### 5.1 The chemical identity audit

**Method.** For every row: parse the SMILES, canonicalise it, compute molecular weight from the
structure, and compare against the workbook's supplied MW under a two-tier tolerance.

```
high mismatch:   |ΔMW| > 20 g/mol  AND  relative difference > 10%
medium mismatch: |ΔMW| >  5 g/mol  AND  relative difference >  5%
```

**Result.**

| Severity | Rows | Unique names affected |
|---|---:|---:|
| High mismatch | 30 | — |
| Medium mismatch | 29 | — |
| **Total affected** | **59** | **14** |

All 191 SMILES parse successfully. Parsing success does **not** establish that the structure
matches the stated compound.

**The compound-level breakdown:**

| Compound label | Rows | Severity | Diagnosis |
|---|---:|---|---|
| Bromoform | 24 | High | Stored SMILES `CCC(CC)OC(=O)C(CC)CC` is 3-ethylpentyl-type ester (MW ≈ 186.3), not CHBr₃ (MW ≈ 252.7) |
| Glucose | 8 | Medium | SMILES includes a disconnected water component; hydrate convention differs |
| Phenylalanine | 6 | Medium | Stored connectivity/protonation requires reconciliation |
| Chlortoluron | 4 | Medium | Structure/name or MW disagreement |
| Diuron | 4 | Medium | Structure/name or MW disagreement |
| Heptafluorobutyric acid | 3 | Medium | SMILES begins with disconnected `FF`; malformed salt/component notation |
| Ampicillin | 2 | Medium | Hydrate/solvate component changes formula and mass |
| Diatrizoate | 2 | High | Iodinated structure and supplied mass disagree materially |
| **Benzyl alcohol** | 1 | **High** | Row uses acetic-acid SMILES `CC(=O)O` |
| Dikegulac | 1 | High | Disconnected waters/solvate convention |
| Trichloroacetic acid | 1 | High | Multi-component SMILES does not represent simple TCA |
| Urea | 1 | High | Stored components represent acetone/ammonia-like fragments, not urea |

**Why the benzyl alcohol row is the most damaging single defect.** Benzyl alcohol is *already* a
repeated model-failure molecule (3 failed holdout rows, max error 42.9 pp). At least one row
labelled "benzyl alcohol" is chemically acetic acid at the SMILES level. Any molecule-level
aggregation therefore mixes two entirely different chemistries under one name — and then blames
the model for failing to fit the mixture.

### 5.2 Entity cardinality conflicts

Sixteen normalised names map to more than one canonical structure:

| Name | Distinct structures |
|---|---:|
| Hydrocortisone | 4 |
| 17α-Ethynilestradiol | 3 |
| Ampicillin, 17β-Estradiol, Benzyl alcohol, Sucrose, Tetracycline, Albendazole, Trichloroacetic acid, Urea, Estriol, Glucose, Diuron, Estrone, Dexamethasone, perfluorooctane sulfonate | 2 each |

Additionally, 4 structures map to more than one name.

Multiple structures per name can be *legitimate* — stereoisomers, salts, hydrates and protonation
states are real distinctions. They are **unsafe for modelling** unless an explicit entity layer
records which distinction is intended. The recommended entity contract:

```
compound_parent_id           # the chemical species family
exact_structure_id           # the specific molecular species
canonical_smiles             # normalised structure
original_smiles              # as supplied, retained for provenance
form_type                    # neutral | ion | salt | hydrate | mixture
descriptor_structure_policy  # which structure descriptors are computed from
```

Descriptors and concentration conversion **must use the same declared structure policy**, or the
molar concentration and the molecular size will describe different molecules.

### 5.3 The contradiction scrubber failure — the project's pivotal finding

**The original rule.** A molecule–pore group was marked anomalous when:

- SMILES identical, **and**
- pore radius rounded to 0.01 nm identical, **and**
- more than one observation exists, **and**
- max measured rejection − min measured rejection > 30 points.

**What it did:** flagged 67 groups, **deleted 383 rows**.

**The problem.** This rule holds *nothing else* constant. It does not control for membrane
identity, membrane type, pressure, pH, ionic strength, concentration, measurement time,
temperature, or study reference. Two rows for the same molecule on the same nominal pore radius
but different membranes at different pressures are **not contradictory** — they are the physics
the model is supposed to learn.

**The corrected comparison.** Re-run with the complete condition key:

```
canonical molecule identity
membrane name AND membrane type
pore radius within tolerance
pressure within tolerance
pH and ionic strength within tolerance
concentration within tolerance
measurement time / exposure stage
temperature
study / reference
```

**Result:**

| Metric | Coarse rule | Condition-aware rule |
|---|---:|---:|
| Contradictory groups | 67 | **1** |
| Contradictory rows | 383 | **2** |
| Rows exonerated by condition matching | — | 381 of 383 |
| **False-positive rate of the coarse rule** | — | **99.478%** |
| Share of workbook deleted | 25.5% | 0.13% |

**The one surviving conflict:** acetic acid on ES20 RO, pore radius 0.27 nm, pressure 294 kPa,
pH 7, concentration 10 mg/L, time 10 min, same reference — reporting **30.00%** and **78.17%**
rejection, a 48.17-point spread. Even this row is subsequently removed by the identity gate,
because the 78.17% row supplies MW 108.14 g/mol for acetic acid instead of ≈60.05 g/mol. The
condition-conflict gate therefore removes **zero additional rows** in the final pipeline.

**The five downstream harms of the coarse rule:**

1. **Selection bias** — difficult membrane-dependent rows were preferentially removed
2. **Artificially simplified residual target** — ML saw less within-molecule condition variation
3. **Incorrect anomaly attribution** — chemistry was blamed for disagreement created by omitted
   grouping dimensions
4. **Reduced sample size** — 25.5% of the workbook lost
5. **Validation distortion** — molecule groups with legitimate response variability became
   underrepresented

**The replacement logic:**

```python
if exact_condition_match and rejection_spread > tolerance:
    flag = "duplicate_measurement_conflict"
    retain rows with conflict_group_id unless provenance proves an error
elif important_conditions_missing:
    flag = "under_specified_comparison"
else:
    flag = "legitimate_condition_variation"
```

Training uses confidence/sample weights for unresolved conflicts rather than deleting all members
of a coarse group. Rows with important missing conditions are labelled **under-specified**, not
**contradictory** — a distinction the original rule could not express.

### 5.4 The guard layer that resulted

Six validation guards were specified and implemented as a direct result of the audit:

| Guard | Prevents | Implementation |
|---|---|---|
| **Chemical identity guard** | Wrong name/SMILES/MW entering descriptors | Parse → canonicalise → recompute MW → compare under absolute and relative tolerance → quarantine |
| **Unit-integrity guard** | Double conversions and dimensionally invalid ratios | Single conversion boundary; source and simulator units declared per input |
| **Provenance guard** | Defaults treated like measurements | Every parameter carries value, bounds, units, provenance tier, confidence, source record, missingness reason, and whether it may activate a mechanism |
| **Charge/speciation guard** | Applying Henderson–Hasselbalch twice | Charge source recorded as `effective_input`, `pka_ph_speciation`, or `nominal_unresolved` |
| **Condition-complete contradiction guard** | Deleting legitimate variation | Full condition key comparison before any row is labelled contradictory |
| **Missingness/domain guard** | Unknown state treated as known state | Missing time disables time correction; missing solubility disables precipitation; missing ionic strength uses a bounded prior with a warning |

### 5.5 The unit registry

| Input | Common source unit | Equation unit | Required check |
|---|---|---|---|
| Pore radius | nm | m | positive and plausible range |
| Pressure | kPa / bar | Pa | detect unit from schema, **never** by magnitude guessing |
| Diffusivity | cm²/s | m²/s | multiply by 10⁻⁴ exactly once |
| Concentration | mg/L | mol/m³ | requires verified molecular weight |
| Surface charge | mC/m² | model-specific mol/m³ | requires a documented physical conversion |
| Roughness | nm | m | no double conversion |
| Molecular/pore radius ratio | same/same | dimensionless | reject mixed units |

The fourth row is not theoretical. The LSER bridge in the legacy engine computed
`size_ratio = r_s / (r_p * 1e-9)` when both `r_s` and `r_p` were already in metres — making the
apparent size ratio approximately **10⁹ times too large** and collapsing the exponential size
weight to zero. Chapter 13.3 documents the consequences.

### 5.6 Data-quality severity matrix

| Finding | Severity | Confidence | Downstream risk | Automated test |
|---|---|---|---|---|
| Name–SMILES identity mismatch | **Critical** | High | Wrong descriptors, wrong mechanism class | Name/CAS/SMILES registry reconciliation |
| MW mismatch | High | High | Wrong molar concentration and size features | Calculated-vs-supplied MW tolerance |
| Coarse contradiction deletion | **Critical** | High | Removes legitimate variation, biases training | Condition-complete duplicate key |
| Multiple structures per name | High | High | Mixed chemical entities in one group | Parent/exact structure cardinality contract |
| Missing pKa / LogD | Medium | High | Incorrect mechanism activation | Provenance-aware not-null or fallback test |
| Disconnected SMILES components | Medium–high | High | Salt/hydrate mass and descriptor inconsistency | Fragment count plus declared form policy |
| Basic numeric range violations | Pass | High | None detected | Maintain range assertions |

### 5.7 Final eligible dataset

| Stage | Rows |
|---|---:|
| Source rows with usable structure and target | 1,501 |
| − SMILES-derived MW conflicts (identity gate) | −59 |
| − Condition-matched contradictions (after identity gate) | −0 |
| **Eligible rows for model development** | **1,442** |

---

> **Key terms — say it out loud like this:**
>
> - "We had a rule that called two rows 'contradictory' if they matched on just the chemical and
>   the rounded pore size — and it was deleting a quarter of the entire dataset because it wasn't
>   holding the membrane, pressure, pH or reference constant, so it was mostly just deleting real
>   variation, not errors."
> - "A value in this system isn't just a number — it also carries where it came from, so a
>   measured value, a value we derived from chemistry, and a value we guessed as a fallback are
>   never allowed to look identical to the model."
> - "The confidence number the system outputs is not a probability that the answer is right — it's
>   a statement about whether the inputs are the kind of inputs the equations were built for."
> - "Almost two-thirds of our data sits in the 80-to-100%-removal band, so any single overall
>   accuracy number is mostly just a report card on that one band — which is why we always report
>   accuracy separately per band."

---
---

# MOVEMENT II — THE FOUR ARCHITECTURES

---

## 6. Chronology of the build — the turmoil, commit by commit

The project ran from 19 February 2026 to 25 August 2026 across 22 commits. The commit history is
not a tidy progression; it is a record of three complete architectural abandonments. This chapter
narrates it honestly, because the failures are the substance of the work.

### 6.1 Phase 1 — Diagnostics-first exploration (19–26 February 2026)

| Date | Commit | Content |
|---|---|---|
| 2026-02-19 | `58a7840` | Low-zone diagnostics, feature-gap analysis, model report, VIF table outputs |
| 2026-02-20 | `053af9c` | Pipeline documentation via HTML flowchart and theory PDFs; feature gaps, correlations, model diagnostics |
| 2026-02-22 | `49a2d95` | *"BEtter??"* |
| 2026-02-23 | `5d1994b` | Model evaluation reports and diagnostics for outputs |
| 2026-02-26 | `4eea04c` | Inverse-design summary JSON report for pollutant-removal analysis |
| 2026-02-26 | `9a4bd5f` | Low-risk scoring and interactive app for inverse design |

The commit message `BEtter??` on 22 February is the most honest artifact in the repository. At
this point the project had a model that scored well and diagnostics that said the score was a
lie. The **low-zone diagnostics** committed on 19 February are the origin of everything that
followed: they were the first evidence that the aggregate metric and the useful metric were
different numbers.

Notably, the earliest work already included **VIF (variance inflation factor) analysis** and
**feature-gap analysis** — the project was suspicious of its own features from week one.

### 6.2 The four-month gap (February → June 2026)

Between 26 February and 21 June there are no commits. This is the interval in which the
conclusion of Phase 1 — that a purely data-driven model could not be trusted for inverse design —
was absorbed, and the physics route was researched. The `docs/Membrane_Equations_Comprehensive_Flows.md`
handbook (266 lines, 12 interconnected equation chains, 4 global interdependency hubs, 7 deep
system feedback loops) is the intellectual product of that gap.

### 6.3 Phase 2 — Inverse design and the full ML pipeline (21 June – 1 July 2026)

| Date | Commit | Content |
|---|---|---|
| 2026-06-21 | `2319dfe` | Inverse-design dashboard with robust candidate sampling and interactive UI |
| 2026-06-21 | `a7ba7d0` | Simplified inverse-design parameter configuration; removed auto-controllables |
| 2026-06-30 | `7344a67` | Detailed technical documentation for ML pipeline architecture; dataset updated for model readiness |
| 2026-06-30 | `1903c5f` | **Engineered the Steric Hindrance Ratio feature**; hyperparameters updated with weight decay |
| 2026-06-30 | `df9238a` | Diagnostic plots for model performance, feature importance, error analysis |
| 2026-06-30 | `1872c32` | Retrained model with updated dataset; exported optimised best-weight file |
| 2026-06-30 | `92facf8` | Fixed `optuna_tuning_history` database schema to resolve access errors |
| 2026-07-01 | `dd25695` | Comprehensive architecture documentation; visualization scripts; finalised model artifacts with tuning history |
| 2026-07-01 | `af07118` | Updated training pipeline; refined dataset; performance visualization plots |
| 2026-07-01 | `62b0bf3` | **Flask backend for real-time inference; frontend interface** |

Four commits on a single day (30 June) mark the intensive tuning period. The
`Steric_Hindrance_Ratio` commit is the first **physics injection** into a machine-learning model —
the moment the project stopped treating the problem as generic tabular regression. The Optuna
schema fix on the same day is a reminder that a meaningful fraction of research time is spent on
infrastructure, not science.

### 6.4 Phase 3 — Restructure and physics integration (17–18 August 2026)

| Date | Commit | Content |
|---|---|---|
| 2026-08-17 | `a1ba36c` | **Workspace restructured** into `src/`, `scripts/`, `data/`, `models/`, `results/`, `docs/` |
| 2026-08-18 | `b9978ab` | LSER descriptors and empirical physics formulas integrated into `HybridRejectionPredictor`; evaluated on unseen PFAS datasets |
| 2026-08-18 | `4f16fb1` | Rigorous thermodynamic state flags for the physics engine |

The restructure on 17 August is the point at which the project became reproducible. Before it,
scripts, data and outputs lived together and PYTHONPATH was implicit.

The 18 August commits introduce the **LSER (Abraham linear solvation energy relationship)**
descriptor bridge and the thermodynamic state flags. The flags commit is the origin of the
central lesson: the flags were correct, complete, and **wired to nothing**.

### 6.5 Phase 4 — The gated rewrite and coupling (25 August 2026)

| Date | Commit | Content |
|---|---|---|
| 2026-08-25 | `61c5264` | **Coupled ML parameter learning into gated physics simulation** |

This single commit carries the independent gated simulator (`src/gated_hybrid_simulator.py`,
897 lines), the V2 parameter wiring, and the coupled V3 architecture. It is the culmination of
the failure analysis documented in `docs/Equation_Error_Flow_and_Gated_Refinement.md` (1,119
lines) — a document longer than most of the code it critiques.

### 6.6 The shape of the turmoil

Plotted as a narrative rather than a timeline:

```
Feb 19    Build a good model            → it scores 1.31 pp MAE above 90% removal
Feb 19    Run low-zone diagnostics      → 28.17 pp MAE, 57% false-high on low rows
Feb 22    "BEtter??"                    → the crisis of confidence
Feb–Jun   Study membrane transport      → 266-line equation handbook
Jun 30    Inject physics into ML        → Steric_Hindrance_Ratio feature
Jul 01    Ship it                       → Flask + dashboard, KNN fallback
Aug 17    Make it reproducible          → src/scripts/data/models/results/docs
Aug 18    Add real physics              → LSER, thermodynamic state flags
Aug 18    Discover the flags do nothing → the saturation catastrophe
Aug 18    Write the 1,119-line autopsy  → Equation_Error_Flow_and_Gated_Refinement.md
Aug 25    Rebuild from scratch, gated   → V1 → V2 → coupled V3
Aug 25    Promotion decision: FALSE     → and say so
```

Three times the project reached something that worked and then proved to itself that it should
not be trusted. That pattern — *build, diagnose, refuse to promote, rebuild* — is the method,
not a deviation from it.

---

## 7. Architecture 1a: the legacy tabular machine-learning pipeline

### 7.1 Design

The first major implementation was a conventional, data-driven model-selection pipeline built
directly around the Nature workbook.

| Property | Value |
|---|---|
| Rows | 1,501 |
| Split | random 80/20 by row |
| Training rows | 1,200 |
| Test rows | 301 |
| Raw features | 53 |
| Retained features | 49 (after removing identifier-like fields) |
| Removed identifiers | membrane name, contaminant label, CAS number, SMILES |
| Imputation | KNN for numeric fields |
| Dimensionality control | correlation-cluster reduction + variance-inflation-factor checks |
| Categoricals | one-hot encoding for allowed fields |
| Tuning | Optuna |
| Candidate models | Histogram Gradient Boosting, Random Forest, Extra Trees, XGBoost, stacking ensemble |

### 7.2 The result that looked excellent

Of 1,501 observations, **760 had removal at or above 90%**. The best high-zone result came from
Histogram Gradient Boosting:

| Metric | Value |
|---|---:|
| MAE above 90% removal | **1.31 percentage points** |
| High-zone hit rate | **99.34%** |

At face value this is an outstanding regression result for literature-sourced chemistry data.

### 7.3 The result that killed it

On the **149 low-zone test rows**:

| Metric | Value |
|---|---:|
| MAE | **28.17 percentage points** |
| RMSE | **37.42** |
| False-high rate | **57.0%** |
| Mean overprediction | **+27.42 percentage points** |

And globally across all test rows:

| Metric | Value |
|---|---:|
| R² | **0.153** |
| RMSE | **26.36** |

**Interpretation.** The model had learned the dataset's marginal distribution, not the physics.
It predicted "high rejection" and was right 65% of the time by construction. On the rows where a
practitioner actually needs an answer — *will this contaminant break through?* — it was wrong
more than half the time, and wrong in the dangerous direction.

### 7.4 The two consequences

**Consequence 1 — Inverse design became untrustworthy.** The February inverse-design dashboard
recommends operating conditions to achieve a target removal. An apparently precise recommendation
resting on a model with a 57% false-high rate in the relevant regime is not a recommendation; it
is a liability.

**Consequence 2 — The validation philosophy changed permanently.** The legacy split was random by
row. The same chemical, or closely related membrane conditions, could appear in both training and
test. From this point onward every evaluation in the project used **canonical-molecule-disjoint
splits**, and the absence of membrane-disjoint validation was recorded as an explicit outstanding
limitation rather than ignored.

---

## 8. Architecture 1b: the PyTorch tabular self-attention network

Implementation: `src/heatdraft_pipeline.py` (1,247 lines).

### 8.1 Exploratory analysis and dimensionality reduction

An automated `visualize_data()` module generates:

- `.describe()` statistical profiles → `visualizations/0_data_statistics.csv`
- missing-value heatmap → `1_missing_values.png`
- feature distribution histograms (3 parts) → `2_numeric_distributions_part_{1,2,3}.png`
- Pearson correlation heatmap → `3_correlation_heatmap.png`
- **PCA and t-SNE projection with K-Means (n=4) clustering** → `4_clusters_and_dim_reduction.png`

**Rationale.** Two questions had to be answered before committing to a neural architecture:
(a) are the raw chemical properties skewed enough to justify a power transform, and (b) does the
data contain genuine structure that a network could learn? PCA and t-SNE answered (b)
affirmatively — the dataset contains **structured molecular–membrane–condition regimes rather
than one homogeneous population**.

That finding cuts both ways, and this is the subtle part: distinct regimes mean a network *can*
learn boundaries, and they also mean a **random row split can place near-identical points in both
train and test**, producing optimistic scores with no transfer. The clustering result is
simultaneously the justification for the architecture and the indictment of its validation.

### 8.2 Deterministic chemical imputation with RDKit

Rather than mean/median/KNN filling for chemical properties, missing values are computed from the
molecular graph:

| Property | RDKit descriptor |
|---|---|
| Molecular weight | `Descriptors.MolWt` |
| Hydrophobicity | `Descriptors.MolLogP` |
| Topological polar surface area | `Descriptors.TPSA` |
| Hydrogen-bond donors / acceptors | `NumHDonors` / `NumHAcceptors` |

**Rationale.** A molecule's molecular weight is a fixed physical constant determined by its
atomic graph. It is not the average of its neighbours in a spreadsheet. Statistical imputation of
a deterministic quantity injects noise where exactness is available, and — worse — makes the
imputed value depend on the dataset composition. Deterministic derivation guarantees correctness
and is reproducible independent of which rows happen to be present.

### 8.3 External API fallback: PubChem REST

For pKa1, which cannot be reliably computed from topology because it depends on complex aqueous
thermodynamics, the pipeline queries the **NIH PubChem REST API**:

```
SMILES → PubChem CID lookup → JSON record retrieval → empirical pKa extraction
```

Implementation: `fetch_pka_from_pubchem(smiles)` and `impute_pka1_pubchem(df)`.

**Rationale.** Local pKa prediction software is notoriously unreliable. Falling back to a curated
empirical database means the network learns from peer-reviewed laboratory values rather than
estimated noise. The cost is an external dependency and a rate-limited network call, mitigated by
caching.

### 8.4 Non-linear surrogate imputation: XGBoost with calibrated noise injection

For the **diffusion coefficient**, which is neither topologically derivable nor reliably present
in PubChem for niche pharmaceuticals, a standalone XGBoost regressor is trained on the clean
subset using `RD_MW`, `RD_LogP`, `RD_TPSA` as inputs.

Critically, after prediction, **Gaussian noise calibrated to the surrogate's own error is
injected**:

```python
np.random.normal(0, 0.0931)   # sigma = the XGBoost model's measured MAE
```

**Rationale — this is a subtle and important design decision.** A perfectly smooth, deterministic
surrogate prediction is *identifiable*. A downstream network can learn to recognise "this value
came from the imputer" and exploit that as a signal, effectively learning the imputer rather than
the chemistry. Injecting noise at the surrogate's known error scale forces imputed values to
carry the same variance signature as genuine laboratory measurements, removing the artificial
regularity that the network would otherwise exploit.

### 8.5 Feature engineering

**The Steric Hindrance Ratio (physics injection):**

```
S_h = r_contaminant / r_pore
```

**Rationale.** A neural network is a blank slate; it does not inherently know that a molecule
larger than the pore cannot pass. Injecting the ratio explicitly encodes steric exclusion: when
`S_h > 1.0`, removal mechanically approaches 100%. Providing this relationship directly, rather
than requiring the network to discover it from `r_contaminant` and `r_pore` separately,
substantially accelerates convergence — and is the conceptual seed of the entire later physics
programme.

**The pKa2 sparse-data indicator.** The secondary acid dissociation constant is missing for over
70% of rows because many compounds simply have no second dissociation point. Rather than dropping
the column or imputing impossible physics, a binary indicator `has_pka2` is created and missing
values are zero-filled.

**Rationale.** Missingness here is *informative*, not accidental. A missing pKa2 means "this
molecule does not have one", which is chemical information. The binary flag converts sparse data
into a classification signal distinguishing single- from double-dissociation compounds.

**Collinearity pruning.** A complete Pearson correlation matrix is computed and any feature with
|r| > 0.90 against another feature (excluding the target) is dropped.

**Rationale.** Two features at 95% correlation carry practically identical information. Feeding
both confuses the attention mechanism into double-counting that trait and inflates the embedding
dimensionality without adding signal.

**Yeo–Johnson power transformation.** `sklearn.preprocessing.PowerTransformer(method="yeo-johnson")`
is applied to all numerical features.

**Rationale.** Raw feature scales differ by orders of magnitude — pH spans 1–14 while pressure
spans 100–2,000 kPa. Un-normalised, the loss gradients explode or vanish and the Adam optimizer
fails. Yeo–Johnson was chosen specifically over Box–Cox because it **handles zero and negative
values**, which Box–Cox cannot, and several descriptors (LogP, charge) are legitimately negative.

**Hard ban on imputing experimental conditions.** A strict `.dropna()` rule drops any row missing
applied pressure, feed pH, or cross-flow velocity.

**Rationale.** This is the sharpest data-integrity decision in the pipeline. Chemical properties
are intrinsic and can be derived. Laboratory conditions are *arbitrary choices made by a human
experimenter*. Imputing a missing pressure with a median of 1,500 kPa does not fill a gap — it
fabricates an experiment that never happened and presents it to the network as ground truth.
Dropping the rows costs sample size and buys integrity.

### 8.6 The TabularAttentionNet architecture

```python
class TabularAttentionNet(nn.Module):
    def __init__(self, num_features, d_model=32, n_heads=4, num_layers=2, dropout=0.1)
```

Each scalar feature is projected into a `d_model`-dimensional vector — every spreadsheet column
becomes a **token**. These tokens pass through `nn.TransformerEncoderLayer` with
Query–Key–Value self-attention.

**Rationale.** Standard dense MLPs are historically weak on tabular data because the first layer
mixes all columns indiscriminately with static weights. Self-attention lets the network compute
**dynamic attention weights between columns**. Concretely, it can learn to attend strongly to
`Molecule Charge` *only when* `Membrane Zeta Potential` is strongly negative — which is a direct
learned analogue of electrostatic repulsion. The interaction is conditional and data-dependent,
which static weights cannot express.

### 8.7 Loss function and class balance

Two custom components address the regime-imbalance trap directly:

```python
def make_zone_labels(y, threshold=REMOVAL_ZONE_THRESHOLD)
def make_zone_sample_weights(...)
class BalancedZoneHuberLoss(nn.Module):
    def __init__(self, beta=ROBUST_LOSS_BETA)
    def forward(self, preds, targets, sample_weights=None)
```

- **Zone labelling** splits rows into low- and high-removal regimes at a declared threshold
- **Zone sample weighting** upweights the sparse low-removal regime
- **Huber loss** (β-parameterised) is robust to the outliers that dominate the low-rejection band

`calculate_zone_metrics()` and `print_zone_metrics()` then report performance **separately per
zone**, making it structurally impossible to hide a low-zone failure behind an aggregate score.
This is the direct implementation of the lesson from Chapter 7.

### 8.8 Optuna hyperparameter optimisation

**Tree-structured Parzen Estimator (TPE)** Bayesian optimisation over embedding width, attention
head count, layer count, learning rate, and dropout, bound to a **persistent SQLite database**
(`optuna_tuning_history.db`, study name `Self-Attention-Tuning`).

**Rationale for persistence.** Guessing Transformer depth and width is infeasible. Bayesian
search over the architecture space is efficient, and binding it to a persistent store means a
crashed or paused run resumes with full memory of which shapes already failed — zero wasted
compute across multi-day training.

### 8.9 Regularisation and the custom early-stopping algorithm

Three layers of overfitting defence, necessary because the dataset has only ~1,140 usable rows
after cleaning:

1. **L2 weight decay** (`1e-4`) hardcoded in the Adam optimizer
2. **High dropout floor** — Optuna constrained to select between 20% and 50%
3. **Tandem Shifting Patience early stopping** — custom algorithm

**Why standard early stopping failed.** The training loop uses `ReduceLROnPlateau`, which takes
progressively smaller steps. Standard early stopping compares each epoch to the *all-time best*
and terminates when that record is not beaten within the patience window. With a decaying
learning rate, late-stage improvements are genuine but small, and standard early stopping kills
training before the model escapes a complex local minimum.

**The fix.** Tandem Shifting Patience resets the patience counter if the model improves over the
*immediately previous epoch*, not over the historical best. This permits slow, monotonic descent
out of a local minimum while still terminating on genuine stagnation.

### 8.10 Output constraint and diagnostics

**Physical boundary clamping.** `np.clip(test_preds, 0.0, 100.0)` is applied before metrics are
computed.

**Rationale.** Neural networks operate on unbounded real domains. Presented with an extreme
outlier — a molecule ten times larger than the pore — an unconstrained regression head may output
105% or −2% rejection. A physical membrane can do neither. The clamp enforces reality before MSE
and R² are computed, so the reported metrics describe physically admissible predictions.

**Permutation feature importance.** Each feature's values are shuffled across the test set, the
corrupted data is passed through the network, and the MSE inflation is recorded.
→ `visualizations/6_feature_importance.png`

**Rationale.** This is the only available proof that the network relies on physics rather than
spurious correlation. If shuffling the Steric Hindrance Ratio causes a large error spike, the
network has demonstrably learned size-exclusion mechanics.

**Error analysis against physical constraints.** Absolute prediction error is plotted against the
actual values of the top three most important features.
→ `visualizations/7_error_analysis.png`

**Rationale.** An aggregate accuracy figure is insufficient for an engineering report. Plotting
error against physical variables reveals *operational boundaries* — for example, whether accuracy
stays tight during normal operation but becomes erratic above pH 12. This is how a model's
validity envelope is established rather than assumed.

**Predicted vs actual with 1:1 line.** → `visualizations/5_predicted_vs_actual.png`

### 8.11 Verdict on Architecture 1

The self-attention network is a competent, carefully regularised implementation with genuine
physics injection and honest zone-stratified reporting. It nonetheless inherits the fundamental
limitation of Architecture 1a: **it has no concept of transport.** It cannot say *why* a
prediction is what it is, cannot extrapolate to unseen membrane chemistry, and cannot be
interrogated when it is wrong. That is what drove the move to first principles.

---

## 9. Architecture 2: the first-principles RO/NF transport engine

Implementation: `src/simulate_removal.py` (1,898 lines), class `OmniMembraneSimulator`.
Equation reference: `docs/Engine_Equations_Calibrated.md`.

This chapter reproduces the complete implemented equation sheet **in the exact order the code
evaluates it**, because the evaluation order is where the defects live.

### 9.1 Scope of the simulator

`OmniMembraneSimulator` implements four process modes:

| Mode | Method | Physics |
|---|---|---|
| **RO/NF** | `simulate_mode_RO` | pressure-driven rejection (the project focus) |
| **Membrane distillation** | `simulate_mode_MD` | thermal, Antoine vapour pressure, temperature polarization |
| **Pressure-retarded osmosis** | `simulate_mode_PRO` | dual polarization, structural parameter, power density |
| **Electrodialysis** | `simulate_mode_ED` | ion flux, limiting current density, current efficiency |

Only the RO/NF mode is validated in this report. The other three exist because the underlying
equation handbook covers them and the object model made them cheap; they are not evidence of
anything.

### 9.2 PART 0 — the learnable parameter vector

Twenty-four learnable parameters, fitted by `scripts/calibrate.py`, stored in
`models/calibrated_params.json`. Everything else in the engine is a **fixed structural constant**.

| # | Parameter | Sits in | Default | Fitted | Bounds |
|---|---|---|---:|---:|---|
| 1 | `pore_scale` | steric pore radius | 1.00 | 0.8376 | [0.70, 2.60] |
| 2 | `steric_exp` | steric partition exponent | 2.00 | 1.402 | [1.00, 3.00] |
| 3 | `align_gain` | orientation alignment | 1.60 | 0.3733 | [0.00, 4.00] |
| 4 | `hydration_k` | hydration shell | 0.06 | 0.00051 | [0.00, 0.20] |
| 5 | `eps_pore` | dielectric exclusion | 42.0 | 30.64 | [10.0, 80.0] |
| 6 | `dipole_amp` | neutral-polar valence | 0.90 | 0.6933 | [0.00, 2.00] |
| 7 | `dipole_slope` | polar-density slope | 1.50 | 0.9150 | [0.30, 4.00] |
| 8 | `donnan_scale` | Donnan charge ratio | 1.00 | 2.801 | [0.10, 3.00] |
| 9 | `tortuosity` | pore diffusion path | 2.50 | 1.473 | [1.00, 6.00] |
| 10 | `dm_factor` | solution–diffusion base | 0.02 | 0.1854 | [0.001, 0.20] |
| 11 | `km_base` | SD partition prefactor | 0.002 | 0.02114 | [1e-4, 0.02] |
| 12 | `km_logp` | SD LogP slope | 0.50 | 1.516 | [0.00, 1.50] |
| 13 | `hbond_k` | H-bond friction | 0.20 | 0.0849 | [0.00, 0.60] |
| 14 | `reject_gain` | global leakage calibration | 1.00 | 0.4400 | [0.30, 1.50] |
| 15 | `aspect_gain` | shape → aspect ratio | 4.00 | fit | [1.00, 8.00] |
| 16 | `creep_k` | loading → surface creep | 0.20 | fit | [0.02, 1.00] |
| 17 | `entangle_gap` | SD size cutoff (nm) | 0.28 | fit | [0.20, 0.50] |
| 18 | `entangle_exp` | SD cutoff steepness | 8.00 | fit | [2.00, 12.0] |
| 19 | `swell_a` | Flory–Huggins χ base | 0.50 | fit | [0.20, 0.80] |
| 20 | `swell_b` | Flory–Huggins χ curve | 0.10 | fit | [0.00, 0.40] |
| 21 | `zeta_charge_scale` | \|ζ\| → fixed charge | 0.37 | fit | [0.05, 2.00] |
| 22 | **`hydro_gain`** | **hydrophobic bypass strength** | **0.00** | **fit** | **[0.00, 5.00]** |
| 23 | `hydro_logp` | bypass LogP sensitivity | 1.00 | fit | [0.30, 3.00] |
| 24 | `hydro_size` | bypass size scale (nm) | 0.50 | fit | [0.30, 0.80] |

Row 22 is highlighted deliberately. `hydro_gain = 0.00` by default, and it stayed at zero. The
entire hydrophobic bypass pathway — a fully implemented, physically motivated parallel transport
channel — was **multiplied by zero for the life of the legacy engine**. Chapter 13.2 quantifies
what that cost.

Defaults reproduce the original hand-tuned engine exactly; nothing changes until fitted. Fitted
values for parameters 1–14 come from the 14-parameter run (validation MAE 16.7%); 15–24 populate
from the 24-parameter fit.

### 9.3 PART 1 — molecular descriptors (RDKit, cached per SMILES)

**Volume-equivalent Stokes radius** from computed molar volume `V_m`:

```
r_s = ( 3 * V_m / (4 * pi * N_A) )^(1/3) / 100        [m]
```

**Formal charge heuristic** (SMARTS proxy, overridden per row by dataset charge):

```
z = count[N;!H0] - count[C(=O)[O-,OH]]
```

**The charge/speciation contract** — three rules, and the second is the one that repeatedly
caused bugs:

1. A *measured fractional charge* is already the effective charge at the row's pH and enters the
   dielectric and Donnan equations **directly**.
2. A *nominal integer valence* is speciated **only when explicitly marked nominal**:
   ```
   acids: z_eff,pH = z_nominal / (1 + 10^(pKa - pH))
   bases: z_eff,pH = z_nominal / (1 + 10^(pH - pKa))
   ```
3. This prevents applying Henderson–Hasselbalch **twice** to datasets that already computed
   pH-dependent charge.

The Nature workbook contains fractional charges such as −0.8735, +0.8504, +0.9892. These are
already effective row-condition charges. Re-speciating them attenuates them a second time,
silently weakening every electrostatic term.

Other descriptors: `MW`, `LogP`, `HBD`, `HBA`, `TPSA`, `asphericity`, `eccentricity`.

### 9.4 PART 2 — solvent and solute transport properties

```
Hydration shell:        r_hyd = r_s * (1 + hydration_k * (HBD + HBA))
Viscosity:              mu(T) = 0.00089 * exp( 1500 * (1/T - 1/298.15) )
Stokes–Einstein:        D_i = k_B * T / (6 * pi * mu * r_hyd)

Wilke–Chang cross-check (reported as a feature):
    V_A  = (4/3) * pi * (r_s*100)^3 * N_A                              [cm3/mol]
    D_WC = 7.4e-8 * ((2.6*18)^0.5 * T) / ((mu*1000) * V_A^0.6) * 1e-4  [m2/s]

Temperature Correction Factor (piecewise):
    TCF = exp( k_tcf * (1/298.15 - 1/T) )
    k_tcf = 2640  if T >= 298.15 K
    k_tcf = 3020  if T <  298.15 K
```

The TCF discontinuity at 25 °C is a real feature of the ASTM correlation, not an implementation
artifact.

### 9.5 PART 3 — ellipsoidal geometry

```
shape = max(asphericity, 0.6 * ecc)
p     = 1 + aspect_gain * clamp(shape, 0, 0.95)      # aspect ratio a/b
b     = r_s / p^(1/3)                                # semi-minor
a     = p * b                                        # semi-major
```

Volume-conserving: `a * b² = r_s³`.

### 9.6 PART 4 — orientational partition function (the probabilistic core)

This is the most physically sophisticated component of the legacy engine. The ellipsoid tilts at
angle θ to the pore axis; its blocking radius sweeps between the minor axis (aligned) and the
major axis (broadside). A Boltzmann average over orientation gives the steric partition
coefficient.

```
Effective steric pore radius:
    r_p_eff = pore_scale * r_p

Wall shear rate and rotational diffusion:
    gamma_dot = 8 * u / d_h
    D_rot     = k_B * T / (8 * pi * mu * b^3)
    Pe_rot    = gamma_dot / D_rot            # rotational Peclet (Jeffery-orbit alignment)

Alignment strength (surface creep softens it):
    alpha = align_gain * ln(1 + Pe_rot) * (1 - 0.5 * P_creep)

Per-orientation blocking radius and steric term:
    r_eff(theta)  = sqrt( (b*cos theta)^2 + (a*sin theta)^2 )
    lambda(theta) = r_eff(theta) / r_p_eff
    Phi_st(theta) = (1 - lambda)^steric_exp   if lambda < 1, else 0

Boltzmann x solid-angle weight, 32-point quadrature:
    w(theta)    = exp(-alpha * sin^2 theta) * sin theta
    Phi_orient  = SUM[ Phi_st(theta) * w(theta) ] / SUM[ w(theta) ]
    lambda_eff  = SUM[ lambda(theta) * w(theta) ] / SUM[ w(theta) ]
```

**Why this matters.** A spherical-radius model cannot represent a flexible or elongated molecule
approaching a pore. The Jeffery-orbit alignment term captures the physical reality that shear
flow preferentially orients elongated molecules along the flow axis, reducing their effective
blocking radius. This is genuine transport physics, not a fitting device.

**Its limitation, established later.** The formulation still assumes a rigid ellipsoid. For
flexible polyols such as xylitol, the minimum cross-section and orientation cannot be captured by
any rigid-body description — which is exactly what the xylitol failure (Chapter 13.6) shows.

### 9.7 PART 5 — hindered transport factors (Renkin / Bungay–Brenner)

Evaluated at `lambda = lambda_eff`:

```
Diffusive hindrance:
    K_d = 1 - 2.104*lambda + 2.09*lambda^3 - 0.95*lambda^5     (>= 0)

Convective hindrance (SHP form):
    K_c = (2 - (1-lambda)^2) * (1 + 0.054*lambda - 0.988*lambda^2 + 0.441*lambda^3)
```

### 9.8 PART 6 — dielectric (Born) exclusion, DSPM-DE

Confined-pore water has lower permittivity than bulk; charged and polar solutes pay a solvation
penalty.

```
Polar-surface density and effective valence:
    polar_density = TPSA / MW
    z_dipole      = dipole_amp * tanh( dipole_slope * polar_density )
    z_eff         = sqrt( z^2 + z_dipole^2 )

Born solvation energy and partition:
    dW_Born  = z_eff^2 * e^2 / (8 * pi * eps_0 * r_s) * ( 1/eps_pore - 1/eps_bulk )
    Phi_diel = exp( -dW_Born / (k_B * T) )        with eps_bulk = 80
```

The fitted `eps_pore = 30.64` versus bulk 80 reflects the standard physical picture of confined
water: hydrogen-bond network disruption near a polymer wall reduces the effective dielectric
constant substantially.

The `z_dipole` term is an extension beyond textbook DSPM-DE: it gives **neutral but strongly
polar** molecules an effective valence, so they receive a Born penalty. Without it, a neutral
polar solute would see no dielectric exclusion at all, which is physically wrong.

### 9.9 PART 7 — Donnan co-ion exclusion

Fixed membrane charge `X_d` repels like-signed solutes; its sign and magnitude derive from the
row's zeta potential.

```
X_d = -zeta_charge_scale * |zeta_mV|             (sign follows sign(zeta))

Charge ratio:
    rho = donnan_scale * |X_d| / (2 * C)

Partition (co-ion repelled; counter-ion capped at 1):
    Phi_Donnan = ( sqrt(rho^2 + 1) - rho )^|z|   if sign(z) == sign(X_d), else 1
```

**The known weakness.** `X_d` is derived from *surface* zeta potential, which is not the same
physical quantity as the *internal* fixed charge density of the selective layer. The conversion
scale is a fitted parameter absorbing that mismatch. Additionally, `C` should be background
electrolyte concentration but the workbook only reports trace solute concentration — a
substitution flagged with a warning and a wide uncertainty band in the gated rewrite.

### 9.10 PART 8 — total partition and reflection coefficient

```
Phi_total = Phi_orient * Phi_diel * Phi_Donnan
sigma     = clamp( 1 - K_c * Phi_total , 0, 1 )
```

**This is where the catastrophe originates.** Because the partition factors multiply, a single
near-zero factor drives `Phi_total → 0`, hence `sigma → 1`, hence total rejection —
*independently of every other mechanism in the model*. See Chapter 13.

### 9.11 PART 9 — hydrodynamics and concentration polarization (per spatial node)

```
Dimensionless groups:
    Re = rho * u * d_h / mu
    Sc = mu / (rho * D_i)
    Sh = 1.85 * (d_h/L * Re * Sc)^0.33        (laminar, Re < 2100)
       = 0.023 * Re^0.8 * Sc^0.33             (turbulent)
    f  = 96/Re (laminar) or 0.316 * Re^-0.25 (turbulent)
    k  = Sh * D_i / d_h                        (mass-transfer coefficient)

Concentration polarization:
    CP = exp( J_w / k )

Osmotic non-ideality (Pitzer-lite), m ~ C/1000:
    phi_osm(C) = 1 - 0.35*sqrt(m) + 0.15*m
    pi(C)      = phi_osm(C) * C * R * T
```

### 9.12 PART 10 — implicit water-flux loop (Picard, under-relaxed)

Membrane resistance is swollen by Flory–Huggins affinity:

```
chi      = swell_a + swell_b * |LogP - 1.5|^2
swelling = clamp(chi, 0.5, 1)
R_m      = R_m_base * swelling
```

Iterate to convergence:

```
CP  = exp( J_w / k )
NDP = P - sigma * ( pi(C*CP) - pi(C) )
J_w = 0.1 * max(0, NDP / (mu * R_m)) + 0.9 * J_w      # 10% under-relaxation
```

Under-relaxation at 0.1 is required because the flux–polarization coupling is a positive feedback
loop: higher flux raises polarization, which raises osmotic pressure, which chokes flux. Direct
substitution oscillates.

### 9.13 PART 11 — solute permeability, two parallel pathways

```
1. Hindered pore diffusion:
    P_s_pore = Phi_total * K_d * D_i / ( delta_m * tortuosity )

2. Solution–diffusion through the dense layer:
    K_m              = km_base * exp( km_logp * max(0, LogP) )
    entanglement     = exp( -( r_s_nm / entangle_gap )^entangle_exp )
    h_bond_friction  = exp( -hbond_k * (HBA + HBD) )
    D_m              = D_i * dm_factor * entanglement * h_bond_friction
    P_SD             = D_m * K_m / delta_m

3. Total:
    P_s = P_s_pore + P_SD
```

The comment in the source says "two parallel pathways". Chapter 13.1 shows that downstream logic
makes this false.

### 9.14 PART 12 — Spiegler–Kedem–Katchalsky rejection

```
Real rejection:
    F      = exp( -(1 - sigma) * J_w / P_s )
    R_real = sigma * (1 - F) / (1 - sigma * F)
    R_real = 1   if P_s -> 0 or sigma -> 1

Observed rejection (polarization-corrected):
    R_obs = R_real / ( R_real + (1 - R_real) * CP )
```

### 9.15 PART 12b — hydrophobic permeation bypass

A small greasy solute can cross the membrane by **dissolving into and diffusing through the
polymer**, even when the pore sterically reflects it. Applied per node, after SKK:

```
1. Hydrophobic partition into polymer (LogP NOT clamped, so hydrophilic solutes stay rejected):
       K_hydro = exp( hydro_logp * LogP )

2. Size gate (small molecules dissolve/diffuse more easily):
       G_size = exp( -( r_s_nm / hydro_size )^2 )

3. Bypass permeance (a solution-diffusion conductance):
       P_hydro = hydro_gain * D_i * K_hydro * G_size / delta_m     [m/s]

4. Flux-diluted passage fraction (bounded 0..1):
       passage_hydro = P_hydro / ( J_w + P_hydro )

5. Relaxed observed rejection:
       R_obs <- R_obs * ( 1 - passage_hydro )
```

**The bypass is genuinely coupled, not bolted on:**

- `D_i` carries the hydration shell, temperature and viscosity — a bulkier hydration shell slows
  the bypass
- `J_w` is the converged water flux from PART 10, itself set by pressure, swelling, `sigma` and
  CP. Higher flux **dilutes** the bypass, so the same solute leaks *less* at high pressure — a
  genuine feedback with the flux loop
- `LogP` raises both `K_m` (PART 11) and `K_hydro` here — hydrophobicity acts through two coupled
  channels
- `r_s` feeds both the steric partition that *creates* rejection and `G_size` that *relaxes* it —
  the two size dependencies oppose each other, which is exactly the small-molecule regime the
  bypass targets

`hydro_gain = 0` disables the channel and reproduces the previous engine exactly. **It was zero.**

### 9.16 PART 13 — 1D module mass balance (10-node plug flow)

Marched along element `dz` at each node:

```
local_permeate = J_w * W * dz
P  <- P - f * (rho * u^2) / (2 * d_h) * dz          # Darcy-Weisbach pressure drop
u  <- max(0.01, u - (J_w / d_h) * dz)                # water removal slows crossflow
C  <- C * ( 1 + (J_w * R_obs * dz) / (u * d_h) )     # wall enrichment

Cup-mixed permeate concentration:
C_p = SUM[ local_permeate * C_node * (1 - R_obs) ] / SUM[ local_permeate ]
```

### 9.17 PART 14 — global soft calibration and output

A lumped pore-size-distribution / defect-leakage correction on the pass fraction:

```
passage     = clamp( C_p / C_f , 0, 1 )
passage_cal = passage ^ reject_gain
Rejection_% = 100 * ( 1 - passage_cal )
```

`reject_gain < 1` lifts passage most where the ideal model rejects hardest. The fitted value of
**0.4400** is a strong correction — and its magnitude is itself evidence that the upstream
equations were systematically over-rejecting. A calibration constant doing this much work is a
symptom, not a solution.

### 9.18 PART 15 — auxiliary relations

```
Langmuir adsorption -> surface creep probability:
    q_max   = max(1, 10*LogP)
    K       = max(0.01, 0.5*LogP)
    q       = q_max * K * C / (1 + K * C)
    P_creep = 1 - exp( -creep_k * q )

Antoine water vapour pressure (MD mode):
    p_sat(T) = 10^( 8.07131 - 1730.63/(233.426 + T_C) ) * 133.322     [Pa]
```

### 9.19 Additional implemented mechanisms

Beyond the core chain, `OmniMembraneSimulator` implements:

| Method | Physics |
|---|---|
| `confined_viscosity_dielectric(r_p_nm)` | pore-size-dependent viscosity and permittivity |
| `dehydration_barrier(...)` | hydration-stripping penalty at confinement |
| `sorption_breakthrough(R_steady, time, logp)` | time-dependent adsorption → breakthrough |
| `xdlvo_fouling_factor(delta_gs_m, C_feed)` | extended DLVO adhesion energy |
| `wenzel_contact_angle(theta_Y, rms_roughness)` | roughness-corrected wetting |
| `time_fouling_factor(...)` | flux-dependent time fouling |
| `estimate_from_mwco(mwco_da, r_p)` | pore radius from molecular-weight cutoff |
| `lser_rejection(E,S,A,B,V)` / `lser_chemical_affinity(...)` | Abraham LSER descriptor bridge |
| `interpolate_log_d(log_d_55, log_d_74, pH)` | LogD interpolation to experimental pH |
| `psd_weighted_sigma(r_s, r_p_mean, sigma_p=0.22)` | pore-size-distribution-weighted reflection |
| `effective_solubility(WS, pH, pka, z)` | pH-corrected solubility for precipitation |
| `combine_removal_mechanisms(...)` | final mechanism combination |

### 9.20 Baseline performance

| Benchmark | Rows | MAE (pp) | R² |
|---|---:|---:|---:|
| Nature full-input | 1,501 | 14.1 | 0.172 |
| Nature core per-row | 1,501 | 13.92 | 0.212 |
| Radjenović/WATRES external | 16 | 15.2 | −0.216 |

Interpretable, mechanistically complete, and **wrong in a structured, diagnosable way** — which
turned out to be far more valuable than being right for unknown reasons.

---

## 10. Supporting subsystems

Three subsystems were built to make the physics engine honest about what it does and does not
know. They are not modelling contributions in themselves; they are the infrastructure that makes
the modelling claims defensible.

### 10.1 Bounded empirical conditions

Reference: `docs/Empirical_Conditions.md`. Implementation: `OmniMembraneSimulator.EMPIRICAL_DEFAULTS`
and `EMPIRICAL_BOUNDS`.

The simulator separates three categories of number that had previously been indistinguishable in
the source:

| Category | Examples | Mutability |
|---|---|---|
| **1. Fundamental constants** | gas constant, Faraday constant, Boltzmann constant, elementary charge, Avogadro constant, vacuum permittivity | **Fixed forever** |
| **2. Calibrated rejection parameters** | the 24 learnable parameters | Fitted, stored in `calibrated_params.json` |
| **3. Empirical conditions and correlation assumptions** | Sherwood coefficients, Langmuir scales, osmotic corrections, numerical controls | Configurable within declared bounds |

**Why this separation matters.** Before it, a Sherwood correlation coefficient and the Boltzmann
constant were both just floats in the source. Nothing prevented an experiment from silently using
an impossible pressure, temperature, pore size, solver setting, or correlation coefficient.

Configuration:

```python
sim = OmniMembraneSimulator(
    feed_pressure_bar=8.0,
    pore_radius_nm=0.34,
    empirical_conditions={
        "sherwood_laminar_coeff": 2.1,
        "langmuir_qmax_logp_scale": 8.0,
        "module_steps": 20,
    },
)
```

Unknown keys and out-of-range values **raise**. For explicit sensitivity analysis,
`bounds_policy="clip"` clips to the nearest declared bound instead:

```python
sim = OmniMembraneSimulator(bounds_policy="clip", empirical_conditions={"module_steps": 500})
assert sim.empirical["module_steps"] == 100
```

**The empirical groups:**

| Group | Configurable values |
|---|---|
| Solvent and temperature | water density, bulk dielectric, reference viscosity, viscosity activation, TCF activation |
| Molecular estimation | fallback solute density, Wilke–Chang association factor, prefactor, volume exponent |
| Shape and orientation | eccentricity weight, descriptor cap, rotational drag, creep/alignment coupling |
| Thermodynamics | osmotic square-root and linear corrections, Flory–Huggins LogP centre |
| Adsorption | Langmuir capacity floor, LogP capacity scale, affinity floor, LogP affinity scale |
| Membrane wetting | reference contact angle, contact-angle scale |
| Module transport | Reynolds transition, laminar/turbulent Sherwood coefficients and exponents, friction coefficients and exponent, shear factor |
| Numerical controls | axial steps, Picard iterations, relaxation, tolerance, CP cap, minimum velocity |

Operating-condition bounds are validated for module dimensions, pore radius, membrane charge,
thickness, temperature, velocity, pressure, hydraulic diameter, membrane resistance, pump
efficiency, dielectric constant, concentration, contact angle, zeta potential, solute charge, pH
and pKa.

**Verification that the refactor changed nothing:** the empirical defaults reproduce the former
hardcoded equations exactly. The post-refactor benchmark retains all 1,501 Nature rows and all 16
external rows, at MAE 14.1 / 13.92 / 15.2 as in §9.20.

### 10.2 Provenance-aware parameter resolution

Reference: `docs/Missing_Parameter_Inference.md`. Implementation: `src/parameter_resolution.py`
(`ParameterSpec`, `ResolvedParameter`, `ParameterResolver`, `JsonReferenceParameterProvider`,
`MissingParameterError`).

**Three policies:**

| Policy | Behaviour |
|---|---|
| `legacy` | preserve historical fixed-default behaviour |
| `infer` | resolve missing values from deterministic relations, an optional estimator, and bounded theory priors, then **propagate their uncertainty** |
| `strict` | reject incomplete physical states outright |

**Resolution order** (strictly ordered, first match wins):

1. explicit measured input
2. deterministic physical derivation
3. optional fitted / ML estimator
4. bounded theory prior or legacy default

> **No runtime resolution step has access to measured rejection.** This is enforced structurally,
> not by convention.

**Usage:**

```python
from simulate_removal import OmniMembraneSimulator

sim = OmniMembraneSimulator(missing_parameter_policy="infer")
result = sim.simulate_mode_RO_distribution(
    "CCO", pore_radius_nm=0.40, pressure_bar=8.0, samples=32,
)
```

`result` contains the central equation result, an **80% rejection interval**, resolved parameter
values and bounds, provenance, confidence, sensitivities, and warnings. The numeric
`simulate_mode_RO` return remains backward-compatible.

Each resolved parameter carries: value, lower and upper plausible bounds, units, provenance tier
(measured / deterministically derived / database / ML estimate / theory prior), confidence, source
record or reference, missingness reason, and **whether it is permitted to activate a mechanism**.

That last field is the important one. A parameter resolved from a theory prior may be good enough
to keep the numerics stable and *not* good enough to switch on an electrostatic exclusion term.

### 10.3 Bounded inverse calibration — the only component permitted to see the target

Implementation: `src/inverse_calibration.py` (`BoundedInverseCalibrator`, `InverseCalibrationResult`).

**Algorithm:** Sobol multi-start search (256 candidates, 8 starts) → bounded L-BFGS-B refinement
→ differential evolution as fallback.

**Returns:** the closest plausible shared parameter set, near-optimal ranges, boundary hits, and
**identifiability classifications**.

**The discipline:** inverse fitting must be performed at a physically meaningful *group* level —
membrane/reference, or compound/membrane. Fitting every parameter freely for every individual
observation is curve-fitting, not predictive validation, and the class refuses to present it as
such.

**What it found — a structural failure, reported as such.** Applied to an 8-row NF200 group from
a single reference:

| Property | Value |
|---|---|
| Group | NF200, "The role of membrane surface charge and solute physico-chemical properties in the rejection of organic acids by NF membranes" |
| Rows | 8 |
| Fitted `defect_fraction` | 0.19169 (**boundary hit**) |
| Fitted `pore_scale` | 1.94592 (**boundary hit**) |
| Fitted `donnan_screening` | 0.43831 |
| Objective | 3.339 |
| **MAE after free fitting** | **24.72 pp** |
| Predictions | 75.73, 76.20, 76.52, 76.66, 76.70, 76.72, 76.73, 76.73 |
| Near-optimal ranges | collapsed to single points |
| Identifiability | **all three: `undetermined`** |
| **Classification** | **`equation_structure_failure`** |

Read the prediction list carefully. Eight different experimental rows, three parameters fitted
freely against the measurements themselves, and the model returns **essentially the same number
eight times** (75.7 → 76.7, a 1.0-point spread) with a 24.72-point MAE.

This is the cleanest possible demonstration that the problem was never a missing parameter value.
When bounded plausible parameter sweeps cannot move the result toward the target even with the
answer in hand, the **equation structure itself** is the constraint. The calibrator was built to
find good parameters and instead produced a formal proof that no parameters would do.

That single result justified the complete rewrite in Chapter 12.

---

## 11. Architecture 3: the situation-aware residual hybrid

Reference: `docs/Hybrid_Rejection_Model.md`. Implementation: `src/hybrid_rejection.py`
(`HybridRejectionPredictor`, `build_hybrid_features`). Training:
`scripts/train_hybrid_residual.py`.

### 11.1 Design

The hybrid keeps the calibrated physics simulator as its baseline and uses a small
`HistGradientBoostingRegressor` **only to predict the remaining rejection error**:

```
e            = R_observed - R_physics
R_hybrid     = clip( R_physics + gate * predicted_error , 0, 100 )
```

**Design constraints, each chosen to prevent a specific failure mode:**

| Constraint | Failure it prevents |
|---|---|
| No contaminant names or membrane product names as features | learning brand identity instead of physics |
| Molecule-disjoint train/validation/test partitions | chemical leakage inflating scores |
| ML correction capped at ±45 rejection points | unbounded override of physics |
| Validation-derived regime gates disable unhelpful corrections | correcting in a regime where correction hurts |
| Missing or out-of-range features shrink the correction toward physics | confident correction from absent evidence |
| API returns physics baseline, correction, gate and final result | unauditable output |

### 11.2 Feature set

27 features: physics prediction, molecular weight, Stokes radius, LogP, TPSA, hydrogen bonding,
shape descriptors, aromaticity, pore radius, pressure, zeta potential, contact angle, charge, pH,
pKa, concentration, membrane class, size/pore ratio, pressure/pore ratio, charge–zeta interaction,
LogP–wetting interaction, and **missing-condition indicators**.

The missing-condition indicators are the mechanism by which the model learns *that it is
uncertain*, not merely *what to predict*.

### 11.3 Split and results

| Cohort | Rows | Molecules |
|---|---:|---:|
| Training | 735 | 110 |
| Validation | 225 | 37 |
| Holdout | 158 | 37 |
| External (Radjenović) | 16 | — |

| Evaluation | Physics MAE | Hybrid MAE | Physics RMSE | Hybrid RMSE |
|---|---:|---:|---:|---:|
| Molecule-disjoint holdout (205-row variant) | 17.95 | **16.01** | 28.16 | **24.80** |
| Radjenović/WATRES external | 15.17 | **14.49** | 22.28 | **21.63** |

Full holdout metrics from `results/hybrid_training_results.json` (158 rows):

| Model | MAE | RMSE | Bias | R² | Within ±20 pp |
|---|---:|---:|---:|---:|---:|
| Physics | 29.29 | 43.99 | +29.29 | −0.791 | 59.49% |
| **Hybrid** | **12.76** | **20.65** | +7.70 | **0.606** | **78.48%** |

Band-stratified improvement on the holdout:

| Actual band | Rows | Physics MAE | Hybrid MAE | Change |
|---|---:|---:|---:|---:|
| 0–20% | 25 | 90.72 | 36.59 | **−54.13** |
| 20–40% | 9 | 71.46 | 22.51 | **−48.95** |
| 40–60% | 12 | 52.40 | 19.55 | **−32.84** |
| 60–80% | 18 | 27.19 | 14.34 | **−12.84** |
| 80–100% | 94 | 6.36 | 4.31 | −2.05 |

The corrections are enormous because the physics being corrected was catastrophically
over-rejecting (bias +29.29). **A residual model that must apply a −54-point correction is not
correcting a model; it is replacing one.**

### 11.4 Validation regime gates

The validation cohort contained **zero rows** in the 0–40%, 40–60% and 60–80% *physics-predicted*
bands — every validation row's physics prediction landed in 80–100%. Only one gate could be
fitted:

| Physics band | Validation rows | Gate | Physics MAE | Gated MAE |
|---|---:|---:|---:|---:|
| 0–40 | 0 | 1.0 | — | — |
| 40–60 | 0 | 1.0 | — | — |
| 60–80 | 0 | 1.0 | — | — |
| 80–100 | 225 | 0.95 | 20.169 | **10.509** |

This is a direct measurement of the saturation problem: the physics engine essentially never
predicted anything below 80%.

### 11.5 Inference contract

```python
from hybrid_rejection import HybridRejectionPredictor

model  = HybridRejectionPredictor.load()
result = model.predict(
    "CC(=O)O",
    pore_radius_nm=0.34, pressure_bar=5.9, solute_charge=-1,
    pH=5.9, pka=4.76, membrane_type="NF",
    solute_charge_is_effective=False,
    return_details=True,
)
```

`result` contains final prediction, physics prediction, raw and applied corrections, situation
gate, feature coverage, and out-of-distribution score.

### 11.6 The merged parameter-informed variant

A further variant (`scripts/train_merged_hybrid.py` → `results/merged_hybrid_results.json`)
tested whether feeding resolved-parameter confidence into the residual helps. The validation
floor sweep is instructive:

| Gate floor | Validation MAE |
|---:|---:|
| 0.00 | 16.69 |
| 0.25 | 13.83 |
| 0.50 | 11.89 |
| 0.75 | 10.83 |
| **1.00** | **10.41** |

Validation monotonically preferred **floor = 1.0** — that is, *never attenuate the correction*.
Holdout: merged hybrid 13.15 MAE versus existing hybrid 12.76. The parameter-informed variant was
therefore **not** an improvement, and the monotonic preference for no attenuation is itself a
warning: when the underlying physics is this biased, validation will always reward more ML.

### 11.7 Verdict on Architecture 3

The residual hybrid works numerically and fails philosophically. It can move a prediction from
100% to 45% without answering the only question that matters for an engineering model: **which
mechanism was wrong?** Worse, §11.4 and §11.6 show the system had drifted to a state where the
physics was a nearly constant offset and the ML was doing the real work — the opposite of the
stated architecture.

The external caveat also matters: the 16-row Radjenović set contains **five compounds that
canonically overlap** with the Nature training source. It is a useful condition-transfer check,
not a molecule-independent benchmark, and the hybrid *decreases* the share within ±20 points from
75.0% to 68.75% even while improving MAE.

---
## 12. Architecture 4: the independent condition-gated simulator

Implementation: `src/gated_hybrid_simulator.py` (897 lines). Classes: `GateResult`,
`MechanismResult`, `SimulationResult`, `GatedTransportSimulator`, `IndependentGatedHybrid`,
`CoupledPhysicsHybrid`.

References: `docs/Independent_Gated_Hybrid_Simulator.md` (V1),
`docs/Independent_Gated_Hybrid_V2_Parameter_Wiring.md` (V2),
`docs/Coupled_Physics_Hybrid_V3.md` (V3).

> **The new runtime does not import or call the old simulator.** The legacy model is loaded only
> by the benchmark script to produce comparison columns. It is not a feature, parameter source,
> training target, fallback, or runtime dependency of the new hybrid.

### 12.1 The design contract

Six invariants define the architecture. Each one is a direct negation of a diagnosed legacy
failure:

| # | Invariant | Legacy failure it negates |
|---|---|---|
| 1 | Typed, auditable state — every stage has a named variable | generic `pore` and `charge` values silently reused |
| 2 | Sequential pore-state updates in fixed order | ambiguous ordering of scale/compaction/swelling |
| 3 | Every mechanism carries `A × C × D` gating | flags that control nothing |
| 4 | Passage paths evaluated **independently**, combined **once** | `sigma ≥ 0.9999` erasing parallel paths |
| 5 | Identity mismatches quarantined before fitting | Bromoform/benzyl-alcohol contamination |
| 6 | Effective charge never speciated twice | double Henderson–Hasselbalch |

### 12.2 The evaluation graph

```
SMILES + operating conditions
        |
        v
identity and unit guards
        |
        v
molecular descriptors + charge/logD resolution
        |
        v
raw pore -> scaled pore -> pressure-compacted pore -> gated swelling
        |
        v
steric, Donnan, dielectric, dehydration state factors
        |
        v
independent pore + solution-diffusion + hydrophobic + defect passages
        |
        v
bounded total passage -> time-gated sorption -> physics rejection
        |
        v
OOD gate x input-confidence gate x structure gate
        |
        v
bounded ML residual -> final hybrid rejection
```

**The critical property:** no downstream equation reads an ambiguous generic pore or charge
value. It reads an explicitly named state such as `pore_effective_nm` or `effective_charge`. A
later stage therefore cannot silently consume an earlier, unmodified value.

### 12.3 Gate semantics

Every mechanism `m` receives a gate:

```
g_m = A_m · C_m · D_m ,    0 <= g_m <= 1
```

| Symbol | Meaning |
|---|---|
| `A_m` | **Applicability** — is this mechanism physically relevant under the current chemistry and membrane regime? |
| `C_m` | **Input confidence** — are the required input values adequate to quantify it? |
| `D_m` | **Domain confidence** — is the equation inside its intended calibrated domain? |

Each mechanism reports both raw and applied values:

```
P_m,applied = g_m · P_m,raw
```

**A low-confidence mechanism is attenuated, not silently dropped and not allowed to act at full
strength.** Its reason and warnings remain in the result. This three-way separation is the
central conceptual advance: physical applicability, input quality, and domain validity are
different questions, and collapsing them into one boolean is what produced the legacy failures.

A bounded smooth gate form:

```
g_i = PROD_k sigmoid( s_ik * (x_k - t_ik) / r_ik )
```

where `t_ik` is a mechanism threshold, `r_ik` controls transition width, and `s_ik ∈ {−1,+1}`
sets direction. Hard gates are reserved for invalid inputs or logically impossible mechanisms.

Input confidence combines provenance with uncertainty width:

```
c_j = c_source,j * exp[ -alpha_j * (u_j - l_j) / max(|v_j|, eps) ]
```

Mechanism confidence uses a **conservative geometric mean**, so one essential low-confidence
input dominates:

```
c_i = ( PROD_{j in inputs(i)} c_j^{w_ij} )^{1 / SUM_j w_ij}
```

### 12.4 The gate registry

| Gate | Activating condition | Missing-input behaviour | Role |
|---|---|---|---|
| **Plasticization** | neutral fraction and sufficiently high LogD | fall back LogD→LogP at lower confidence | modifies compacted pore before transport |
| **Steric** | valid geometry and pore/free-volume regime | estimate cross-section from volume and flexibility | smooth size exclusion, no hard λ=1 switch |
| **Donnan** | non-zero effective charge and double-layer overlap | infer low-confidence zeta / ionic strength | co-ion exclusion only when sign and charge support it |
| **Dielectric** | charged or strongly polar solute | attenuated descriptor-based estimate | confined-water solvation penalty |
| **Dehydration** | hydrated solute under confinement | attenuated geometry estimate | hydration-stripping penalty |
| **Pore transport** | aqueous selective path | geometry confidence controls contribution | one independent passage path |
| **Solution diffusion** | strongest for dense RO, weaker for NF | LogP fallback lowers confidence | **remains active even if steric entry saturates** |
| **Hydrophobic partition** | neutral and hydrophobic solute | LogP fallback lowers confidence | polymer-partition passage path |
| **Defect transport** | membrane-regime prior | deliberately low confidence without row evidence | bounded non-selective passage |
| **Sorption** | hydrophobicity plus measurement time | weak gate, no time correction if time absent | transient passage reduction before breakthrough |

### 12.5 Core equation wiring

**1. Molecular size and sequential pore state.**

```
r_s = ( 3 (MW/rho) / (4 pi N_A) )^(1/3)

r_p,1   = s_p * r_p,0                       # pore scale
r_p,2   = r_p,1 * (1 - c_dP)                # pressure compaction
r_p,eff = r_p,2 * (1 + g_plast * S)         # gated plasticization

lambda  = r_cross-section / r_p,eff         # computed ONLY after this sequence
```

The dimensionless size ratio is calculated **only after** the full sequence, removing the earlier
unit-path risk in which a solute radius in metres was divided by a pore radius multiplied by
another 10⁻⁹.

**2. Smooth steric entry.**

```
phi_s = [ sigmoid( (1 - lambda) / w_s ) ]^{n_s}
```

This replaces the discontinuous all-or-nothing `(1-λ)^n if λ<1 else 0` closure. The applied
steric passage also retains an explicit confidence relaxation, so *estimated* geometry is not
treated as *exact* geometry.

**3. Charge resolved exactly once.** If the supplied charge is already effective and fractional,
it passes through unchanged. If it is nominal and pKa/pH are available, Henderson–Hasselbalch is
applied once. Source recorded as `effective_input`, `pka_ph_speciation`, or `nominal_unresolved`.

Donnan then activates only for a charged solute with sufficient double-layer overlap and
compatible membrane-charge information. Same-sign solute and membrane charge lowers passage; an
opposite-sign pair receives **no** co-ion exclusion.

pKa is instead used for a **charge-state sensitivity** term:

```
q_sensitivity = exp( -|pH - pKa| / 1.5 )
```

which *lowers confidence* near a transition where a single pKa and one scalar charge may not
describe a multi-site or zwitterionic molecule. pKa informs uncertainty, not the charge value.

**4. Parallel paths reconciled exactly once.**

```
P_total = clip_[0,1]( P_pore + P_SD + P_hydro + P_defect )

if measurement time exists:
    P_total <- bounded early-sorption factor applied

R_physics = 100 * (1 - P_total)
```

> **The load-bearing invariant: a steric saturation flag cannot set solution-diffusion or defect
> passage to zero.** This single sentence is the fix for the legacy catastrophe.

**5. ML corrects assembled physics; it does not replace it** (V1/V2 residual form).

```
e        = R_observed - R_physics
R_hybrid = clip_[0,100]( R_physics + g_ML * e_hat )
g_ML     = g_domain * g_input * g_structure
```

The ML feature set contains descriptors, resolved conditions, **mechanism gate weights, and
individual applied passage values**. It therefore learns from the equation dependency graph
rather than from an unexplained final score.

### 12.6 Data scope and validation definitions

| Cohort | Rows | Unique molecules | Use |
|---|---:|---:|---|
| Training | 780 | 108 | physics calibration and residual fitting |
| Validation | 293 | 36 | residual algorithm and gate-floor selection |
| **Holdout** | **369** | **36** | untouched internal evaluation |
| External | 16 | — | transfer check |

Source: 1,501 rows → −59 identity quarantined → −0 condition-conflict → **1,442 eligible**.

The split is by **canonical molecule**, not by random row.

### 12.7 V1 — physics calibration and first results

Eighty seeded Optuna trials minimised a mixture of overall MAE and equal-weight MAE across
target rejection bands, using the training cohort only.

| Parameter | Allowed range | Selected | Interpretation |
|---|---|---:|---|
| pore scale | 0.75–2.50 | 0.7980 | shrinks tabulated pore proxy before compaction |
| steric softness | 0.04–0.60 | 0.1760 | smooth transition around size matching |
| pore diffusion scale | 0.005–1.00 | 0.7008 | **dominant** calibrated aqueous passage scale |
| solution-diffusion scale | 0.0001–0.30 | 0.01079 | small but non-zero dense-polymer path |
| SD LogD slope | 0–1.5 | 0.1174 | weak hydrophobic dependence |
| SD size scale (nm) | 0.20–1.20 | 0.7687 | size attenuation length |
| **hydrophobic scale** | 0.00001–0.30 | **0.0001468** | hydrophobic passage **almost disabled by calibration** |
| hydrophobic LogD slope | 0–2.0 | 1.1261 | steep response × a very small scale |
| hydrophobic size scale (nm) | 0.20–1.20 | 0.5374 | size attenuation length |
| NF defect prior | 0–0.20 | 0.000752 | very small fitted NF defect passage |
| RO defect prior | 0–0.08 | 0.03996 | larger fitted RO non-selective passage |
| dehydration scale | 0–2.0 | 0.3692 | moderate hydration penalty |

**Residual learner selection, validation-only:**

| Candidate | Validation MAE | Selected gate floor |
|---|---:|---:|
| **Histogram gradient boosting** | **13.39** | 0.75 |
| Extra Trees | 14.47 | 0.80 |
| Random Forest | 14.97 | 0.80 |

Selected **before** holdout evaluation. The 0.75 floor means missing or low-confidence inputs
reduce the correction but do not eliminate it — empirically favoured, and simultaneously a
warning that the model still leans heavily on ML when ionic strength, LogD or geometry are
inferred.

**V1 holdout results (369 rows):**

| Model | MAE | RMSE | Bias | R² | Within ±20 pp |
|---|---:|---:|---:|---:|---:|
| New physics | 15.69 | 20.78 | −3.94 | 0.274 | 66.67% |
| **New gated hybrid** | **11.71** | **17.36** | **−0.51** | **0.493** | **83.47%** |
| Saved legacy hybrid, same rows | 10.55 | 18.53 | +7.03 | 0.423 | 84.55% |

**V1 band results — the architecture's real achievement:**

| Actual band | Rows | New physics | New hybrid | Saved legacy |
|---|---:|---:|---:|---:|
| 0–20% | 16 | 39.38 | **33.09** | 52.77 |
| 20–40% | 24 | 28.85 | **26.64** | 43.74 |
| 40–60% | 22 | **14.21** | 15.63 | 22.73 |
| 60–80% | 47 | 15.13 | 15.09 | **12.78** |
| 80–100% | 260 | 13.24 | 8.07 | **3.46** |

The new hybrid is **dramatically better below 60% rejection** — 33.09 vs 52.77 in the 0–20% band
— which is precisely the regime the legacy stack could not handle. It is worse in the dominant
80–100% band, and because 260 of 369 rows live there, aggregate MAE still favours the legacy
model. This is the central tension of the entire project expressed in one table.

**V1 external (16 rows):**

| Model | MAE | RMSE | Bias | R² | Within ±20 pp |
|---|---:|---:|---:|---:|---:|
| New physics | 15.33 | 21.15 | +1.31 | −0.096 | 75.0% |
| New gated hybrid | 15.25 | 21.16 | +3.34 | −0.097 | 75.0% |
| Saved legacy hybrid | **13.37** | **20.71** | +7.32 | −0.051 | 75.0% |

All models have **negative external R²** — none beats the external sample mean under that metric.
With 16 rows this is a warning, not a model-selection signal.

**Promotion decision: false.**

### 12.8 V2 — parameter wiring and clash-aware equations

V2 wires previously unused dataset parameters into the equation graph. The target was
high-rejection equation performance.

| Metric | V1 physics | **V2 physics** | V1 hybrid | V2 hybrid |
|---|---:|---:|---:|---:|
| Holdout MAE (369 rows) | 15.69 | **13.20** | **11.71** | 12.68 |
| Holdout 80–100% MAE (260 rows) | 13.24 | **7.64** | **8.07** | 11.35 |
| External MAE (16 rows) | 15.33 | **13.80** | **15.25** | 15.81 |
| Bias | −3.94 | +2.86 | −0.51 | −5.19 |

**The equation layer improved by 5.60 MAE points in the dominant high-rejection band** — the
single largest physics improvement in the project. Overall equation MAE improved 2.48 points;
external equation MAE improved 1.53 points.

#### 12.8.1 Contact-angle wiring

Membrane hydrophobicity:

```
H_m = sigmoid( (theta - 55) / 10 )
```

affects **four** distinct states:

1. **Aqueous pore wetting:** `f_wet = 1 - k_wet * H_m * C_theta`
2. **Polymer/solute affinity**, from the distance between membrane and solute hydrophobicity
3. **Hydrophobic partition passage**
4. **Sorption and swelling applicability**

Calibrated: wetting scale **0.0508**, partition scale **0.7409**. The fitted model therefore uses
contact angle far more strongly for membrane/solute affinity than for directly reducing aqueous
flux — a non-obvious, data-driven conclusion.

#### 12.8.2 The high-rejection consensus gate

Four exclusion contributions combined with explicit importance weights:

```
E = 0.38*E_steric + 0.27*E_Donnan + 0.14*E_dielectric + 0.21*E_dehydration
```

Each contribution already carries its own applicability and confidence. The gate requires **all
four** of:

- exclusion score above a calibrated threshold (**0.6818**)
- support from **more than one** mechanism
- **agreement** among the mechanisms
- sufficient geometry, charge, contact-angle and membrane-regime confidence

Applied as:

```
P_pore,new = P_pore,base * exp( -k_HR * G_HR * E )     with k_HR = 1.7369
```

This gate is responsible for most of the high-band physics improvement. **It is not allowed to
erase solution-diffusion, hydrophobic or defect passage** — the invariant from §12.5 holds.

#### 12.8.3 The mechanism clash gate

Clash is evaluated when exclusion equations predict low passage while solution-diffusion,
hydrophobic partition or defect equations predict material alternative passage:

```
C = sigmoid( (E - 0.35)/0.08 ) * sigmoid( (P_alt - 0.025)/0.015 )
```

Calibrated clash penalty: **0.5772**. A clash lowers the domain confidence of the high-rejection
gate and lowers the ML residual gate. **It does not arbitrarily declare one mechanism correct.**

On the holdout, **108 of 369 rows are marked `mechanism_conflict`**; the remaining 261 are `ok`.
This count is deliberately visible: it identifies exactly where additional measurements or a more
specific transport model are needed.

#### 12.8.4 The exact-membrane empirical gate

For each membrane with ≥4 training rows, V2 computes the median difference between observed and
physics passage logits:

```
Delta_m = median[ logit(P_obs) - logit(P_physics) ]
C_m     = n_m / (n_m + 18)                              # support shrinkage
P_m     = sigmoid( logit(P) + G_m * Delta_m )
```

**Only training rows are used.** The molecule-disjoint holdout never contributes to the registry.
Thirty-seven membranes have final train+validation support; 31 at selection time. Aliases such as
`BW30-RO` and `BW30` canonicalise to one key.

| Membrane | Training support | Confidence | Passage-logit offset |
|---|---:|---:|---:|
| NF90 | 189 | 0.913 | **−1.109** |
| NF270 | 176 | 0.907 | −0.806 |
| XLE | 115 | 0.865 | −0.770 |
| BW30 | 45 | 0.714 | −1.009 |
| NTR7450 | 30 | 0.625 | **+1.144** |
| CPA3 | 20 | 0.526 | −0.644 |
| DESAL51HL | 11 | 0.379 | +0.765 |
| AK | 5 | 0.217 | +2.306 |
| BW440 | 4 | 0.182 | −0.554 |

Negative offsets mean training evidence supports **less** passage than base equations; positive
means more. The support-shrinkage confidence `n/(n+18)` means a 5-row membrane like AK gets only
21.7% of its large apparent offset applied — the registry is deliberately conservative where
evidence is thin.

#### 12.8.5 The missing-parameter completeness guard

Missing or inferred inputs accumulate costs:

| Condition | Cost |
|---|---:|
| ionic strength inferred | 0.50 |
| LogD replaced with LogP | 1.00 |
| molecular projection estimated | 1.00 |
| membrane charge inferred | 0.75 |
| measurement time missing | 0.50 |
| contact angle inferred | 0.75 |
| membrane registry unavailable | 0.75 |

```
G_complete = exp( -0.30 * SUM(cost) )
```

**This gate is applied outside the tunable residual-floor parameter, so model selection cannot
silently disable it.** That architectural detail matters: §11.6 showed validation will happily
drive an attenuation floor to 1.0 if allowed. Placing the completeness gate outside the
optimiser's reach is a deliberate constraint on the optimiser.

Measured effect: it reduced the unguarded V2 external hybrid MAE from **18.86 to 15.81**, and
improved external physics further by enabling the BW30 alias.

#### 12.8.6 V2 calibrated parameters (complete)

| Parameter | Value | Parameter | Value |
|---|---:|---|---:|
| pore scale | 0.7867 | Donnan scale | 1.1210 |
| steric softness | 0.5596 | dielectric scale | 0.4029 |
| pore diffusion scale | 0.9903 | dehydration scale | 0.7640 |
| SD scale | 0.000296 | CP scale | 0.6933 |
| SD LogD slope | 0.4988 | contact wetting scale | 0.0508 |
| SD size scale (nm) | 0.4840 | contact partition scale | 0.7409 |
| hydrophobic scale | 0.000376 | high-rejection scale | 1.7369 |
| hydrophobic LogD slope | 0.00339 | high-rejection threshold | 0.6818 |
| hydrophobic size (nm) | 1.1846 | clash penalty | 0.5772 |
| NF defect prior | 0.1568 | RO defect prior | 0.0496 |

Optuna: 120 trials, best objective 22.177.

**Interpretation caution.** The relatively high NF defect prior (0.1568) and near-zero independent
hydrophobic scale (0.000376) are **effective fitted terms, not membrane-property measurements**.
They show where the present equation family is still compensating for unrepresented free-volume
distributions or membrane chemistry.

#### 12.8.7 V2 band results and the division of labour

| Actual band | Rows | V2 physics | V2 hybrid | Saved legacy |
|---|---:|---:|---:|---:|
| 0–20% | 16 | 46.57 | **27.07** | 52.77 |
| 20–40% | 24 | 39.02 | **23.32** | 43.74 |
| 40–60% | 22 | 23.15 | **12.82** | 22.73 |
| 60–80% | 47 | 14.78 | **9.69** | 12.78 |
| 80–100% | 260 | 7.64 | 11.35 | **3.46** |

V2 creates a **clear division of labour**:

- the equation layer is strongest for high rejection (7.64 MAE)
- the residual layer is useful for low and middle rejection
- **a single global residual is unsafe for some unseen high-rejection families**

Residual selection chose Extra Trees, band-balanced weighting, confidence floor 1.0 (with the
independent completeness gate still active), no forced upper-tail protection, and a ±60-point
correction cap.

**Where ±60 proved too permissive:** sulfadiazine/NF270 physics near 76–80% is dragged by the
residual toward 34–38%, while measured rejection is 81–92%. This is not an equation-wiring
failure of the V1 kind — it is a **family-generalisation failure in the global residual learner**.

**Promotion decision: false.** Recommended operational use of V2: treat `physics_prediction` as
the preferred output for high-rejection or parameter-poor external cases, and the guarded hybrid
output as an additional estimate for low- and mid-rejection cases.

### 12.9 V3 — coupled physics–ML, the architectural resolution

V3 removes the additive residual entirely. The saved runtime asserts:

```
no_additive_residual = true
prediction = coupled_physics_prediction = final physics_prediction
```

#### 12.9.1 The coupled graph

```
validated inputs
    |
    v
base molecular/membrane state
    |
    v
base gated equation evaluation
    |
    +--> descriptors, conditions, mechanism gates, passage values
    |                         |
    |                         v
    |              ML parameter-modifier model
    |                         |
    |                         v
    |         OOD x completeness x clash x structure gate
    |                         |
    |                         v
    |            bounded equation parameter overrides
    |                         |
    +-------------------------+
                              |
                              v
                   full equation graph rerun
                              |
                              v
                 one coupled physics prediction
```

> **There is no path from ML directly to final rejection.** Every learned change must travel
> through a named equation parameter and affect the result through the corresponding physical
> dependency.

#### 12.9.2 The 13 coupled parameters

1. pore scale
2. pore-diffusion scale
3. Donnan scale
4. dielectric scale
5. dehydration scale
6. solution-diffusion scale
7. hydrophobic-passage scale
8. NF defect prior
9. RO defect prior
10. concentration-polarization scale
11. contact-angle wetting scale
12. contact-angle partition scale
13. high-rejection consensus scale

For parameter `θ_j`, ML predicts `δ_j`. The applied value is:

```
theta_j,row = bound_j[ theta_j,base * exp( G_couple * s * delta_j ) ]
```

where `s` is the validation-selected global coupling strength and `G_couple` is the row
confidence gate. Each value must also remain inside its **original physical parameter range**.

**Regime interlocks:** NF defect movement is disabled for RO rows; RO defect movement is disabled
for non-RO rows. A learned vector cannot move an inapplicable mechanism.

#### 12.9.3 Coupling confidence

```
G_couple = G_domain * G_complete * G_clash * G_structure
```

| Factor | What it measures |
|---|---|
| `domain` | feature-range distance from fitting data |
| `complete` | penalises inferred ionic strength, missing LogD, estimated projection, inferred membrane charge, missing time/contact angle, unknown membrane calibration |
| `clash` | reduces coupling when exclusion and alternative-passage mechanisms disagree |
| `structure` | reduces coupling for saturated or structure-limited states |

| Cohort | Mean coupling gate |
|---|---:|
| Molecule-disjoint holdout | **0.746** |
| External | **0.285** |

The much lower external value is **desirable and by design**: external rows omit several physical
inputs, so their learned parameter movement stays close to base equations. The system
automatically becomes more conservative when it knows less.

#### 12.9.4 Equation-sensitivity training targets — the key methodological idea

**ML is not trained against rejection.** For every fitting row and every coupled parameter, the
trainer evaluates a bounded positive and negative perturbation (ε = 0.08) and estimates the local
sensitivity:

```
S_j = dR / d(log theta_j)
```

Given equation error `e = R_observed − R_base`, the target parameter vector is the **regularised
minimum-movement solution**:

```
delta = e * W * S / ( S^T * W * S + lambda )
```

where `W` contains mechanism-specific movement allowances and `λ` prevents unstable changes when
local sensitivities are weak.

**Three properties follow directly from this construction:**

1. Parameters with no local effect receive **no target movement**
2. Correction is distributed across mechanisms according to their **actual equation sensitivity**
3. The model **cannot** learn an arbitrary final rejection offset

This is the mathematical core of the architecture. The ML model is not asked "what is the right
answer?"; it is asked "given that the equations are off by `e`, what is the smallest physically
weighted parameter movement that would explain it?"

#### 12.9.5 What the model actually learned to move

Mean absolute sensitivity-derived target movement:

| Parameter | Mean |Δlog θ| |
|---|---:|
| **pore-diffusion scale** | **0.3410** |
| **pore scale** | **0.1952** |
| NF defect prior | 0.0242 |
| concentration-polarization scale | 0.0221 |
| dielectric scale | 0.0204 |
| dehydration scale | 0.0174 |
| Donnan scale | 0.00460 |
| RO defect prior | 0.00407 |
| contact wetting scale | 0.00139 |
| high-rejection scale | 0.000554 |
| solution-diffusion scale | 0.000214 |
| hydrophobic-passage scale | 0.000133 |
| contact partition scale | 0.000018 |

**This table is a scientific result, not a diagnostic.** The learned relationship is dominated by
pore geometry and aqueous pore transport, an order of magnitude above everything else. ML is
demonstrably *not* freely manipulating every mechanism. Charge, hydration and defect parameters
provide secondary movement; the current solution-diffusion and hydrophobic equations have almost
**no local leverage** on the fitting errors.

The interpretation is deliberately left open: if chemistry suggests those mechanisms *should*
matter more, then **their equations or parameterisation need refinement — not larger ML weights.**
The architecture converts a modelling failure into a specific, actionable physics question.

#### 12.9.6 Validation selection

Sixty-four candidate configurations evaluated on the 293-row, 36-molecule validation cohort.

| Setting | Selected |
|---|---|
| Parameter model | Extra Trees multi-output regression |
| Sample weighting | rejection-band balanced |
| Coupling strength | 1.0 |
| Maximum absolute log movement | 1.0 |
| Validation MAE | 15.34 |

A log limit of 1 permits at most an `e⁻¹` to `e¹` proposal **before** the confidence gate and
original physical bounds are applied. It does not permit unbounded per-row coefficients.

#### 12.9.7 V3 results

| Evaluation | Base v2 physics | **Coupled v3** | Separate residual v2 | Saved legacy |
|---|---:|---:|---:|---:|
| Holdout MAE, 369 rows | 13.20 | **12.29** | 12.68 | **10.55** |
| Holdout RMSE | 19.59 | 17.40 | **17.26** | 18.53 |
| Holdout bias | +2.86 | **−0.15** | −5.19 | +7.03 |
| Holdout R² | 0.355 | 0.491 | **0.499** | 0.423 |
| Within ±20 points | 78.05% | 78.05% | 76.42% | **84.55%** |
| External MAE, 16 rows | **13.80** | 14.12 | 15.81 | 13.37 |

**Band behaviour — the conservative trade:**

| Actual band | Rows | Base physics | Coupled V3 | Separate residual V2 | Saved legacy |
|---|---:|---:|---:|---:|---:|
| 0–20% | 16 | 46.57 | 39.53 | **27.07** | 52.77 |
| 20–40% | 24 | 39.02 | 29.73 | **23.32** | 43.74 |
| 40–60% | 22 | 23.15 | 15.66 | **12.82** | 22.73 |
| 60–80% | 47 | 14.78 | 12.57 | **9.69** | 12.78 |
| 80–100% | 260 | **7.64** | 8.66 | 11.35 | **3.46** |

Coupled V3 improves every low/mid band over base physics — less aggressively than a direct
residual — and **only worsens the high band by 1.02 points rather than 3.71 points**. This is the
expected behaviour of constrained coupling: it sacrifices direct error correction to preserve
equation consistency and high-tail safety.

#### 12.9.8 Row-level diagnostic

Coupled V3 improves 210 of 369 holdout rows and worsens 159. Mean row-level gain over base
physics is **+0.915** points; median gain **+0.281** — so a limited number of larger improvements
contribute materially.

| Actual band | Rows | Mean row gain | Contribution to total MAE improvement |
|---|---:|---:|---:|
| 0–20% | 16 | +7.04 | +0.305 |
| 20–40% | 24 | +9.29 | +0.604 |
| 40–60% | 22 | +7.49 | +0.446 |
| 60–80% | 47 | +2.20 | +0.281 |
| 80–100% | 260 | **−1.02** | **−0.722** |

Low and middle bands together create **+1.64** MAE points of improvement; the high band gives
back **0.72**. **High-band degradation offsets approximately 79% of the net gain.** The aggregate
improvement is therefore explicitly *not* evidence that high-rejection behaviour is solved.

#### 12.9.9 Gate strength separates useful from harmful coupling

| Coupling-gate group | Rows | Base MAE | Coupled MAE | Mean gain |
|---|---:|---:|---:|---:|
| Lowest (mean gate 0.546) | 108 | 11.64 | 12.33 | **−0.69** |
| Middle (mean gate 0.768) | 89 | 14.52 | 12.93 | +1.59 |
| Highest (mean gate 0.861) | 172 | 13.50 | 11.93 | +1.57 |

Coupling **helps when the gate is high and hurts when the gate is low** — exactly as designed,
and independently verifiable from the saved prediction files.

Rows marked `mechanism_conflict` worsen slightly (MAE 9.06 → 9.25) while `ok` rows improve
(14.37 → 13.14). **This suggests the conflict attenuation factor of 0.65 is still too
permissive**; a future validation search should allow near-zero parameter movement for strong
clashes.

#### 12.9.10 Improvement is membrane-dependent

Among membranes with ≥5 holdout rows:

| Membrane | Mean gain (pp/row) |
|---|---:|
| TS80 | **+3.64** |
| UTC60 | +3.03 |
| Desal5DL | +2.29 |
| NF270 | +2.11 |
| BW30 | +1.50 |
| NF90 | +0.21 |
| UTC70 | −1.17 |
| Desal51HL | **−4.01** |

The result supports exact-membrane coupling and simultaneously shows that **a single global
parameter model does not transfer uniformly across membrane chemistries**.

#### 12.9.11 Chemical-family gains and regressions

| Improvements | Gain | Rows | Regressions | Loss | Rows |
|---|---:|---:|---|---:|---:|
| Benzylparaben | +10.62 | 2 | Tryptophan | −5.41 | 6 |
| Lindane | +7.92 | — | Pentoxifylline | −4.12 | 3 |
| Benzoic acid | +5.90 | — | Thymol | −2.90 | 4 |
| Ethanol | +5.64 | — | Sulfamethazine | −2.66 | 29 |
| PFOS | +3.85 | 44 | Clofibric acid | −1.21 | 21 |
| Sulfamethoxazole | +2.10 | 63 | Naproxen | −0.81 | 26 |

PFOS (+3.85 across 44 rows) and sulfamethoxazole (+2.10 across 63 rows) are the most trustworthy
gains because of their row support. The **repeat-row regressions** — tryptophan, sulfamethazine,
clofibric acid, naproxen — make zwitterionic/ionisable chemistry and high-rejection
pharmaceuticals the highest-value next equation targets.

#### 12.9.12 External coupling behaviour

Only **4 of 16** external rows improve; 12 worsen. Mean external row gain −0.317, consistent with
external MAE moving 13.80 → 14.12. Mean coupling gate 0.285, so the regression is bounded.
Largest external improvements: gemfibrozil (+1.07), acetaminophen/NF90 (+1.04), mefenamic acid
(+0.74). Most high-rejection NF90 rows worsen by less than one point.

**This is verified evidence that completeness gating limits damage. It does not establish
transfer improvement.** A larger external cohort with more than two membrane types is needed
before tuning external coupling strength.

#### 12.9.13 Diagnostic confidence — an explicit epistemic ladder

| Level | Claim |
|---|---|
| **Verified** | Aggregate, band, row, membrane, molecule, status and gate-group results are reproduced from the saved holdout/external prediction files |
| **Strongly supported** | Pore-scale and pore-diffusion movement drive most coupled behaviour, because their mean target movements exceed all others by an order of magnitude |
| **Unresolved** | Whether the weak movement of charge, hydrophobic and solution-diffusion terms reflects correct irrelevance or insufficient sensitivity in their present equations |
| **Not established** | Causal physical parameter recovery. The learned modifiers are predictive effective parameters derived from one rejection target, **not** independently measured membrane properties |

This four-level ladder should accompany every result in the project.

#### 12.9.14 Runtime contract

For every prediction the coupled runtime can return:

- base physics prediction
- raw ML log modifiers by equation parameter
- applied modifiers after confidence gating
- final bounded parameter values
- every final mechanism gate and passage
- coupling, domain and completeness gates
- final coupled physics prediction
- `no_additive_residual: true`

The separate residual V2 implementation is retained **only as a benchmark**. It is not imported
or called by the coupled runtime.

#### 12.9.15 Promotion decision

> The architectural correction is successful and should become the basis for future hybrid
> development. **Statistical promotion over the saved production model remains false** because
> coupled MAE is 12.29 vs 10.55 internally and 14.12 vs 13.37 externally.
>
> Recommended next step: improve the underlying charge, zwitterion, projection, and
> membrane-partition equations, then retrain the same coupled parameter model.
> **Do not restore a final additive residual merely to improve one aggregate score.**

---

> **Key terms — say it out loud like this:**
>
> - "The physics engine multiplies four exclusion factors together, so if any one of them collapses
>   toward zero, the whole prediction collapses toward 'fully rejected' regardless of what the
>   other three factors say — that multiplicative structure is the root of most of our worst
>   failures."
> - "We stopped letting machine learning predict the final answer directly, and instead made it
>   predict a small nudge to a handful of named physical parameters — so every correction the model
>   makes has to travel through an equation, not just appear from nowhere."
> - "We switched from splitting data randomly to making sure a given molecule only ever appears in
>   one of training, validation, or holdout — because random splitting was letting the model see
>   near-identical chemistry in both the exam and the study guide."
> - "Our best-scoring model on paper and our most honest model are two different models, and we say
>   so out loud instead of picking whichever one makes the slide look better."

---
---

# MOVEMENT III — THE AUTOPSIES

---

## 13. Autopsy I: the saturation catastrophe and the four equation defects

Primary reference: `docs/Equation_Error_Flow_and_Gated_Refinement.md` (1,119 lines).
Reproduction: `scripts/trace_equation_failures.py` → `results/equation_failure_trace.json`,
`results/equation_failure_trace_rows.csv`.

### 13.1 The evaluation cohort

| Property | Value |
|---|---:|
| Total holdout rows (legacy hybrid) | 158 |
| Large-error threshold | \|error\| > 20 rejection points |
| Large-error rows | **34** |
| Unique failing molecules | 19 |
| Large **over**predictions | **32** |
| Large **under**predictions | 2 |

Error definition: `e = R_prediction − R_measured`; positive means overprediction.

On these 34 rows:

| Model | MAE | Bias |
|---|---:|---:|
| Raw physics | **72.63** | **+72.63** |
| After residual ML correction | 39.96 | — |

Physics bias equals physics MAE exactly — meaning **every single one of the 34 rows was
overpredicted by the physics engine**. Not most. All.

### 13.2 Failure concentration by molecule

| Molecule | Failed rows | Max error | Flagged by contradiction rule |
|---|---:|---:|:---:|
| Chloroform | 6 | 62.7 | Yes |
| Phenacetine | 4 | 61.4 | No |
| Benzyl alcohol | 3 | 42.9 | No |
| Benzoic acid | 2 | 77.4 | No |
| Benzylparaben | 2 | 55.9 | No |
| Bisphenol A | 2 | 47.2 | Yes |
| Benzonitrile | 2 | 44.9 | No |
| Dichloroacetic acid | 2 | 31.7 | No |
| Carbadox | 1 | 62.0 | Yes |
| Sulfachloropyridazine | 1 | 52.3 | Yes |
| Bromoform label | 1 | 49.0 | Yes + identity mismatch |
| Ethylparaben | 1 | 37.4 | No |
| Propylparaben | 1 | 37.3 | No |
| Isopropanol | 1 | 35.0 | No |
| Glutamine | 1 | 29.4 | Yes |
| Xylitol | 1 | 29.3 | No |
| Linuron | 1 | 27.3 | No |
| Indomethacin | 1 | 21.7 | No |
| Diphenylaminosulfonic acid | 1 | 20.2 | Yes |

**Only 13 of 34 failed rows belong to molecules caught by the contradiction rule.** Data ambiguity
explains part of the failure but **not the majority** — a critical finding, because the easy
explanation ("the data is bad") is demonstrably insufficient.

### 13.3 Where the error first enters: steric partition saturation

Median partition factors across the 34 failed rows:

| Factor | Median | Interpretation |
|---|---:|---|
| **Steric/orientation** | **0.000556** | Nearly no entry into the selective pore |
| Donnan | 1.000000 | Usually no additional Donnan exclusion |
| Dielectric | 0.899318 | Mild typical exclusion, stronger in selected ions |
| Dehydration | 1.000000 | Usually inactive, but strong for selected polyols/parabens |

Because `Φ_total = Φ_steric · Φ_diel · Φ_Donnan · Φ_dehyd`, when `Φ_steric ≈ 0` then
`Φ_total ≈ 0` **regardless of every other factor**. This drives `σ → 1` and saturates rejection
at 100%.

### 13.4 Interaction-aware Shapley attribution

A four-mechanism Shapley analysis evaluates **all 16 active/inactive combinations** of steric,
Donnan, dielectric and dehydration barriers for every failed row, distributing interaction
effects fairly:

| Barrier | Mean rejection contribution | Median |
|---|---:|---:|
| **Steric/orientation** | **65.9 points** | **85.0 points** |
| Dehydration | 5.1 | 0.0 |
| Dielectric | 1.2 | 0.02 |
| Donnan | 0.05 | 0.0 |

Removing all four barriers reduces mean physics rejection from **≈100% to 27.65%**. Mean measured
rejection in the same cohort is **≈27.35%**.

**This 0.30-point agreement is striking and must be interpreted carefully.** It is an *aggregate
diagnostic*, not evidence that every physical barrier should be removed. What it proves is that
the present barrier graph supplies **essentially all** of the aggregate positive bias.

### 13.5 The four verified equation defects

#### Defect 1 — near-unity reflection erases parallel solution–diffusion

The simulator computes `P_s,dynamic = P_s,pore + P_SD` and then applies:

```python
if P_s_dynamic <= 1e-15 or sigma >= 0.9999:
    R_pore = 1.0
```

The `sigma >= 0.9999` condition **ignores `P_SD` entirely**, even though the code describes it as
a parallel dense-polymer pathway.

**Empirical proof:** a tenfold polymer-permeability multiplier produces **no aggregate change** in
the failed-row cohort.

**Required refinement:**
- calculate aqueous-pore passage from pore-specific reflection and permeability
- calculate dense-polymer passage independently
- combine solute fluxes or permeate concentrations **after** each pathway is evaluated
- **never** allow aqueous-pore `sigma` to suppress a physically separate polymer path

#### Defect 2 — hydrophobic bypass is defined but disabled

`hydro_gain = 0.0`. The pathway never alters rejection. The simulator may emit
`flag_steric_breakdown = 1`, but that flag becomes only an ML feature.

Diagnostic sweep:

| Counterfactual | Failed-row physics MAE | Improvement |
|---|---:|---:|
| Current physics | 72.63 | — |
| `hydro_gain = 0.00001` | 71.69 | 0.95 |
| `hydro_gain = 0.0001` | 65.35 | 7.29 |
| **`hydro_gain = 0.001`** | **49.12** | **23.51** |

The 0.001 value is the best tested single counterfactual for **23 of 34 rows**. It is explicitly
**not** a validated production value and must not be promoted without training-only fitting and
molecule-disjoint validation.

#### Defect 3 — LSER size ratio unit error

Both `r_s` and `r_p` are already in metres, but the code computes:

```python
size_ratio = r_s / (r_p * 1e-9)     # WRONG
size_ratio = r_s / r_p              # dimensionally consistent
```

The extra multiplication makes the apparent size ratio approximately **one billion times too
large**. The exponential size weight collapses toward zero, suppressing LSER chemical-affinity
influence entirely. This disproportionately affects hydrophobic and aromatic compounds —
parabens, phenacetine, bisphenol A, linuron — which are exactly the molecules in the failure list.

#### Defect 4 — defect bounds cannot explain very low rejection alone

The defect equation combines selective passage with a non-selective fraction bounded at 0.20. A
20% defect fraction improves failed-row physics MAE by 13.81 points, but a baseline near 100%
rejection **generally remains near 80%** after this correction. It cannot reproduce 1–20%
measurements by itself.

#### Supporting negative results

| Counterfactual | Failed-row MAE change | Interpretation |
|---|---:|---|
| Donnan strength reduced to 10% | **0.003 points** | Expected: median Donnan partition is already 1.0; steric has closed the pore first |
| Pore scale increased to 1.50 | 0.81 points | Orientation/steric equations too steep, or pore radius does not describe effective free volume, or downstream logic maintains saturation |

The Donnan result is the cleanest demonstration of the masking problem described in §2.2: a
90% reduction in an entire electrostatic mechanism changes the answer by three thousandths of a
percentage point.

### 13.6 How chemistry maps to equation failures

#### Small neutral and volatile solutes
*Chloroform, benzonitrile, benzyl alcohol, isopropanol, phenacetine.*

Expected physics: little or no Donnan exclusion; significant aqueous-pore or polymer diffusion;
membrane-partition effects dependent on polymer chemistry; possible recovery bias for volatiles.

Observed error flow: steric partition → 0; `σ` → 1; solution–diffusion short-circuited;
hydrophobic bypass zero; residual ML partially lowers rejection but cannot reach the measured
range.

**Chloroform is the diagnostic case.** All six holdout cases fail across four membranes. Mean
measured rejection ≈5.2%, physics ≈100%, hybrid ≈52.1%. Removing all four explicit barriers still
leaves ≈60% rejection — demonstrating an **additional downstream transport floor** or an
experimental-recovery issue beyond the four barriers.

#### Weak acids and condition-sensitive ions
*Benzoic acid, dichloroacetic acid, parabens, bisphenol A, sulfachloropyridazine, indomethacin.*

Input conflicts: a fractional charge may already encode experimental pH; pKa/pH may independently
re-speciate nominal charge; ionic strength is often missing or derived from solute concentration
rather than background electrolyte; membrane zeta potential may not represent internal effective
charge.

**Benzoic acid's Shapley attribution is dominated by sterics**, with dielectric and dehydration
each adding ~11–12 points. Donnan contributes **less than one point**. This directly contradicts
the intuitive assumption that benzoic-acid failure is principally Donnan overexclusion — an
assumption that would have sent the project down the wrong repair path.

Dichloroacetic acid contains the two large *under*prediction cases after ML. Its response is
condition-specific; a global bypass gain risks worsening one row while improving another.

#### Hydrophobic aromatics and breakthrough
*Benzylparaben, ethylparaben, propylparaben, bisphenol A, linuron, indomethacin.*

Expected: membrane sorption can *increase* early apparent removal; saturation and breakthrough
later *increase* passage; polymer swelling/plasticization modifies free volume; aromatic rigidity
and cross-sectional orientation matter.

Current limitations: measurement time frequently absent; LSER weighting suppressed by the unit
error; hydrophobic bypass gain zero; plasticization changes pore size but cannot overcome
downstream saturation consistently.

**Benzylparaben:** mean measured 26%, physics ≈100%. A diagnostic hydrophobic gain of 0.001 lowers
mean physics to ≈21.8% — illustrating that a polymer-partition route is *structurally capable* of
explaining this family when properly fitted and gated.

#### Flexible polyols and zwitterions
*Xylitol, glutamine.*

Xylitol's Shapley attribution splits roughly evenly between steric and dehydration. A spherical-
radius description **cannot** represent a flexible polyol's minimum cross-section and orientation.

Glutamine can contain separated positive and negative centres while having a modest net charge.
Reducing this to one scalar loses zwitterionic hydration and local electrostatic interactions
entirely.

#### Large hydrophobic ions with downstream transport floors
*Indomethacin.*

Remains near **92% predicted rejection even after all four explicit barriers are neutralised**.
Its bottleneck therefore lies **downstream** — in dense-polymer diffusivity, entanglement
suppression, solution–diffusion handling, or post-transport combination logic. This is a
structurally different failure from the steric-saturation family and needed a different fix.

### 13.7 Molecule-level diagnostic signature table

| Molecule | Mean measured | Mean physics | Mean hybrid | Main Shapley driver | Four-barrier-free | Best tested change |
|---|---:|---:|---:|---|---:|---|
| Chloroform | 5.2 | 100.0 | 52.1 | Steric, 39.8 | 60.2 | hydro gain 0.001 |
| Phenacetine | 34.8 | 100.0 | 74.9 | Steric, 77.8 | 22.2 | hydro gain 0.001 |
| Benzyl alcohol | 33.0 | 99.9 | 38.8 | Steric, 38.1 | 61.9 | hydro gain 0.001 |
| Benzoic acid | 4.5 | 100.0 | 58.9 | Steric + dielectric/dehydration | 0.0 | defect 0.20 |
| Benzylparaben | 26.0 | 100.0 | 81.3 | Steric 74.5; dehydration 21.9 | 3.6 | hydro gain 0.001 |
| Bisphenol A | 29.8 | 100.0 | 65.2 | Steric 31.1; dehydration 21.4 | 47.5 | hydro gain 0.001 |
| Benzonitrile | 5.3 | 99.9 | 40.0 | Steric, 44.8 | 55.1 | hydro gain 0.001 |
| Dichloroacetic acid | 58.9 | 99.8 | 53.8 | Steric 87.4 + diel/dehyd | 0.0 | defect 0.10 |
| Carbadox | 14.1 | 99.9 | 76.1 | Steric, 99.5 | 0.0 | defect 0.20 |
| Sulfachloropyridazine | 13.3 | 99.9 | 65.6 | Steric, 99.8 | 0.0 | defect 0.20 |
| Bromoform-labelled | 34.0 | 100.0 | 83.0 | **Invalid identity** | 0.0 | quarantine |
| Ethylparaben | 50.0 | 100.0 | 87.4 | Steric, 99.9 | 0.0 | hydro gain 0.001 |
| Propylparaben | 50.0 | 100.0 | 87.3 | Steric, 99.9 | 0.1 | hydro gain 0.001 |
| Isopropanol | 6.7 | 99.0 | 41.7 | Steric, 98.9 | 0.0 | defect 0.20 |
| Glutamine | 31.0 | 99.9 | 60.4 | Steric, 97.9 | 0.0 | defect 0.20 |
| Xylitol | 15.0 | 100.0 | 44.3 | Steric/dehydration split | 0.0 | defect 0.20 |
| Linuron | 53.1 | 100.0 | 80.4 | Steric, 100.0 | 0.0 | hydro gain 0.0001 |
| **Indomethacin** | 68.8 | 100.0 | 90.5 | **Downstream floor; steric only 7.7** | **92.3** | hydro gain 0.001 |
| Diphenylaminosulfonic acid | 74.0 | 100.0 | 94.2 | Steric, 95.8 | 0.0 | defect 0.20 |

**Interpretation cautions (stated in the source and repeated here):**

- "Best tested change" means **lowest error among a small diagnostic set**, not scientific
  identification or fitted optimality
- Four-barrier-free results reveal downstream transport floors; they are **not** proposed
  predictions
- Molecules with changing error direction across conditions require **membrane/condition gates**,
  not molecule-global corrections

---

## 14. Autopsy II: flags are not gates — the root-cause taxonomy

Beyond the four equation defects lies a fifth, deeper problem: **mechanism-gate incompleteness and
poor gate wiring**. This chapter is the conceptual heart of the project.

### 14.1 The four failure types

The legacy simulator had no gate layer between resolved inputs and mechanism equations. Gating
was distributed across local `if` statements, continuous flags, default parameters and ML
features. This produces four distinct failure modes:

| # | Failure type | Description |
|---|---|---|
| **1** | **Detection without intervention** | A failure condition is recognised but does not alter physics |
| **2** | **Activation without effective circulation** | A mechanism is calculated but its contribution is overwritten or short-circuited downstream |
| **3** | **Activation with insufficient evidence** | A mechanism runs from weak proxies or default values without confidence attenuation |
| **4** | **Missing mechanism arbitration** | Mutually dependent, competing or parallel mechanisms have no central rule controlling how they coexist |

### 14.2 The definition that resolves it

A **diagnostic flag** records a condition:

```python
flag_steric_breakdown = 1.0
```

A **functional gate** controls a declared consumer:

```python
hydro_gate = applicability * input_confidence * domain_confidence
J_hydro    = hydro_gate * calculate_hydrophobic_flux(state)
```

> **If no downstream consumer changes, the item is observability metadata — not a mechanism gate.**

For every gate the runtime must declare: inputs and units, provenance requirements, applicability
and confidence equations, calibrated domain, controlled flux, fallback behaviour, warnings, and
tests.

### 14.3 The gate-circulation invariant

Every mechanism contribution must satisfy:

```
J_s,i^applied = g_i * c_i * d_i * J_s,i^raw
```

and total transport must reconcile:

```
J_s,total = SUM_i J_s,i^applied
```

**Three testable consequences:**

- Changing a gate must change **only** its declared contribution and downstream totals
- A gate that changes **no** value is ineffective
- A gate that changes **undeclared** mechanisms is improperly wired

### 14.4 Existing gates that did not function adequately

| Existing gate/condition | Intended purpose | Actual problem | Consequence |
|---|---|---|---|
| `flag_steric_breakdown` | Detect small hydrophobic solutes violating pore-only assumptions | Becomes an ML feature only | Physics remains saturated after detecting its own invalid regime |
| `hydro_gain > 0` | Activate polymer-dissolution bypass | Gain is 0.0 | Bypass always inactive |
| `sigma >= 0.9999` | Handle limiting SKK behaviour | Forces rejection to 1 and erases parallel `P_SD` | Solution–diffusion cannot rescue sterically blocked compounds |
| Debye-length Donnan flag | Suppress electrostatics under strong screening | Ionic strength inferred from trace feed concentration | Gate uses the wrong physical quantity |
| Co-ion sign test | Apply Donnan only to repelled ions | Depends on uncertain charge sign and effective membrane charge | Incorrect provenance silently disables electrostatics |
| Wenzel gate | Activate roughness/wetting correction | Hydrophilic surfaces treated as automatically active | Weak roughness evidence modifies contact angle |
| XDLVO threshold | Activate adhesion/fouling | Hard threshold with uncertain surface-energy inputs | False precision around the threshold |
| Plasticization condition | Expand pores for small neutral hydrophobes | Uses MW, scalar charge, LogP without polymer identity, activity or time | Can activate outside a supported regime |
| Sorption breakthrough | Model time-dependent breakthrough | Missing/zero time returns steady rejection without uncertainty | Unknown stage treated as known |
| Solubility presence check | Activate precipitation override | Ignores solubility confidence and measurement definition | Unsupported precipitation becomes removal |
| LSER completeness | Activate affinity bridge | Does not guard size units or membrane domain | Complete descriptors still produce zero influence |
| Defect fraction presence | Add non-selective passage | No membrane-evidence gate | Defect becomes a generic fitting knob |
| Residual feature-domain gate | Reduce ML correction out of domain | Operates **after** saturated physics | Cannot safely repair missing physics |

### 14.5 Necessary gates that were entirely absent

| Missing gate | Problem it prevents | Severity |
|---|---|---|
| Chemical identity gate | Wrong name/SMILES/MW entering descriptors | **Critical** |
| Unit-integrity gate | Double conversions, dimensionally invalid ratios | **Critical** |
| Parameter provenance gate | Defaults treated like measurements | High |
| Membrane-regime gate | Porous and dense-polymer assumptions mixed | **Critical** |
| Steric-validity gate | Exclusion applied with uncertain geometry | High |
| **Steric-saturation escape gate** | **Near-zero partition blocking parallel pathways** | **Critical** |
| **Independent solution–diffusion gate** | **Dense-polymer transport erased by pore reflection** | **Critical** |
| Hydrophobic-partition gate | Neutral hydrophobic passage missing or globally activated | High |
| Plasticization evidence gate | Swelling inferred from LogP/MW alone | High |
| Charge-mode gate | Effective and nominal charge interpreted inconsistently | **Critical** |
| Zwitterion gate | Net charge hiding separated charge centres | High |
| Dielectric-confidence gate | Born exclusion from uncertain dielectric/radius | Medium–high |
| Dehydration-validity gate | Flexible polyols treated as rigid hydrated spheres | High |
| Sorption-stage gate | Early adsorption and steady breakthrough conflated | High |
| Fouling-regime gate | Barrier-enhancing fouling and damage conflated | High |
| Defect-evidence gate | Molecule errors absorbed into membrane defects | High |
| Precipitation-evidence gate | Solubility uncertainty converted into removal certainty | Medium–high |
| Concentration-polarization gate | Trace concentration substituted for electrolyte conditions | High |
| Calibration-domain gate | Mechanisms extrapolated beyond training | **Critical** |
| Equation-structure-failure gate | Parameter search continues after sensitivity collapses | **Critical** |

Eight critical gates were missing. The two highlighted — steric-saturation escape and independent
solution–diffusion — are the direct cause of the 72.63-point failure-cohort MAE.

### 14.6 Saturation and structural-failure guards

The runtime should identify when the equation graph **loses sensitivity**:

```text
steric_saturation      = phi_steric < 1e-4
reflection_saturation  = sigma > 0.9999
prediction_saturation  = R_physics > 99.5
parameter_insensitivity = max_parameter_sweep_delta < 2 points
```

If **two or more** saturation conditions occur:

```text
equation_status = "structure_limited"
```

and independent bypass pathways must be evaluated. If bounded plausible parameter sweeps cannot
move the result toward the target during offline calibration, the case is classified as
`equation_structure_failure` — **not** as a missing-parameter problem.

This is exactly the classification the inverse calibrator returned in §10.3.

### 14.7 The gate pseudocode — the target architecture

```python
validated = validate_and_resolve(raw_inputs)

steric      = evaluate_steric(validated)
donnan      = evaluate_donnan(validated)      if donnan_gate(validated)      else inactive()
dielectric  = evaluate_dielectric(validated)  if dielectric_gate(validated)  else inactive()
dehydration = evaluate_dehydration(validated) if dehydration_gate(validated) else inactive()

pore_flux = evaluate_pore_flux(
    steric=steric, donnan=donnan,
    dielectric=dielectric, dehydration=dehydration,
)

sd_flux     = evaluate_solution_diffusion(validated) if sd_gate(validated)     else zero_flux()
hydro_flux  = evaluate_hydrophobic_flux(validated)   if hydro_gate(validated)  else zero_flux()
defect_flux = evaluate_defect_flux(validated)        if defect_gate(validated) else zero_flux()

physics = combine_parallel_fluxes(pore_flux, sd_flux, hydro_flux, defect_flux)
physics = apply_supported_post_transport_effects(physics, validated)

status         = diagnose_saturation_and_domain(physics, validated)
residual       = residual_model.predict(physics.features)
residual_gate  = domain_gate * confidence_gate * regime_gate
final          = clip(physics.rejection + residual_gate * residual, 0, 100)
```

### 14.8 The refined parallel transport formulation

The selective aqueous-pore, dense-polymer, hydrophobic and defect paths remain genuinely parallel:

```
J_s,total = J_s,pore + g_SD*J_s,SD + g_hydro*J_s,hydro + g_defect*J_s,defect
C_p       = J_s,total / J_w
R         = 1 - C_p / C_f
```

Each pathway produces solute flux under its own assumptions. Permeate concentration follows from
**total** solute and water flux. This formulation structurally prevents steric reflection in the
aqueous pore from erasing solution–diffusion or defect passage.

Mechanism confidence should **widen uncertainty** rather than simply switching uncertain physics
fully on:

```
R_physics ~ f(x, theta),   theta_i ~ p(theta_i | provenance, confidence)
```

### 14.9 The guarded residual formulation

```
R_final = clip( R_physics + g_domain * g_confidence * g_regime * dR_ML , 0, 100 )
```

Required residual guards:

- molecule-disjoint training and evaluation
- external dataset untouched during fitting
- correction cap depending on physics confidence and rejection regime
- out-of-domain distance gate
- stronger audit for low-rejection predictions
- **no measured rejection as a runtime input**
- correction provenance returned in API details
- fallback to the established hybrid when the experimental architecture is uncertain

The failed-row results show why the residual remained necessary at that stage: it improves MAE by
32.68 points. They equally show why it was insufficient: it cannot reliably remove a mean physics
bias of 72.63 points when its average applied correction is only about **−32.7** points.

---

## 15. Autopsy III: where the gated architectures still fail

The gated rewrite fixed the wiring. It did not fix the chemistry. This chapter documents what
remains broken, because a report that stops at the successes is not a research report.

### 15.1 False-high rejection — passage suppressed too strongly

| Representative row | Actual | Physics | Hybrid | Equation-flow diagnosis |
|---|---:|---:|---:|---|
| Benzoic acid / UTC20 | 6.50 | 81.97 | 77.74 | anionic solute plus effective pore 0.223 nm yields pore passage 0.177; inferred ionic strength and generic membrane charge cannot explain the observed high passage |
| Sulfamethoxazole / TS80 | 21.50 | 94.54 | 86.31 | estimated cross-section, high polarity and fractional anionic charge suppress pore passage to 0.051; residual correction too small |
| Benzoic acid / NTR7450 | 2.60 | 73.11 | 65.44 | generic NF regime misses membrane-specific permeability/charge behaviour |
| PFOS / NF70 | 42.46 | 69.83 | 96.32 | large, strongly charged PFAS pushed toward exclusion; **ML over-corrects upward**; counter-ion form and ionic strength unresolved |
| Bisphenol A / UTC60 | 32.04 | 69.71 | 85.45 | strong inferred sorption/plasticization signal not reconciled with membrane-specific breakthrough; **residual adds +15.74 in the wrong direction** |

**The benzoic acid interpretation matters.** Benzoic acid is expected to be substantially ionised
near neutral pH. The low measured removals therefore do **not** prove electrostatics are
irrelevant. They indicate the row lacks enough membrane charge, ionic strength, orientation and
protocol information to distinguish exclusion from enhanced passage. **A generic "NF" label is not
a substitute for these properties.**

### 15.2 False-low rejection — aqueous pore passage too permissive

| Representative row | Actual | Physics | Hybrid | Diagnosis |
|---|---:|---:|---:|---|
| Pentoxifylline / NF270 | 94.00 | 41.48 | 35.17 | neutral polar solute receives pore passage 0.603; LogD falls back to LogP and **the residual wrongly lowers rejection further** |
| Sulfamethazine / NF270 | 88.00 | 63.50 | 43.41 | effective charge only +0.091, pore passage 0.466; missing shape/hydration and membrane terms dominate, then ML applies −20.09 |
| Sulfamethazine / NF270 | 93.14 | 58.43 | 51.36 | repeated high-removal NF270 behaviour not captured by the generic pore proxy |
| Tryptophan / Desal51HL | 95.00 | — | 59.68 | **zwitterionic state cannot be represented by one scalar net charge** |
| Caprolactam / NF70 | 71.20 | underpredicted | 34.27 | small neutral molecule needs membrane-specific partition/diffusion state, not size alone |

**Sulfamethazine is the clearest systematic miss:** 29 holdout rows, mean actual 87.39%, new-hybrid
MAE 16.78%, saved-legacy MAE 5.95%. The residual learner is not merely failing to correct the
equations — **on the worst rows it strengthens the wrong-direction error**. This supports a
dedicated residual sign guard or a chemistry/regime expert rather than a larger global residual.

### 15.3 Compound-level error concentration

| Compound | Rows | Mean actual | New hybrid MAE | Saved legacy MAE | New bias |
|---|---:|---:|---:|---:|---:|
| Benzoic acid | 3 | 26.13 | 45.00 | 47.86 | +44.39 |
| 4-Chloro-3-nitrobenzaldehyde | 3 | 12.00 | 39.03 | 43.54 | +39.03 |
| Benzylparaben | 2 | 26.00 | 31.61 | 58.12 | +31.61 |
| 2,4-Dichlorophenol | 5 | 50.12 | 24.88 | 34.28 | +24.88 |
| Glutamine | 6 | 60.00 | 24.84 | 21.53 | −0.79 |
| Pentoxifylline | 3 | 90.94 | 24.77 | 11.48 | −23.17 |
| Sulfamethazine | 29 | 87.39 | 16.78 | 5.95 | −8.11 |

**The failures cluster by chemical family and membrane.** Treating all rows as independent random
errors would materially **understate** uncertainty. This is a statistical statement with practical
consequences: the effective sample size for generalisation claims is far smaller than the row
count suggests.

### 15.4 The two error-propagation chains, now traceable

**False-high path:**

1. A tabulated pore proxy is scaled below one by the fitted pore factor
2. Pressure compaction makes the pore slightly smaller
3. Cross-section is estimated from spherical volume when projection is absent
4. The resulting size ratio activates steric and dehydration penalties
5. Missing ionic strength is filled with 10 mM; Donnan confidence is lowered, but the
   geometry-controlled pore path remains influential
6. Pore passage becomes too small → physics rejection too high
7. The residual gate remains near 0.9 because its confidence floor is 0.75
8. If training analogues are mostly high-rejection, ML **cannot** supply the large negative
   correction needed for the anomalous membrane/solute pair

**False-low path:**

1. A relatively open NF pore and neutral scalar charge produce a moderate size ratio
2. Donnan exclusion is weak or inactive
3. The calibrated pore-diffusion scale (0.701 in V1, 0.990 in V2) allows substantial passage
4. Specific hydration, orientation, zwitterionic character and membrane chemistry are only
   partially represented by global descriptors
5. Physics rejection becomes too low
6. The global residual model associates similar feature states with **still lower** rejection and
   applies a negative correction
7. The hybrid therefore **worsens** rather than repairs the mechanistic error

**This is the achievement, stated plainly.** Unlike the legacy engine, it is now possible to
identify whether the error originates in input resolution, a mechanism gate, parallel-path
assembly, or residual correction. The model is wrong in a way that can be debugged.

### 15.5 The nine remaining weaknesses

| # | Weakness | Consequence |
|---|---|---|
| 1 | **Membrane identity is too coarse** | RO/NF regime is represented, but material, skin thickness, charge-density curve, free-volume distribution and defect evidence are not |
| 2 | **Ionic strength is usually missing** | The 10 mM fallback is useful for stability, not a faithful reconstruction of any experiment |
| 3 | **Net scalar charge is inadequate** | Zwitterions and distributed charge (tryptophan-like) need site-specific speciation or multipole-aware descriptors |
| 4 | **Cross-section is frequently estimated** | A volume-derived radius cannot capture orientation or minimum projected area |
| 5 | **The hydrophobic path calibrates to near zero** | Its equation is either redundant or misspecified |
| 6 | **Parallel passages are additive effective fractions** | Auditable and stable, but future work needs normalised path fractions or true permeability units |
| 7 | **The residual gate is not calibrated confidence** | A high gate means near-domain inputs, not 90% probability of accuracy |
| 8 | **No membrane-disjoint validation has been run** | The split prevents molecule leakage but can still share membranes across cohorts |
| 9 | **The external set is only 16 rows** | Cannot resolve family-specific or membrane-specific generalisation |

Weakness 8 is the most serious outstanding methodological gap in the entire project and is stated
as such.

---

> **Key terms — say it out loud like this:**
>
> - "A gate isn't a flag — a flag just notices something is wrong, a gate actually has to change a
>   number downstream, and we found several places in the old engine where we had flags pretending
>   to be gates, doing nothing but sitting in a diagnostic field."
> - "We called it the 'saturation catastrophe' — once the steric term got close enough to zero, it
>   dragged the whole prediction to 100% rejection and made it look like every other mechanism, and
>   even a tenfold change in a completely separate transport pathway, simply didn't matter."
> - "Instead of turning mechanisms on and off one at a time to see which one caused an error, we
>   used a fair-attribution method — Shapley values — because when four things multiply together,
>   testing them one at a time hides how they interact and gives you the wrong answer about which
>   one is responsible."
> - "The single biggest fix wasn't a new equation — it was a rule that a saturated pore-entry term
>   is no longer allowed to silently zero out a completely separate transport pathway like
>   solution-diffusion."

---
---

# MOVEMENT IV — VALIDATION AND DELIVERY

---

## 16. Internal validation: the molecule-disjoint evaluation protocol

### 16.1 Why random row splits are invalid here

The legacy pipeline used a random 80/20 split by row. With 1,501 rows across only 191 canonical
structures, the average molecule appears in **7.9 rows**. A random row split therefore places
near-identical chemistry in both training and test with near-certainty. The reported test score
measures interpolation within a molecule, not generalisation to new chemistry.

The PCA/t-SNE/K-means analysis (§8.1) made this concrete: the dataset contains distinct
molecular–membrane–condition regimes. Random splitting samples within regimes.

### 16.2 The protocol adopted

> **A canonical molecule appears in exactly one internal cohort.**

| Cohort | Rows | Molecules | Share | Purpose |
|---|---:|---:|---:|---|
| Training | 780 | 108 | 54.1% | physics calibration and coupled-model fitting |
| Validation | 293 | 36 | 20.3% | architecture, gate-strength and hyperparameter selection |
| **Holdout** | **369** | **36** | **25.6%** | final internal generalisation test — untouched |
| External | 16 | — | — | transfer check, never used in fitting |

Splitting is on **canonical SMILES**, not name — a direct consequence of the entity-cardinality
finding in §5.2, where 16 names map to multiple structures.

### 16.3 Enforced data-grain rules

1. No training row may be deleted as contradictory unless the **complete** comparison key matches
2. Molecule-disjoint splits must use canonical exact-structure or parent-compound IDs according
   to a documented policy
3. External molecules must remain excluded from parameter and residual fitting
4. Reference-database priors may use physical inputs but **never** measured rejection at runtime
5. Duplicate conflict groups must remain traceable through stable IDs

### 16.4 Metric definitions

All metrics are in **absolute rejection percentage points (pp)**.

| Metric | Definition |
|---|---|
| Error | `e = R_predicted − R_measured` (positive = overprediction) |
| MAE | `mean(|e|)` |
| RMSE | `sqrt(mean(e²))` |
| Bias | `mean(e)` |
| R² | coefficient of determination against the cohort mean |
| Within ±20 | share of rows with `|e| ≤ 20` |

**Every metric is also reported stratified by measured-rejection band**, because §2.4 established
that aggregate metrics are dominated by the 80–100% band.

### 16.5 Required molecule-family validation slices

Performance should be reported separately for each of:

- small neutral volatile compounds
- small neutral polar compounds
- weak acids near pKa
- strongly ionised acids/bases
- hydrophobic aromatic neutrals
- polyols and flexible molecules
- zwitterions
- large hydrophobic ions
- PFAS and other persistent anions
- identity-verified versus identity-uncertain rows

Each slice should report count, MAE, RMSE, bias, within-20 rate, physics saturation rate, mean
residual gate, and uncertainty coverage. This slice specification is implemented for bands,
charge classes, size bands, membranes and compounds; the full family taxonomy remains partially
implemented and is listed in the forward programme (Chapter 23).

---

## 17. External validation I: the Radjenović/WATRES transfer check

**Source:** `datasets/radjenovic_2008_watres.csv`. **Script:** `scripts/evaluate_radjenovic.py`.

| Property | Value |
|---|---:|
| Rows | 16 |
| Compounds canonically overlapping the Nature training source | **5** |

### 17.1 Results across architectures

| Model | MAE | RMSE | Bias | R² | Within ±20 pp |
|---|---:|---:|---:|---:|---:|
| Legacy physics | 15.17 / 15.79 | 22.28 / 25.64 | +15.79 | −0.610 | 75.0% |
| Legacy hybrid (production) | **13.37 / 13.46** | 20.71 / 20.85 | +7.32 | −0.051 | 75.0% |
| Gated physics V1 | 15.33 | 21.15 | +1.31 | −0.096 | 75.0% |
| Gated hybrid V1 | 15.25 | 21.16 | +3.34 | −0.097 | 75.0% |
| Gated physics V2 | **13.80** | 21.26 | +5.26 | −0.107 | 81.25% |
| Gated hybrid V2 | 15.81 | 20.47 | **+0.96** | −0.026 | 81.25% |
| **Coupled V3** | 14.12 | 21.05 | +4.63 | −0.086 | 81.25% |

| Band | Rows | Base physics | Coupled V3 | Residual V2 | Saved legacy |
|---|---:|---:|---:|---:|---:|
| 20–40% | 1 | 59.67 | 58.93 | 55.44 | 60.46 |
| 40–60% | 1 | 42.18 | 41.15 | 36.28 | **22.60** |
| 60–80% | 2 | 23.45 | 22.91 | **19.84** | 29.99 |
| 80–100% | 12 | 6.01 | 6.67 | 10.13 | **5.91** |

### 17.2 What this cohort can and cannot establish

**Can establish:**
- That completeness gating bounds the damage from parameter movement on incomplete inputs (mean
  coupling gate 0.285, mean row loss only −0.317 pp)
- That the legacy hybrid's large positive bias (+7.32) persists on genuinely external conditions

**Cannot establish:**
- Any model-selection conclusion. **All models have negative R²** — none beats the cohort mean
- Molecule-independent generalisation, because 5 of the compounds overlap training chemistry
- Anything family-specific: 12 of 16 rows sit in a single band

The cohort is a **condition-transfer check, not a benchmark**. It is reported because omitting an
inconvenient external result would be dishonest, and because its 16 rows caught a real
regression: the unguarded V2 external hybrid MAE was **18.86** before the completeness gate was
added, falling to **15.81** after.

Additionally, the legacy hybrid **decreases** the within-±20 share from 75.0% to 68.75% while
improving MAE — a reminder that MAE and reliability are different objectives.

---

## 18. External validation II: the 2,449-row PFAS corpus stress test

**Reference:** `docs/External_Dataset_Validation.md`.
**Script:** `scripts/benchmark_pfas_external.py` (536 lines) →
`results/pfas_external_results.json`, `results/pfas_external_predictions.csv`.

This is the only genuinely large external evaluation in the project.

### 18.1 Source and provenance

| Property | Value |
|---|---|
| Citation | Tomsovic et al. (2026), *Mechanistic Insights into PFAS Rejection in Nanofiltration and Reverse Osmosis from Data-Driven Analysis* |
| DOI | `10.1021/acs.est.6c02287` |
| Workbook | `datasets/external/PMC13173650_supplementary/es6c02287_si_002.xlsx` |
| Licence | CC-BY 4.0 |
| Downloaded as of | 2026-07-28 |

### 18.2 Sources that were inspected and correctly rejected

Two other public sources were examined and **not scored**:

| Source | Why it was rejected |
|---|---|
| **NF-10K** (`github.com/ignaczgerg/nf10k`) | Contains trained models, molecule inputs and model *predictions* — but **not** the 9,921 measured training rows |
| **Jeong PFAS archive** (`doi.org/10.5281/zenodo.13978802`) | Notebooks reference `AFFF_data_final_20240308.xlsx`, which is **absent from the archive** |

> Their predictions were therefore not misrepresented as experimental external measurements and
> neither source was scored.

This decision cost the project two large apparent benchmarks. Scoring a model against another
model's predictions measures agreement between models, not agreement with reality. Recording the
rejection explicitly is part of the result.

### 18.3 Dataset quality audit

| Property | Value |
|---|---:|
| Workbook rows | 2,517 |
| Paper's claimed data points | 2,353 |
| **Unreconciled difference** | **164** |
| Exact duplicate rows | 4 |
| Unique reference identifiers | 62 |
| Unique PFAS labels | 37 |
| Unresolved proprietary identifiers (`C1007311I`, `T100731`) | 2 labels, 34 rows |
| Ultrafiltration rows (outside RO/NF scope) | 28 |
| Right-censored source rows (at detection limit) | 306 |
| **Eligible RO/NF rows** | **2,449** |
| **Uncensored scoreable rows** | **2,170** |
| Rows with pH + zeta + contact angle + pressure | 1,423 |
| Rows with molecules unseen in training | 933 |
| Rows with overlapping molecules | 1,394 |
| Ultratrace feed concentrations clipped to numerical minimum | 505 |

The 164-row discrepancy between the workbook and the paper's stated count is flagged and
**should be reconciled with the authors before the workbook is treated as a canonical
model-training source**. It is not silently ignored.

### 18.4 The pore-radius proxy — an explicit uncertainty

**The workbook does not report membrane pore radius.** A bounded proxy maps each membrane's log
pure-water-permeance percentile into:

```
RO: 0.20 – 0.35 nm
NF: 0.35 – 0.80 nm
```

**Sensitivity:** median prediction change across the class endpoints is **zero** (because many
PFAS predictions saturate), while the **90th-percentile change is 6.01 rejection points**.

This is an uncertainty-bearing proxy, not a measured pore radius, and it is stated as such
everywhere the results appear.

### 18.5 Structure resolution

PFAS structures were resolved through PubChem (`datasets/external/pfas_pubchem_smiles.json`) and
checked against reported molecular weights:

| Check | Result |
|---|---|
| Labels checked | 30 |
| **Median relative MW discrepancy** | **0%** |
| Labels over 5% discrepancy | 1 |

The single exception is **PFBS potassium salt**: reported MW 338.188, structure MW 300.098, 11.26%
relative error. It is normalised to its **membrane-active parent anion**, which is the correct
treatment — the potassium counter-ion does not permeate as part of the rejected species.

### 18.6 Training-overlap disclosure

| Property | Value |
|---|---:|
| Unique external molecules | 34 |
| **Canonically overlapping with training** | **6** |
| Overlapping rows | 1,394 |

The six overlapping canonical structures are PFNA, PFOA, PFHpA, PFHxA, PFPeA (perfluoroalkyl
carboxylic acids C5–C9) and PFOS. Because of this, **the unseen-molecule subset (933 rows) is the
scientifically meaningful number**, and it is reported separately everywhere.

### 18.7 Results — uncensored measurements

| Evaluation set | Rows | Physics MAE | Hybrid MAE | Physics RMSE | Hybrid RMSE | Hybrid within ±20 |
|---|---:|---:|---:|---:|---:|---:|
| All scoreable | 2,170 | 10.70 | **10.58** | 17.92 | **17.03** | 85.76% |
| Complete conditions | 1,423 | 10.34 | **9.92** | 17.33 | **16.41** | 86.23% |
| **Molecules unseen in training** | **933** | 12.40 | **11.83** | 19.55 | **18.24** | 82.53% |

Full detail on all 2,170 uncensored rows:

| Model | MAE | RMSE | Bias | R² | Within ±20 | Over by >20 | Under by >20 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Physics | 10.70 | 17.92 | +2.02 | −0.703 | 84.19% | 201 | 142 |
| **Hybrid** | **10.58** | **17.03** | **−1.15** | **−0.538** | **85.76%** | **165** | 144 |

The hybrid correction improves fully-unseen-molecule MAE by **0.56 points** and reduces bias from
+4.49 to **+0.72**. Across all uncensored rows, errors over 20 points fall from **343 to 309**.

**Note the negative R².** Both models fail to beat the cohort mean under R² even while achieving
~10.6 pp MAE and 85.8% within-±20. This is a direct consequence of the distribution: 1,815 of
2,170 rows are in the 80–100% band, so the cohort mean is itself an excellent predictor and R²
is a punishing metric here. Reporting it anyway is deliberate.

**Reference-equal weighting** (avoiding domination by large papers): macro MAE is **11.21**
physics, **11.05** hybrid across the 60 references.

### 18.8 Censoring-aware evaluation

For the 279 scoreable right-censored rows, the reported rejection is a **lower bound**. A
prediction at or above that bound receives zero error.

| Model | Rows | One-sided MAE | Within 20 **or above limit** |
|---|---:|---:|---:|
| Physics | 2,449 | **10.16** | 85.55% |
| Hybrid | 2,449 | 10.33 | **86.93%** |

The hybrid improves threshold coverage but slightly worsens mean one-sided error. **Both measures
are retained** rather than choosing whichever favours the hybrid.

### 18.9 Where performance succeeds and fails

**By membrane class:**

| Class | Rows (uncensored) | Hybrid MAE |
|---|---:|---:|
| **RO** | 165 | **2.96** |
| NF | 2,005 | 11.20 |

**By measured rejection band — the systematic failure:**

| Actual band | Rows | Physics MAE | Hybrid MAE | Hybrid bias |
|---|---:|---:|---:|---:|
| 0–20 | 6 | 80.57 | 76.38 | **+76.38** |
| 20–40 | 25 | 61.16 | 58.15 | **+58.15** |
| 40–60 | 85 | 38.26 | 34.92 | +29.77 |
| 60–80 | 239 | 22.19 | 17.54 | +9.68 |
| **80–100** | **1,815** | **6.97** | 7.65 | −5.10 |

The model **systematically assumes strong PFAS rejection** in conditions where loose NF, membrane
defects, charge screening, dissolved organic matter, or concentration polarization permit
substantial transmission. On the six rows where PFAS genuinely broke through, the model is wrong
by **76 percentage points**.

**By PFAS chemistry:**

| Class | Rows | Physics MAE | Hybrid MAE | Δ (hybrid − physics) | Hybrid bias |
|---|---:|---:|---:|---:|---:|
| **PFECA** (ether carboxylates) | 103 | 16.22 | **14.46** | −1.76 | −8.41 |
| FASA (sulfonamides) | 31 | 12.00 | 12.78 | +0.78 | −1.87 |
| PFCA (carboxylates) | 1,009 | 12.35 | 11.98 | −0.38 | −2.42 |
| FTSA (fluorotelomer sulfonates) | 61 | 11.16 | 11.26 | +0.09 | −5.85 |
| **PFSA** (sulfonates) | 957 | **8.34** | 8.61 | **+0.27** | +1.32 |
| Precursor | 9 | 6.28 | 6.12 | −0.16 | −4.33 |

PFECA is the weakest class (14.46). PFSA performs best (8.61) but its **hybrid correction is
slightly worse than physics alone** — for this class the ML layer is actively harmful and the
physics should be used directly.

### 18.10 Assessment: share with caveats

> The model is useful for high-rejection RO and many high-rejection NF cases. It is **not**
> reliable as a universal PFAS predictor because:
>
> - low-rejection behaviour is poorly represented (76 pp bias in the 0–20% band)
> - the pore radius is not measured, only proxied
> - water-matrix interaction features are absent from the production hybrid
> - six of 34 resolved external molecules overlap the original training chemistry

**The methodological commitment:** the PFAS set **must remain an evaluation set**. Any
PFAS-specific correction should be trained with whole-reference holdouts and evaluated on papers
never used during fitting. **Tuning directly on this benchmark would invalidate its external
status** — which is precisely why it was not done, despite the obvious temptation to close a
14-point PFECA gap.

---

## 19. Delivery: inference server, dashboard, and runtime contract

### 19.1 The Flask backend

Implementation: `src/server.py` (232 lines).

```
GET  /                → app/index.html
GET  /<path>          → static assets from app/
POST /api/predict     → prediction
```

**Startup sequence:**

1. Attempt to load `HybridRejectionPredictor` (the situation-aware physics residual model)
2. Attach `JsonReferenceParameterProvider` from `models/parameter_priors.json` to the simulator's
   parameter resolver
3. Load the reference database, power transformer, label encoders and feature names
4. Load the Optuna study `Self-Attention-Tuning` from `sqlite:///optuna_tuning_history.db`,
   reconstruct `TabularAttentionNet` with the best hyperparameters, and load
   `best_final_model.pth`

**Graceful degradation is explicit:**

```python
except Exception as e:
    hybrid_predictor = None
    print(f"Hybrid predictor unavailable; retaining neural fallback. Error: {e}")
```

If the hybrid fails to load, the neural network serves. If the neural stack fails to load, the
server still starts and reports why. The system never silently serves a broken model.

### 19.2 The missing-parameter API opt-in

```json
POST /api/predict
{
  "inferMissingParameters": true,
  "uncertaintySamples": 32
}
```

Response adds `prediction_interval`, `resolved_parameters`, `parameter_confidences`,
`sensitivity`, and `warnings`.

> **Until validation gates pass, the normal API path continues to use legacy behaviour.** The
> uncertainty machinery is opt-in, not default — a deliberate conservatism.

### 19.3 The web dashboard

Implementation: `app/index.html`, `app/app.js` (10.9 KB), `app/style.css`, `app/app_data.js`
(422 KB — the embedded experimental reference dataset).

**The KNN inference engine.** Before the PyTorch API server was complete, the frontend was given
a mathematical **K-Nearest Neighbours engine written in pure JavaScript**. It normalises the
user's requested membrane and chemical properties and computes multi-dimensional Euclidean
distance against all 1,140 rows of embedded training data, returning the 15 closest experimental
matches.

**Rationale.** When users enter custom chemical properties, an exact experimental match rarely
exists. Rigid string filtering returned empty, broken results. The KNN distance engine ensures
the dashboard always yields a mathematically defensible answer **and shows the user exactly which
historical experiments most closely resemble their input** — which is arguably more honest than a
point prediction, because the user can judge the analogy themselves.

### 19.4 The user-facing workflow

```
01 USER INPUT      Select contaminant and membrane; optionally enter pressure, pH,
                   concentration and time
        |
02 DATA RESOLUTION Load profiles, validate the selection, resolve the physical
                   parameters required by the engine
        |
03 PREDICTION      Run the local backend, gated equation graph and coupled parameter model
        |
04 RESULT          Return predicted removal %, confidence, resolved properties and
                   matching experiments
```

**Stated operating boundary:** the interface depends on the local prediction backend. Confidence
describes input and domain support; **it is not the probability that the prediction is correct.**

### 19.5 The observability / API diagnostic contract

Every opt-in detailed prediction exposes:

```json
{
  "prediction": 0.0,
  "prediction_interval": {"lower": 0.0, "upper": 0.0, "level": 0.8},
  "physics_prediction": 0.0,
  "hybrid_correction": 0.0,
  "equation_status": "ok | structure_limited | invalid_input | out_of_domain",
  "resolved_parameters": {},
  "mechanisms": {
    "steric":             {"active": true,  "gate": 0.0, "confidence": 0.0, "contribution": 0.0},
    "donnan":             {"active": false, "reason": "neutral_solute"},
    "solution_diffusion": {"active": true,  "solute_flux": 0.0},
    "hydrophobic":        {"active": false, "reason": "low_confidence_logD"},
    "defect":             {"active": false, "reason": "no_membrane_evidence"}
  },
  "guards": [],
  "warnings": [],
  "model_versions": {}
}
```

**Required guard codes:**

```
IDENTITY_SMILES_MW_MISMATCH
MULTI_FRAGMENT_STRUCTURE_UNDECLARED
UNIT_CONVERSION_AMBIGUOUS
EFFECTIVE_AND_NOMINAL_CHARGE_CONFLICT
IONIC_STRENGTH_INFERRED_LOW_CONFIDENCE
STERIC_PARTITION_SATURATED
REFLECTION_SATURATED
PARALLEL_PATH_SUPPRESSED
MISSING_MEASUREMENT_TIME
OUTSIDE_MECHANISM_CALIBRATION_DOMAIN
EQUATION_STRUCTURE_FAILURE
```

**This contract makes failures inspectable without exposing measured rejection to production
inference.** Every guard code in this list corresponds to a specific failure the project actually
encountered and diagnosed.

---

> **Key terms — say it out loud like this:**
>
> - "Splitting by molecule stops the model from seeing the same chemical in both training and
>   testing, but it doesn't stop it from seeing the same membrane in both — so we still haven't
>   proven the model generalizes to a membrane it's never seen, and we say that's our biggest gap."
> - "Some of our external measurements aren't exact numbers — they're 'at least this much,' because
>   the instrument hit its detection limit, so we score those two different ways and report both
>   instead of picking the one that looks better."
> - "An external test only tells you something if the chemistry in it is actually new to the model
>   — so every time we report an external number, we also report the smaller, less flattering number
>   for just the molecules the model had never seen before."
> - "We turned down two other public PFAS benchmarks entirely, because they only gave us another
>   model's predictions instead of the real lab measurements, and scoring against someone else's
>   guess isn't the same as scoring against reality."

---
---

# MOVEMENT V — JUDGEMENT

---

## 20. Consolidated results: every model on every cohort

### 20.1 Master comparison — internal molecule-disjoint holdout (369 rows)

| Model | MAE | RMSE | Bias | R² | Within ±20 |
|---|---:|---:|---:|---:|---:|
| Gated physics V1 | 15.69 | 20.78 | −3.94 | 0.274 | 66.67% |
| Gated physics V2 (base) | 13.20 | 19.59 | +2.86 | 0.355 | 78.05% |
| **Coupled physics–ML V3** | **12.29** | 17.40 | **−0.15** | 0.491 | 78.05% |
| Gated hybrid V2 (separate residual) | 12.68 | **17.26** | −5.19 | **0.499** | 76.42% |
| Gated hybrid V1 (separate residual) | 11.71 | 17.36 | −0.51 | 0.493 | 83.47% |
| **Saved legacy production hybrid** | **10.55** | 18.53 | +7.03 | 0.423 | **84.55%** |

**Reading this table honestly.** No single model wins on all metrics:

- **Lowest MAE:** saved legacy hybrid (10.55) — but with the worst bias (+7.03)
- **Lowest bias:** coupled V3 (−0.15) — effectively unbiased
- **Best R²:** separate residual V2 (0.499)
- **Best RMSE:** separate residual V2 (17.26)
- **Best within-±20:** saved legacy hybrid (84.55%)

The legacy model is excellent on the large high-rejection cohort and makes **severe positive
errors on low-removal rows**. The coupled model is unbiased and consistent but gives up accuracy
in the band that dominates the count. These are different models for different purposes, and the
metrics correctly refuse to agree.

**One caveat stated in the source and repeated here:** the comparison with the saved legacy
artifact is **not a fully independent model contest**. Its historical training split may include
some molecules or rows present in this new holdout. It is retained as an *operational baseline*,
not as an unbiased estimate of legacy generalisation.

### 20.2 Band-stratified master table (369-row holdout)

| Band | Rows | Phys V1 | Phys V2 | Hybrid V1 | Hybrid V2 | Coupled V3 | Legacy |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0–20% | 16 | 39.38 | 46.57 | 33.09 | **27.07** | 39.53 | 52.77 |
| 20–40% | 24 | 28.85 | 39.02 | 26.64 | **23.32** | 29.73 | 43.74 |
| 40–60% | 22 | 14.21 | 23.15 | 15.63 | **12.82** | 15.66 | 22.73 |
| 60–80% | 47 | 15.13 | 14.78 | 15.09 | **9.69** | 12.57 | 12.78 |
| 80–100% | 260 | 13.24 | 7.64 | 8.07 | 11.35 | 8.66 | **3.46** |

**The structural insight this table encodes:** the legacy model is best in the band that contains
70.5% of the rows and worst in every other band. The gated architectures reverse that profile.
Aggregate MAE therefore measures band composition, not model quality — which is why the promotion
gate is band-aware.

### 20.3 External cohorts

**Radjenović/WATRES (16 rows):**

| Model | MAE | RMSE | Bias | R² | Within ±20 |
|---|---:|---:|---:|---:|---:|
| Gated physics V1 | 15.33 | 21.15 | +1.31 | −0.096 | 75.0% |
| Gated physics V2 | **13.80** | 21.26 | +5.26 | −0.107 | 81.25% |
| Gated hybrid V1 | 15.25 | 21.16 | +3.34 | −0.097 | 75.0% |
| Gated hybrid V2 | 15.81 | **20.47** | **+0.96** | **−0.026** | 81.25% |
| Coupled V3 | 14.12 | 21.05 | +4.63 | −0.086 | 81.25% |
| Saved legacy hybrid | **13.37** | 20.71 | +7.32 | −0.051 | 75.0% |

**PFAS corpus (2,170 uncensored rows / 2,449 censoring-aware):**

| Evaluation | Rows | Physics MAE | Hybrid MAE |
|---|---:|---:|---:|
| All uncensored | 2,170 | 10.70 | **10.58** |
| Complete conditions | 1,423 | 10.34 | **9.92** |
| Unseen molecules | 933 | 12.40 | **11.83** |
| Reference-macro-averaged | 60 refs | 11.21 | **11.05** |
| Censoring-aware one-sided | 2,449 | **10.16** | 10.33 |

### 20.4 Full-dataset legacy physics baselines

| Benchmark | Rows | MAE | RMSE | Bias | R² | Within ±20 |
|---|---:|---:|---:|---:|---:|---:|
| Nature main set | 1,501 | 13.918 | 23.869 | +4.315 | 0.212 | 78.0% |
| Radjenović external | 16 | 15.166 | 22.284 | +1.274 | −0.216 | 75.0% |

Stratified by solute size:

| Size band | Rows | MAE | RMSE | Bias | R² | Within ±20 |
|---|---:|---:|---:|---:|---:|---:|
| 0.30–0.35 nm | 169 | 20.401 | 30.163 | +2.253 | 0.143 | 69.2% |
| 0.35–0.45 nm | 767 | 16.622 | 27.002 | +5.605 | — | — |

### 20.5 The progression in one view

| Stage | Best internal MAE | Bias | Interpretability | Verdict |
|---|---:|---:|---|---|
| Pure ML (high zone only) | 1.31 | — | None | **Rejected** — 28.17 MAE / 57% false-high on low zone |
| Pure physics (full Nature) | 13.92 | +4.32 | Complete | **Diagnosable** — but saturated |
| Residual hybrid | 12.76 | +7.70 | Partial | **Rejected** — physically ungrounded |
| Gated physics V2 | 13.20 | +2.86 | Complete + gated | **Accepted as baseline** |
| **Coupled V3** | **12.29** | **−0.15** | **Complete + gated + traceable ML** | **Accepted as architecture; promotion false** |

---

## 21. Verification, testing, and the promotion gate

### 21.1 Test suite

| Version | Repository tests passing | Tests exercising the new engine |
|---|---:|---:|
| V1 | 31 | 6 |
| V2 | **37** | **12** |

### 21.2 Implemented guards and invariants

- Invalid SMILES fail immediately
- Material SMILES/MW conflicts generate `IDENTITY_SMILES_MW_MISMATCH`; such rows are excluded
  before training
- Parameter names are allow-listed and every value is range-checked
- Effective fractional charge **cannot** be speciated twice
- Pore state is explicitly named at each transformation
- Geometry, LogD, membrane regime, zeta, ionic strength and time fallbacks lower confidence and
  emit warnings
- Every passage and final rejection is bounded
- Parallel passage reconciliation is tested numerically
- Solution diffusion is tested to remain active under steric saturation
- Increasing pore radius is tested **not** to increase steric exclusion
- Constant-feature out-of-domain distance is finite and bounded
- Runtime feature schema must **exactly** match the training schema
- ML correction is bounded to ±80 points (V1) / ±60 points (V2) and further reduced by domain,
  confidence and structure gates

### 21.3 Unit and identity tests

| Test | Expected invariant |
|---|---|
| Radius ratio | Same physical result for equivalent nm and m inputs after boundary conversion |
| Pressure conversion | 1 bar, 100 kPa, and 100,000 Pa map to the same internal state |
| Diffusivity conversion | 1 cm²/s maps to 10⁻⁴ m²/s **exactly once** |
| MW consistency | Supplied and SMILES-derived MW within declared form-specific tolerance |
| Fragment handling | Salt/hydrate/mixture SMILES require a declared descriptor policy |
| Charge mode | Effective charge bypasses respeciation; nominal charge uses pKa/pH **once** |

### 21.4 Equation isolation tests

| Test | Expected behaviour |
|---|---|
| Increase pore radius | Steric rejection must **not** increase, all else equal |
| Increase defect fraction | Rejection must **not** increase |
| **Increase independent polymer permeability** | **Passage must increase even when pore `sigma` is one** |
| Set hydrophobic gain to zero | Hydrophobic flux must be **exactly** zero |
| Remove all barriers | Barrier-attributed rejection must reconcile to the full-barrier prediction |
| Set solute charge to zero | Donnan contribution must be zero |
| Increase ionic strength | Co-ion Donnan exclusion should weaken monotonically in its calibrated domain |
| Increase measurement time | Sorption transient should move consistently toward the defined steady state |

The third row is the regression test for the entire saturation catastrophe.

### 21.5 Dependency and reconciliation tests

For every prediction, mechanism accounting must reconcile within numerical tolerance:

```
J_s,total - SUM_i J_s,i = 0
```

Attribution must also reconcile:

```
R_full - R_no_barriers = SUM_i phi_i^Shapley
```

> The runtime **fails** tests when a mechanism is described as parallel but is controlled by
> another pathway's reflection coefficient.

### 21.6 V2-specific verification

- Contact angle changes **both** pore and hydrophobic states
- Effective fractional charge is not re-speciated
- pKa proximity is recorded
- Exact-membrane offsets have the correct passage direction
- BW30 aliases resolve consistently
- Missing inputs reduce the ML completeness gate
- High-rejection and clash gates remain bounded
- Larger pores do not increase steric exclusion
- Solution diffusion remains active under steric saturation
- Parallel passage values reconcile
- Diff and whitespace checks pass

### 21.7 The promotion gate

A refined model is promoted **only when all** of the following pass:

1. Holdout MAE no worse than the existing hybrid
2. External MAE no worse than the existing hybrid
3. Improved 0–20% and 20–40% rejection bands
4. No material degradation in the 80–100% band
5. Uncertainty intervals calibrated to their nominal coverage
6. No increase in chemically invalid predictions
7. Stable results across molecule-disjoint seeds and membrane/reference slices

Promotion is **blocked** if any of the following occurs:

- Identity-critical rows remain in training
- Condition-aware duplicate conflicts are silently removed
- Full holdout MAE improves but the low-rejection band worsens materially
- External MAE worsens beyond a predefined tolerance
- Uncertainty coverage is materially below nominal
- More than a defined share of rows return `structure_limited` without a fallback
- Residual corrections grow because physics became **less** accurate
- Mechanism flux reconciliation fails
- Any required mechanism lacks applicability, input-confidence and domain gates
- Any equation-controlling gate has no verified downstream consumer
- A diagnostic flag is presented as an active mechanism gate
- A parallel pathway can still be suppressed by another pathway's gate

### 21.8 Current promotion status

| Criterion | Coupled V3 | Pass? |
|---|---|:---:|
| Holdout MAE ≤ legacy (10.55) | 12.29 | ✗ |
| External MAE ≤ legacy (13.37) | 14.12 | ✗ |
| Improved 0–20% band vs legacy (52.77) | 39.53 | ✓ |
| Improved 20–40% band vs legacy (43.74) | 29.73 | ✓ |
| No material 80–100% degradation vs base physics (7.64) | 8.66 | Marginal |
| Bias | −0.15 | ✓ |
| Mechanism reconciliation | passes | ✓ |

> **PROMOTION: FALSE.** Two hard criteria fail. The architecture is accepted for continued
> development; the model is not promoted to production.

This decision was made with the result in hand and is not revisited by re-weighting metrics until
it passes.

---

## 22. Limitations — stated without softening

### 22.1 Data limitations

1. **Fifty-nine rows (3.9%) are chemically misidentified** and were quarantined; the underlying
   registry problem in the source workbook is unresolved upstream
2. **Sixteen compound names map to multiple structures**; the entity layer that would resolve
   this is specified but not fully implemented
3. **Ionic strength is not a column in either dataset.** A 10 mM prior is used and warned about
4. **The 164-row discrepancy** between the PFAS workbook and its paper is unreconciled
5. **The Radjenović external set has 16 rows, 5 of which overlap training chemistry** — it cannot
   support model selection
6. **Six of 34 PFAS molecules overlap training**, so only the 933-row unseen subset is a clean
   external measurement
7. The source workbook combines multiple studies and **may not contain every condition required
   to make rows directly comparable**
8. Some rejection variation may reflect **adsorption, degradation, volatilization, recovery, or
   differing experimental definitions** rather than membrane permeation at all

### 22.2 Physics limitations

9. **Membrane identity is represented only as RO/NF regime plus an empirical passage offset.**
   Material, skin thickness, charge-density-versus-pH curve, free-volume distribution and defect
   evidence are absent
10. **Molecular cross-section is estimated from spherical volume** in most rows; orientation and
    minimum projected area are not captured
11. **Net scalar charge cannot represent zwitterions**; tryptophan and glutamine failures are
    direct evidence
12. **The hydrophobic passage equation calibrates to near zero** (0.000376) and may be misspecified
    rather than unimportant
13. **Parallel passages are additive effective fractions**, not normalised path fractions in true
    permeability units
14. **Downstream transport floors exist** that the four explicit barriers do not explain —
    indomethacin remains at 92% predicted rejection with all barriers neutralised
15. **The pore radius in the PFAS corpus is a permeance-percentile proxy**, with a 90th-percentile
    sensitivity of 6.01 rejection points

### 22.3 Modelling and validation limitations

16. **No membrane-disjoint validation has been run.** The molecule-disjoint split prevents
    chemical leakage but membranes are shared across cohorts. This is the most serious
    outstanding methodological gap
17. **No publication-disjoint validation has been run** on the internal dataset
18. **The residual/coupling gate is not a calibrated probability** and must never be reported as
    one
19. **Failures cluster by chemical family and membrane**, so treating rows as independent
    understates uncertainty; the effective sample size is smaller than the row count
20. **Causal physical parameter recovery is not established.** Learned modifiers are predictive
    effective parameters derived from one rejection target
21. **The mechanism-conflict attenuation factor (0.65) is measurably too permissive** — conflict
    rows worsen from 9.06 to 9.25 MAE under coupling
22. **Counterfactual hydrophobic-gain and defect values in the autopsy are sensitivity tests**,
    not fitted production parameters
23. **Shapley attribution depends on the chosen neutralization definitions**, though it is
    demonstrably superior to one-at-a-time ablation for this multiplicative graph
24. **Removing all barriers matching mean measured rejection is an aggregate observation** and
    does not validate barrier-free predictions row by row

### 22.4 The single most important caveat

> A gate value of 0.9 means the inputs are near the fitted feature domain and the mechanisms have
> usable inputs. **It does not mean the prediction has a 90% probability of being accurate.**
> The gates represent equation applicability and input confidence; they are **not** calibrated
> statistical probabilities. This is a predictive validation result, not a causal or mechanistic
> proof.

---

## 23. Forward research programme

The next steps are ordered by expected value per unit of effort, derived directly from the
failure analysis rather than from general ambition.

### 23.1 Priority 1 — the membrane registry

**Problem addressed:** limitations 9, 16; the Desal51HL (−4.01) and UTC70 (−1.17) regressions.

Build a registry keyed by **exact membrane name** containing:

- material and polymer chemistry
- skin thickness
- MWCO and measured pore-size distribution (not a single radius)
- zeta-potential-versus-pH relation (not a single value)
- contact angle with measurement method
- defect propensity / integrity test history
- per-property uncertainty

**Do not infer all membrane behaviour from RO/NF labels.** The current empirical passage-offset
registry is a stopgap that encodes membrane identity as a single scalar; it demonstrably does not
transfer uniformly.

### 23.2 Priority 2 — molecular geometry beyond the sphere

**Problem addressed:** limitations 10, 11; xylitol, tryptophan, glutamine failures.

Replace scalar size with:

- minimum projection area
- maximum projection area
- shape anisotropy
- conformer ensemble where available

Preserve the current volume-derived estimate **only as a lower-confidence fallback**.

### 23.3 Priority 3 — multi-site and zwitterionic charge

**Problem addressed:** limitation 11; tryptophan (−5.41 across 6 rows), glutamine.

Add multi-site acid/base state and an explicit zwitterion representation rather than a single net
charge. Include counter-ion and salt form in the identity guard. At minimum, a categorical
zwitterion flag with dedicated hydration/electrostatic calibration.

### 23.4 Priority 4 — expert residuals with a sign guard

**Problem addressed:** limitation 19; sulfamethazine (−8.11 bias across 29 rows), sulfadiazine
residual over-correction.

Split the residual into **gated experts**:

- high-rejection NF/RO
- low-rejection cases
- charged solutes
- neutral hydrophobes

Add a **residual sign/magnitude guard trained only on validation data**. The evidence that a
single global residual is unsafe is unambiguous: on the worst rows it strengthens the
wrong-direction error.

### 23.5 Priority 5 — balanced resampling

**Problem addressed:** §2.4, the 70.5% high-band concentration.

Refit with balanced molecule/family/membrane sampling so the 80–100% band does not dominate while
still preserving its accuracy. The coupled V3 band analysis shows high-band degradation offsets
79% of the net gain; better sampling may resolve this without architectural change.

### 23.6 Priority 6 — membrane-disjoint and publication-disjoint validation

**Problem addressed:** limitations 16, 17 — the most serious methodological gap.

Add both split types, then expand the external benchmark before any promotion attempt.

### 23.7 Priority 7 — tighten the clash gate

**Problem addressed:** limitation 21.

A future validation search should allow **near-zero parameter movement for strong clashes**, since
the current 0.65 attenuation measurably worsens conflict rows.

### 23.8 Priority 8 — normalised path fractions

**Problem addressed:** limitation 13.

Move from additive effective passage fractions to normalised path fractions or true permeability
units when the required physical measurements exist.

### 23.9 The acceptance target

> A cross-fitted expert residual (or improved coupling) that preserves V2 physics high-band MAE
> near **7.64**, retains the current hybrid's low/mid-band advantages, and brings external MAE
> below **13.80** — evaluated on a genuinely external cohort with more than two membrane types.

### 23.10 What must not be done

> **Do not restore a final additive residual merely to improve one aggregate score.**

This is recorded as a standing instruction because it is the obvious shortcut, it would improve
the headline number, and it would destroy the property that makes the architecture worth having.

---

## 24. Reproducibility, artifact map, and glossary

### 24.1 Environment

| Component | Version |
|---|---|
| Python | 3.14.6 (`C:\Python314\python.exe`) |
| Node.js | v24.18.0 (deck tooling only) |
| python-pptx | 1.0.2 |
| Key libraries | RDKit, scikit-learn, XGBoost, PyTorch, Optuna, pandas, NumPy, SciPy, matplotlib, Flask, Flask-CORS, joblib |

### 24.2 Path setup

```powershell
$env:PYTHONPATH='F:\heatdraft local\src;F:\heatdraft local\scripts'
```

### 24.3 Command reference

**Data-quality audit:**
```powershell
C:\Python314\python.exe scripts\deep_data_quality_audit.py
# -> results/deep_data_quality_audit.json
# -> results/chemical_identity_anomalies.csv
# -> results/condition_aware_contradictions.csv
```

**Equation failure trace:**
```powershell
C:\Python314\python.exe scripts\trace_equation_failures.py
# -> results/equation_failure_trace.json
# -> results/equation_failure_trace_rows.csv
```

**Physics calibration:**
```powershell
C:\Python314\python.exe scripts\calibrate.py
# -> models/calibrated_params.json
```

**Residual hybrid training:**
```powershell
C:\Python314\python.exe scripts\train_hybrid_residual.py
# -> models/hybrid_residual_model.joblib
# -> results/hybrid_training_results.json
# -> results/hybrid_holdout_predictions.csv
# -> results/hybrid_external_predictions.csv
```

**Independent gated hybrid (V1/V2):**
```powershell
C:\Python314\python.exe scripts\train_independent_gated_hybrid.py
# -> models/independent_gated_hybrid.joblib
# -> results/independent_gated_hybrid_results.json
# -> results/independent_gated_{holdout,external}_predictions.csv
# -> results/independent_gated_compound_summary.csv
```

**Coupled hybrid (V3):**
```powershell
C:\Python314\python.exe scripts\train_coupled_gated_hybrid.py
# -> models/coupled_gated_hybrid.joblib
# -> results/coupled_gated_hybrid_results.json
# -> results/coupled_gated_{holdout,external}_predictions.csv
```

**External PFAS benchmark:**
```powershell
C:\Python314\python.exe scripts\benchmark_pfas_external.py
# -> results/pfas_external_results.json
# -> results/pfas_external_predictions.csv
# -> datasets/external/pfas_pubchem_smiles.json
```

**Failure analysis:**
```powershell
C:\Python314\python.exe scripts\analyze_independent_gated_failures.py
# -> results/independent_gated_failure_trace.json
```

**Serve the application:**
```powershell
C:\Python314\python.exe src\server.py
# http://127.0.0.1:5000
```

**Rebuild this report's presentation:**
```powershell
C:\Python314\python.exe scripts\build_thesis_deck.py
# -> output/HeatDraft_Thesis_Master_Deck.pptx
```

### 24.4 Complete artifact map

**Runtime source (`src/`)**

| File | Lines | Role |
|---|---:|---|
| `simulate_removal.py` | 1,898 | `OmniMembraneSimulator` — legacy first-principles engine, RO/NF/MD/PRO/ED modes |
| `heatdraft_pipeline.py` | 1,247 | Data pipeline, RDKit/PubChem/XGBoost imputation, `TabularAttentionNet`, Optuna objective |
| `gated_hybrid_simulator.py` | 897 | `GatedTransportSimulator`, `IndependentGatedHybrid`, `CoupledPhysicsHybrid` |
| `hybrid_rejection.py` | 419 | `HybridRejectionPredictor` — situation-aware residual hybrid |
| `parameter_resolution.py` | 299 | `ParameterResolver`, provenance and confidence machinery |
| `server.py` | 232 | Flask inference API |
| `inverse_calibration.py` | 194 | `BoundedInverseCalibrator` — the only target-aware component |

**Training and analysis (`scripts/`)**

| File | Lines | Role |
|---|---:|---|
| `benchmark_pfas_external.py` | 536 | PFAS corpus benchmark with censoring and proxy handling |
| `train_independent_gated_hybrid.py` | 491 | V1/V2 physics calibration, membrane registry, residual selection |
| `train_hybrid_residual.py` | 457 | Residual hybrid training and regime gates |
| `train_coupled_gated_hybrid.py` | 363 | V3 sensitivity targets and coupled model |
| `inverse_parameter_validation.py` | 328 | Inverse-calibration validation |
| `trace_equation_failures.py` | 259 | Shapley attribution and counterfactual sweeps |
| `categorize_simulation_errors.py` | 252 | Error stratification by band/charge/size |
| `benchmark_external.py` | 241 | External benchmark harness |
| `benchmark_missing_parameter_simulation.py` | 222 | Missing-parameter policy benchmark |
| `test_gated_hybrid_simulator.py` | 220 | 12 dedicated gated-engine tests |
| `calibrate.py` | 215 | 24-parameter physics calibration |
| `deep_data_quality_audit.py` | 197 | Identity, contradiction and missingness audit |
| `train_merged_hybrid.py` | 183 | Parameter-informed residual variant |
| `benchmark_perrow.py` | 181 | Per-row benchmark |
| *plus* | — | `calibrate_{bypass,ionization,lowbias,missing_parameter_group}.py`, `analyze_independent_gated_failures.py`, `build_{merged_report,parameter_priors}.py`, `evaluate_{pfas_dataset,radjenovic}.py`, `failure_analysis.py`, `generate_final_pdf.py`, `test_*.py` |

**Models (`models/`)**

| File | Contents |
|---|---|
| `coupled_gated_hybrid.joblib` | V3 coupled parameter model + physics parameters + membrane registry |
| `independent_gated_hybrid.joblib` | V1/V2 gated physics + residual model |
| `hybrid_residual_model.joblib` | Situation-aware residual hybrid |
| `merged_hybrid_model.joblib` | Parameter-informed residual variant |
| `calibrated_params.json` | 24-parameter legacy engine calibration |
| `calibrated_params_{14,21,24}.json` | Intermediate calibration runs |
| `calibrated_params_{failuredetect,preion,prewet}.json` | Targeted calibration experiments |
| `parameter_priors.json` | Bounded theory priors for the parameter resolver |

**Results (`results/`)** — 30 files: aggregate JSON summaries, per-row prediction CSVs for every
architecture on every cohort, failure traces, data-quality audits, error categorisations, and
`simulation_error_analysis.db`.

**Documentation (`docs/`)** — see Appendix D.

### 24.5 Glossary

| Term | Definition |
|---|---|
| **Rejection / removal rate** | `100 × (1 − C_permeate / C_feed)`, in percentage points |
| **pp** | Percentage points (the unit of all error metrics) |
| **DSPM-DE** | Donnan-Steric Pore Model with Dielectric Exclusion |
| **SKK** | Spiegler–Kedem–Katchalsky irreversible-thermodynamics rejection model |
| **SHP** | Steric Hindrance Pore model |
| **LSER** | Linear Solvation Energy Relationship (Abraham descriptors E, S, A, B, V) |
| **Φ (partition factor)** | Fraction of solute that can enter the pore under a given mechanism |
| **σ (reflection coefficient)** | Fraction of solute reflected by the membrane; σ=1 means perfect rejection |
| **CP** | Concentration polarization, `exp(J_w/k)` |
| **λ (lambda)** | Dimensionless size ratio, solute cross-section / effective pore radius |
| **Pe_rot** | Rotational Péclet number — shear alignment versus rotational diffusion |
| **K_c, K_d** | Bungay–Brenner convective and diffusive hindrance factors |
| **Gate `g = A·C·D`** | Applicability × input confidence × domain confidence |
| **Molecule-disjoint split** | A canonical structure appears in exactly one cohort |
| **Right-censored** | A measurement reported only as "at or above a detection limit" |
| **Structure-limited** | State where ≥2 saturation conditions hold and the equation graph has lost sensitivity |
| **Equation structure failure** | Bounded parameter sweeps cannot reach the target even with the answer known |
| **Promotion** | Formal decision to replace the production model; currently **false** |

---

> **Key terms — say it out loud like this:**
>
> - "Promotion is a formal decision, and right now it's false — meaning we don't get to swap out
>   the production model just because our new one is more honest, unless it also beats it on the
>   numbers, and right now it doesn't on two hard criteria."
> - "The architecture is accepted and the statistics are not — those are two separate verdicts, and
>   we're not letting a good engineering story quietly stand in for a good score, or vice versa."
> - "Every calibrated number in our parameter tables is an effective fitted value for this dataset,
>   not a measured physical property of a real membrane — if a fitted 'pore scale' comes out at
>   0.79, that doesn't mean the real pore shrank by 21%, it means the equations needed that number
>   to fit what we saw."
> - "We wrote down what would have to happen for us to promote this model, before looking at
>   whether it passed — and then we published the result even though it failed, instead of moving
>   the goalposts."

---
---

# APPENDICES

## Appendix A — Legacy engine learnable parameters

See §9.2 for the complete 24-parameter table with defaults, fitted values and bounds.

**Summary of the most diagnostic values:**

| Parameter | Fitted | What the value reveals |
|---|---:|---|
| `reject_gain` | 0.4400 | A very strong global leakage correction — evidence that upstream equations systematically over-reject |
| `eps_pore` | 30.64 | Confined-pore permittivity well below bulk 80, consistent with hydrogen-bond network disruption |
| `hydration_k` | 0.00051 | Hydration shell effectively disabled by calibration |
| `donnan_scale` | 2.801 | Pushed near its upper bound of 3.00 — the fit wants more electrostatic exclusion than the equation provides |
| **`hydro_gain`** | **0.00** | **The hydrophobic bypass was never activated** |

## Appendix B — Gated engine calibrated parameters

### B.1 V1 (12 parameters, 80 Optuna trials)

See §12.7.

### B.2 V2 (20 parameters, 120 Optuna trials, best objective 22.177)

See §12.8.6.

### B.3 V3 coupling configuration

| Setting | Value |
|---|---|
| Parameter model | Extra Trees, multi-output |
| Sample weighting | rejection-band balanced |
| Coupling strength `s` | 1.0 |
| Max absolute log movement | 1.0 |
| Candidates evaluated | 64 |
| Validation MAE | 15.34 |
| Sensitivity perturbation ε | 0.08 |
| Mean holdout coupling gate | 0.746 |
| Mean external coupling gate | 0.285 |

## Appendix C — Gate and guard registries

- **Mechanism gate registry (10 gates):** §12.4
- **Legacy gates that malfunctioned (13 entries):** §14.4
- **Missing gates (20 entries, 8 critical):** §14.5
- **Gate decision matrix:** activation evidence, suppression evidence, essential inputs, failure
  response per mechanism — `docs/Equation_Error_Flow_and_Gated_Refinement.md` §8.10
- **Guard codes (11):** §19.5
- **Saturation guards (4 conditions):** §14.6
- **Completeness cost table (7 conditions):** §12.8.5

## Appendix D — Documentation map

| Document | Lines | Scope |
|---|---:|---|
| `HeatDraft_Master_Technical_Report.md` | *this file* | Consolidated end-to-end report |
| `Equation_Error_Flow_and_Gated_Refinement.md` | 1,119 | The failure autopsy; gate taxonomy; required guards |
| `Independent_Gated_Hybrid_Simulator.md` | 500 | V1 architecture, calibration, results, failures |
| `Coupled_Physics_Hybrid_V3.md` | 377 | V3 coupled architecture and diagnostics |
| `Engine_Equations_Calibrated.md` | 332 | Complete legacy equation sheet in evaluation order |
| `Independent_Gated_Hybrid_V2_Parameter_Wiring.md` | 306 | V2 parameter routing, clash and consensus gates |
| `Membrane_Equations_Comprehensive_Flows.md` | 266 | Theory handbook: 12 equation chains, 4 hubs, 7 feedback loops |
| `HeatDraft_Comprehensive_Report.md` | 232 | ML pipeline architecture (Parts 1–4 consolidated) |
| `applications/PhD_Application_HeatDraft_Narrative.md` | 188 | Application-facing narrative |
| `External_Dataset_Validation.md` | 147 | PFAS corpus validation |
| `Empirical_Conditions.md` | 94 | Bounded empirical-condition subsystem |
| `Hybrid_Rejection_Model.md` | 88 | Situation-aware residual hybrid |
| `Missing_Parameter_Inference.md` | 60 | Parameter resolution policies and inverse calibration |
| `Part_{1,2,3,4}_Detailed.md` | 179 total | Original ML pipeline write-ups (superseded by the comprehensive report) |

## Appendix E — Repository structure

```
F:\heatdraft local\
├── README.md               # Entry point: structure, deliverables, quickstart
├── app/                    # Web dashboard (HTML/CSS/JS + embedded reference data)
├── archive/                # Superseded experiments and disposable scratch
│   ├── legacy_deck_build/  # Previous deck toolchain (codex-pptx, codex-finalizer)
│   ├── scratch/            # Test documents and intermediate render helpers
│   ├── hybrid_training_results_scrubbed.json
│   └── train_small_set.py
├── data/                   # Nature paper.xlsx (primary source)
├── datasets/
│   ├── external/           # PFAS corpus, PubChem SMILES cache, external READMEs
│   └── radjenovic_2008_watres.csv
├── docs/                   # Technical documentation (see Appendix D)
│   ├── applications/       # PhD application narrative and response documents
│   └── references/         # External papers, handbooks, source PDFs
├── models/                 # Trained artifacts and calibrated parameter sets
├── output/
│   ├── assets/             # Generated deck charts (rebuilt by build_thesis_deck.py)
│   ├── pdf/                # Rendered validation reports
│   └── *.pptx              # Presentation decks
├── results/                # Metrics JSON, per-row prediction CSVs, failure traces
├── scripts/                # Training, calibration, benchmarking, testing, tooling
├── src/                    # Runtime library
├── tmp/                    # Disposable browser/render cache (gitignored, safe to delete)
└── visualizations/         # Diagnostic plots from the ML pipeline
```

---

## Closing statement

HeatDraft set out to build a model and ended up building a method for deciding whether a model
deserves to be believed.

The measurable outputs are real: a mechanistically complete RO/NF transport engine, a gated
parallel-flux simulator that cannot let one saturated mechanism erase another, a coupled hybrid
in which machine learning can only act through named physical parameters, and a 2,170-row
external evaluation that the model was never tuned against.

The more durable outputs are the refusals. The project refused to accept a 1.31 pp headline
score that hid a 57% false-high rate. It refused to score itself against another model's
predictions when the measurements were unavailable. It refused to tune on the external benchmark
that would have closed its worst gap. It refused to delete 383 inconvenient rows. And with a
complete, working, better-in-five-of-six-bands architecture in hand, it refused to promote it,
because two hard criteria failed.

The promotion decision is **false**, the architecture is **accepted**, and the next questions are
**specific**: membrane-specific state, zwitterionic charge, molecular orientation, and
membrane-disjoint validation.

That is the result.

---

*End of report.*

"""Theoretical Gate-First Equation Selection & Empirical Condition Engine (HeatDraft v2).

Principle: Never guess missing physical parameters to force an equation to run.
Every physical equation declares explicit measurement requirements and empirical domain
validity bounds. Before any equation runs, its gate evaluates to one of:
  - ACTIVE_EXACT:     required inputs measured/exact & within physical domain -> run exact
  - INACTIVE:         regime does not apply physically -> skip cleanly (zero bias)
  - FALLBACK:         valid lower-requirement equation exists -> run named fallback
  - INTERVAL_BOUNDED: mechanism MUST act, but a required condition is unmeasured ->
                      propagate physical admissibility bounds [lo, hi] instead of guessing
  - ABSTAIN:          critical governing input invalid/missing -> refuse point estimate
"""

from heatdraft.gating.contracts import (
    GateDecision,
    GateStatus,
    MeasurementStatus,
    PhysicalState,
    Quantity,
)
from heatdraft.gating.executor import (
    GatedRunResult,
    GatedSequentialSimulator,
    physical_state_from_canonical_row,
)

__all__ = [
    "GateDecision",
    "GateStatus",
    "MeasurementStatus",
    "PhysicalState",
    "Quantity",
    "GatedRunResult",
    "GatedSequentialSimulator",
    "physical_state_from_canonical_row",
]

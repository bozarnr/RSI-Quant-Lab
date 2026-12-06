"""Exact K-Search (arXiv:2602.19128) Co-Evolving Intrinsic World Model + LLM-SR Bilevel Decoupling.

Maintains a persisted strategic hypothesis tree $\\mathcal{T}_W = (\\mathcal{V}, \\mathcal{E})$ decoupling
outer-loop structural optimization hypotheses $h \\in \\mathcal{T}_W$ (e.g., Ascend `O_ROUTE` dataflow
schedules or Quant `Project V8` microstructure factor skeletons) from inner-loop continuous/discrete
`BaCO + HEBO` parameter instantiation $\\theta \\in \\Theta(h)$.

Key Invariants (`Cao et al., 2026` & NPU `KernelTuner panko_harness.py`):
1. Explicit node statuses: `OPEN`, `VERIFIED`, `PRUNED_INFEASIBLE`, `HELD`.
2. Composite `V_pypto` selection rule:
   $$S_t(h) = w_{\\mathrm{stage}}(h) \\cdot g_{\\mathrm{prior}}(h) \\cdot \\nu(\\mathrm{stagnation}_h) \\cdot (V_t(h) + c_{\\mathrm{unc}} \\sigma_V(h))$$
3. Decoupled failure accounting:
   - Hard structural/causal impossibilities (`ERR_ARCH_UNSUPPORTED_*`, `PIT_LEAK_DETECTED`) prune
     the branch immediately in 1 step (`PRUNED_INFEASIBLE`).
   - Tunable inner-parameter boundary overflows (`ALLOC_FAILED_*`, `TURNOVER_EXCEEDED`) increment
     `infeasible_count` (capped at `infeasible_K = 16`) without corrupting structural belief $V_t(h)$!
4. Typed co-evolution tree edits: `insert_hypothesis`, `update_belief_v`, `prune_hypothesis`,
   and `promote_held_children`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple


VALID_NODE_STATUSES = ("OPEN", "VERIFIED", "PRUNED_INFEASIBLE", "HELD")

HARD_STRUCTURAL_ERROR_PREFIXES = (
    "ERR_ARCH_UNSUPPORTED",
    "PIT_LEAK",
    "ERR_DIMENSIONAL_MISMATCH",
    "AST_TABOO_CLONE",
)


@dataclass
class WorldModelHypothesisNode:
    """Strategic optimization hypothesis node $h \\in \\mathcal{T}_W$."""

    node_id: str
    name: str
    intent: str
    parent_id: Optional[str] = None
    status: str = "OPEN"                    # OPEN | VERIFIED | PRUNED_INFEASIBLE | HELD
    stage_weight: float = 1.0               # w_stage in (0, 2]
    prior_directness: float = 0.6           # g_prior in {0.3, 0.6, 0.9}
    belief_v: float = 0.55                  # V_t(h) in [0, 1]
    uncertainty: float = 0.25               # epistemic uncertainty sigma_V(h)
    prerequisite_ids: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    tried_count: int = 0
    valid_count: int = 0
    stagnation_count: int = 0
    infeasible_count: int = 0
    best_utility: float = float("-inf")
    best_params: Any = None
    children_ids: List[str] = field(default_factory=list)
    evidence_notes: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.status not in VALID_NODE_STATUSES:
            raise ValueError(f"Invalid node status '{self.status}'. Must be in {VALID_NODE_STATUSES}")
        self.belief_v = float(min(1.0, max(0.0, self.belief_v)))
        self.uncertainty = float(min(0.5, max(0.01, self.uncertainty)))


class KSearchWorldModelTree:
    """Co-evolving intrinsic World-Model tree $\\mathcal{T}_W$ (`arXiv:2602.19128`)."""

    def __init__(
        self,
        stagnation_k: int = 7,
        infeasible_k: int = 16,
        uncertainty_bonus: float = 0.35,
        decay_gamma: float = 1.25,
        utility_squash_scale: float = 1.0,
    ) -> None:
        self.stagnation_k = max(1, int(stagnation_k))
        self.infeasible_k = max(1, int(infeasible_k))
        self.uncertainty_bonus = float(uncertainty_bonus)
        self.decay_gamma = float(decay_gamma)
        self.utility_squash_scale = max(1.0e-6, float(utility_squash_scale))

        self.nodes: Dict[str, WorldModelHypothesisNode] = {}
        self.edit_log: List[Dict[str, Any]] = []
        self.step_counter: int = 0

    # ------------------------------------------------------------------
    # Typed Tree Edit Operations (`Insert`, `UpdateV`, `Prune`, `Promote`)
    # ------------------------------------------------------------------

    def insert_hypothesis(
        self,
        node: WorldModelHypothesisNode,
        reason: str = "initial_seed",
    ) -> WorldModelHypothesisNode:
        """Typed `Insert(u_new, delta, V_0)` tree edit."""
        if node.node_id in self.nodes:
            raise ValueError(f"Duplicate node_id '{node.node_id}' in WorldModelTree.")
        if node.parent_id is not None:
            if node.parent_id not in self.nodes:
                raise KeyError(f"Parent node '{node.parent_id}' does not exist.")
            parent = self.nodes[node.parent_id]
            if node.node_id not in parent.children_ids:
                parent.children_ids.append(node.node_id)

        self.nodes[node.node_id] = node
        self.edit_log.append({
            "step": self.step_counter,
            "op": "Insert",
            "node_id": node.node_id,
            "parent_id": node.parent_id,
            "status": node.status,
            "belief_v": node.belief_v,
            "reason": reason,
        })
        return node

    def update_belief_v(
        self,
        node_id: str,
        new_v: float,
        new_uncertainty: Optional[float] = None,
        reason: str = "posterior_evidence_update",
    ) -> None:
        """Typed `UpdateV(u, V', reason)` tree edit."""
        node = self.nodes[node_id]
        old_v = node.belief_v
        node.belief_v = float(min(1.0, max(0.0, new_v)))
        if new_uncertainty is not None:
            node.uncertainty = float(min(0.5, max(0.01, new_uncertainty)))
        node.evidence_notes.append(f"[step={self.step_counter}] V:{old_v:.3f}->{node.belief_v:.3f}: {reason}")
        self.edit_log.append({
            "step": self.step_counter,
            "op": "UpdateV",
            "node_id": node_id,
            "old_v": old_v,
            "new_v": node.belief_v,
            "uncertainty": node.uncertainty,
            "reason": reason,
        })

    def prune_hypothesis(
        self,
        node_id: str,
        target_status: str = "PRUNED_INFEASIBLE",
        reason: str = "infeasible_or_dominated",
        cascade_held_children: bool = True,
    ) -> None:
        """Typed `Prune(u, reason)` or saturation transition (`PRUNED_INFEASIBLE` / `VERIFIED`)."""
        if target_status not in ("PRUNED_INFEASIBLE", "VERIFIED"):
            raise ValueError(f"Invalid target_status '{target_status}' for prune/close.")
        node = self.nodes[node_id]
        prev_status = node.status
        node.status = target_status
        if target_status == "PRUNED_INFEASIBLE":
            node.belief_v = 0.0
            node.uncertainty = 0.01
        node.evidence_notes.append(f"[step={self.step_counter}] {prev_status}->{target_status}: {reason}")
        self.edit_log.append({
            "step": self.step_counter,
            "op": "Prune" if target_status == "PRUNED_INFEASIBLE" else "VerifyClose",
            "node_id": node_id,
            "prev_status": prev_status,
            "new_status": target_status,
            "reason": reason,
        })

        if target_status == "PRUNED_INFEASIBLE" and cascade_held_children:
            for cid in node.children_ids:
                child = self.nodes[cid]
                if child.status == "HELD" and node_id in child.prerequisite_ids:
                    self.prune_hypothesis(
                        cid,
                        target_status="PRUNED_INFEASIBLE",
                        reason=f"prerequisite_pruned:{node_id}",
                        cascade_held_children=True,
                    )

    def promote_held_children(self) -> List[str]:
        """Promote `HELD -> OPEN` whenever all `prerequisite_ids` have proven valid feasibility."""
        promoted: List[str] = []
        for nid, node in self.nodes.items():
            if node.status != "HELD":
                continue
            prereqs_ready = True
            for pid in node.prerequisite_ids:
                pnode = self.nodes.get(pid)
                if pnode is None or pnode.status == "PRUNED_INFEASIBLE" or pnode.valid_count == 0:
                    prereqs_ready = False
                    break
            if prereqs_ready:
                node.status = "OPEN"
                promoted.append(nid)
                self.edit_log.append({
                    "step": self.step_counter,
                    "op": "PromoteHeld",
                    "node_id": nid,
                    "reason": "prerequisites_satisfied",
                })
        return promoted

    # ------------------------------------------------------------------
    # K-Search / PANKO Composite Action Selection (`V_pypto`)
    # ------------------------------------------------------------------

    def compute_selection_score(self, node: WorldModelHypothesisNode) -> float:
        """Compute exact `K-Search` composite priority score `S_t(h)` for an OPEN node."""
        if node.status != "OPEN":
            return -1.0
        stag_ratio = min(1.0, float(node.stagnation_count) / float(self.stagnation_k))
        novelty_decay = max(0.05, (1.0 - stag_ratio) ** self.decay_gamma)
        optimistic_v = min(1.25, node.belief_v + self.uncertainty_bonus * node.uncertainty)
        return float(node.stage_weight * node.prior_directness * novelty_decay * optimistic_v)

    def select_open_hypothesis(self) -> Optional[WorldModelHypothesisNode]:
        """Return highest-scoring `OPEN` hypothesis $h^* = \\arg\\max_{h \\in \\mathcal{V}_{\\mathrm{open}}} S_t(h)$."""
        open_nodes = [n for n in self.nodes.values() if n.status == "OPEN"]
        if not open_nodes:
            return None
        return max(open_nodes, key=self.compute_selection_score)

    # ------------------------------------------------------------------
    # Co-Evolution Step from Inner-Loop Parameter Instantiation Evidence
    # ------------------------------------------------------------------

    def _utility_to_belief(self, utility: float) -> float:
        """Map domain utility (e.g., HAP in [0,1] or FWL t-stat) smoothly onto [0, 1] belief scale."""
        if not math.isfinite(utility):
            return 0.0
        if self.utility_squash_scale == 1.0 and 0.0 <= utility <= 1.0:
            return float(utility)
        # Logistic squash centered at positive signal threshold
        scaled = utility / self.utility_squash_scale
        return float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, scaled)))))

    def record_instantiation_outcome(
        self,
        node_id: str,
        valid: bool,
        utility: float,
        params: Any = None,
        error_code: str = "OK",
        bottleneck_hint: str = "",
    ) -> str:
        """Update World-Model beliefs and status from one inner-loop evaluation `(valid, utility)`.

        Crucial Bilevel Decoupling Principle:
          - Hard structural errors immediately prune `node_id` (`PRUNED_INFEASIBLE`).
          - Tunable capacity/turnover errors (`ALLOC_FAILED_*`) do NOT collapse `belief_v`;
            they only increment `infeasible_count` up to `infeasible_k`.
          - Valid outcomes update `belief_v` toward the **upper envelope** of achieved utility
            so noisy sub-optimal parameter draws never mask a strong structural skeleton!
        """
        self.step_counter += 1
        node = self.nodes[node_id]
        node.tried_count += 1

        if not valid:
            if any(error_code.startswith(pref) for pref in HARD_STRUCTURAL_ERROR_PREFIXES):
                self.prune_hypothesis(
                    node_id,
                    target_status="PRUNED_INFEASIBLE",
                    reason=f"hard_structural_violation:{error_code}",
                )
                return node.status

            node.infeasible_count += 1
            # Slight epistemic uncertainty nudge without destroying structural ceiling belief!
            if node.infeasible_count >= self.infeasible_k and node.valid_count == 0:
                self.prune_hypothesis(
                    node_id,
                    target_status="PRUNED_INFEASIBLE",
                    reason=f"exceeded_infeasible_K={self.infeasible_k}:{error_code}",
                )
            elif node.infeasible_count >= self.infeasible_k and node.valid_count > 0:
                self.prune_hypothesis(
                    node_id,
                    target_status="VERIFIED",
                    reason=f"saturated_valid_node_after_infeasible_K:{error_code}",
                )
            return node.status

        # Valid execution observed!
        node.valid_count += 1
        improved = utility > (node.best_utility + 1.0e-5)
        if improved:
            node.best_utility = float(utility)
            node.best_params = params
            node.stagnation_count = 0
        else:
            node.stagnation_count += 1

        # Bilevel upper-envelope belief update (tracks best_utility, not mean of exploratory noise!)
        envelope_v = self._utility_to_belief(node.best_utility)
        obs_v = self._utility_to_belief(utility)
        target_v = 0.80 * envelope_v + 0.20 * max(obs_v, envelope_v * 0.9)
        alpha_ema = 0.45 if node.valid_count <= 3 else 0.30
        new_v = (1.0 - alpha_ema) * node.belief_v + alpha_ema * target_v
        new_unc = max(0.02, node.uncertainty / math.sqrt(1.0 + 0.35 * node.valid_count))

        self.update_belief_v(
            node_id,
            new_v=new_v,
            new_uncertainty=new_unc,
            reason=f"valid_eval(u={utility:.4f}, best={node.best_utility:.4f}, hint={bottleneck_hint})",
        )

        # Promote held child hypotheses whose prerequisite now has verified feasibility
        self.promote_held_children()

        # Transition saturated hypothesis to VERIFIED once stagnation_k non-improving steps elapse
        if node.stagnation_count >= self.stagnation_k and node.status == "OPEN":
            self.prune_hypothesis(
                node_id,
                target_status="VERIFIED",
                reason=f"stagnation_K={self.stagnation_k}_saturated(best={node.best_utility:.4f})",
            )

        return node.status

    def best_verified_hypothesis(self) -> Optional[WorldModelHypothesisNode]:
        """Return node achieving highest `best_utility` across the entire World-Model tree."""
        valid_nodes = [n for n in self.nodes.values() if n.valid_count > 0]
        if not valid_nodes:
            return None
        return max(valid_nodes, key=lambda n: n.best_utility)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize persistent `world_model.json` state compatible with NPU Platform `kernel_agent` / `PANKO`."""
        best = self.best_verified_hypothesis()
        return {
            "schema": "ksearch_world_model_v2",
            "step_counter": self.step_counter,
            "stagnation_K": self.stagnation_k,
            "infeasible_K": self.infeasible_k,
            "best_node_id": best.node_id if best is not None else None,
            "best_utility": best.best_utility if best is not None else None,
            "status_counts": {
                st: sum(1 for n in self.nodes.values() if n.status == st)
                for st in VALID_NODE_STATUSES
            },
            "nodes": {
                nid: {
                    "node_id": n.node_id,
                    "parent_id": n.parent_id,
                    "name": n.name,
                    "intent": n.intent,
                    "status": n.status,
                    "belief_v": round(n.belief_v, 6),
                    "uncertainty": round(n.uncertainty, 6),
                    "tried_count": n.tried_count,
                    "valid_count": n.valid_count,
                    "stagnation_count": n.stagnation_count,
                    "infeasible_count": n.infeasible_count,
                    "best_utility": n.best_utility if math.isfinite(n.best_utility) else None,
                    "children_ids": list(n.children_ids),
                }
                for nid, n in self.nodes.items()
            },
            "num_edits": len(self.edit_log),
        }

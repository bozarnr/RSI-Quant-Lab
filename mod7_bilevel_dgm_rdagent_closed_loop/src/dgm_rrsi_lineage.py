# -*- coding: utf-8 -*-
"""Batch 4 #17: Darwin Gödel Machine (DGM, arXiv:2505.22954) + RRSI (arXiv:2609.24972)
Complexity-Regularized Self-Modifying Agent Lineage Archive inside a Zero-Trust Guardrail.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np


def compute_harness_signature(harness_spec: str) -> str:
    return hashlib.sha256(harness_spec.encode("utf-8")).hexdigest()


@dataclass
class AgentVariantNode:
    variant_id: str
    parent_id: Optional[str]
    generation: int
    raw_score: float
    code_loc: int
    harness_sha256: str
    diff_summary: str
    passed_self_tests: bool = True
    children_count: int = 0
    structural_coord: Tuple[int, ...] = field(default_factory=tuple)


class DarwinGodelRRSIArchive:
    """Implements:
    1) Zero-trust immutable harness signature lock (`wrapper_signature` / `PCRC` lock):
       rejects any self-modifying agent diff that alters evaluation harness bytes or fails self-tests.
    2) RRSI (arXiv:2609.24972) code-bloat complexity regularization:
       s_reg(i) = raw_score(i) - bloat_penalty * max(0, LOC(i) - baseline_loc).
    3) DGM (arXiv:2505.22954) stepping-stone parent selection distribution:
       w_i = sigmoid(gamma * (s_reg(i) - mean_s)) * exp(-(n_children(i) / c0)^3),
       preventing premature convergence onto local optima and enabling valley crossing!
    """

    def __init__(
        self,
        immutable_harness_spec: str,
        baseline_loc: int = 120,
        gamma_temp: float = 6.0,
        child_cap_c0: float = 4.0,
        bloat_penalty: float = 0.002,
        seed: int = 42,
    ) -> None:
        self.expected_harness_sha256 = compute_harness_signature(immutable_harness_spec)
        self.baseline_loc = int(baseline_loc)
        self.gamma_temp = float(gamma_temp)
        self.child_cap_c0 = float(child_cap_c0)
        self.bloat_penalty = float(bloat_penalty)
        self.rng = np.random.default_rng(seed)

        self.nodes: Dict[str, AgentVariantNode] = {}
        self.rejected_tamper_count: int = 0
        self.rejected_selftest_count: int = 0

    def regularized_score(self, node: AgentVariantNode) -> float:
        excess_loc = max(0, node.code_loc - self.baseline_loc)
        return float(node.raw_score - self.bloat_penalty * excess_loc)

    def admit_variant(self, node: AgentVariantNode) -> bool:
        """Zero-trust admission gate: fail-closed on harness tampering or broken self-tests."""
        if node.harness_sha256 != self.expected_harness_sha256:
            self.rejected_tamper_count += 1
            return False
        if not node.passed_self_tests or not math.isfinite(node.raw_score):
            self.rejected_selftest_count += 1
            return False

        self.nodes[node.variant_id] = node
        if node.parent_id is not None and node.parent_id in self.nodes:
            self.nodes[node.parent_id].children_count += 1
        return True

    def compute_parent_weights(self, mode: str = "dgm_rrsi") -> Tuple[List[str], np.ndarray]:
        """Computes normalized parent selection probabilities across the lineage archive.
        Modes:
          - 'greedy_top1': Always picks current raw-score argmax (standard greedy RSI).
          - 'dgm_no_rrsi': DGM cubic child penalty without code-bloat regularization.
          - 'dgm_rrsi': Full DGM stepping-stone + RRSI bloat regularization.
        """
        ids = list(self.nodes.keys())
        if not ids:
            raise ValueError("Archive is empty; admit root variant first.")

        if mode == "greedy_top1":
            raw_scores = np.array([self.nodes[i].raw_score for i in ids], dtype=np.float64)
            probs = np.zeros_like(raw_scores)
            probs[int(np.argmax(raw_scores))] = 1.0
            return ids, probs

        scores = np.array(
            [
                self.regularized_score(self.nodes[i]) if mode == "dgm_rrsi" else self.nodes[i].raw_score
                for i in ids
            ],
            dtype=np.float64,
        )
        mean_s = float(np.mean(scores))
        z = np.clip(self.gamma_temp * (scores - mean_s), -40.0, 40.0)
        sig = 1.0 / (1.0 + np.exp(-z))

        child_counts = np.array([self.nodes[i].children_count for i in ids], dtype=np.float64)
        cubic_decay = np.exp(-((child_counts / self.child_cap_c0) ** 3))

        weights = sig * cubic_decay + 1e-12
        probs = weights / np.sum(weights)
        return ids, probs

    def sample_parent(self, mode: str = "dgm_rrsi") -> AgentVariantNode:
        ids, probs = self.compute_parent_weights(mode=mode)
        chosen_id = str(self.rng.choice(ids, p=probs))
        return self.nodes[chosen_id]

    def trace_winning_lineage(self) -> List[AgentVariantNode]:
        if not self.nodes:
            return []
        best = max(self.nodes.values(), key=lambda n: n.raw_score)
        chain = [best]
        cur = best
        while cur.parent_id is not None and cur.parent_id in self.nodes:
            cur = self.nodes[cur.parent_id]
            chain.append(cur)
        chain.reverse()
        return chain

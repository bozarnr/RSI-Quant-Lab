# -*- coding: utf-8 -*-
"""Batch 4 #20: RD-Agent(Q) (NeurIPS 2025, arXiv:2505.15155) + EVOQUANT (arXiv:2607.12455)
Non-Stationary Bandit Factor-Model / Kernel-Graph Co-Optimization & Diagnostic Verifier Cascade.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Sequence, Tuple
import numpy as np


@dataclass
class BottleneckDiagnosis:
    """EVOQUANT / Ascend Bottleneck Diagnostic Output."""
    bottleneck_kind: str  # 'FEATURE_SPACE_SATURATED' | 'AGGREGATOR_CAPACITY_BOTTLENECK' | 'INTERACTION_MISMATCH'
    recommended_arm: int
    diagnostic_ratio: float
    rationale: str


class SlidingWindowDiscountedUCB:
    """RD-Agent(Q) Non-Stationary Multi-Armed Bandit Scheduler allocating compute across:
      Arm 0: Representation / Factor / Kernel-Tile Space Evolution
      Arm 1: Model Architecture / Compiler Graph-Pass Fusion Evolution
      Arm 2: Coupled Joint Co-Adaptation Step
    Uses discount factor gamma in (0, 1) so stale early-stage gains decay as one side saturates!
    """

    def __init__(
        self,
        n_arms: int = 3,
        discount_gamma: float = 0.88,
        exploration_c: float = 0.65,
    ) -> None:
        self.n_arms = int(n_arms)
        self.discount_gamma = float(discount_gamma)
        self.exploration_c = float(exploration_c)
        self.discounted_counts = np.zeros(self.n_arms, dtype=np.float64)
        self.discounted_rewards = np.zeros(self.n_arms, dtype=np.float64)
        self.raw_pulls = np.zeros(self.n_arms, dtype=np.int64)

    def select_arm(self, diagnosis_prior: Dict[int, float] | None = None) -> int:
        # Ensure each arm is tried once initially
        for a in range(self.n_arms):
            if self.raw_pulls[a] == 0:
                return a

        total_n = float(np.sum(self.discounted_counts)) + 1e-9
        ucb_scores = np.zeros(self.n_arms, dtype=np.float64)
        for a in range(self.n_arms):
            mean_r = self.discounted_rewards[a] / max(self.discounted_counts[a], 1e-9)
            bonus = self.exploration_c * math.sqrt(max(0.0, 2.0 * math.log(total_n)) / max(self.discounted_counts[a], 1e-9))
            prior_boost = 0.0 if diagnosis_prior is None else float(diagnosis_prior.get(a, 0.0))
            ucb_scores[a] = mean_r + bonus + prior_boost
        return int(np.argmax(ucb_scores))

    def update(self, arm: int, marginal_gain: float) -> None:
        self.discounted_counts *= self.discount_gamma
        self.discounted_rewards *= self.discount_gamma
        self.discounted_counts[arm] += 1.0
        self.discounted_rewards[arm] += max(0.0, float(marginal_gain))
        self.raw_pulls[arm] += 1


class CoupledCoOptimizationEnv:
    """Mathematically grounded coupled bilinear + diminishing-returns environment isomorphic to:
    1) Quant Factor-Model Co-Optimization (RD-Agent(Q) + EVOQUANT):
       Feature subspace coverage F in R^D and Model interaction capacity M in R^D have strong
       cross-synergy term F^T W_cross M: evolving nonlinear factors while holding a purely linear
       ridge model fixed (or vice versa) hits a hard ceiling!
    2) Ascend Kernel-Graph Co-Optimization:
       Evolving intra-kernel Ascend C tiles F while holding GE `fusion_switch.cfg` / `MC2` graph M
       static hits an HBM launch-wall ceiling until both co-evolve!
    """

    def __init__(self, dim: int = 8, seed: int = 42) -> None:
        self.dim = int(dim)
        self.rng = np.random.default_rng(seed)
        raw_w = self.rng.uniform(0.3, 1.0, size=(self.dim, self.dim))
        self.w_cross = 0.5 * (raw_w + raw_w.T) / self.dim

    def evaluate_joint_utility(self, f_state: np.ndarray, m_state: np.ndarray) -> float:
        # Diminishing standalone returns + strong cross-curvature synergy
        u_f = 0.85 * float(np.mean(1.0 - np.exp(-1.5 * f_state)))
        u_m = 0.85 * float(np.mean(1.0 - np.exp(-1.5 * m_state)))
        synergy = 2.40 * float(np.tanh(f_state) @ self.w_cross @ np.tanh(m_state))
        return u_f + u_m + synergy

    def diagnose_bottleneck(self, f_state: np.ndarray, m_state: np.ndarray) -> BottleneckDiagnosis:
        """EVOQUANT Verifier-Guided Bottleneck Diagnosis."""
        eps = 0.05
        base = self.evaluate_joint_utility(f_state, m_state)
        grad_f = (self.evaluate_joint_utility(f_state + eps, m_state) - base) / eps
        grad_m = (self.evaluate_joint_utility(f_state, m_state + eps) - base) / eps

        ratio = (grad_f + 1e-6) / (grad_m + 1e-6)
        if ratio > 1.35:
            return BottleneckDiagnosis(
                bottleneck_kind="FEATURE_OR_KERNEL_UNDERDEVELOPED",
                recommended_arm=0,
                diagnostic_ratio=ratio,
                rationale="Marginal return of new orthogonal factors / kernel tiles dominates model/graph pass gain.",
            )
        if ratio < 1.0 / 1.35:
            return BottleneckDiagnosis(
                bottleneck_kind="MODEL_OR_GRAPH_PASS_BOTTLENECK",
                recommended_arm=1,
                diagnostic_ratio=ratio,
                rationale="Existing factors/kernels are bottlenecked by aggregator capacity / unfused graph boundaries.",
            )
        return BottleneckDiagnosis(
            bottleneck_kind="CO_ADAPTATION_SYNERGY_REGIME",
            recommended_arm=2,
            diagnostic_ratio=ratio,
            rationale="Balanced gradients; joint factor-model / kernel-graph co-mutation maximizes cross-curvature.",
        )


def run_cooptimization_trajectory(
    policy: str,
    budget_steps: int = 90,
    dim: int = 8,
    seed: int = 42,
) -> Dict[str, object]:
    """Runs controlled trajectory under:
      - 'factor_only': Only mutates F (freezes M at initial baseline)
      - 'model_only': Only mutates M (freezes F at initial baseline)
      - 'round_robin': Blindly alternates 0 -> 1 -> 2
      - 'rdagent_evoquant': Discounted UCB + EVOQUANT diagnostic verifier cascade
    """
    rng = np.random.default_rng(seed)
    env = CoupledCoOptimizationEnv(dim=dim, seed=seed)
    f_cur = np.full(dim, 0.15, dtype=np.float64)
    m_cur = np.full(dim, 0.15, dtype=np.float64)
    bandit = SlidingWindowDiscountedUCB(n_arms=3, discount_gamma=0.88, exploration_c=0.55)

    cur_score = env.evaluate_joint_utility(f_cur, m_cur)
    history: List[float] = [cur_score]
    arm_counts = [0, 0, 0]

    for step in range(budget_steps):
        if policy == "factor_only":
            arm = 0
        elif policy == "model_only":
            arm = 1
        elif policy == "round_robin":
            arm = step % 3
        elif policy == "rdagent_evoquant":
            diag = env.diagnose_bottleneck(f_cur, m_cur)
            prior = {diag.recommended_arm: 0.08}
            arm = bandit.select_arm(diagnosis_prior=prior)
        else:
            raise ValueError(f"Unknown policy: {policy}")

        arm_counts[arm] += 1

        # EVOQUANT multi-candidate verifier screening (screens K_cand=4 proposed diffs on cheap fidelity)
        k_cand = 4 if policy == "rdagent_evoquant" else 1
        best_cand_score = -1e9
        best_f, best_m = f_cur, m_cur

        for _ in range(k_cand):
            f_prop = f_cur.copy()
            m_prop = m_cur.copy()
            if arm == 0:
                idx = int(rng.integers(0, dim))
                f_prop[idx] = max(0.0, f_prop[idx] + float(rng.normal(0.14, 0.12)))
            elif arm == 1:
                idx = int(rng.integers(0, dim))
                m_prop[idx] = max(0.0, m_prop[idx] + float(rng.normal(0.14, 0.12)))
            else:
                idx = int(rng.integers(0, dim))
                delta = float(rng.normal(0.10, 0.09))
                f_prop[idx] = max(0.0, f_prop[idx] + delta)
                m_prop[idx] = max(0.0, m_prop[idx] + float(rng.normal(0.10, 0.09)))

            cand_score = env.evaluate_joint_utility(f_prop, m_prop)
            if cand_score > best_cand_score:
                best_cand_score = cand_score
                best_f, best_m = f_prop, m_prop

        gain = max(0.0, best_cand_score - cur_score)
        if best_cand_score > cur_score:
            f_cur, m_cur = best_f, best_m
            cur_score = best_cand_score

        if policy == "rdagent_evoquant":
            bandit.update(arm, gain)
        history.append(cur_score)

    return {
        "policy": policy,
        "initial_score": history[0],
        "final_score": history[-1],
        "net_gain": history[-1] - history[0],
        "arm_counts": arm_counts,
        "trajectory_quartiles": [
            history[0],
            history[len(history) // 4],
            history[len(history) // 2],
            history[(3 * len(history)) // 4],
            history[-1],
        ],
    }

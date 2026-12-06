"""
Exact Reproduction of AB-MCTS (arXiv:2503.04412) Coupled with QoMax-SDA (AISTATS 2022, arXiv:2203.10883)
and ShinkaEvolve Pre-Evaluation Novelty Rejection + UCB1 Mutation Bandit (arXiv:2509.19349).

Pure PyTorch + NumPy + Python stdlib implementation (zero scipy/sklearn/optuna/pandas dependencies).
"""

from __future__ import annotations

import functools
import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


@functools.lru_cache(maxsize=8192)
def _cached_embed_tuple(code_or_expr: str, dim: int) -> Tuple[float, ...]:
    vec = np.zeros(dim, dtype=np.float64)
    normalized = re.sub(r"\s+", " ", code_or_expr.strip())
    if not normalized:
        vec[0] = 1.0
        return tuple(float(v) for v in vec)

    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+\.\d+|\d+|[^\w\s]", normalized)
    features: List[Tuple[str, float]] = []
    for tok in tokens:
        weight = 2.0 if tok[0].isalpha() or tok[0] == "_" else 1.0
        features.append((f"tok:{tok}", weight))
    for idx in range(len(tokens) - 1):
        features.append((f"bg:{tokens[idx]}|{tokens[idx + 1]}", 1.5))
    for idx in range(len(tokens) - 2):
        features.append((f"tg:{tokens[idx]}|{tokens[idx + 1]}|{tokens[idx + 2]}", 1.25))

    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, byteorder="little", signed=False)
        bucket = val % dim
        sign = 1.0 if ((val >> 32) & 1) == 0 else -1.0
        vec[bucket] += sign * weight

    norm = float(np.linalg.norm(vec))
    if norm < 1e-12:
        vec[0] = 1.0
        return tuple(float(v) for v in vec)
    vec = vec / norm
    return tuple(float(v) for v in vec)


def embed_code_signature(code_or_expr: str, dim: int = 64) -> np.ndarray:
    """
    Deterministic structural + token n-gram feature hashing into an L2-normalized vector e(x) in R^d.
    Captures identifier tokens, structural AST delimiters, numeric tile/window constants, and 3-grams
    without external API calls so ShinkaEvolve novelty filtering operates deterministically offline.
    """
    if dim <= 0:
        raise ValueError("Embedding dimension must be strictly positive.")
    return np.asarray(_cached_embed_tuple(code_or_expr, int(dim)), dtype=np.float64)


@dataclass
class CandidateArtifact:
    """Represents a candidate kernel schedule or quantitative alpha AST node in the search tree."""

    artifact_id: str
    code_or_expr: str
    embedding: np.ndarray
    mutation_op: str = "init"
    family_id: int = -1
    depth: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluationOutcome:
    """Structured hardware verifier / walk-forward backtest evaluation result."""

    reward: float
    compiled_and_valid: bool
    diagnostic_tags: List[str] = field(default_factory=list)
    api_cost: float = 1.0
    metrics: Dict[str, float] = field(default_factory=dict)


class NoveltyRejectionFilter:
    """
    ShinkaEvolve (arXiv:2509.19349) Pre-Evaluation Embedding Novelty Rejection-Sampling Gate.

    Computes exact cosine distance to archive A_t:
        d_cos(z', A_t) = 1 - max_{z in A_t} <e(z'), e(z)> / (||e(z')|| * ||e(z)||)
    and rejects z' BEFORE expensive hardware compilation / panel backtesting if d_cos < delta_nov.
    """

    def __init__(self, delta_nov: float = 0.12, dim: int = 64):
        if not (0.0 <= delta_nov <= 2.0):
            raise ValueError("delta_nov must lie in [0.0, 2.0].")
        self.delta_nov = float(delta_nov)
        self.dim = int(dim)
        self._archive_embeddings: List[np.ndarray] = []
        self.total_checked: int = 0
        self.total_rejected: int = 0

    @staticmethod
    def _normalize(vec: np.ndarray) -> np.ndarray:
        arr = np.asarray(vec, dtype=np.float64).reshape(-1)
        norm = float(np.linalg.norm(arr))
        if norm < 1e-12:
            out = np.zeros_like(arr)
            out[0] = 1.0
            return out
        return arr / norm

    def min_cosine_distance(self, embedding: np.ndarray) -> float:
        """Returns 1 - max_{z in A_t} cos_sim(embedding, z), or 1.0 if archive is empty."""
        if not self._archive_embeddings:
            return 1.0
        unit_emb = self._normalize(embedding)
        mat = np.vstack(self._archive_embeddings)  # [|A_t|, dim]
        sims = mat @ unit_emb
        max_sim = float(np.clip(np.max(sims), -1.0, 1.0))
        return 1.0 - max_sim

    def check_and_register(self, embedding: np.ndarray, register_on_accept: bool = True) -> Tuple[bool, float]:
        """
        Evaluates pre-backtest novelty gate.
        Returns (accepted: bool, min_cosine_distance: float).
        """
        self.total_checked += 1
        unit_emb = self._normalize(embedding)
        dist = self.min_cosine_distance(unit_emb)
        if dist < self.delta_nov:
            self.total_rejected += 1
            return False, dist
        if register_on_accept:
            self._archive_embeddings.append(unit_emb)
        return True, dist

    def register(self, embedding: np.ndarray) -> None:
        self._archive_embeddings.append(self._normalize(embedding))

    @property
    def archive_size(self) -> int:
        return len(self._archive_embeddings)

    def mean_pairwise_cosine_distance(self) -> float:
        n = len(self._archive_embeddings)
        if n < 2:
            return 0.0
        mat = np.vstack(self._archive_embeddings)
        sim_mat = mat @ mat.T
        tri_u = np.triu_indices(n, k=1)
        return float(np.mean(1.0 - np.clip(sim_mat[tri_u], -1.0, 1.0)))


class UCB1MutationBandit:
    """
    ShinkaEvolve (arXiv:2509.19349) UCB1 Multi-Armed Bandit over LLM Mutation Operators.

    Selects mutation operator m_t maximizing:
        m_t = argmax_{m in {1..M}} [ mu_hat_m(t) + c_ucb * sqrt(ln(t + 1) / (N_m(t) + 1)) ]
    where mu_hat_m(t) tracks cost-normalized positive fitness improvement max(0, R_child - R_parent) / cost_m.
    """

    def __init__(
        self,
        operators: Sequence[str],
        c_ucb: float = 0.75,
        operator_costs: Optional[Dict[str, float]] = None,
        ema_decay: Optional[float] = None,
    ):
        if len(operators) == 0:
            raise ValueError("operators list must be non-empty.")
        self.operators: List[str] = list(operators)
        self.c_ucb = float(c_ucb)
        self.ema_decay = ema_decay
        self.costs: Dict[str, float] = {
            op: float(operator_costs.get(op, 1.0)) if operator_costs else 1.0
            for op in self.operators
        }
        self.counts: Dict[str, int] = {op: 0 for op in self.operators}
        self.mean_gains: Dict[str, float] = {op: 0.0 for op in self.operators}
        self.total_steps: int = 0

    def select_operator(self, rng: Optional[np.random.Generator] = None) -> str:
        # Initial round-robin exploration of unvisited operators
        unvisited = [op for op in self.operators if self.counts[op] == 0]
        if unvisited:
            if rng is not None and len(unvisited) > 1:
                return str(unvisited[int(rng.integers(0, len(unvisited)))])
            return unvisited[0]

        t = max(1, self.total_steps)
        best_op = self.operators[0]
        best_score = -float("inf")
        for op in self.operators:
            n_m = self.counts[op]
            bonus = self.c_ucb * math.sqrt(math.log(t + 1.0) / (n_m + 1.0))
            score = self.mean_gains[op] + bonus
            if score > best_score:
                best_score = score
                best_op = op
        return best_op

    def update(self, operator: str, parent_reward: float, child_reward: float, cost_override: Optional[float] = None) -> float:
        if operator not in self.counts:
            raise KeyError(f"Unknown mutation operator: {operator}")
        cost = float(cost_override) if cost_override is not None else self.costs[operator]
        cost = max(1e-6, cost)
        pos_gain = max(0.0, float(child_reward) - float(parent_reward)) / cost

        self.counts[operator] += 1
        self.total_steps += 1
        n = self.counts[operator]
        if self.ema_decay is not None and n > 1:
            alpha = float(self.ema_decay)
            self.mean_gains[operator] = (1.0 - alpha) * self.mean_gains[operator] + alpha * pos_gain
        else:
            self.mean_gains[operator] += (pos_gain - self.mean_gains[operator]) / float(n)
        return pos_gain

    def ucb_scores(self) -> Dict[str, float]:
        t = max(1, self.total_steps)
        return {
            op: self.mean_gains[op] + self.c_ucb * math.sqrt(math.log(t + 1.0) / (self.counts[op] + 1.0))
            for op in self.operators
        }


class QoMaxEstimator:
    """
    Quantile-of-Maxima (QoMax) Extreme-Value Estimator (Baudry, Russac & Kaufmann, AISTATS 2022, arXiv:2203.10883).

    Given n i.i.d. (or subtree) observations Y_1, ..., Y_n, partitions the history into m_n blocks of size b_n,
    computes block maxima M_r = max_{j in block r} Y_j, and evaluates the empirical q-quantile Q_hat_q({M_r}).

    Key Extreme-Value Identity:
        P(max_{1 <= j <= b} Y_j <= x) = F(x)^b <= q  <==>  1 - F(x) >= 1 - q^(1/b) ~ (-ln q) / b.
    Hence for q = 0.80 (-ln q = 0.2231) and b >= 4, an arm with 7% breakthrough mass at 2.60 satisfies
    1 - 0.93^4 = 0.252 > 1 - 0.80 = 0.20, lifting its population QoMax directly to 2.60 even though its mean is 0.182!
    """

    def __init__(
        self,
        quantile_q: float = 0.80,
        gamma_block: float = 0.55,
        min_block_size: int = 2,
    ):
        if not (0.0 < quantile_q < 1.0):
            raise ValueError("quantile_q must lie strictly in (0, 1).")
        if not (0.1 <= gamma_block <= 0.9):
            raise ValueError("gamma_block must lie in [0.1, 0.9].")
        self.quantile_q = float(quantile_q)
        self.gamma_block = float(gamma_block)
        self.min_block_size = max(1, int(min_block_size))

    def adaptive_block_geometry(self, n_obs: int) -> Tuple[int, int]:
        """Returns (num_blocks m, block_size b) for sample size n_obs."""
        if n_obs <= 0:
            return 0, 0
        if n_obs < 2 * self.min_block_size:
            return 1, n_obs
        raw_b = max(self.min_block_size, int(math.floor(n_obs ** self.gamma_block)))
        # Ensure at least 2 blocks for valid quantile dispersion
        b = min(raw_b, max(1, n_obs // 2))
        m = n_obs // b
        return m, b

    @staticmethod
    def compute_block_maxima(rewards: Sequence[float], num_blocks: int, block_size: int) -> np.ndarray:
        """
        Computes exact block maxima over the last (num_blocks * block_size) observations
        (Baudry et al. 2022 'last-block' alignment for subsampling duels).
        """
        arr = np.asarray(rewards, dtype=np.float64)
        n = arr.size
        if n == 0 or num_blocks <= 0 or block_size <= 0:
            return np.zeros(0, dtype=np.float64)
        usable = num_blocks * block_size
        if usable > n:
            usable = n
            block_size = max(1, n // num_blocks)
            usable = num_blocks * block_size
        tail_slice = arr[n - usable :]
        blocks = tail_slice.reshape(num_blocks, block_size)
        return np.max(blocks, axis=1)

    @staticmethod
    def empirical_order_quantile(values: np.ndarray, q: float) -> float:
        """Exact order-statistic quantile V_{(ceil(q * m))} without scipy."""
        if values.size == 0:
            return 0.0
        sorted_v = np.sort(values)
        idx = int(math.ceil(q * sorted_v.size)) - 1
        idx = max(0, min(sorted_v.size - 1, idx))
        return float(sorted_v[idx])

    def estimate(self, rewards: Sequence[float], q_override: Optional[float] = None) -> Tuple[float, int, int]:
        """
        Returns (qomax_value, num_blocks m, block_size b).
        """
        n = len(rewards)
        if n == 0:
            return 0.0, 0, 0
        q = float(q_override) if q_override is not None else self.quantile_q
        m, b = self.adaptive_block_geometry(n)
        maxima = self.compute_block_maxima(rewards, m, b)
        return self.empirical_order_quantile(maxima, q), m, b

    def subsampled_duel_win(
        self,
        challenger_rewards: Sequence[float],
        leader_rewards: Sequence[float],
        round_idx: int,
        c_forced: float = 1.15,
    ) -> bool:
        """
        Exact Baudry et al. (AISTATS 2022) QoMax-SDA Subsampling Duel between Challenger k and Leader L:
          1. Forced sublinear block-exploration check: if m_k < m_min(r) = max(2, floor(c_forced * ln(r + 1))),
             challenger wins exploration eligibility so heavy-tailed arms are not starved before 1/p pulls.
          2. Matched-geometry Last-Block Duel: compute Challenger's QoMax_q over (m_k, b_k) and compare against
             Leader's QoMax_q over Leader's LAST m_k blocks of identical block size b_k!
        """
        n_c = len(challenger_rewards)
        n_l = len(leader_rewards)
        if n_c == 0:
            return True
        m_c, b_c = self.adaptive_block_geometry(n_c)
        m_min = max(2, int(math.floor(c_forced * math.log(max(2, round_idx) + 1.0))))
        if m_c < m_min:
            return True
        if n_l < m_c * b_c:
            q_c, _, _ = self.estimate(challenger_rewards)
            q_l, _, _ = self.estimate(leader_rewards)
            return q_c >= q_l

        challenger_maxima = self.compute_block_maxima(challenger_rewards, m_c, b_c)
        leader_sub_maxima = self.compute_block_maxima(leader_rewards, m_c, b_c)
        q_c = self.empirical_order_quantile(challenger_maxima, self.quantile_q)
        q_l = self.empirical_order_quantile(leader_sub_maxima, self.quantile_q)
        return q_c >= q_l

    @staticmethod
    def theoretical_block_exceedance_prob(tail_prob_p: float, block_size_b: int) -> float:
        """Exact P(max_{1<=j<=b} Y_j >= x^*) = 1 - (1 - p)^b."""
        p = min(1.0, max(0.0, float(tail_prob_p)))
        return 1.0 - ((1.0 - p) ** max(1, int(block_size_b)))


class QoMaxSDABandit:
    """
    Standalone Anytime Extreme K-Armed Bandit Algorithm QoMax-SDA (Baudry et al., AISTATS 2022, Algorithm 2).
    """

    def __init__(
        self,
        num_arms: int,
        quantile_q: float = 0.80,
        gamma_block: float = 0.55,
        min_block_size: int = 3,
        c_forced: float = 1.20,
    ):
        if num_arms <= 0:
            raise ValueError("num_arms must be >= 1.")
        self.num_arms = int(num_arms)
        self.estimator = QoMaxEstimator(
            quantile_q=quantile_q,
            gamma_block=gamma_block,
            min_block_size=min_block_size,
        )
        self.c_forced = float(c_forced)
        self.arm_rewards: List[List[float]] = [[] for _ in range(self.num_arms)]
        self.round_idx: int = 0
        self._pending_queue: List[int] = list(range(self.num_arms))

    def select_leader(self) -> int:
        max_n = max(len(r) for r in self.arm_rewards)
        threshold_n = max(1, int(math.floor(0.5 * max_n)))
        eligible = [k for k, r in enumerate(self.arm_rewards) if len(r) >= threshold_n]
        best_arm = eligible[0]
        best_tuple = (-float("inf"), -float("inf"))
        for k in eligible:
            q_val, _, _ = self.estimator.estimate(self.arm_rewards[k])
            emp_max = max(self.arm_rewards[k]) if self.arm_rewards[k] else -float("inf")
            cand = (q_val, emp_max)
            if cand > best_tuple:
                best_tuple = cand
                best_arm = k
        return best_arm

    def select_arm(self) -> int:
        if not self._pending_queue:
            self.round_idx += 1
            leader = self.select_leader()
            winners: List[int] = []
            for k in range(self.num_arms):
                if k == leader:
                    continue
                if self.estimator.subsampled_duel_win(
                    challenger_rewards=self.arm_rewards[k],
                    leader_rewards=self.arm_rewards[leader],
                    round_idx=self.round_idx,
                    c_forced=self.c_forced,
                ):
                    winners.append(k)
            if not winners:
                winners.append(leader)
            elif len(self.arm_rewards[leader]) <= min(len(self.arm_rewards[w]) for w in winners):
                winners.append(leader)
            self._pending_queue.extend(winners)
        return self._pending_queue.pop(0)

    def update(self, arm: int, reward: float) -> None:
        self.arm_rewards[int(arm)].append(float(reward))

    def best_found_reward(self) -> float:
        all_max = [max(r) for r in self.arm_rewards if r]
        return float(max(all_max)) if all_max else 0.0


@dataclass
class MCTSNode:
    """Tree node supporting Mean-UCT, PW-MCTS, and AB-MCTS (with explicit virtual GEN widening action)."""

    node_id: int
    artifact: CandidateArtifact
    parent: Optional["MCTSNode"] = None
    children: List["MCTSNode"] = field(default_factory=list)
    own_reward: float = 0.0
    own_valid: bool = True
    visit_count: int = 0
    reward_sum: float = 0.0
    max_subtree_reward: float = 0.0
    subtree_rewards: List[float] = field(default_factory=list)
    subtree_valid_flags: List[bool] = field(default_factory=list)
    gen_failures_in_a_row: int = 0

    @property
    def mean_reward(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.reward_sum / float(self.visit_count)

    def record_outcome(self, reward: float, valid: bool) -> None:
        r = float(reward)
        self.visit_count += 1
        self.reward_sum += r
        if self.visit_count == 1 or r > self.max_subtree_reward:
            self.max_subtree_reward = r
        self.subtree_rewards.append(r)
        self.subtree_valid_flags.append(bool(valid))


class HierarchicalMixedEffectsPosterior:
    """
    Bayesian Mixed-Effects + Normal-Inverse-Gamma (NIG) Conjugate Posterior for Sakana AB-MCTS (arXiv:2503.04412),
    coupled with QoMax-SDA Extreme-Value Tail Tracking.

    Generative Score Model at parent node v with children j in {1..K}:
        z_{j, k} = mu_v + alpha_j + eps_{j, k},
        alpha_j ~ N(0, sigma_branch^2),   eps_{j, k} ~ N(0, sigma_refine^2),
        sigma_branch^2 ~ Inv-Gamma(alpha_0, beta_0),   mu_v | sigma_branch^2 ~ N(mu_0, sigma_branch^2 / kappa_0).

    - Selecting action 'GEN' (index -1) samples a fresh child branch alpha_new ~ N(0, sigma_branch^2) ("Go Wider").
    - Selecting child j >= 0 descends into child c_j to refine its subtree deeper ("Go Deeper").
    - When use_qomax_sda=True, child j's target statistic z_j is its QoMax block-maxima upper quantile Q_hat_q(c_j)
      filtered through QoMax-SDA subsampling duels rather than raw sample mean y_bar_j!
    """

    def __init__(
        self,
        mu_0: float = 0.85,
        kappa_0: float = 1.0,
        alpha_0: float = 2.5,
        beta_0: float = 0.35,
        sigma_refine: float = 0.25,
        use_qomax_sda: bool = True,
        qomax_estimator: Optional[QoMaxEstimator] = None,
        c_sda_forced: float = 1.20,
    ):
        self.mu_0 = float(mu_0)
        self.kappa_0 = float(kappa_0)
        self.alpha_0 = float(alpha_0)
        self.beta_0 = float(beta_0)
        self.sigma_refine = float(sigma_refine)
        self.use_qomax_sda = bool(use_qomax_sda)
        self.qomax = qomax_estimator or QoMaxEstimator(quantile_q=0.80, gamma_block=0.55, min_block_size=3)
        self.c_sda_forced = float(c_sda_forced)

    def _child_target_and_effective_n(
        self,
        parent: MCTSNode,
        child: MCTSNode,
        leader_child: Optional[MCTSNode],
    ) -> Tuple[float, float, bool]:
        """
        Computes (target_score z_j, effective_precision_count n_eff, sda_eligible) for child c_j.
        """
        n_raw = len(child.subtree_rewards)
        if n_raw == 0:
            return self.mu_0, 0.0, True

        if not self.use_qomax_sda:
            return child.mean_reward, float(n_raw), True

        qomax_val, m_blocks, b_size = self.qomax.estimate(child.subtree_rewards)
        # Also blend upper-tail order statistic when a breakthrough hit occurred at small n_raw < 2*b_size
        # before m_blocks is large enough for pure block-quantile stability, bounded by empirical max:
        emp_max = child.max_subtree_reward
        if emp_max > qomax_val and n_raw >= 1:
            # Probability that a genuine hit of emp_max is reproducible in future blocks of size b_target:
            n_hits = sum(1 for r in child.subtree_rewards if r >= 0.90 * emp_max and r > 0.0)
            p_hat = n_hits / float(n_raw)
            b_proj = max(b_size, 6)
            p_block_hit = QoMaxEstimator.theoretical_block_exceedance_prob(p_hat, b_proj)
            # Smooth extreme-value projection matching P(max_{1..b} Y >= x*) >= 1 - q
            blend = min(1.0, p_block_hit / max(1e-6, 1.0 - self.qomax.quantile_q))
            z_j = (1.0 - blend) * qomax_val + blend * emp_max
        else:
            z_j = qomax_val

        sda_win = True
        if leader_child is not None and child.node_id != leader_child.node_id:
            sda_win = self.qomax.subsampled_duel_win(
                challenger_rewards=child.subtree_rewards,
                leader_rewards=leader_child.subtree_rewards,
                round_idx=max(1, parent.visit_count),
                c_forced=self.c_sda_forced,
            )

        # Effective sample size in block-maxima space:
        # Unsettled sparse-compile arms (where all pulls so far failed compilation and m_blocks < m_min)
        # have not yet resolved their 1/p extreme tail, so keep low effective precision n_eff to preserve tail variance!
        m_min = max(2, int(math.floor(self.c_sda_forced * math.log(max(2, parent.visit_count) + 1.0))))
        any_valid = any(child.subtree_valid_flags)
        if not any_valid and m_blocks < m_min:
            # Unresolved compile-gated branch: preserve prior mean/variance until tail horizon m_min is tested
            decay = float(m_blocks) / float(m_min)
            prior_anchor = max(self.mu_0, parent.own_reward if parent.own_valid else self.mu_0)
            z_unresolved = (1.0 - 0.5 * decay) * prior_anchor
            n_eff = max(0.25, 0.5 * float(m_blocks))
            return z_unresolved, n_eff, sda_win

        # Settled low-variance safe arm vs high-variance tail arm:
        if n_raw >= 4:
            emp_std = float(np.std(child.subtree_rewards))
            if emp_std < 0.08 and any_valid:
                # Tightly concentrated arm: high precision on its QoMax ceiling
                n_eff = float(n_raw) * 2.0
            else:
                n_eff = float(max(1, m_blocks))
        else:
            n_eff = float(max(1, m_blocks))
        return z_j, n_eff, sda_win

    def select_action(
        self,
        node: MCTSNode,
        torch_gen: torch.Generator,
        can_widen: bool = True,
    ) -> int:
        """
        Performs exact Hierarchical Mixed-Effects Thompson Sampling at `node`.
        Returns:
          -1 if virtual 'GEN' node is chosen (Go Wider: generate a brand-new child under `node`),
          0 <= idx < len(node.children) if existing child `node.children[idx]` is chosen (Go Deeper).
        """
        k_children = len(node.children)
        if k_children == 0:
            return -1

        # Identify QoMax-SDA leader among children if using QoMax-SDA
        leader_child: Optional[MCTSNode] = None
        if self.use_qomax_sda:
            max_n = max(len(c.subtree_rewards) for c in node.children)
            thresh = max(1, max_n // 2)
            eligible_leaders = [c for c in node.children if len(c.subtree_rewards) >= thresh]
            leader_child = max(
                eligible_leaders,
                key=lambda c: (self.qomax.estimate(c.subtree_rewards)[0], c.max_subtree_reward),
            )

        anchor_mu0 = max(self.mu_0, node.own_reward) if (node.own_valid and node.own_reward > 0.0) else self.mu_0
        stats: List[Tuple[float, float, bool]] = [
            self._child_target_and_effective_n(node, child, leader_child)
            for child in node.children
        ]

        # Empirical Bayes / Conjugate Inverse-Gamma update for inter-branch variance sigma_branch^2
        z_vals = np.array([s[0] for s in stats], dtype=np.float64)
        n_effs = np.array([s[1] for s in stats], dtype=np.float64)
        sigma_ref_sq = self.sigma_refine ** 2

        prior_var_est = self.beta_0 / max(0.5, self.alpha_0 - 1.0)
        weights = (n_effs * prior_var_est) / (n_effs * prior_var_est + sigma_ref_sq + 1e-12)
        sum_w = float(np.sum(weights))
        denom_mu = self.kappa_0 + sum_w
        mu_hat_v = (self.kappa_0 * anchor_mu0 + float(np.sum(weights * z_vals))) / denom_mu

        alpha_post = self.alpha_0 + 0.5 * float(k_children)
        ss_within = float(np.sum(weights * ((z_vals - mu_hat_v) ** 2)))
        z_bar_w = float(np.sum(weights * z_vals)) / max(1e-8, sum_w) if sum_w > 1e-8 else anchor_mu0
        ss_prior = (self.kappa_0 * sum_w / denom_mu) * ((z_bar_w - anchor_mu0) ** 2)
        beta_post = max(1e-4, self.beta_0 + 0.5 * (ss_within + ss_prior))

        # Sample sigma_branch^2 ~ Inv-Gamma(alpha_post, beta_post) via 1 / Gamma(alpha_post, rate=beta_post)
        # Note: torch.distributions.Gamma uses concentration=alpha, rate=beta; pass generator via _standard_gamma
        gamma_sample = torch._standard_gamma(torch.tensor([alpha_post], dtype=torch.float64), generator=torch_gen).item()
        sigma_branch_sq = float(beta_post / max(1e-8, gamma_sample))
        sigma_branch_sq = min(4.0, max(0.02, sigma_branch_sq))

        # Recompute exact mixed-effects shrinkage weights under sampled sigma_branch_sq
        w_sampled = (n_effs * sigma_branch_sq) / (n_effs * sigma_branch_sq + sigma_ref_sq + 1e-12)
        sum_ws = float(np.sum(w_sampled))
        mu_post_mean = (self.kappa_0 * anchor_mu0 + float(np.sum(w_sampled * z_vals))) / (self.kappa_0 + sum_ws)
        mu_post_var = sigma_branch_sq / (self.kappa_0 + sum_ws)

        std_normals = torch.randn(k_children + 2, dtype=torch.float64, generator=torch_gen).numpy()
        mu_tilde = mu_post_mean + math.sqrt(mu_post_var) * float(std_normals[0])

        best_idx = -1
        best_sample = -float("inf")

        if can_widen:
            # Predictive sample for virtual GEN node (brand-new sibling branch):
            gen_var = sigma_branch_sq + sigma_ref_sq
            r_tilde_gen = mu_tilde + math.sqrt(gen_var) * float(std_normals[1])
            best_sample = r_tilde_gen
            best_idx = -1

        for j in range(k_children):
            z_j, n_eff_j, sda_ok = stats[j]
            if self.use_qomax_sda and not sda_ok and leader_child is not None and j != node.children.index(leader_child):
                # Dominated in QoMax-SDA subsampling duel and past exploration floor
                continue
            alpha_hat_j = float(w_sampled[j]) * (z_j - mu_post_mean)
            v_j = (sigma_branch_sq * sigma_ref_sq) / (n_eff_j * sigma_branch_sq + sigma_ref_sq + 1e-12)
            pred_var_j = v_j + sigma_ref_sq / max(1.0, n_eff_j)
            r_tilde_j = mu_post_mean + alpha_hat_j + math.sqrt(pred_var_j) * float(std_normals[j + 2])
            if r_tilde_j > best_sample:
                best_sample = r_tilde_j
                best_idx = j

        return best_idx


class BaseTreeSearchPlanner:
    """Common tree management interface for controlled head-to-head MCTS ablations."""

    def __init__(
        self,
        generator_fn: Callable[[MCTSNode, str, np.random.Generator], CandidateArtifact],
        evaluator_fn: Callable[[CandidateArtifact, np.random.Generator], EvaluationOutcome],
        root_artifact: CandidateArtifact,
        seed: int = 42,
    ):
        self.generator_fn = generator_fn
        self.evaluator_fn = evaluator_fn
        self.rng = np.random.default_rng(seed)
        self.torch_gen = torch.Generator(device="cpu")
        self.torch_gen.manual_seed(int(seed))

        self.root = MCTSNode(node_id=0, artifact=root_artifact, parent=None, own_reward=0.0, own_valid=True)
        self._next_node_id: int = 1
        self.eval_history: List[Tuple[int, CandidateArtifact, EvaluationOutcome]] = []
        self.best_reward: float = 0.0
        self.best_artifact: CandidateArtifact = root_artifact
        self.first_breakthrough_step: Optional[int] = None

    @property
    def evaluations_used(self) -> int:
        return len(self.eval_history)

    def _spawn_and_evaluate(
        self,
        parent: MCTSNode,
        mutation_op: str,
        breakthrough_threshold: float = 2.50,
    ) -> Tuple[MCTSNode, EvaluationOutcome]:
        cand = self.generator_fn(parent, mutation_op, self.rng)
        outcome = self.evaluator_fn(cand, self.rng)
        child = MCTSNode(
            node_id=self._next_node_id,
            artifact=cand,
            parent=parent,
            own_reward=outcome.reward,
            own_valid=outcome.compiled_and_valid,
        )
        self._next_node_id += 1
        parent.children.append(child)

        step_idx = len(self.eval_history) + 1
        self.eval_history.append((step_idx, cand, outcome))
        if outcome.reward > self.best_reward:
            self.best_reward = outcome.reward
            self.best_artifact = cand
        if self.first_breakthrough_step is None and outcome.reward >= breakthrough_threshold:
            self.first_breakthrough_step = step_idx

        # Backpropagate outcome up to root
        curr: Optional[MCTSNode] = child
        while curr is not None:
            curr.record_outcome(outcome.reward, outcome.compiled_and_valid)
            curr = curr.parent
        return child, outcome

    def run(self, budget: int, breakthrough_threshold: float = 2.50) -> Dict[str, Any]:
        raise NotImplementedError


class MeanUCTPlanner(BaseTreeSearchPlanner):
    """
    Baseline 1: Standard Mean-Seeking UCT (Kocsis & Szepesvari 2006).
    Expands up to fixed `branch_width` children per visited node and selects children via cumulative mean UCB1:
        UCT(c) = Q_bar(c) + c_uct * sqrt(ln(N(parent)) / N(c)).
    """

    def __init__(
        self,
        generator_fn: Callable[[MCTSNode, str, np.random.Generator], CandidateArtifact],
        evaluator_fn: Callable[[CandidateArtifact, np.random.Generator], EvaluationOutcome],
        root_artifact: CandidateArtifact,
        branch_width: int = 8,
        c_uct: float = 1.0,
        max_depth: int = 3,
        operators: Sequence[str] = ("macro_rewrite", "tile_tune", "crossover", "epilogue_fuse"),
        seed: int = 42,
    ):
        super().__init__(generator_fn, evaluator_fn, root_artifact, seed=seed)
        self.branch_width = int(branch_width)
        self.c_uct = float(c_uct)
        self.max_depth = int(max_depth)
        self.operators = list(operators)

    def _uct_select_child(self, node: MCTSNode) -> MCTSNode:
        log_parent = math.log(max(1, node.visit_count))
        best_child = node.children[0]
        best_val = -float("inf")
        for c in node.children:
            if c.visit_count == 0:
                return c
            val = c.mean_reward + self.c_uct * math.sqrt(log_parent / float(c.visit_count))
            if val > best_val:
                best_val = val
                best_child = c
        return best_child

    def step(self, breakthrough_threshold: float = 2.50) -> EvaluationOutcome:
        curr = self.root
        while curr.artifact.depth < self.max_depth:
            if len(curr.children) < self.branch_width:
                op = str(self.operators[int(self.rng.integers(0, len(self.operators)))])
                _, outcome = self._spawn_and_evaluate(curr, op, breakthrough_threshold=breakthrough_threshold)
                return outcome
            curr = self._uct_select_child(curr)
            # Do not expand children beneath a broken non-compiling node; refine from parent instead
            if not curr.own_valid and curr.artifact.depth >= 2:
                curr = curr.parent or self.root
                break

        op = str(self.operators[int(self.rng.integers(0, len(self.operators)))])
        target_parent = curr if curr.artifact.depth < self.max_depth else (curr.parent or self.root)
        _, outcome = self._spawn_and_evaluate(target_parent, op, breakthrough_threshold=breakthrough_threshold)
        return outcome

    def run(self, budget: int, breakthrough_threshold: float = 2.50) -> Dict[str, Any]:
        for _ in range(int(budget)):
            self.step(breakthrough_threshold=breakthrough_threshold)
        return self.summary(breakthrough_threshold=breakthrough_threshold)

    def summary(self, breakthrough_threshold: float = 2.50) -> Dict[str, Any]:
        return {
            "planner": "Mean-UCT",
            "evaluations": self.evaluations_used,
            "best_reward": self.best_reward,
            "breakthrough_found": self.best_reward >= breakthrough_threshold,
            "first_breakthrough_step": self.first_breakthrough_step,
            "root_children": len(self.root.children),
        }


class ProgressiveWideningUCTPlanner(BaseTreeSearchPlanner):
    """
    Baseline 2: Progressive-Widening UCT (PW-MCTS), matching NPU `triton-auto-evolve` (`config.schema.json`):
        k(s) = floor(c_pw * N(s)^alpha_pw)  with c_pw = 2.0, alpha_pw = 0.5, c_uct = sqrt(2) (normalized),
        and `failure_threshold = 3` consecutive compile failures.
    """

    def __init__(
        self,
        generator_fn: Callable[[MCTSNode, str, np.random.Generator], CandidateArtifact],
        evaluator_fn: Callable[[CandidateArtifact, np.random.Generator], EvaluationOutcome],
        root_artifact: CandidateArtifact,
        c_pw: float = 2.0,
        alpha_pw: float = 0.5,
        c_uct: float = 1.0,
        max_depth: int = 3,
        operators: Sequence[str] = ("macro_rewrite", "tile_tune", "crossover", "epilogue_fuse"),
        seed: int = 42,
    ):
        super().__init__(generator_fn, evaluator_fn, root_artifact, seed=seed)
        self.c_pw = float(c_pw)
        self.alpha_pw = float(alpha_pw)
        self.c_uct = float(c_uct)
        self.max_depth = int(max_depth)
        self.operators = list(operators)

    def _eligible_to_widen(self, node: MCTSNode) -> bool:
        if len(node.children) == 0:
            return True
        max_children = int(math.floor(self.c_pw * ((node.visit_count + 1) ** self.alpha_pw)))
        return max_children > len(node.children)

    def _uct_select_child(self, node: MCTSNode) -> MCTSNode:
        log_parent = math.log(max(1, node.visit_count))
        best_child = node.children[0]
        best_val = -float("inf")
        for c in node.children:
            if c.visit_count == 0:
                return c
            val = c.mean_reward + self.c_uct * math.sqrt(log_parent / float(c.visit_count))
            if val > best_val:
                best_val = val
                best_child = c
        return best_child

    def step(self, breakthrough_threshold: float = 2.50) -> EvaluationOutcome:
        curr = self.root
        while curr.artifact.depth < self.max_depth:
            if self._eligible_to_widen(curr):
                op = str(self.operators[int(self.rng.integers(0, len(self.operators)))])
                _, outcome = self._spawn_and_evaluate(curr, op, breakthrough_threshold=breakthrough_threshold)
                return outcome
            curr = self._uct_select_child(curr)
            if not curr.own_valid and curr.artifact.depth >= 2:
                curr = curr.parent or self.root
                break

        op = str(self.operators[int(self.rng.integers(0, len(self.operators)))])
        target_parent = curr if curr.artifact.depth < self.max_depth else (curr.parent or self.root)
        _, outcome = self._spawn_and_evaluate(target_parent, op, breakthrough_threshold=breakthrough_threshold)
        return outcome

    def run(self, budget: int, breakthrough_threshold: float = 2.50) -> Dict[str, Any]:
        for _ in range(int(budget)):
            self.step(breakthrough_threshold=breakthrough_threshold)
        return {
            "planner": "PW-MCTS",
            "evaluations": self.evaluations_used,
            "best_reward": self.best_reward,
            "breakthrough_found": self.best_reward >= breakthrough_threshold,
            "first_breakthrough_step": self.first_breakthrough_step,
            "root_children": len(self.root.children),
        }


class ABMCTSQoMaxPlanner(BaseTreeSearchPlanner):
    """
    Frontier Algorithm: Sakana AB-MCTS (arXiv:2503.04412) Coupled with QoMax-SDA (AISTATS 2022, arXiv:2203.10883)
    + ShinkaEvolve Pre-Evaluation Novelty Rejection Filter & UCB1 Operator Bandit (arXiv:2509.19349).

    At every internal node v:
      - Virtual `GEN` node competes directly against existing child refinements {c_1, ..., c_k} via
        Hierarchical Mixed-Effects + NIG Thompson Sampling.
      - Child quality tracks upper-tail potential via QoMax block-maxima empirical quantile + Subsampling Duel (SDA),
        automatically going WIDER when existing branches stagnate and going DEEPER when a child exhibits
        heavy-tailed breakthrough potential!
    """

    def __init__(
        self,
        generator_fn: Callable[[MCTSNode, str, np.random.Generator], CandidateArtifact],
        evaluator_fn: Callable[[CandidateArtifact, np.random.Generator], EvaluationOutcome],
        root_artifact: CandidateArtifact,
        use_qomax_sda: bool = True,
        use_novelty_filter: bool = True,
        delta_nov: float = 0.08,
        max_novelty_retries: int = 6,
        max_depth: int = 3,
        operators: Sequence[str] = ("macro_rewrite", "tile_tune", "crossover", "epilogue_fuse"),
        operator_costs: Optional[Dict[str, float]] = None,
        quantile_q: float = 0.80,
        c_sda_forced: float = 1.25,
        seed: int = 42,
    ):
        super().__init__(generator_fn, evaluator_fn, root_artifact, seed=seed)
        self.use_qomax_sda = bool(use_qomax_sda)
        self.use_novelty_filter = bool(use_novelty_filter)
        self.max_novelty_retries = max(1, int(max_novelty_retries))
        self.max_depth = int(max_depth)

        self.novelty_filter = NoveltyRejectionFilter(delta_nov=delta_nov, dim=root_artifact.embedding.size)
        self.novelty_filter.register(root_artifact.embedding)
        self.operator_bandit = UCB1MutationBandit(operators=operators, c_ucb=0.75, operator_costs=operator_costs)
        self.qomax_estimator = QoMaxEstimator(quantile_q=quantile_q, gamma_block=0.55, min_block_size=3)
        self.posterior = HierarchicalMixedEffectsPosterior(
            mu_0=0.85,
            kappa_0=1.0,
            alpha_0=2.5,
            beta_0=0.35,
            sigma_refine=0.25,
            use_qomax_sda=use_qomax_sda,
            qomax_estimator=self.qomax_estimator,
            c_sda_forced=c_sda_forced,
        )
        self._node_saturated_nov: Dict[int, int] = {}

    def _generate_novel_child(
        self,
        parent: MCTSNode,
        breakthrough_threshold: float = 2.50,
    ) -> Tuple[MCTSNode, EvaluationOutcome]:
        op = self.operator_bandit.select_operator(self.rng)
        chosen_cand: Optional[CandidateArtifact] = None

        if self.use_novelty_filter:
            best_dist = -1.0
            for _ in range(self.max_novelty_retries):
                cand = self.generator_fn(parent, op, self.rng)
                accepted, dist = self.novelty_filter.check_and_register(cand.embedding, register_on_accept=True)
                if accepted:
                    chosen_cand = cand
                    self._node_saturated_nov[parent.node_id] = 0
                    break
                if dist > best_dist:
                    best_dist = dist
                    chosen_cand = cand
            if chosen_cand is None:
                chosen_cand = self.generator_fn(parent, op, self.rng)
            else:
                # If all retries were rejected, increment saturation counter on parent
                if best_dist >= 0.0 and best_dist < self.novelty_filter.delta_nov:
                    self._node_saturated_nov[parent.node_id] = self._node_saturated_nov.get(parent.node_id, 0) + 1
                    self.novelty_filter.register(chosen_cand.embedding)
        else:
            chosen_cand = self.generator_fn(parent, op, self.rng)

        outcome = self.evaluator_fn(chosen_cand, self.rng)
        child = MCTSNode(
            node_id=self._next_node_id,
            artifact=chosen_cand,
            parent=parent,
            own_reward=outcome.reward,
            own_valid=outcome.compiled_and_valid,
        )
        self._next_node_id += 1
        parent.children.append(child)

        parent_ref_reward = parent.own_reward if parent.node_id != 0 else 0.80
        self.operator_bandit.update(
            operator=op,
            parent_reward=parent_ref_reward,
            child_reward=outcome.reward,
            cost_override=outcome.api_cost,
        )

        step_idx = len(self.eval_history) + 1
        self.eval_history.append((step_idx, chosen_cand, outcome))
        if outcome.reward > self.best_reward:
            self.best_reward = outcome.reward
            self.best_artifact = chosen_cand
        if self.first_breakthrough_step is None and outcome.reward >= breakthrough_threshold:
            self.first_breakthrough_step = step_idx

        curr: Optional[MCTSNode] = child
        while curr is not None:
            curr.record_outcome(outcome.reward, outcome.compiled_and_valid)
            curr = curr.parent
        return child, outcome

    def step(self, breakthrough_threshold: float = 2.50) -> EvaluationOutcome:
        curr = self.root
        while curr.artifact.depth < self.max_depth:
            # If novelty filter shows parent's local generator space is already covered, prefer descending
            nov_stalls = self._node_saturated_nov.get(curr.node_id, 0)
            can_widen = (nov_stalls < 2) or (len(curr.children) == 0)
            action_idx = self.posterior.select_action(curr, self.torch_gen, can_widen=can_widen)
            if action_idx == -1:
                _, outcome = self._generate_novel_child(curr, breakthrough_threshold=breakthrough_threshold)
                return outcome
            next_node = curr.children[action_idx]
            # If descending into a leaf at max_depth or a non-compiling intermediate stub, refine under its parent/self
            if next_node.artifact.depth >= self.max_depth:
                _, outcome = self._generate_novel_child(curr, breakthrough_threshold=breakthrough_threshold)
                return outcome
            curr = next_node

        target_parent = curr if curr.artifact.depth < self.max_depth else (curr.parent or self.root)
        _, outcome = self._generate_novel_child(target_parent, breakthrough_threshold=breakthrough_threshold)
        return outcome

    def run(self, budget: int, breakthrough_threshold: float = 2.50) -> Dict[str, Any]:
        for _ in range(int(budget)):
            self.step(breakthrough_threshold=breakthrough_threshold)
        label = "AB-MCTS + QoMax-SDA" if self.use_qomax_sda else "AB-MCTS (Mean-Only)"
        return {
            "planner": label,
            "evaluations": self.evaluations_used,
            "best_reward": self.best_reward,
            "breakthrough_found": self.best_reward >= breakthrough_threshold,
            "first_breakthrough_step": self.first_breakthrough_step,
            "root_children": len(self.root.children),
            "novelty_checked": self.novelty_filter.total_checked,
            "novelty_rejected": self.novelty_filter.total_rejected,
            "operator_counts": dict(self.operator_bandit.counts),
            "operator_mean_gains": dict(self.operator_bandit.mean_gains),
        }


class HeavyTailedDiscoveryBenchmarkEnv:
    """
    Controlled Heavy-Tailed Kernel / Alpha Discovery Tree Benchmark Environment (Experiment 1).

    Models the exact structural dilemma of Ascend MC^2 / L0C->UB kernel synthesis & cross-asset nonlinear alpha search:
      - Root spawns candidate architectural families from `num_families = 7` distinct structural basins
        (with randomized family permutation per seed so planners cannot exploit index ordering, plus LLM sampling
        redundancy where common safe templates have higher raw generation probability than rare breakthrough templates).
      - `5` Safe Mediocre Families: Always compile (100% pass), returning reward N(0.80, 0.02^2) (mean = 0.80, std = 0.02),
        with minor local tile refinement ceiling <= 0.84.
      - `1` Dead-End Broken Family: 0% pass (always 0.0 compile error) to test sublinear abandonment of true dead-ends.
      - `1` Heavy-Tailed Breakthrough Family (`MC2_PingPong_L0C_UB` / `Nonlinear_CrossAsset_Alpha`):
          * 93% compile/constraint failure -> reward 0.0
          * 7% breakthrough pass -> reward ~ N(2.60, 0.03^2) (population mean = 0.07 * 2.60 = 0.182 << 0.80!)
          * Deeper refinement beneath an already-compiled (>= 2.50) breakthrough node further polishes tile/window
            parameters with 35% pass rate up to N(2.78, 0.04^2)!
    """

    OPERATORS: Tuple[str, ...] = ("macro_rewrite", "tile_tune", "crossover", "epilogue_fuse")

    def __init__(self, seed: int = 1000, breakthrough_pass_prob: float = 0.07, breakthrough_score: float = 2.60):
        self.seed = int(seed)
        self.breakthrough_pass_prob = float(breakthrough_pass_prob)
        self.breakthrough_score = float(breakthrough_score)

        env_rng = np.random.default_rng(self.seed + 7919)
        # 7 distinct architectural families: 5 safe (type 'safe'), 1 dead-end ('dead'), 1 breakthrough ('bt')
        family_types = ["safe", "safe", "safe", "safe", "safe", "dead", "bt"]
        perm = env_rng.permutation(len(family_types))
        self.family_types: List[str] = [family_types[i] for i in perm]
        self.breakthrough_family_id: int = self.family_types.index("bt")
        self.dead_family_id: int = self.family_types.index("dead")

        # Raw LLM proposal distribution at root (safe textbook motifs proposed more often than rare MC2/nonlinear motifs)
        raw_weights = np.array(
            [0.20 if t == "safe" else (0.08 if t == "dead" else 0.12) for t in self.family_types],
            dtype=np.float64,
        )
        self.root_proposal_probs = raw_weights / np.sum(raw_weights)
        self._artifact_counter: int = 0

    def make_root_artifact(self) -> CandidateArtifact:
        code = "def kernel_root(X): return baseline_eager_op(X)"
        return CandidateArtifact(
            artifact_id="root_0",
            code_or_expr=code,
            embedding=embed_code_signature(code, dim=64),
            mutation_op="init",
            family_id=-1,
            depth=0,
        )

    def generate(self, parent: MCTSNode, mutation_op: str, rng: np.random.Generator) -> CandidateArtifact:
        self._artifact_counter += 1
        depth = parent.artifact.depth + 1
        if parent.artifact.family_id < 0:
            # Spawning a macro paradigm under root
            fam_id = int(rng.choice(len(self.family_types), p=self.root_proposal_probs))
            variant_tag = int(rng.integers(0, 2))  # Often repeats same template unless novelty-filtered!
            code = f"arch_family_{fam_id}_template_{variant_tag}(tile_m=128, op='{mutation_op}')"
        else:
            fam_id = parent.artifact.family_id
            knob_id = int(rng.integers(0, 12))
            if mutation_op == "tile_tune":
                code = f"arch_family_{fam_id}_refine_tile_{knob_id}_from_{parent.own_valid}(step={knob_id})"
            elif mutation_op == "epilogue_fuse":
                code = f"arch_family_{fam_id}_epilogue_fuse_{knob_id}_d{depth}(valid_base={parent.own_valid})"
            else:
                code = f"arch_family_{fam_id}_mut_{mutation_op}_{knob_id}_d{depth}"

        emb = embed_code_signature(code, dim=64)
        return CandidateArtifact(
            artifact_id=f"cand_{self._artifact_counter}",
            code_or_expr=code,
            embedding=emb,
            mutation_op=mutation_op,
            family_id=fam_id,
            depth=depth,
            metadata={
                "parent_reward": parent.own_reward,
                "parent_valid": parent.own_valid,
                "family_type": self.family_types[fam_id],
            },
        )

    def evaluate(self, cand: CandidateArtifact, rng: np.random.Generator) -> EvaluationOutcome:
        fam_type = self.family_types[cand.family_id]
        parent_reward = float(cand.metadata.get("parent_reward", 0.0))

        if fam_type == "safe":
            base = 0.80 + (0.02 if cand.depth >= 2 and cand.mutation_op in ("tile_tune", "epilogue_fuse") else 0.0)
            score = float(np.clip(base + rng.normal(0.0, 0.02), 0.70, 0.86))
            return EvaluationOutcome(
                reward=score,
                compiled_and_valid=True,
                diagnostic_tags=["SAFE_MEDIOCRE_BOUND"],
                api_cost=1.0,
                metrics={"family_type_code": 0.0},
            )

        if fam_type == "dead":
            return EvaluationOutcome(
                reward=0.0,
                compiled_and_valid=False,
                diagnostic_tags=["UNSOLVABLE_SHAPE_INCOMPATIBLE"],
                api_cost=1.0,
                metrics={"family_type_code": -1.0},
            )

        # Heavy-tailed breakthrough family ('bt'):
        if parent_reward >= 2.50 and cand.mutation_op in ("tile_tune", "epilogue_fuse"):
            # Refining an already-discovered breakthrough node deeper (Go Deeper payoff!)
            if float(rng.random()) < 0.35:
                score = float(np.clip(self.breakthrough_score + 0.18 + rng.normal(0.0, 0.04), 2.60, 2.95))
                return EvaluationOutcome(
                    reward=score,
                    compiled_and_valid=True,
                    diagnostic_tags=["BREAKTHROUGH_REFINED"],
                    api_cost=1.0,
                    metrics={"family_type_code": 2.0},
                )
            return EvaluationOutcome(
                reward=0.0,
                compiled_and_valid=False,
                diagnostic_tags=["PIPE_BARRIER_MISMATCH"],
                api_cost=1.0,
                metrics={"family_type_code": 1.0},
            )

        # Standard 7% breakthrough pass / 93% compile or constraint failure (mean = 0.07 * 2.60 = 0.182)
        if float(rng.random()) < self.breakthrough_pass_prob:
            score = float(np.clip(self.breakthrough_score + rng.normal(0.0, 0.03), 2.52, 2.72))
            return EvaluationOutcome(
                reward=score,
                compiled_and_valid=True,
                diagnostic_tags=["BREAKTHROUGH_MC2_L0C_UB"],
                api_cost=1.0,
                metrics={"family_type_code": 1.0},
            )
        return EvaluationOutcome(
            reward=0.0,
            compiled_and_valid=False,
            diagnostic_tags=["COMPILE_SYNC_ERROR"],
            api_cost=1.0,
            metrics={"family_type_code": 1.0},
        )

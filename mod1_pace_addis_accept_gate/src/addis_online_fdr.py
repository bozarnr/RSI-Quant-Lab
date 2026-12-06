"""
ADDIS: Adaptive Discarding Algorithm for Online FDR Control with Conservative Nulls
(Tian & Ramdas, NeurIPS 2019, arXiv:1905.11465) + e-LOND (Xu & Ramdas, 2024) + e-BH (Wang & Ramdas, JRSSB 2022).

Implements:
1. Infinite-horizon normalized monotone decay schedules {gamma_m}_{m=1}^inf with exact
   Euler-Maclaurin Riemann zeta normalization sum_{m=1}^inf gamma_m = 1.
2. Exact ADDIS online FDR controller with discarding threshold tau in (0, 1), testable
   fraction lambda in (0, tau), S_j = I{p_j <= tau}, C_j = I{p_j <= lambda}:
       alpha_j = min(lambda, (tau - lambda) * (W_0 * gamma_{t_j} + (alpha - W_0) * sum_{k: R_k=1} gamma_{t_j - tau_k^*}))
   preserving STRICT 0.0 wealth expenditure and invariant candidate counter t_j whenever p_j > tau.
   Also supports Tian & Ramdas candidate-masked counter mode (K_j = sum_{i<=j} S_i(1 - C_i)).
3. Prior-art baselines: BonferroniOnlineFDR and LordPlusPlusOnlineFDR (Javanmard & Montanari 2018 /
   Ramdas et al. 2017) demonstrating alpha-wealth starvation under conservative RSI nulls.
4. Arbitrary-dependence e-value multiple testing: deterministic & randomized e-to-p calibration,
   online e-LOND, and exact finite-sample batch e-BH.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np


def riemann_zeta_euler_maclaurin(q: float, n_direct: int = 10000) -> float:
    """
    Compute Riemann zeta(q) = sum_{m=1}^inf m^{-q} for q > 1 to IEEE-754 float64 precision
    without scipy, using direct summation + 5th-order Euler-Maclaurin asymptotic tail.
    """
    if q <= 1.0:
        raise ValueError(f"Exponent q must be strictly > 1.0 for convergence, got {q}")
    m = np.arange(1, n_direct + 1, dtype=np.float64)
    head = float(np.sum(m ** (-q)))
    n = float(n_direct)
    # Tail sum_{m = n+1}^inf m^{-q} = head_from_n - n^{-q}
    # Euler-Maclaurin from n to inf: n^{1-q}/(q-1) + 0.5*n^{-q} + (q/12)*n^{-q-1} - q(q+1)(q+2)/720 * n^{-q-3}
    tail = (
        (n ** (1.0 - q)) / (q - 1.0)
        - 0.5 * (n ** (-q))
        + (q / 12.0) * (n ** (-q - 1.0))
        - (q * (q + 1.0) * (q + 2.0) / 720.0) * (n ** (-q - 3.0))
        + (q * (q + 1.0) * (q + 2.0) * (q + 3.0) * (q + 4.0) / 30240.0) * (n ** (-q - 5.0))
    )
    return head + tail


class GammaSchedule:
    """
    Infinite-horizon nonnegative monotonically non-increasing discount sequence {gamma_m}_{m=1}^inf
    satisfying sum_{m=1}^inf gamma_m <= 1.0.
    """

    def __init__(
        self,
        q: float = 1.6,
        schedule_type: str = "zeta",
        initial_capacity: int = 16384,
    ) -> None:
        if schedule_type not in ("zeta", "log_smooth"):
            raise ValueError(f"Unsupported schedule_type '{schedule_type}', expected 'zeta' or 'log_smooth'")
        if schedule_type == "zeta" and q <= 1.0:
            raise ValueError(f"q must be > 1.0 for 'zeta' schedule, got {q}")
        self.q = float(q)
        self.schedule_type = schedule_type
        if schedule_type == "zeta":
            self.norm_const = riemann_zeta_euler_maclaurin(self.q)
        else:
            # Upper-bound normalization for g(m) = ln(max(m,2)) / (m * exp(sqrt(ln m)))
            # Direct sum up to 200,000 + analytical integral tail int_N^inf (ln x)/(x e^{sqrt(ln x)}) dx
            # With u = sqrt(ln x), dx/x = 2u du, ln x = u^2 => int_{u_N}^inf 2 u^3 e^{-u} du
            # = 2 * e^{-u_N} * (u_N^3 + 3 u_N^2 + 6 u_N + 6). Exact analytical tail!
            n_ref = 200000
            idx = np.arange(1, n_ref + 1, dtype=np.float64)
            ln_idx = np.log(np.maximum(idx, 2.0))
            raw_head = float(np.sum(ln_idx / (idx * np.exp(np.sqrt(np.log(idx))))))
            u_n = math.sqrt(math.log(float(n_ref)))
            tail_int = 2.0 * math.exp(-u_n) * (u_n**3 + 3.0 * u_n**2 + 6.0 * u_n + 6.0)
            self.norm_const = raw_head + tail_int

        self._cache: np.ndarray = np.empty(0, dtype=np.float64)
        self._ensure_capacity(max(64, int(initial_capacity)))

    def _ensure_capacity(self, required_m: int) -> None:
        if required_m <= self._cache.shape[0]:
            return
        new_cap = max(required_m, max(64, 2 * self._cache.shape[0]))
        idx = np.arange(1, new_cap + 1, dtype=np.float64)
        if self.schedule_type == "zeta":
            self._cache = (idx ** (-self.q)) / self.norm_const
        else:
            ln_idx = np.log(np.maximum(idx, 2.0))
            self._cache = (ln_idx / (idx * np.exp(np.sqrt(np.log(idx))))) / self.norm_const

    def __call__(self, m: int) -> float:
        """Return gamma_m for 1-based positive integer index m >= 1."""
        if m < 1:
            raise ValueError(f"Gamma index m must be >= 1, got {m}")
        self._ensure_capacity(m)
        return float(self._cache[m - 1])

    def prefix_array(self, length: int) -> np.ndarray:
        """Return 0-indexed numpy view [gamma_1, gamma_2, ..., gamma_length]."""
        if length < 1:
            return np.empty(0, dtype=np.float64)
        self._ensure_capacity(length)
        return self._cache[:length].copy()


@dataclass
class OnlineFDRStepResult:
    """Detailed per-hypothesis audit record for online FDR procedures."""

    step_index: int
    p_value: float
    alpha_j: float
    rejected: bool
    selected_s: bool
    candidate_c: bool
    candidate_counter_t: int
    wealth_spent: float
    wealth_earned: float


@dataclass
class OnlineFDRBatchSummary:
    """Vectorized execution trace over a stream of J hypotheses."""

    p_values: np.ndarray
    alpha_thresholds: np.ndarray
    rejected: np.ndarray
    selected_s: np.ndarray
    candidate_c: np.ndarray
    counter_trace: np.ndarray
    num_discoveries: int
    num_discarded: int


def e_to_p_deterministic(e_values: float | Sequence[float] | np.ndarray) -> float | np.ndarray:
    """
    Deterministic anytime-valid e-to-p conversion: p_j = min(1, 1 / E_j).
    By Markov's inequality, if E_{H_0}[E_j] <= 1 and E_j >= 0, P_{H_0}(p_j <= u) <= u for all u in [0, 1].
    """
    if isinstance(e_values, (int, float, np.floating)):
        ev = float(e_values)
        if ev < 0.0 or math.isnan(ev):
            raise ValueError(f"E-value must be non-negative, got {e_values}")
        if ev <= 1.0:
            return 1.0
        return 1.0 / ev
    arr = np.asarray(e_values, dtype=np.float64)
    if np.any(arr < 0.0) or np.any(np.isnan(arr)):
        raise ValueError("All e-values must be non-negative and non-NaN")
    out = np.ones_like(arr, dtype=np.float64)
    mask = arr > 1.0
    out[mask] = 1.0 / arr[mask]
    return out


def e_to_p_randomized(
    e_values: float | Sequence[float] | np.ndarray,
    rng: Optional[np.random.Generator] = None,
) -> float | np.ndarray:
    """
    Calibrated randomized e-to-p conversion (Ramdas & Wang 2024): p_j = min(1, U_j / E_j), U_j ~ Unif(0, 1).
    Satisfies exact conditional super-uniformity P_{H_0}(p_j <= u) = E[min(1, u E_j)] <= u E[E_j] <= u
    with strictly higher discovery power than 1/E_j and conservative super-uniformity when E_j < 1.
    """
    gen = rng if rng is not None else np.random.default_rng()
    if isinstance(e_values, (int, float, np.floating)):
        ev = float(e_values)
        if ev < 0.0 or math.isnan(ev):
            raise ValueError(f"E-value must be non-negative, got {e_values}")
        if ev == 0.0:
            return 1.0
        u = float(gen.uniform(0.0, 1.0))
        return min(1.0, u / ev)
    arr = np.asarray(e_values, dtype=np.float64)
    if np.any(arr < 0.0) or np.any(np.isnan(arr)):
        raise ValueError("All e-values must be non-negative and non-NaN")
    u_vec = gen.uniform(0.0, 1.0, size=arr.shape)
    out = np.ones_like(arr, dtype=np.float64)
    pos = arr > 0.0
    out[pos] = np.minimum(1.0, u_vec[pos] / arr[pos])
    return out


class AddisOnlineFDR:
    """
    Exact ADDIS Online False Discovery Rate Controller (Tian & Ramdas, NeurIPS 2019).

    Given target FDR alpha in (0, 1), discarding threshold tau in (0, 1), testing threshold
    lambda in (0, tau), initial wealth W_0 in (0, alpha), and normalized monotone gamma_m:
      - S_j = I{p_j <= tau}     (non-discarded indicator; p_j > tau discarded at 0.0 wealth cost!)
      - C_j = I{p_j <= lambda}  (testable candidate indicator)

    In default mode (candidate_masking=False, matching exact prompt specification):
      - Candidate counter t_j = sum_{i <= j} S_i advances ONLY when p_j <= tau.
      - Prospective threshold on non-discarded event:
            alpha_j = min(lambda, (tau - lambda) * (W_0 * gamma_{t_j} + (alpha - W_0) * sum_{k: R_k=1} gamma_{t_j - tau_k^*}))
      - Any p_j > tau does NOT advance t_j and spends 0.0 alpha-wealth.

    In candidate_masking=True mode (full Tian-Ramdas SAFFRON+Discarding):
      - Effective counter K_j = sum_{i <= j} S_i * (1 - C_i) advances ONLY when lambda < p_j <= tau,
        so neither p_j > tau NOR strong candidates p_j <= lambda spend wealth, and subsequent
        discoveries (m >= 2) earn full alpha reward.
    """

    def __init__(
        self,
        alpha: float = 0.05,
        tau: float = 0.5,
        lam: float = 0.25,
        w0: Optional[float] = None,
        q: float = 1.6,
        schedule_type: str = "zeta",
        candidate_masking: bool = False,
    ) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
        if not (0.0 < tau < 1.0):
            raise ValueError(f"tau must lie in (0, 1), got {tau}")
        if not (0.0 < lam < tau):
            raise ValueError(f"lam ({lam}) must satisfy 0 < lam < tau ({tau})")

        self.alpha = float(alpha)
        self.tau = float(tau)
        self.lam = float(lam)
        self.w0 = float(0.5 * alpha if w0 is None else w0)
        if not (0.0 < self.w0 < self.alpha):
            raise ValueError(f"Initial wealth w0 ({self.w0}) must satisfy 0 < w0 < alpha ({self.alpha})")

        self.candidate_masking = bool(candidate_masking)
        self.gamma = GammaSchedule(q=q, schedule_type=schedule_type)
        self.reset()

    def reset(self) -> None:
        self.step_count: int = 0
        self.t_selected: int = 0  # sum_{i <= j} S_i
        self.k_non_cand: int = 0  # sum_{i <= j} S_i * (1 - C_i)
        self.discovery_counters: List[int] = []
        self.discovery_steps: List[int] = []
        self.cumulative_wealth_spent: float = 0.0
        self.cumulative_wealth_earned: float = 0.0

    def peek_next_alpha(self) -> float:
        """
        Return the exact predictable F_{j-1}-measurable test threshold alpha_j that will be
        applied to the next hypothesis H_j (valid on {p_j <= tau}; note alpha_j <= lam < tau).
        """
        base_counter = self.k_non_cand if self.candidate_masking else self.t_selected
        m_pros = base_counter + 1
        wealth_rate = self.w0 * self.gamma(m_pros)
        for idx_d, tau_k_star in enumerate(self.discovery_counters):
            lag = m_pros - tau_k_star
            reward = (self.alpha - self.w0) if (idx_d == 0 or not self.candidate_masking) else self.alpha
            wealth_rate += reward * self.gamma(lag)
        raw_alpha = (self.tau - self.lam) * wealth_rate
        return min(self.lam, raw_alpha)

    def step(self, p_value: float) -> OnlineFDRStepResult:
        """Test a single online p-value p_j in [0, 1] and update ADDIS state."""
        p_j = float(p_value)
        if p_j < 0.0 or p_j > 1.0 or math.isnan(p_j):
            raise ValueError(f"p_value must lie in [0, 1], got {p_value}")

        self.step_count += 1
        alpha_j = self.peek_next_alpha()

        selected_s = p_j <= self.tau
        candidate_c = p_j <= self.lam
        # Because alpha_j <= self.lam < self.tau, p_j <= alpha_j implies candidate_c=True and selected_s=True
        rejected = p_j <= alpha_j

        wealth_spent = 0.0
        wealth_earned = 0.0

        if selected_s:
            # Advance candidate counter t_j = sum_{i <= j} S_i ONLY when p_j <= tau
            self.t_selected += 1
            if not self.candidate_masking:
                # Wealth spent on non-discarded non-candidates (or tracked on S_j - C_j)
                if not candidate_c:
                    wealth_spent = alpha_j / (self.tau - self.lam)
                if rejected:
                    wealth_earned = self.alpha - self.w0
                    self.discovery_counters.append(self.t_selected)
                    self.discovery_steps.append(self.step_count)
            else:
                if rejected:
                    wealth_earned = (
                        (self.alpha - self.w0) if len(self.discovery_counters) == 0 else self.alpha
                    )
                    self.discovery_counters.append(self.k_non_cand)
                    self.discovery_steps.append(self.step_count)
                if not candidate_c:
                    wealth_spent = alpha_j / (self.tau - self.lam)
                    self.k_non_cand += 1
        # Crucial ADDIS invariant: if p_j > tau (selected_s == False),
        # NEITHER t_selected NOR k_non_cand changes, and wealth_spent == 0.0!

        self.cumulative_wealth_spent += wealth_spent
        self.cumulative_wealth_earned += wealth_earned

        return OnlineFDRStepResult(
            step_index=self.step_count,
            p_value=p_j,
            alpha_j=alpha_j,
            rejected=rejected,
            selected_s=selected_s,
            candidate_c=candidate_c,
            candidate_counter_t=self.t_selected,
            wealth_spent=wealth_spent,
            wealth_earned=wealth_earned,
        )

    def step_evalue(
        self,
        e_value: float,
        calibration: str = "deterministic",
        rng: Optional[np.random.Generator] = None,
    ) -> OnlineFDRStepResult:
        """Calibrate an anytime-valid e-value E_j into a valid p-value and apply ADDIS."""
        if calibration == "deterministic":
            p_val = float(e_to_p_deterministic(e_value))
        elif calibration == "randomized":
            p_val = float(e_to_p_randomized(e_value, rng=rng))
        else:
            raise ValueError(f"Unknown calibration '{calibration}', expected 'deterministic' or 'randomized'")
        return self.step(p_val)

    def run_stream(self, p_values: Sequence[float] | np.ndarray) -> OnlineFDRBatchSummary:
        """Fast exact execution over a stream of J p-values."""
        p_arr = np.asarray(p_values, dtype=np.float64)
        if np.any((p_arr < 0.0) | (p_arr > 1.0) | np.isnan(p_arr)):
            raise ValueError("All p_values must lie in [0, 1]")

        n = int(p_arr.shape[0])
        self.reset()
        gammas = self.gamma.prefix_array(n + 2)

        alphas = np.empty(n, dtype=np.float64)
        rejected = np.zeros(n, dtype=bool)
        selected_s = p_arr <= self.tau
        candidate_c = p_arr <= self.lam
        counter_trace = np.empty(n, dtype=np.int64)

        disc_arr = np.empty(n, dtype=np.int64)
        disc_rewards = np.empty(n, dtype=np.float64)
        n_disc = 0

        t_sel = 0
        k_nc = 0
        scale_tl = self.tau - self.lam
        w0 = self.w0
        alpha = self.alpha
        lam = self.lam
        cand_mask = self.candidate_masking

        for j in range(n):
            base_c = k_nc if cand_mask else t_sel
            m_pros = base_c + 1
            w_rate = w0 * gammas[m_pros - 1]
            if n_disc > 0:
                lags = (m_pros - disc_arr[:n_disc]) - 1
                w_rate += float(np.dot(disc_rewards[:n_disc], gammas[lags]))
            aj = scale_tl * w_rate
            if aj > lam:
                aj = lam
            alphas[j] = aj

            pj = p_arr[j]
            is_rej = pj <= aj
            rejected[j] = is_rej

            if pj <= self.tau:
                t_sel += 1
                if not cand_mask:
                    if is_rej:
                        disc_arr[n_disc] = t_sel
                        disc_rewards[n_disc] = alpha - w0
                        n_disc += 1
                else:
                    if is_rej:
                        disc_arr[n_disc] = k_nc
                        disc_rewards[n_disc] = (alpha - w0) if n_disc == 0 else alpha
                        n_disc += 1
                    if pj > lam:
                        k_nc += 1

            counter_trace[j] = t_sel

        self.step_count = n
        self.t_selected = t_sel
        self.k_non_cand = k_nc
        self.discovery_counters = disc_arr[:n_disc].tolist()
        self.discovery_steps = (np.flatnonzero(rejected) + 1).tolist()

        return OnlineFDRBatchSummary(
            p_values=p_arr,
            alpha_thresholds=alphas,
            rejected=rejected,
            selected_s=selected_s,
            candidate_c=candidate_c,
            counter_trace=counter_trace,
            num_discoveries=int(n_disc),
            num_discarded=int(n - np.sum(selected_s)),
        )


class LordPlusPlusOnlineFDR:
    """
    LORD++ Online FDR Controller (Javanmard & Montanari 2018; Ramdas et al., NeurIPS 2017).

    Does NOT discard conservative nulls (p_j > tau): every hypothesis increments clock j -> j+1.
    Consequently, streams dominated by conservative nulls (e.g. 94% bad RSI mutations) rapidly
    exhaust gamma_{j - tau_k} and suffer late-stage alpha-wealth starvation ("alpha-death").
    """

    def __init__(
        self,
        alpha: float = 0.05,
        w0: Optional[float] = None,
        q: float = 1.6,
        schedule_type: str = "zeta",
    ) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
        self.alpha = float(alpha)
        self.w0 = float(0.5 * alpha if w0 is None else w0)
        if not (0.0 < self.w0 < self.alpha):
            raise ValueError(f"w0 ({self.w0}) must satisfy 0 < w0 < alpha ({self.alpha})")
        self.gamma = GammaSchedule(q=q, schedule_type=schedule_type)
        self.reset()

    def reset(self) -> None:
        self.step_count: int = 0
        self.discovery_steps: List[int] = []

    def step(self, p_value: float) -> OnlineFDRStepResult:
        p_j = float(p_value)
        if p_j < 0.0 or p_j > 1.0 or math.isnan(p_j):
            raise ValueError(f"p_value must lie in [0, 1], got {p_value}")

        self.step_count += 1
        j = self.step_count
        aj = self.w0 * self.gamma(j)
        for idx_d, tau_k in enumerate(self.discovery_steps):
            reward = (self.alpha - self.w0) if idx_d == 0 else self.alpha
            aj += reward * self.gamma(j - tau_k)

        rejected = p_j <= aj
        earned = 0.0
        if rejected:
            earned = (self.alpha - self.w0) if len(self.discovery_steps) == 0 else self.alpha
            self.discovery_steps.append(j)

        return OnlineFDRStepResult(
            step_index=j,
            p_value=p_j,
            alpha_j=aj,
            rejected=rejected,
            selected_s=True,
            candidate_c=True,
            candidate_counter_t=j,
            wealth_spent=aj,
            wealth_earned=earned,
        )

    def run_stream(self, p_values: Sequence[float] | np.ndarray) -> OnlineFDRBatchSummary:
        p_arr = np.asarray(p_values, dtype=np.float64)
        n = int(p_arr.shape[0])
        self.reset()
        gammas = self.gamma.prefix_array(n + 2)

        alphas = np.empty(n, dtype=np.float64)
        rejected = np.zeros(n, dtype=bool)
        disc_steps = np.empty(n, dtype=np.int64)
        disc_rewards = np.empty(n, dtype=np.float64)
        n_disc = 0

        w0 = self.w0
        alpha = self.alpha
        for idx in range(n):
            j = idx + 1
            aj = w0 * gammas[j - 1]
            if n_disc > 0:
                lags = (j - disc_steps[:n_disc]) - 1
                aj += float(np.dot(disc_rewards[:n_disc], gammas[lags]))
            alphas[idx] = aj
            if p_arr[idx] <= aj:
                rejected[idx] = True
                disc_steps[n_disc] = j
                disc_rewards[n_disc] = (alpha - w0) if n_disc == 0 else alpha
                n_disc += 1

        self.step_count = n
        self.discovery_steps = disc_steps[:n_disc].tolist()
        ones_b = np.ones(n, dtype=bool)
        return OnlineFDRBatchSummary(
            p_values=p_arr,
            alpha_thresholds=alphas,
            rejected=rejected,
            selected_s=ones_b,
            candidate_c=ones_b,
            counter_trace=np.arange(1, n + 1, dtype=np.int64),
            num_discoveries=int(n_disc),
            num_discarded=0,
        )


class BonferroniOnlineFDR:
    """
    Infinite-Horizon Weighted Bonferroni Spending Baseline: alpha_j = alpha * gamma_j
    (or alpha / fixed_horizon if fixed_horizon is specified).
    Never replenishes wealth upon discoveries and never discards conservative nulls.
    """

    def __init__(
        self,
        alpha: float = 0.05,
        q: float = 1.6,
        fixed_horizon: Optional[int] = None,
    ) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
        self.alpha = float(alpha)
        self.fixed_horizon = fixed_horizon
        self.gamma = GammaSchedule(q=q, schedule_type="zeta")
        self.step_count: int = 0

    def reset(self) -> None:
        self.step_count = 0

    def step(self, p_value: float) -> OnlineFDRStepResult:
        p_j = float(p_value)
        self.step_count += 1
        j = self.step_count
        if self.fixed_horizon is not None:
            aj = self.alpha / float(self.fixed_horizon)
        else:
            aj = self.alpha * self.gamma(j)
        rej = p_j <= aj
        return OnlineFDRStepResult(
            step_index=j,
            p_value=p_j,
            alpha_j=aj,
            rejected=rej,
            selected_s=True,
            candidate_c=True,
            candidate_counter_t=j,
            wealth_spent=aj,
            wealth_earned=0.0,
        )

    def run_stream(self, p_values: Sequence[float] | np.ndarray) -> OnlineFDRBatchSummary:
        p_arr = np.asarray(p_values, dtype=np.float64)
        n = int(p_arr.shape[0])
        self.reset()
        if self.fixed_horizon is not None:
            alphas = np.full(n, self.alpha / float(self.fixed_horizon), dtype=np.float64)
        else:
            alphas = self.alpha * self.gamma.prefix_array(n)
        rejected = p_arr <= alphas
        self.step_count = n
        ones_b = np.ones(n, dtype=bool)
        return OnlineFDRBatchSummary(
            p_values=p_arr,
            alpha_thresholds=alphas,
            rejected=rejected,
            selected_s=ones_b,
            candidate_c=ones_b,
            counter_trace=np.arange(1, n + 1, dtype=np.int64),
            num_discoveries=int(np.sum(rejected)),
            num_discarded=0,
        )


class ELondOnlineFDR:
    """
    Online e-LOND Controller (Xu & Ramdas, AISTATS 2024).

    Controls finite-sample online FDR <= alpha at EVERY horizon J >= 1 directly on e-values
    E_1, E_2, ... under COMPLETELY ARBITRARY / ADVERSARIAL ADAPTIVE DEPENDENCE:
        alpha_j = alpha * gamma_j * (D_{j-1} + 1),   reject H_j iff E_j >= 1 / alpha_j
    where D_{j-1} = sum_{i=1}^{j-1} R_i.
    """

    def __init__(self, alpha: float = 0.05, q: float = 1.6) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
        self.alpha = float(alpha)
        self.gamma = GammaSchedule(q=q, schedule_type="zeta")
        self.reset()

    def reset(self) -> None:
        self.step_count: int = 0
        self.num_discoveries: int = 0

    def step_evalue(self, e_value: float) -> Tuple[bool, float]:
        ev = float(e_value)
        if ev < 0.0 or math.isnan(ev):
            raise ValueError(f"e_value must be non-negative, got {e_value}")
        self.step_count += 1
        j = self.step_count
        alpha_j = min(1.0, self.alpha * self.gamma(j) * float(self.num_discoveries + 1))
        rejected = ev >= (1.0 / alpha_j)
        if rejected:
            self.num_discoveries += 1
        return rejected, alpha_j


@dataclass(frozen=True)
class EBHResult:
    """Output of the Wang & Ramdas (JRSSB 2022) arbitrary-dependence batch e-BH procedure."""

    rejected_indices: List[int]
    rejected_mask: np.ndarray
    k_star: int
    min_rejected_evalue: float


def ebh_discoveries(e_values: Sequence[float] | np.ndarray, alpha: float = 0.05) -> EBHResult:
    """
    Exact e-BH Procedure (Wang & Ramdas, JRSSB 2022).

    Given K non-negative e-values E_1, ..., E_K satisfying E_{H_0}[E_i] <= 1 under ARBITRARY
    unknown dependence (zero PRDS or log(K) BY penalty required):
      1. Sort E_{(1)} >= E_{(2)} >= ... >= E_{(K)}.
      2. Let k* = max{ k in {1, ..., K} : (k * E_{(k)}) / K >= 1 / alpha } (or 0 if empty).
      3. Reject H_{(1)}, ..., H_{(k*)}.
    Guarantees exact finite-sample FDR <= (|H_0| / K) * alpha <= alpha.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    arr = np.asarray(e_values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"e_values must be 1-D, got shape {arr.shape}")
    k_total = int(arr.shape[0])
    if k_total == 0:
        return EBHResult(
            rejected_indices=[],
            rejected_mask=np.zeros(0, dtype=bool),
            k_star=0,
            min_rejected_evalue=math.inf,
        )
    if np.any(arr < 0.0) or np.any(np.isnan(arr)):
        raise ValueError("All e-values must be >= 0 and non-NaN")

    order = np.argsort(-arr, kind="mergesort")
    sorted_e = arr[order]
    ranks = np.arange(1, k_total + 1, dtype=np.float64)
    threshold_rhs = float(k_total) / alpha
    qualifies = (ranks * sorted_e) >= threshold_rhs
    valid_k = np.flatnonzero(qualifies)
    if valid_k.size == 0:
        return EBHResult(
            rejected_indices=[],
            rejected_mask=np.zeros(k_total, dtype=bool),
            k_star=0,
            min_rejected_evalue=math.inf,
        )

    k_star = int(valid_k[-1] + 1)
    chosen = np.sort(order[:k_star])
    mask = np.zeros(k_total, dtype=bool)
    mask[chosen] = True
    return EBHResult(
        rejected_indices=chosen.tolist(),
        rejected_mask=mask,
        k_star=k_star,
        min_rejected_evalue=float(sorted_e[k_star - 1]),
    )

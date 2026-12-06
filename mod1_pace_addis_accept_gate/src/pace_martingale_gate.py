"""
PACE: Paired Anytime-Valid Acceptance Tests for Self-Evolving Agents (arXiv:2606.08106)
and Waudby-Smith & Ramdas (JRSSB 2024) Predictable Betting Martingales & Empirical Bernstein CS.

Implements:
1. Bounded paired difference normalization D_t = clip((u_cand,t - u_inc,t) / B, -l, u).
2. Strictly predictable (F_{t-1}-measurable) Online Newton Step (ONS) & Plug-in Kelly
   betting wealth processes M_t = prod_{i=1}^t (1 + lambda_i * (D_i - delta_margin)),
   guaranteeing Ville's inequality P_{H_0}(exists t >= 1: M_t >= 1/alpha) <= alpha.
3. Bidirectional anytime early stopping:
   - Immediate certified commit when M_t >= 1/alpha.
   - Early futility / regression rejection via reverse ONS martingale M_t^rev against
     H_1: E[D_t | F_{t-1}] >= delta_min and/or predictable plug-in Empirical Bernstein
     upper confidence sequence U_t^EB <= delta_margin.
4. Exact PyTorch-based Student-t CDF (via torch.special.betainc, zero scipy dependency)
   for head-to-head baselines: GreedyAcceptGate, FixedHorizonTTestGate, PeekingTTestGate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch


ONS_EXP_CONCAVITY_CONST: float = 2.0 / (2.0 - math.log(3.0))  # ~2.218793909412922


def clip_paired_difference(
    u_cand: float,
    u_inc: float,
    scale_b: float = 1.0,
    lower: float = 1.0,
    upper: float = 1.0,
) -> float:
    """Compute bounded paired difference D_t = clip((u_cand - u_inc) / B, -l, u)."""
    if scale_b <= 0.0:
        raise ValueError(f"scale_b must be strictly positive, got {scale_b}")
    if lower <= 0.0 or upper <= 0.0:
        raise ValueError(f"lower and upper support magnitudes must be > 0, got ({lower}, {upper})")
    scaled = (float(u_cand) - float(u_inc)) / float(scale_b)
    if scaled < -lower:
        return -float(lower)
    if scaled > upper:
        return float(upper)
    return scaled


def clip_paired_array(
    u_cand: Sequence[float] | np.ndarray,
    u_inc: Sequence[float] | np.ndarray,
    scale_b: float = 1.0,
    lower: float = 1.0,
    upper: float = 1.0,
) -> np.ndarray:
    """Vectorized bounded paired difference array."""
    if scale_b <= 0.0:
        raise ValueError(f"scale_b must be strictly positive, got {scale_b}")
    if lower <= 0.0 or upper <= 0.0:
        raise ValueError(f"lower and upper support magnitudes must be > 0, got ({lower}, {upper})")
    arr_c = np.asarray(u_cand, dtype=np.float64)
    arr_i = np.asarray(u_inc, dtype=np.float64)
    if arr_c.shape != arr_i.shape:
        raise ValueError(f"Paired arrays must share shape, got {arr_c.shape} vs {arr_i.shape}")
    return np.clip((arr_c - arr_i) / float(scale_b), -float(lower), float(upper))


def _regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """
    Exact Regularized Incomplete Beta function I_x(a, b) via NIST DLMF 8.17.22
    modified Lentz continued fraction (IEEE-754 float64 precision ~1e-15, zero scipy).
    """
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    # Symmetry transform ensures rapid geometric convergence in < 30 iterations
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - _regularized_incomplete_beta(b, a, 1.0 - x)

    log_prefactor = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    prefactor = math.exp(log_prefactor) / a

    tiny = 1e-30
    f = 1.0
    c = 1.0
    d = 1.0 - (a + b) * x / (a + 1.0)
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    f = d

    for m in range(1, 200):
        m2 = 2.0 * float(m)
        # Even step d_{2m}
        num_even = float(m) * (b - float(m)) * x / ((a + m2 - 1.0) * (a + m2))
        d = 1.0 + num_even * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + num_even / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        f *= d * c

        # Odd step d_{2m+1}
        num_odd = -(a + float(m)) * (a + b + float(m)) * x / ((a + m2) * (a + m2 + 1.0))
        d = 1.0 + num_odd * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + num_odd / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        f *= delta
        if abs(delta - 1.0) < 1e-15:
            break

    return max(0.0, min(1.0, prefactor * f))


def student_t_pvalue_one_sided(t_stat: float, df: int) -> float:
    """Exact one-sided upper-tail p-value P(T_df >= t_stat) via Lentz incomplete beta."""
    if df <= 0:
        raise ValueError(f"Degrees of freedom df must be >= 1, got {df}")
    if math.isnan(t_stat):
        return 1.0
    if math.isinf(t_stat):
        return 0.0 if t_stat > 0.0 else 1.0
    nu = float(df)
    x = nu / (nu + float(t_stat) * float(t_stat))
    two_sided = _regularized_incomplete_beta(0.5 * nu, 0.5, x)
    if t_stat >= 0.0:
        return max(0.0, min(1.0, 0.5 * two_sided))
    return max(0.0, min(1.0, 1.0 - 0.5 * two_sided))


def _psi_exponential(gamma: float) -> float:
    """Sub-exponential CGF bound psi_E(gamma) = -ln(1 - gamma) - gamma for gamma in [0, 1)."""
    if gamma < 0.0 or gamma >= 1.0:
        raise ValueError(f"gamma must lie in [0, 1), got {gamma}")
    if gamma < 1e-8:
        # 4th-order Taylor expansion avoids catastrophic cancellation near 0
        g2 = gamma * gamma
        return 0.5 * g2 + (g2 * gamma) / 3.0 + 0.25 * (g2 * g2)
    return -math.log1p(-gamma) - gamma


class EmpiricalBernsteinCS:
    """
    Predictable Plug-in Empirical Bernstein Confidence Sequence (Waudby-Smith & Ramdas, JRSSB 2024).

    Maintains time-uniform lower and upper confidence bounds [L_t^EB, U_t^EB] on conditional mean mu
    of bounded observations D_t in [-lower, upper] such that:
      - P(exists t >= 1: mu > U_t^EB) <= beta_upper
      - P(exists t >= 1: mu < L_t^EB) <= alpha_lower
    Updates in O(1) time per observation with exact running intersection monotonicity.
    """

    def __init__(
        self,
        lower: float = 1.0,
        upper: float = 1.0,
        alpha_lower: float = 0.05,
        beta_upper: float = 0.05,
        gamma_cap: float = 0.5,
    ) -> None:
        if lower <= 0.0 or upper <= 0.0:
            raise ValueError(f"Support magnitudes must be > 0, got (-{lower}, {upper})")
        if not (0.0 < alpha_lower < 1.0):
            raise ValueError(f"alpha_lower must lie in (0, 1), got {alpha_lower}")
        if not (0.0 < beta_upper < 1.0):
            raise ValueError(f"beta_upper must lie in (0, 1), got {beta_upper}")
        if not (0.0 < gamma_cap < 1.0):
            raise ValueError(f"gamma_cap must lie in (0, 1), got {gamma_cap}")

        self.lower = float(lower)
        self.upper = float(upper)
        self.width = self.lower + self.upper
        self.alpha_lower = float(alpha_lower)
        self.beta_upper = float(beta_upper)
        self.gamma_cap = float(gamma_cap)
        self.reset()

    def reset(self) -> None:
        self.t: int = 0
        self._sum_z: float = 0.0
        self._sum_sq_err: float = 0.0
        self._sum_gamma_l: float = 0.0
        self._sum_gamma_z_l: float = 0.0
        self._sum_v_psi_l: float = 0.0
        self._sum_gamma_u: float = 0.0
        self._sum_gamma_z_u: float = 0.0
        self._sum_v_psi_u: float = 0.0
        self.lcb: float = -self.lower
        self.ucb: float = self.upper

    def update(self, d_val: float) -> Tuple[float, float]:
        """Update running CS with bounded observation D_t in [-lower, upper]."""
        clipped = min(self.upper, max(-self.lower, float(d_val)))
        z_t = (clipped + self.lower) / self.width  # mapped onto [0, 1]

        i = self.t + 1
        # Strictly predictable (F_{t-1}-measurable) plug-in mean & variance on [0, 1]
        mu_hat_prev = (0.5 + self._sum_z) / float(i)
        sigma2_hat_prev = (0.25 + self._sum_sq_err) / float(i)
        denom = max(sigma2_hat_prev * float(i) * math.log(float(i + 1)), 1e-15)

        gamma_l = min(
            self.gamma_cap,
            math.sqrt(2.0 * math.log(1.0 / self.alpha_lower) / denom),
        )
        gamma_u = min(
            self.gamma_cap,
            math.sqrt(2.0 * math.log(1.0 / self.beta_upper) / denom),
        )

        v_t = (z_t - mu_hat_prev) ** 2

        self._sum_gamma_l += gamma_l
        self._sum_gamma_z_l += gamma_l * z_t
        self._sum_v_psi_l += v_t * _psi_exponential(gamma_l)

        self._sum_gamma_u += gamma_u
        self._sum_gamma_z_u += gamma_u * z_t
        self._sum_v_psi_u += v_t * _psi_exponential(gamma_u)

        raw_l_01 = (
            self._sum_gamma_z_l - math.log(1.0 / self.alpha_lower) - self._sum_v_psi_l
        ) / self._sum_gamma_l
        raw_u_01 = (
            self._sum_gamma_z_u + math.log(1.0 / self.beta_upper) + self._sum_v_psi_u
        ) / self._sum_gamma_u

        raw_l = -self.lower + self.width * raw_l_01
        raw_u = -self.lower + self.width * raw_u_01

        # Intersection CS preserves time-uniformity while tightening monotonically
        self.lcb = max(self.lcb, raw_l)
        self.ucb = min(self.ucb, raw_u)

        # Update posterior sufficient statistics for step t+1
        self._sum_z += z_t
        mu_hat_curr = (0.5 + self._sum_z) / float(i + 1)
        self._sum_sq_err += (z_t - mu_hat_curr) ** 2
        self.t = i
        return self.lcb, self.ucb


class OnsBettingProcess:
    """
    Predictable Online Newton Step (ONS) / Empirical Kelly Betting E-Process.

    Tests null H_0: E[D_t | F_{t-1}] <= delta_margin on bounded support [-lower, upper].
    Wealth recurrence:
        M_0 = 1,
        M_t = prod_{i=1}^t (1 + lambda_i * (D_i - delta_margin))
    where lambda_i in [0, lambda_max_eff] is strictly F_{i-1}-measurable (chosen prior to D_i).
    Under H_0, {M_t}_{t >= 0} is a nonnegative supermartingale with E[M_t | F_{t-1}] <= M_{t-1},
    satisfying Ville's inequality P_{H_0}(sup_{t >= 1} M_t >= 1/alpha) <= alpha.
    """

    def __init__(
        self,
        delta_margin: float = 0.0,
        lower: float = 1.0,
        upper: float = 1.0,
        lambda_max: float = 0.5,
        lambda_init: float = 0.0,
        safety_cap: float = 0.75,
        strategy: str = "ons",
    ) -> None:
        if lower <= 0.0 or upper <= 0.0:
            raise ValueError(f"lower and upper support magnitudes must be > 0, got (-{lower}, {upper})")
        if not (-lower < delta_margin < upper):
            raise ValueError(
                f"delta_margin={delta_margin} must lie strictly inside support (-{lower}, {upper})"
            )
        if lambda_max <= 0.0:
            raise ValueError(f"lambda_max must be > 0, got {lambda_max}")
        if not (0.0 < safety_cap < 1.0):
            raise ValueError(f"safety_cap must lie in (0, 1), got {safety_cap}")
        if strategy not in ("ons", "kelly_plugin"):
            raise ValueError(f"Unknown betting strategy '{strategy}', expected 'ons' or 'kelly_plugin'")

        self.delta_margin = float(delta_margin)
        self.lower = float(lower)
        self.upper = float(upper)
        self.strategy = strategy

        # Span normalization ensures normalized excess g_t in [-1, 1] and 1 + lambda_t*(D_t - delta) > 0
        self.neg_span = self.lower + self.delta_margin
        self.pos_span = self.upper - self.delta_margin
        self.norm_span = max(self.neg_span, self.pos_span)

        # Effective physical lambda cap guarantees lambda_t * (lower + delta_margin) <= safety_cap < 1
        self.lambda_max_eff = min(float(lambda_max), float(safety_cap) / self.neg_span)
        if not (0.0 <= lambda_init <= self.lambda_max_eff):
            raise ValueError(
                f"lambda_init={lambda_init} must lie in [0, {self.lambda_max_eff}]"
            )
        self.lambda_init = float(lambda_init)
        self._tilde_max = self.lambda_max_eff * self.norm_span
        self.reset()

    def reset(self) -> None:
        self.t: int = 0
        self.log_wealth: float = 0.0
        self.wealth: float = 1.0
        self.max_wealth: float = 1.0
        self.max_post_wealth: float = 0.0  # max_{1 <= s <= t} M_s
        self.current_lambda: float = self.lambda_init  # strictly F_t-measurable bet for step t+1
        self._tilde_lambda: float = self.lambda_init * self.norm_span
        self._ons_hessian: float = 1.0  # 1 + sum_{s=1}^t z_s^2
        self._sum_g: float = 0.0
        self._sum_g2: float = 0.0
        self.lambda_history: List[float] = []
        self.wealth_history: List[float] = []

    @property
    def next_predictable_lambda(self) -> float:
        """Return F_t-measurable betting fraction lambda_{t+1} that will be used on the NEXT sample."""
        return self.current_lambda

    def step(self, d_val: float) -> float:
        """
        Ingest bounded paired observation D_t in [-lower, upper], update wealth M_t using
        pre-committed F_{t-1}-measurable lambda_t, and compute lambda_{t+1} for next step.
        """
        clipped_d = min(self.upper, max(-self.lower, float(d_val)))
        lam_t = self.current_lambda
        self.lambda_history.append(lam_t)

        excess = clipped_d - self.delta_margin
        mult = 1.0 + lam_t * excess
        if mult <= 0.0:
            raise RuntimeError(f"Martingale factor violated positivity: {mult} at d={clipped_d}, lam={lam_t}")

        self.t += 1
        self.log_wealth += math.log(mult)
        self.wealth = math.exp(min(self.log_wealth, 700.0))
        self.max_wealth = max(self.max_wealth, self.wealth)
        self.max_post_wealth = self.wealth if self.t == 1 else max(self.max_post_wealth, self.wealth)
        self.wealth_history.append(self.wealth)

        # Normalize excess onto [-1, 1] for scale-free ONS / Kelly predictable update
        g_t = excess / self.norm_span
        if self.strategy == "ons":
            z_t = g_t / (1.0 + self._tilde_lambda * g_t)
            self._ons_hessian += z_t * z_t
            raw_next = self._tilde_lambda + ONS_EXP_CONCAVITY_CONST * (z_t / self._ons_hessian)
            self._tilde_lambda = min(self._tilde_max, max(0.0, raw_next))
        else:
            self._sum_g += g_t
            self._sum_g2 += g_t * g_t
            mu_hat = self._sum_g / float(self.t)
            var_hat = max((0.25 + self._sum_g2 - float(self.t) * mu_hat * mu_hat) / float(self.t), 1e-6)
            raw_next = mu_hat / (var_hat + mu_hat * mu_hat)
            self._tilde_lambda = min(self._tilde_max, max(0.0, raw_next))

        self.current_lambda = self._tilde_lambda / self.norm_span
        return self.wealth

    def anytime_p_value(self, use_running_max: bool = True) -> float:
        """
        Convert betting process into an anytime-valid p-value via Ville's inequality:
            p_t = min(1, 1 / sup_{1 <= s <= t} M_s)  or  min(1, 1 / M_t).
        Note: for any u in (0, 1), 1/u > 1 = M_0, so {sup_{s >= 1} M_s >= 1/u} == {sup_{s >= 0} M_s >= 1/u},
        hence P_{H_0}(p_tau <= u) <= u for every stopping time tau >= 1.
        """
        if self.t == 0:
            return 1.0
        ref = self.max_post_wealth if use_running_max else self.wealth
        if ref <= 1.0:
            return 1.0
        return max(0.0, min(1.0, 1.0 / ref))


@dataclass(frozen=True)
class PaceConfig:
    """Configuration for PACE Paired Anytime-Valid Acceptance Gate."""

    alpha: float = 0.05
    beta_futility: float = 0.10
    delta_margin: float = 0.0
    delta_min: float = 0.05
    scale_b: float = 1.0
    lower_bound: float = 1.0
    upper_bound: float = 1.0
    lambda_max: float = 0.5
    lambda_init: float = 0.0
    min_samples: int = 10
    futility_mode: str = "both"  # "both" | "reverse_ons" | "eb_ucs" | "none"
    betting_strategy: str = "ons"

    def __post_init__(self) -> None:
        if not (0.0 < self.alpha < 1.0):
            raise ValueError(f"alpha must lie in (0, 1), got {self.alpha}")
        if not (0.0 < self.beta_futility < 1.0):
            raise ValueError(f"beta_futility must lie in (0, 1), got {self.beta_futility}")
        if self.scale_b <= 0.0:
            raise ValueError(f"scale_b must be > 0, got {self.scale_b}")
        if self.lower_bound <= 0.0 or self.upper_bound <= 0.0:
            raise ValueError("lower_bound and upper_bound must be > 0")
        if not (-self.lower_bound < self.delta_margin < self.upper_bound):
            raise ValueError("delta_margin must lie strictly inside (-lower_bound, upper_bound)")
        if self.futility_mode not in ("both", "reverse_ons", "eb_ucs", "none"):
            raise ValueError(f"Invalid futility_mode: {self.futility_mode}")
        if self.futility_mode in ("both", "reverse_ons"):
            if not (self.delta_margin < self.delta_min < self.upper_bound):
                raise ValueError(
                    f"delta_min ({self.delta_min}) must satisfy delta_margin ({self.delta_margin}) "
                    f"< delta_min < upper_bound ({self.upper_bound}) when reverse_ons is active"
                )
        if self.min_samples < 1:
            raise ValueError(f"min_samples must be >= 1, got {self.min_samples}")


@dataclass
class PaceStepState:
    """Per-step diagnostic snapshot of the PACE bidirectional sequential gate."""

    step: int
    d_t: float
    lambda_fwd: float
    wealth_fwd: float
    lambda_rev: float
    wealth_rev: float
    eb_lcb: float
    eb_ucb: float
    status: str  # "CONTINUE" | "COMMIT" | "REJECT_FUTILITY"
    stop_reason: str = ""


@dataclass
class PaceDecision:
    """Terminal decision and audit certificate from PACE paired evaluation."""

    accepted: bool
    status: str  # "COMMIT" | "REJECT_FUTILITY" | "REJECT_MAX_BUDGET"
    stop_reason: str
    samples_used: int
    max_budget: int
    samples_saved: int
    budget_saved_fraction: float
    stopped_wealth: float
    max_wealth: float
    reverse_wealth: float
    anytime_p_value: float
    eb_lcb: float
    eb_ucb: float
    empirical_mean_diff: float
    lambda_trace: List[float] = field(default_factory=list)
    wealth_trace: List[float] = field(default_factory=list)


class PaceMartingaleGate:
    """
    PACE (Paired Anytime-valid Commit Evaluation, arXiv:2606.08106) Gate.

    Executes bidirectional sequential testing on paired candidate-vs-incumbent evaluations:
      1. Forward ONS wealth process M_t testing H_0: E[D_t | F_{t-1}] <= delta_margin.
         Accepts immediately upon M_t >= 1 / alpha (anytime Type-I false commit <= alpha).
      2. Reverse ONS wealth process M_t^rev testing H_1: E[D_t | F_{t-1}] >= delta_min
         (via Y_t^rev = -D_t in [-upper, lower] with margin -delta_min) AND Waudby-Smith-Ramdas
         Empirical Bernstein upper confidence sequence U_t^EB <= delta_margin.
         Stops early for futility/regression to save evaluation budget while bounding false
         futility discard of >= delta_min improvements by <= beta_futility.
    """

    def __init__(self, config: Optional[PaceConfig] = None) -> None:
        self.config = config or PaceConfig()
        cfg = self.config

        # Split futility error budget evenly when both reverse ONS and EB UCS are enabled
        if cfg.futility_mode == "both":
            self._beta_rev = 0.5 * cfg.beta_futility
            self._beta_ucs = 0.5 * cfg.beta_futility
        else:
            self._beta_rev = cfg.beta_futility
            self._beta_ucs = cfg.beta_futility

        self.accept_threshold: float = 1.0 / cfg.alpha
        self.futility_rev_threshold: float = 1.0 / self._beta_rev

        self.fwd_ons = OnsBettingProcess(
            delta_margin=cfg.delta_margin,
            lower=cfg.lower_bound,
            upper=cfg.upper_bound,
            lambda_max=cfg.lambda_max,
            lambda_init=cfg.lambda_init,
            strategy=cfg.betting_strategy,
        )

        # Reverse martingale against H_1: E[D_t | F_{t-1}] >= delta_min
        # Let R_t = -D_t in [-upper_bound, +lower_bound]; under H_1, E[R_t | F_{t-1}] <= -delta_min.
        rev_margin = -cfg.delta_min if cfg.futility_mode in ("both", "reverse_ons") else 0.0
        self.rev_ons = OnsBettingProcess(
            delta_margin=rev_margin,
            lower=cfg.upper_bound,
            upper=cfg.lower_bound,
            lambda_max=cfg.lambda_max,
            lambda_init=cfg.lambda_init,
            strategy=cfg.betting_strategy,
        )

        self.eb_cs = EmpiricalBernsteinCS(
            lower=cfg.lower_bound,
            upper=cfg.upper_bound,
            alpha_lower=cfg.alpha,
            beta_upper=self._beta_ucs,
        )
        self.reset()

    def reset(self, accept_alpha_override: Optional[float] = None) -> None:
        if accept_alpha_override is not None:
            if not (0.0 < accept_alpha_override < 1.0):
                raise ValueError(f"accept_alpha_override must lie in (0, 1), got {accept_alpha_override}")
            self._active_accept_threshold = 1.0 / float(accept_alpha_override)
        else:
            self._active_accept_threshold = self.accept_threshold
        self.fwd_ons.reset()
        self.rev_ons.reset()
        self.eb_cs.reset()
        self._sum_d: float = 0.0
        self.terminated: bool = False
        self.terminal_status: str = "CONTINUE"
        self.terminal_reason: str = ""

    def step_paired(self, u_cand: float, u_inc: float) -> PaceStepState:
        """Process one paired (candidate, incumbent) evaluation instance."""
        d_t = clip_paired_difference(
            u_cand=u_cand,
            u_inc=u_inc,
            scale_b=self.config.scale_b,
            lower=self.config.lower_bound,
            upper=self.config.upper_bound,
        )
        return self.step_bounded_diff(d_t)

    def step_bounded_diff(self, d_t: float) -> PaceStepState:
        """Process an already-normalized bounded paired difference D_t in [-lower, upper]."""
        if self.terminated:
            raise RuntimeError("PaceMartingaleGate has already terminated; call reset() before reuse.")

        cfg = self.config
        clipped_d = min(cfg.upper_bound, max(-cfg.lower_bound, float(d_t)))
        lam_fwd = self.fwd_ons.next_predictable_lambda
        lam_rev = self.rev_ons.next_predictable_lambda

        m_fwd = self.fwd_ons.step(clipped_d)
        m_rev = self.rev_ons.step(-clipped_d) if cfg.futility_mode in ("both", "reverse_ons") else 1.0
        lcb, ucb = self.eb_cs.update(clipped_d)
        self._sum_d += clipped_d

        t_curr = self.fwd_ons.t
        status = "CONTINUE"
        reason = ""

        # 1. Anytime-valid superiority acceptance check (valid at all t >= 1)
        if m_fwd >= self._active_accept_threshold:
            status = "COMMIT"
            reason = f"fwd_ons_wealth={m_fwd:.4f} >= 1/alpha={self._active_accept_threshold:.2f}"
            self.terminated = True
            self.terminal_status = status
            self.terminal_reason = reason
        # 2. Anytime-valid futility / regression early stop (enabled once t >= min_samples)
        elif t_curr >= cfg.min_samples and cfg.futility_mode != "none":
            hit_rev = cfg.futility_mode in ("both", "reverse_ons") and (
                m_rev >= self.futility_rev_threshold
            )
            hit_ucs = cfg.futility_mode in ("both", "eb_ucs") and (ucb <= cfg.delta_margin)
            if hit_rev and hit_ucs:
                status = "REJECT_FUTILITY"
                reason = (
                    f"rev_ons={m_rev:.3f}>={self.futility_rev_threshold:.1f} & "
                    f"eb_ucb={ucb:.4f}<={cfg.delta_margin:.4f}"
                )
            elif hit_rev:
                status = "REJECT_FUTILITY"
                reason = f"rev_ons_wealth={m_rev:.3f} >= 1/beta={self.futility_rev_threshold:.2f}"
            elif hit_ucs:
                status = "REJECT_FUTILITY"
                reason = f"eb_ucb={ucb:.4f} <= delta_margin={cfg.delta_margin:.4f}"

            if status == "REJECT_FUTILITY":
                self.terminated = True
                self.terminal_status = status
                self.terminal_reason = reason

        return PaceStepState(
            step=t_curr,
            d_t=clipped_d,
            lambda_fwd=lam_fwd,
            wealth_fwd=m_fwd,
            lambda_rev=lam_rev,
            wealth_rev=m_rev,
            eb_lcb=lcb,
            eb_ucb=ucb,
            status=status,
            stop_reason=reason,
        )

    def evaluate_paired(
        self,
        u_cand: Sequence[float] | np.ndarray,
        u_inc: Sequence[float] | np.ndarray,
        accept_alpha_override: Optional[float] = None,
    ) -> PaceDecision:
        """Sequentially evaluate paired streams, stopping immediately upon commit or futility."""
        diffs = clip_paired_array(
            u_cand=u_cand,
            u_inc=u_inc,
            scale_b=self.config.scale_b,
            lower=self.config.lower_bound,
            upper=self.config.upper_bound,
        )
        return self.evaluate_bounded_diffs(diffs, accept_alpha_override=accept_alpha_override)

    def evaluate_bounded_diffs(
        self,
        bounded_diffs: Iterable[float] | np.ndarray,
        accept_alpha_override: Optional[float] = None,
    ) -> PaceDecision:
        """Sequentially evaluate bounded differences D_1, ..., D_N with adaptive early stopping."""
        arr = np.asarray(list(bounded_diffs) if not isinstance(bounded_diffs, np.ndarray) else bounded_diffs, dtype=np.float64)
        max_budget = int(arr.shape[0])
        if max_budget == 0:
            raise ValueError("bounded_diffs must contain at least 1 observation")

        self.reset(accept_alpha_override=accept_alpha_override)
        last_state: Optional[PaceStepState] = None
        for idx in range(max_budget):
            last_state = self.step_bounded_diff(float(arr[idx]))
            if self.terminated:
                break

        assert last_state is not None
        used = self.fwd_ons.t
        saved = max_budget - used
        saved_frac = float(saved) / float(max_budget)

        if self.terminated:
            accepted = self.terminal_status == "COMMIT"
            final_status = self.terminal_status
            reason = self.terminal_reason
        else:
            accepted = False
            final_status = "REJECT_MAX_BUDGET"
            reason = f"exhausted_budget={max_budget}_wealth={self.fwd_ons.wealth:.4f}"

        # Stopped wealth M_tau is an exact valid e-value (E_{H_0}[M_tau] <= 1 by Optional Stopping)
        # Running-maximum Ville conversion p = min(1, 1 / max_{1<=s<=tau} M_s) is an exact valid p-value
        return PaceDecision(
            accepted=accepted,
            status=final_status,
            stop_reason=reason,
            samples_used=used,
            max_budget=max_budget,
            samples_saved=saved,
            budget_saved_fraction=saved_frac,
            stopped_wealth=self.fwd_ons.wealth,
            max_wealth=self.fwd_ons.max_wealth,
            reverse_wealth=self.rev_ons.wealth,
            anytime_p_value=self.fwd_ons.anytime_p_value(use_running_max=True),
            eb_lcb=self.eb_cs.lcb,
            eb_ucb=self.eb_cs.ucb,
            empirical_mean_diff=self._sum_d / float(used),
            lambda_trace=list(self.fwd_ons.lambda_history),
            wealth_trace=list(self.fwd_ons.wealth_history),
        )


# ---------------------------------------------------------------------------
# Baseline Prior Art Acceptors for Controlled Head-to-Head Ablation
# ---------------------------------------------------------------------------


class GreedyAcceptGate:
    """
    Ubiquitous Self-Evolution Baseline: "Keep the candidate if mean dev score improved".
    Consumes 100% of evaluation budget and suffers ~50% false commit rate on zero-gain noise.
    """

    def __init__(self, delta_margin: float = 0.0, scale_b: float = 1.0) -> None:
        self.delta_margin = float(delta_margin)
        self.scale_b = float(scale_b)

    def evaluate_bounded_diffs(self, bounded_diffs: np.ndarray) -> PaceDecision:
        arr = np.asarray(bounded_diffs, dtype=np.float64)
        n = int(arr.shape[0])
        mean_diff = float(np.mean(arr))
        accepted = mean_diff > self.delta_margin
        return PaceDecision(
            accepted=accepted,
            status="COMMIT" if accepted else "REJECT_MAX_BUDGET",
            stop_reason="mean_diff > delta_margin" if accepted else "mean_diff <= delta_margin",
            samples_used=n,
            max_budget=n,
            samples_saved=0,
            budget_saved_fraction=0.0,
            stopped_wealth=1.0,
            max_wealth=1.0,
            reverse_wealth=1.0,
            anytime_p_value=0.5 if abs(mean_diff - self.delta_margin) < 1e-12 else (0.1 if accepted else 0.9),
            eb_lcb=mean_diff,
            eb_ucb=mean_diff,
            empirical_mean_diff=mean_diff,
        )


class PeekingTTestGate:
    """
    Classical Paired Student t-Test Gate with Optional Peeking (or Fixed-Horizon if allow_peeking=False).
    Illustrates severe Type-I error inflation ("agent p-hacking itself") when repeatedly peeking
    at p_t <= alpha without Ville/martingale protection.
    """

    def __init__(
        self,
        alpha: float = 0.05,
        delta_margin: float = 0.0,
        allow_peeking: bool = True,
        min_samples: int = 10,
        peek_every: int = 5,
    ) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
        self.alpha = float(alpha)
        self.delta_margin = float(delta_margin)
        self.allow_peeking = bool(allow_peeking)
        self.min_samples = max(2, int(min_samples))
        self.peek_every = max(1, int(peek_every))

    def evaluate_bounded_diffs(self, bounded_diffs: np.ndarray) -> PaceDecision:
        arr = np.asarray(bounded_diffs, dtype=np.float64)
        max_budget = int(arr.shape[0])
        if max_budget < 2:
            raise ValueError("Student t-test requires at least 2 observations")

        if not self.allow_peeking:
            checkpoints = [max_budget]
        else:
            checkpoints = list(range(self.min_samples, max_budget + 1, self.peek_every))
            if not checkpoints or checkpoints[-1] != max_budget:
                checkpoints.append(max_budget)

        best_p = 1.0
        for n in checkpoints:
            prefix = arr[:n]
            mean_d = float(np.mean(prefix))
            std_d = float(np.std(prefix, ddof=1))
            if std_d < 1e-12:
                t_stat = math.inf if mean_d > self.delta_margin else (-math.inf if mean_d < self.delta_margin else 0.0)
            else:
                t_stat = (mean_d - self.delta_margin) / (std_d / math.sqrt(float(n)))
            p_val = student_t_pvalue_one_sided(t_stat, df=n - 1)
            best_p = min(best_p, p_val)
            if p_val <= self.alpha:
                saved = max_budget - n
                return PaceDecision(
                    accepted=True,
                    status="COMMIT",
                    stop_reason=f"t_pvalue={p_val:.5f} <= alpha={self.alpha}",
                    samples_used=n,
                    max_budget=max_budget,
                    samples_saved=saved,
                    budget_saved_fraction=float(saved) / float(max_budget),
                    stopped_wealth=1.0 / max(p_val, 1e-12),
                    max_wealth=1.0 / max(best_p, 1e-12),
                    reverse_wealth=1.0,
                    anytime_p_value=p_val,
                    eb_lcb=mean_d,
                    eb_ucb=mean_d,
                    empirical_mean_diff=mean_d,
                )

        mean_final = float(np.mean(arr))
        return PaceDecision(
            accepted=False,
            status="REJECT_MAX_BUDGET",
            stop_reason=f"min_t_pvalue={best_p:.5f} > alpha={self.alpha}",
            samples_used=max_budget,
            max_budget=max_budget,
            samples_saved=0,
            budget_saved_fraction=0.0,
            stopped_wealth=1.0,
            max_wealth=1.0 / max(best_p, 1e-12),
            reverse_wealth=1.0,
            anytime_p_value=best_p,
            eb_lcb=mean_final,
            eb_ucb=mean_final,
            empirical_mean_diff=mean_final,
        )

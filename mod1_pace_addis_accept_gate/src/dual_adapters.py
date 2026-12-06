"""
Dual-Use Adapters for Batch 1 #1 (PACE + ADDIS + e-BH):
  (a) NPU Compiler Adapter: AscendInterleavedBenchGate + AscendDVFSThermalSimulator
      for NPU-Bench HAP, PANKO auto-tuner, KernelAgent-CAKE, and TorchAir/GE kernel evolution
      under +-6% sinusoidal + AR(1) DVFS thermal clock drift.
  (b) Quant Project V8 Adapter: QuantV8InfiniteDiscoveryGate + OnsLiveDecayBreaker
      for 1,000-factor orthogonal RSI (GapTicket, ContractedSkill, PCQ-IR, 10,000-round
      ADDIS online FDR, batch e-BH, and automatic live alpha decay retirement).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .addis_online_fdr import (
    AddisOnlineFDR,
    EBHResult,
    ELondOnlineFDR,
    OnlineFDRStepResult,
    ebh_discoveries,
)
from .pace_martingale_gate import (
    OnsBettingProcess,
    PaceConfig,
    PaceDecision,
    PaceMartingaleGate,
    PeekingTTestGate,
    student_t_pvalue_one_sided,
)


# ===========================================================================
# Part A: NPU Accelerator 910B / 950DT DVFS Thermal Drift & ABBA + PACE Gate
# ===========================================================================


def compute_cann_bench_hap(
    t_cand_us: float,
    t_base_us: float,
    t_hw_roofline_us: float,
) -> Optional[float]:
    """
    Compute exact NPU-Bench Hardware-Anchored Performance (HAP) score (arXiv:2607.20518):
        HAP = (T_base - T_hw) / ((T_cand - T_hw) + (T_base - T_hw))
    Properties:
      - T_cand == T_base => HAP = 0.5
      - T_cand -> T_hw   => HAP -> 1.0
      - Degenerate guard: returns None if T_cand <= 0, T_hw <= 0, T_base <= T_hw, or denom <= 0.
    """
    if t_cand_us <= 0.0 or t_hw_roofline_us <= 0.0 or t_base_us <= t_hw_roofline_us:
        return None
    if t_cand_us < t_hw_roofline_us:
        # Clamp numerical measurement sub-roofline jitter gently to roofline anchor
        t_cand_eff = t_hw_roofline_us
    else:
        t_cand_eff = t_cand_us
    num = t_base_us - t_hw_roofline_us
    denom = (t_cand_eff - t_hw_roofline_us) + num
    if denom <= 0.0:
        return None
    return float(num / denom)


class AscendDVFSThermalSimulator:
    """
    Stateful Hardware Timing Simulator for NPU 910B (dav-c220) / NPU 950DT (dav-c310).

    Models physical device clock / HBM thermal throttling across sequential launch slots s = 0, 1, ...:
        drift(s) = clip(A_sin * sin(2*pi*s / period + phase_0) + eta_s, -max_drift, +max_drift)
        eta_s    = rho_ar * eta_{s-1} + sigma_ar * eps_s
    plus high-frequency Unified-Bus / HBM jitter and optional L2-cache warm-hit distortion when
    consecutive launches execute without explicit L2 cache invalidation.
    """

    def __init__(
        self,
        rng: np.random.Generator,
        sin_amplitude: float = 0.042,
        sin_period_slots: float = 90.0,
        ar1_rho: float = 0.95,
        ar1_sigma: float = 0.007,
        max_clock_drift: float = 0.06,
        jitter_rel_std: float = 0.008,
        unflushed_l2_bias: float = 0.012,
    ) -> None:
        self.rng = rng
        self.sin_amplitude = float(sin_amplitude)
        self.sin_period_slots = float(sin_period_slots)
        self.ar1_rho = float(ar1_rho)
        self.ar1_sigma = float(ar1_sigma)
        self.max_clock_drift = float(max_clock_drift)
        self.jitter_rel_std = float(jitter_rel_std)
        self.unflushed_l2_bias = float(unflushed_l2_bias)
        self.phase_0: float = float(self.rng.uniform(0.0, 2.0 * math.pi))
        self.slot: int = 0
        self._ar_state: float = 0.0
        self._last_kernel_tag: Optional[str] = None

    def advance_idle_slots(self, count: int = 1) -> None:
        for _ in range(max(0, int(count))):
            self._step_drift()
            self._last_kernel_tag = None

    def _step_drift(self) -> float:
        eps = float(self.rng.normal(0.0, 1.0))
        self._ar_state = self.ar1_rho * self._ar_state + self.ar1_sigma * eps
        sin_term = self.sin_amplitude * math.sin(
            2.0 * math.pi * float(self.slot) / self.sin_period_slots + self.phase_0
        )
        self.slot += 1
        total = sin_term + self._ar_state
        return min(self.max_clock_drift, max(-self.max_clock_drift, total))

    def measure_kernel_us(
        self,
        true_latency_us: float,
        kernel_tag: str,
        flush_l2: bool = True,
    ) -> float:
        """Measure single NPU kernel execution latency (in microseconds) at current thermal slot."""
        if true_latency_us <= 0.0:
            raise ValueError(f"true_latency_us must be > 0, got {true_latency_us}")
        drift = self._step_drift()
        jitter = float(self.rng.normal(0.0, self.jitter_rel_std))

        # Without L2 flush, back-to-back identical launches enjoy warm L2 residency after slot 1
        l2_effect = 0.0
        if not flush_l2 and self._last_kernel_tag == kernel_tag:
            l2_effect = -self.unflushed_l2_bias
        self._last_kernel_tag = None if flush_l2 else kernel_tag

        measured = true_latency_us * (1.0 + drift + jitter + l2_effect)
        return max(0.5, measured)


@dataclass
class AscendKernelCommitReport:
    """Structured commit evaluation certificate for NPU-Bench / PANKO / KernelAgent-CAKE."""

    protocol: str
    committed: bool
    pace_accepted: bool
    addis_accepted: bool
    blocks_or_pairs_used: int
    max_pairs_budget: int
    hardware_runs_used: int
    max_hardware_runs: int
    runs_saved_fraction: float
    measured_inc_us: float
    measured_cand_us: float
    measured_rel_speedup: float
    measured_hap: Optional[float]
    stopped_e_value: float
    anytime_p_value: float
    addis_alpha_j: float
    stop_reason: str


class AscendInterleavedBenchGate:
    """
    ABBA Interleaved L2-Flushed PACE + ADDIS Gate for NPU Kernel Evolution.

    Each ABBA block b in {1, ..., R_max} executes 4 L2-flushed device launches:
        slot 4b-3: Incumbent (A_1) -> L2 Flush
        slot 4b-2: Candidate (B_1) -> L2 Flush
        slot 4b-1: Candidate (B_2) -> L2 Flush
        slot 4b  : Incumbent (A_2) -> L2 Flush
    Because mean(A_1, A_2) and mean(B_1, B_2) share the exact block midpoint 4b - 1.5,
    both zeroth-order thermal offset d_0 and first-order linear DVFS ramp d_1 * s cancel
    identically! Normalized paired speedup D_b is fed sequentially into PaceMartingaleGate
    (with bidirectional early stopping) and optionally governed across 10,000+ rounds by ADDIS.
    """

    def __init__(
        self,
        min_speedup_margin: float = 0.005,
        worthwhile_speedup_min: float = 0.015,
        speedup_clip_scale: float = 0.10,
        alpha: float = 0.05,
        beta_futility: float = 0.10,
        min_blocks: int = 6,
        use_addis_fdr: bool = False,
        addis_tau: float = 0.50,
        addis_lam: float = 0.25,
    ) -> None:
        if not (0.0 <= min_speedup_margin < worthwhile_speedup_min < speedup_clip_scale):
            raise ValueError(
                "Require 0 <= min_speedup_margin < worthwhile_speedup_min < speedup_clip_scale"
            )
        self.min_speedup_margin = float(min_speedup_margin)
        self.worthwhile_speedup_min = float(worthwhile_speedup_min)
        self.speedup_clip_scale = float(speedup_clip_scale)
        self.use_addis_fdr = bool(use_addis_fdr)

        delta_margin_norm = self.min_speedup_margin / self.speedup_clip_scale
        delta_min_norm = self.worthwhile_speedup_min / self.speedup_clip_scale

        self.pace_gate = PaceMartingaleGate(
            PaceConfig(
                alpha=alpha,
                beta_futility=beta_futility,
                delta_margin=delta_margin_norm,
                delta_min=delta_min_norm,
                scale_b=1.0,
                lower_bound=1.0,
                upper_bound=1.0,
                lambda_max=0.5,
                min_samples=min_blocks,
                futility_mode="both",
            )
        )
        self.addis = AddisOnlineFDR(
            alpha=alpha,
            tau=addis_tau,
            lam=addis_lam,
        )

    def evaluate_abba_pace(
        self,
        sim: AscendDVFSThermalSimulator,
        true_inc_us: float,
        true_cand_us: float,
        t_hw_roofline_us: float = 40.0,
        max_blocks: int = 30,
    ) -> AscendKernelCommitReport:
        """Run ABBA L2-flushed blocks with PACE anytime early stopping (+ optional ADDIS)."""
        target_alpha = self.addis.peek_next_alpha() if self.use_addis_fdr else None
        self.pace_gate.reset(accept_alpha_override=target_alpha)
        inc_samples: List[float] = []
        cand_samples: List[float] = []

        for _ in range(max_blocks):
            t_a1 = sim.measure_kernel_us(true_inc_us, kernel_tag="inc", flush_l2=True)
            t_b1 = sim.measure_kernel_us(true_cand_us, kernel_tag="cand", flush_l2=True)
            t_b2 = sim.measure_kernel_us(true_cand_us, kernel_tag="cand", flush_l2=True)
            t_a2 = sim.measure_kernel_us(true_inc_us, kernel_tag="inc", flush_l2=True)

            bar_inc = 0.5 * (t_a1 + t_a2)
            bar_cand = 0.5 * (t_b1 + t_b2)
            inc_samples.append(bar_inc)
            cand_samples.append(bar_cand)

            rel_gain = (bar_inc - bar_cand) / max(bar_inc, 1e-9)
            d_b = min(1.0, max(-1.0, rel_gain / self.speedup_clip_scale))
            self.pace_gate.step_bounded_diff(d_b)
            if self.pace_gate.terminated:
                break

        blocks_used = len(inc_samples)
        hw_used = 4 * blocks_used
        max_hw = 4 * max_blocks
        mean_inc = float(np.mean(inc_samples))
        mean_cand = float(np.mean(cand_samples))
        rel_speedup = (mean_inc - mean_cand) / max(mean_inc, 1e-9)
        hap = compute_cann_bench_hap(mean_cand, mean_inc, t_hw_roofline_us)

        pace_acc = self.pace_gate.terminated and (self.pace_gate.terminal_status == "COMMIT")
        p_any = self.pace_gate.fwd_ons.anytime_p_value(use_running_max=True)
        e_stop = self.pace_gate.fwd_ons.wealth
        reason = (
            self.pace_gate.terminal_reason
            if self.pace_gate.terminated
            else f"exhausted_blocks={max_blocks}"
        )

        if self.use_addis_fdr:
            fdr_res = self.addis.step(p_any)
            addis_acc = fdr_res.rejected
            alpha_j = fdr_res.alpha_j
            committed = pace_acc and addis_acc
        else:
            addis_acc = pace_acc
            alpha_j = self.pace_gate.config.alpha
            committed = pace_acc

        return AscendKernelCommitReport(
            protocol="ABBA_L2Flush_PACE" + ("_ADDIS" if self.use_addis_fdr else ""),
            committed=committed,
            pace_accepted=pace_acc,
            addis_accepted=addis_acc,
            blocks_or_pairs_used=blocks_used,
            max_pairs_budget=max_blocks,
            hardware_runs_used=hw_used,
            max_hardware_runs=max_hw,
            runs_saved_fraction=float(max_hw - hw_used) / float(max_hw),
            measured_inc_us=mean_inc,
            measured_cand_us=mean_cand,
            measured_rel_speedup=rel_speedup,
            measured_hap=hap,
            stopped_e_value=e_stop,
            anytime_p_value=p_any,
            addis_alpha_j=alpha_j,
            stop_reason=reason,
        )

    def evaluate_sequential_naive(
        self,
        sim: AscendDVFSThermalSimulator,
        true_inc_us: float,
        true_cand_us: float,
        t_hw_roofline_us: float = 40.0,
        runs_per_kernel: int = 60,
        alpha: float = 0.05,
        flush_l2: bool = False,
    ) -> AscendKernelCommitReport:
        """
        Naive Sequential Benchmark Baseline ('run all baseline then run all candidate'):
        Executes `runs_per_kernel` incumbent runs consecutively, followed by `runs_per_kernel`
        candidate runs consecutively, and tests via one-sided t-test against min_speedup_margin.
        Matched to total hardware budget 2 * runs_per_kernel == 4 * max_blocks when runs_per_kernel=60, max_blocks=30.
        """
        inc_runs = np.array(
            [sim.measure_kernel_us(true_inc_us, "inc", flush_l2=flush_l2) for _ in range(runs_per_kernel)],
            dtype=np.float64,
        )
        cand_runs = np.array(
            [sim.measure_kernel_us(true_cand_us, "cand", flush_l2=flush_l2) for _ in range(runs_per_kernel)],
            dtype=np.float64,
        )
        mean_inc = float(np.mean(inc_runs))
        mean_cand = float(np.mean(cand_runs))
        rel_diffs = (inc_runs - cand_runs) / np.maximum(inc_runs, 1e-9)
        mean_rel = float(np.mean(rel_diffs))
        std_rel = float(np.std(rel_diffs, ddof=1))
        if std_rel < 1e-12:
            t_stat = math.inf if mean_rel > self.min_speedup_margin else -math.inf
        else:
            t_stat = (mean_rel - self.min_speedup_margin) / (std_rel / math.sqrt(float(runs_per_kernel)))
        p_val = student_t_pvalue_one_sided(t_stat, df=runs_per_kernel - 1)
        committed = p_val <= alpha
        hap = compute_cann_bench_hap(mean_cand, mean_inc, t_hw_roofline_us)
        total_hw = 2 * runs_per_kernel

        return AscendKernelCommitReport(
            protocol="Sequential_Naive_TTest",
            committed=committed,
            pace_accepted=committed,
            addis_accepted=committed,
            blocks_or_pairs_used=runs_per_kernel,
            max_pairs_budget=runs_per_kernel,
            hardware_runs_used=total_hw,
            max_hardware_runs=total_hw,
            runs_saved_fraction=0.0,
            measured_inc_us=mean_inc,
            measured_cand_us=mean_cand,
            measured_rel_speedup=(mean_inc - mean_cand) / max(mean_inc, 1e-9),
            measured_hap=hap,
            stopped_e_value=1.0 / max(p_val, 1e-12) if committed else 1.0,
            anytime_p_value=p_val,
            addis_alpha_j=alpha,
            stop_reason=f"seq_t_p={p_val:.5f}",
        )

    def evaluate_abba_peeking_ttest(
        self,
        sim: AscendDVFSThermalSimulator,
        true_inc_us: float,
        true_cand_us: float,
        t_hw_roofline_us: float = 40.0,
        max_blocks: int = 30,
        alpha: float = 0.05,
    ) -> AscendKernelCommitReport:
        """Ablation: ABBA L2-flushed timing blocks paired with Naive Peeking Student t-Test."""
        diffs_norm: List[float] = []
        inc_samples: List[float] = []
        cand_samples: List[float] = []
        committed = False
        p_stop = 1.0

        for b in range(1, max_blocks + 1):
            t_a1 = sim.measure_kernel_us(true_inc_us, kernel_tag="inc", flush_l2=True)
            t_b1 = sim.measure_kernel_us(true_cand_us, kernel_tag="cand", flush_l2=True)
            t_b2 = sim.measure_kernel_us(true_cand_us, kernel_tag="cand", flush_l2=True)
            t_a2 = sim.measure_kernel_us(true_inc_us, kernel_tag="inc", flush_l2=True)
            bar_inc = 0.5 * (t_a1 + t_a2)
            bar_cand = 0.5 * (t_b1 + t_b2)
            inc_samples.append(bar_inc)
            cand_samples.append(bar_cand)
            rel_gain = (bar_inc - bar_cand) / max(bar_inc, 1e-9)
            diffs_norm.append(min(1.0, max(-1.0, rel_gain / self.speedup_clip_scale)))

            if b >= 4 and b % 2 == 0:
                arr = np.asarray(diffs_norm, dtype=np.float64)
                m_d = float(np.mean(arr))
                s_d = float(np.std(arr, ddof=1))
                margin_n = self.min_speedup_margin / self.speedup_clip_scale
                t_stat = (m_d - margin_n) / max(s_d / math.sqrt(float(b)), 1e-12)
                p_stop = student_t_pvalue_one_sided(t_stat, df=b - 1)
                if p_stop <= alpha:
                    committed = True
                    break

        blocks_used = len(inc_samples)
        hw_used = 4 * blocks_used
        max_hw = 4 * max_blocks
        mean_inc = float(np.mean(inc_samples))
        mean_cand = float(np.mean(cand_samples))
        hap = compute_cann_bench_hap(mean_cand, mean_inc, t_hw_roofline_us)
        return AscendKernelCommitReport(
            protocol="ABBA_L2Flush_PeekingTTest",
            committed=committed,
            pace_accepted=committed,
            addis_accepted=committed,
            blocks_or_pairs_used=blocks_used,
            max_pairs_budget=max_blocks,
            hardware_runs_used=hw_used,
            max_hardware_runs=max_hw,
            runs_saved_fraction=float(max_hw - hw_used) / float(max_hw),
            measured_inc_us=mean_inc,
            measured_cand_us=mean_cand,
            measured_rel_speedup=(mean_inc - mean_cand) / max(mean_inc, 1e-9),
            measured_hap=hap,
            stopped_e_value=1.0 / max(p_stop, 1e-12) if committed else 1.0,
            anytime_p_value=p_stop,
            addis_alpha_j=alpha,
            stop_reason=f"peek_t_p={p_stop:.5f}",
        )


# ===========================================================================
# Part B: Quant Project V8 Infinite Discovery Gate & ONS Live Decay Breaker
# ===========================================================================


@dataclass(frozen=True)
class ContractedSkillSpec:
    """
    Typed executable skill contract in Project V8 with PCQ-IR static refinement invariants:
      - delta_lag_days <= 0 (strict lookahead freedom)
      - arrival_clock_hhmm <= 1500 (A-share daily close causality barrier)
      - unit_dim: 4-tuple in Z^4 (return_bp, rmb_amount, time_day, dimless_z)
      - adj_lattice: 'ADJ_VWAP' | 'RAW_LOB' | 'DIMLESS'
    """

    skill_id: str
    delta_lag_days: int = 0
    arrival_clock_hhmm: int = 1500
    unit_dim: Tuple[int, int, int, int] = (0, 0, 0, 1)
    adj_lattice: str = "DIMLESS"

    def verify_pcq_ir(self) -> Tuple[bool, str]:
        if self.delta_lag_days > 0:
            return False, f"PCQ-IR lookahead violation: delta_lag_days={self.delta_lag_days} > 0"
        if not (915 <= self.arrival_clock_hhmm <= 1500):
            return False, f"PCQ-IR clock violation: arrival_clock_hhmm={self.arrival_clock_hhmm} not in [915, 1500]"
        if len(self.unit_dim) != 4 or not all(isinstance(d, int) for d in self.unit_dim):
            return False, f"PCQ-IR unit_dim must lie in Z^4, got {self.unit_dim}"
        if self.adj_lattice not in ("ADJ_VWAP", "RAW_LOB", "DIMLESS"):
            return False, f"PCQ-IR invalid adjustment tag '{self.adj_lattice}'"
        return True, "PCQ_IR_OK"


@dataclass(frozen=True)
class GapTicketSpec:
    """
    400-Token Subspace Residual GapTicket (Project V8 Closing Q30, Q35, Q48).
    """

    ticket_id: str
    target_residual_slice: str
    fwl_subspace_novelty: float = 0.85  # N_orth in [0, 1], Gate A requires >= 0.35
    egraph_structural_novelty: float = 0.80  # N_sem in [0, 1], Gate A requires >= 0.25
    candidate_primitives: Tuple[str, ...] = ()


class OnsLiveDecayBreaker:
    """
    Post-Admission Live Alpha Decay & Crowding Circuit Breaker (Project V8 Closing Q12, Q34).

    Monitors realized daily out-of-sample / live net residual IC or PnL stream r_1, r_2, ...
    of an admitted factor. Tests healthy null H_{0, alive}: E[r_t | F_{t-1}] >= mu_floor via
    decay betting martingale on (-r_t + mu_floor):
        M_t^decay = prod_{s=1}^t (1 + lambda_s^decay * (mu_floor - clip(r_s / scale_b, -1, 1)))
    Automatically retires factor (status = 'RETIRED_DECAY') at the first day tau where
    M_tau^decay >= 1 / alpha_decay (e.g. 20.0 for alpha_decay = 0.05), guaranteeing that any
    genuinely healthy factor (E[r_t] >= mu_floor) suffers false retirement with probability <= alpha_decay!
    """

    def __init__(
        self,
        alpha_decay: float = 0.05,
        mu_floor_norm: float = 0.0,
        scale_b: float = 0.05,
        lambda_max: float = 0.5,
    ) -> None:
        if not (0.0 < alpha_decay < 1.0):
            raise ValueError(f"alpha_decay must lie in (0, 1), got {alpha_decay}")
        self.alpha_decay = float(alpha_decay)
        self.retire_threshold = 1.0 / self.alpha_decay
        self.scale_b = float(scale_b)
        self.mu_floor_norm = float(mu_floor_norm)

        # Under H_{0, alive}: E[X_t] >= mu_floor_norm <=> E[-X_t] <= -mu_floor_norm
        self.decay_ons = OnsBettingProcess(
            delta_margin=-self.mu_floor_norm,
            lower=1.0,
            upper=1.0,
            lambda_max=lambda_max,
        )
        self.retired: bool = False
        self.retire_day: Optional[int] = None

    def reset(self) -> None:
        self.decay_ons.reset()
        self.retired = False
        self.retire_day = None

    def step_live_return(self, daily_residual_ic_or_pnl: float) -> Tuple[bool, float]:
        """Update live decay monitor with 1 trading day of realized net residual return/IC."""
        x_norm = min(1.0, max(-1.0, float(daily_residual_ic_or_pnl) / self.scale_b))
        wealth = self.decay_ons.step(-x_norm)
        if not self.retired and wealth >= self.retire_threshold:
            self.retired = True
            self.retire_day = self.decay_ons.t
        return self.retired, wealth

    def observe_stream(self, daily_series: Sequence[float] | np.ndarray) -> Tuple[bool, Optional[int], float]:
        """Run live decay monitor over a stream, stopping immediately upon retirement."""
        arr = np.asarray(daily_series, dtype=np.float64)
        for val in arr:
            retired, w = self.step_live_return(float(val))
            if retired:
                return True, self.retire_day, w
        return False, None, self.decay_ons.wealth


@dataclass
class QuantCandidateRecord:
    """Audit ledger entry for a Project V8 candidate factor evaluation."""

    candidate_id: str
    round_index: int
    pcq_valid: bool
    gate_a_novel: bool
    pace_decision: Optional[PaceDecision]
    fdr_step: Optional[OnlineFDRStepResult]
    admitted_to_pool: bool
    rejection_stage: str
    live_retired: bool = False
    live_retire_day: Optional[int] = None
    live_decay_wealth: float = 1.0


class QuantV8InfiniteDiscoveryGate:
    """
    End-to-End Project V8 Statistical Admission & Lifecycle Governance Engine.

    Combines:
      1. PCQ-IR static refinement check & Gate-A Tri-Space Novelty check (N_sem >= 0.25, N_orth >= 0.35).
      2. PACE Paired Betting-Martingale test on streaming OOS daily cross-sectional residual IC/PnL
         differences (T = 158..500 trading days) with early futility stopping.
      3. ADDIS 10,000-round Online FDR controller (spending 0.0 alpha-wealth on p_j > tau!)
         + optional cohort arbitrary-dependence e-BH / e-LOND verification.
      4. OnsLiveDecayBreaker automatic retirement for admitted factors that decay in live trading.
    """

    def __init__(
        self,
        fdr_alpha: float = 0.05,
        pace_alpha: float = 0.05,
        pace_beta_futility: float = 0.10,
        ic_scale_b: float = 0.06,
        delta_ic_margin: float = 0.0,
        delta_ic_min: float = 0.004,
        min_eval_days: int = 20,
        addis_tau: float = 0.50,
        addis_lam: float = 0.25,
        min_egraph_novelty: float = 0.25,
        min_fwl_novelty: float = 0.35,
        decay_alpha: float = 0.05,
    ) -> None:
        self.ic_scale_b = float(ic_scale_b)
        self.min_egraph_novelty = float(min_egraph_novelty)
        self.min_fwl_novelty = float(min_fwl_novelty)
        self.decay_alpha = float(decay_alpha)

        self.pace_gate = PaceMartingaleGate(
            PaceConfig(
                alpha=pace_alpha,
                beta_futility=pace_beta_futility,
                delta_margin=delta_ic_margin / ic_scale_b,
                delta_min=delta_ic_min / ic_scale_b,
                scale_b=ic_scale_b,
                lower_bound=1.0,
                upper_bound=1.0,
                lambda_max=0.5,
                min_samples=min_eval_days,
                futility_mode="both",
            )
        )
        self.addis_fdr = AddisOnlineFDR(
            alpha=fdr_alpha,
            tau=addis_tau,
            lam=addis_lam,
        )
        self.elond_fdr = ELondOnlineFDR(alpha=fdr_alpha)
        self.active_breakers: Dict[str, OnsLiveDecayBreaker] = {}
        self.ledger: List[QuantCandidateRecord] = []

    def evaluate_candidate(
        self,
        candidate_id: str,
        cand_daily_ic: Sequence[float] | np.ndarray,
        inc_daily_ic: Sequence[float] | np.ndarray,
        skill: Optional[ContractedSkillSpec] = None,
        ticket: Optional[GapTicketSpec] = None,
        require_both_pace_and_addis: bool = False,
    ) -> QuantCandidateRecord:
        """
        Evaluate a candidate factor over streaming OOS daily cross-sectional residual IC/PnL.
        Note:
          - Static PCQ-IR or Gate-A novelty failures are rejected BEFORE consuming backtest days
            or online FDR budget!
          - Valid candidates run PACE paired sequential evaluation, yielding stopped e-value M_tau
            and anytime-valid p-value p_j = min(1, 1 / max_{1<=s<=tau} M_s), which enters ADDIS.
        """
        round_idx = len(self.ledger) + 1

        if skill is not None:
            ok_pcq, reason_pcq = skill.verify_pcq_ir()
            if not ok_pcq:
                rec = QuantCandidateRecord(
                    candidate_id=candidate_id,
                    round_index=round_idx,
                    pcq_valid=False,
                    gate_a_novel=False,
                    pace_decision=None,
                    fdr_step=None,
                    admitted_to_pool=False,
                    rejection_stage=reason_pcq,
                )
                self.ledger.append(rec)
                return rec

        if ticket is not None:
            if (
                ticket.egraph_structural_novelty < self.min_egraph_novelty
                or ticket.fwl_subspace_novelty < self.min_fwl_novelty
            ):
                rec = QuantCandidateRecord(
                    candidate_id=candidate_id,
                    round_index=round_idx,
                    pcq_valid=True,
                    gate_a_novel=False,
                    pace_decision=None,
                    fdr_step=None,
                    admitted_to_pool=False,
                    rejection_stage="GATE_A_CLONE_FILTER",
                )
                self.ledger.append(rec)
                return rec

        # Couple PACE early-commit threshold directly to ADDIS predictable alpha_j = peek_next_alpha()
        # so genuine discoveries accumulate M_t >= 1/alpha_j before early-stopping!
        target_alpha_j = self.addis_fdr.peek_next_alpha()
        pace_dec = self.pace_gate.evaluate_paired(
            u_cand=cand_daily_ic,
            u_inc=inc_daily_ic,
            accept_alpha_override=target_alpha_j,
        )
        fdr_step = self.addis_fdr.step(pace_dec.anytime_p_value)
        self.elond_fdr.step_evalue(pace_dec.stopped_wealth)

        if require_both_pace_and_addis:
            admitted = pace_dec.accepted and fdr_step.rejected
        else:
            admitted = fdr_step.rejected

        if admitted:
            stage = "ADMITTED_ACTIVE"
            self.active_breakers[candidate_id] = OnsLiveDecayBreaker(
                alpha_decay=self.decay_alpha,
                mu_floor_norm=0.0,
                scale_b=self.ic_scale_b,
            )
        else:
            stage = f"REJECTED_{pace_dec.status}_ADDIS_p={pace_dec.anytime_p_value:.4f}"

        rec = QuantCandidateRecord(
            candidate_id=candidate_id,
            round_index=round_idx,
            pcq_valid=True,
            gate_a_novel=True,
            pace_decision=pace_dec,
            fdr_step=fdr_step,
            admitted_to_pool=admitted,
            rejection_stage=stage,
        )
        self.ledger.append(rec)
        return rec

    def monitor_live_factor(
        self,
        candidate_id: str,
        live_daily_residual_ic: Sequence[float] | np.ndarray,
    ) -> Tuple[bool, Optional[int], float]:
        """Feed live post-admission daily residual IC stream into OnsLiveDecayBreaker."""
        if candidate_id not in self.active_breakers:
            raise KeyError(f"Factor '{candidate_id}' is not in active admitted pool")
        breaker = self.active_breakers[candidate_id]
        retired, day, wealth = breaker.observe_stream(live_daily_residual_ic)
        if retired:
            del self.active_breakers[candidate_id]
        for rec in reversed(self.ledger):
            if rec.candidate_id == candidate_id:
                rec.live_retired = retired
                rec.live_retire_day = day
                rec.live_decay_wealth = wealth
                break
        return retired, day, wealth

    def audit_cohort_ebh(self, alpha: float = 0.05, selected_only: bool = False) -> EBHResult:
        """
        Run arbitrary-dependence batch e-BH across PACE-evaluated candidates in ledger.
        If selected_only=True, restricts cohort to non-discarded candidates (fdr_step.selected_s),
        matching Project V8 finalist cohort auditing.
        """
        eval_evalues = [
            rec.pace_decision.stopped_wealth
            for rec in self.ledger
            if rec.pace_decision is not None
            and (not selected_only or (rec.fdr_step is not None and rec.fdr_step.selected_s))
        ]
        return ebh_discoveries(eval_evalues, alpha=alpha)

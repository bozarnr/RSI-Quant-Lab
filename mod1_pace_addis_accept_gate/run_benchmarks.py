"""
Empirical Benchmark Suite for Batch 1 #1:
  - Experiment 1: 300-Generation Self-Evolution RSI Drift & P-Hacking Pathology (50 MC seeds)
                  Greedy vs Fixed-Horizon t-Test vs Peeking t-Test vs PACE Paired ONS Gate
  - Experiment 2: 10,000-Round Infinite-Horizon RSI Survival under 94% Conservative Nulls (50 MC seeds)
                  Bonferroni vs LORD++ vs ADDIS (tau=0.5, lambda=0.25)
  - Experiment 3: NPU 910B/950DT +-6% DVFS Thermal Drift Kernel Commit Benchmark
                  Sequential vs ABBA+Peeking vs ABBA+PACE vs ABBA+PACE+ADDIS
  - Experiment 4: Quant Project V8 Streaming OOS Residual IC Gate + OnsLiveDecayBreaker

Saves complete reproducible metrics to `artifacts/report.json`.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from src import (
    AddisOnlineFDR,
    AscendDVFSThermalSimulator,
    AscendInterleavedBenchGate,
    BonferroniOnlineFDR,
    ContractedSkillSpec,
    GapTicketSpec,
    GreedyAcceptGate,
    LordPlusPlusOnlineFDR,
    PaceConfig,
    PaceMartingaleGate,
    PeekingTTestGate,
    QuantV8InfiniteDiscoveryGate,
    compute_cann_bench_hap,
)


def run_experiment_1_pace_rsi_drift(
    n_seeds: int = 50,
    n_generations: int = 300,
    max_budget: int = 160,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """
    Experiment 1: 300-generation RSI loop across 50 Monte Carlo seeds.
    Proposal mixture:
      - 45% noisy zero-gain mutations (Delta = 0.0)
      - 45% slight harmful regressions (Delta ~ Unif(-0.105, -0.015))
      - 10% genuine improvements (Delta ~ Unif(+0.130, +0.200))
    Also evaluates a companion Pure-Null Drift Stress Test (50% Delta=0, 50% harmful).
    """
    t0 = time.perf_counter()

    greedy_gate = GreedyAcceptGate(delta_margin=0.0)
    fixed_t_gate = PeekingTTestGate(alpha=alpha, delta_margin=0.0, allow_peeking=False)
    peeking_t_gate = PeekingTTestGate(
        alpha=alpha, delta_margin=0.0, allow_peeking=True, min_samples=10, peek_every=5
    )
    pace_gate = PaceMartingaleGate(
        PaceConfig(
            alpha=alpha,
            beta_futility=0.10,
            delta_margin=0.0,
            delta_min=0.085,
            scale_b=1.0,
            lower_bound=1.0,
            upper_bound=1.0,
            lambda_max=0.5,
            min_samples=12,
            futility_mode="both",
        )
    )

    gates = {
        "Greedy_MeanUp": greedy_gate,
        "FixedHorizon_TTest": fixed_t_gate,
        "Peeking_TTest": peeking_t_gate,
        "PACE_Paired_ONS": pace_gate,
    }

    accum: Dict[str, Dict[str, List[float]]] = {
        name: {
            "fcr": [],
            "fpr_per_null": [],
            "harmful_commits": [],
            "false_commits": [],
            "true_commits": [],
            "tpr": [],
            "cum_true_gain": [],
            "samples_used": [],
            "samples_saved_pct": [],
            "pure_null_commits": [],
            "pure_null_drift": [],
        }
        for name in gates
    }

    obs_sigma = 0.36
    total_nominal_samples = float(n_generations * max_budget)

    for seed in range(n_seeds):
        rng = np.random.default_rng(10000 + seed)

        # Sample true improvement Delta_g for 300 generations: 90% <= 0, 10% > 0
        u_kind = rng.random(n_generations)
        true_deltas = np.zeros(n_generations, dtype=np.float64)
        harmful_mask = (u_kind >= 0.45) & (u_kind < 0.90)
        pos_mask = u_kind >= 0.90
        true_deltas[harmful_mask] = rng.uniform(-0.105, -0.015, size=int(np.sum(harmful_mask)))
        true_deltas[pos_mask] = rng.uniform(0.130, 0.200, size=int(np.sum(pos_mask)))

        # Pre-generate identical paired observation streams D_{g, 1..N_max} for fair comparison
        noise_mat = rng.normal(0.0, obs_sigma, size=(n_generations, max_budget))
        streams = np.clip(true_deltas[:, None] + noise_mat, -1.0, 1.0)

        n_null_props = int(np.sum(true_deltas <= 0.0))
        n_pos_props = int(np.sum(true_deltas > 0.0))

        for name, gate in gates.items():
            false_c = 0
            harmful_c = 0
            true_c = 0
            cum_gain = 0.0
            used_sum = 0

            for g in range(n_generations):
                dec = gate.evaluate_bounded_diffs(streams[g])
                used_sum += dec.samples_used
                if dec.accepted:
                    dg = float(true_deltas[g])
                    cum_gain += dg
                    if dg <= 0.0:
                        false_c += 1
                        if dg < 0.0:
                            harmful_c += 1
                    else:
                        true_c += 1

            tot_c = false_c + true_c
            fcr = float(false_c) / float(max(1, tot_c))
            fpr = float(false_c) / float(max(1, n_null_props))
            tpr = float(true_c) / float(max(1, n_pos_props))
            saved_pct = 100.0 * (1.0 - float(used_sum) / total_nominal_samples)

            accum[name]["fcr"].append(fcr)
            accum[name]["fpr_per_null"].append(fpr)
            accum[name]["harmful_commits"].append(float(harmful_c))
            accum[name]["false_commits"].append(float(false_c))
            accum[name]["true_commits"].append(float(true_c))
            accum[name]["tpr"].append(tpr)
            accum[name]["cum_true_gain"].append(cum_gain)
            accum[name]["samples_used"].append(float(used_sum))
            accum[name]["samples_saved_pct"].append(saved_pct)

        # Companion Pure-Null Stress Run (0% real gains: 50% zero, 50% slight regression)
        rng_null = np.random.default_rng(20000 + seed)
        null_deltas = np.zeros(n_generations, dtype=np.float64)
        reg_idx = rng_null.random(n_generations) >= 0.50
        null_deltas[reg_idx] = rng_null.uniform(-0.065, -0.010, size=int(np.sum(reg_idx)))
        null_streams = np.clip(
            null_deltas[:, None] + rng_null.normal(0.0, obs_sigma, size=(n_generations, max_budget)),
            -1.0,
            1.0,
        )
        for name, gate in gates.items():
            nc = 0
            ndrift = 0.0
            for g in range(n_generations):
                if gate.evaluate_bounded_diffs(null_streams[g]).accepted:
                    nc += 1
                    ndrift += float(null_deltas[g])
            accum[name]["pure_null_commits"].append(float(nc))
            accum[name]["pure_null_drift"].append(ndrift)

    summary_methods: Dict[str, Any] = {}
    for name, m in accum.items():
        summary_methods[name] = {
            "false_commit_rate_pct": round(100.0 * float(np.mean(m["fcr"])), 2),
            "per_null_fpr_pct": round(100.0 * float(np.mean(m["fpr_per_null"])), 2),
            "mean_false_commits": round(float(np.mean(m["false_commits"])), 2),
            "mean_harmful_commits": round(float(np.mean(m["harmful_commits"])), 2),
            "true_positive_retention_pct": round(100.0 * float(np.mean(m["tpr"])), 2),
            "final_cumulative_true_gain_mean": round(float(np.mean(m["cum_true_gain"])), 4),
            "final_cumulative_true_gain_std": round(float(np.std(m["cum_true_gain"], ddof=1)), 4),
            "eval_samples_saved_pct": round(float(np.mean(m["samples_saved_pct"])), 2),
            "mean_samples_used": round(float(np.mean(m["samples_used"])), 1),
            "pure_null_spurious_commits_mean": round(float(np.mean(m["pure_null_commits"])), 2),
            "pure_null_cumulative_drift_mean": round(float(np.mean(m["pure_null_drift"])), 4),
        }

    elapsed = time.perf_counter() - t0
    return {
        "config": {
            "n_seeds": n_seeds,
            "n_generations": n_generations,
            "max_budget_per_gen": max_budget,
            "alpha": alpha,
            "null_fraction": 0.90,
            "positive_fraction": 0.10,
            "runtime_sec": round(elapsed, 3),
        },
        "methods": summary_methods,
    }


def run_experiment_2_addis_infinite_horizon(
    n_seeds: int = 50,
    horizon: int = 10000,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """
    Experiment 2: 10,000-Round Infinite-Horizon RSI Survival across 50 Monte Carlo seeds.
    Stream mixture:
      - 94% conservative nulls: p_j ~ Beta(3, 1) (bad compiler configs / noise alpha factors)
      - 4% uniform boundary nulls: p_j ~ Unif(0, 1)
      - 2% true breakthroughs: one-sided z_j ~ N(3.75, 0.35^2)
    Compares Bonferroni vs LORD++ (no discarding) vs ADDIS (tau=0.5, lambda=0.25).
    """
    t0 = time.perf_counter()

    methods_factory = {
        "Bonferroni_Spending": lambda: BonferroniOnlineFDR(alpha=alpha, q=1.6),
        "LORD_PlusPlus": lambda: LordPlusPlusOnlineFDR(alpha=alpha, q=1.6),
        "ADDIS_Exact": lambda: AddisOnlineFDR(
            alpha=alpha, tau=0.50, lam=0.25, q=1.6, candidate_masking=False
        ),
        "ADDIS_CandidateMasked": lambda: AddisOnlineFDR(
            alpha=alpha, tau=0.50, lam=0.25, q=1.6, candidate_masking=True
        ),
    }

    stats: Dict[str, Dict[str, List[float]]] = {
        name: {
            "fdr": [],
            "overall_power": [],
            "early_power_1_2000": [],
            "late_power_8001_10000": [],
            "effective_counter_end": [],
            "late_mean_alpha": [],
        }
        for name in methods_factory
    }

    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    vec_erfc = np.vectorize(lambda z: 0.5 * math.erfc(float(z) * inv_sqrt2), otypes=[np.float64])

    for seed in range(n_seeds):
        rng = np.random.default_rng(30000 + seed)
        u_kind = rng.random(horizon)
        is_cons_null = u_kind < 0.94
        is_alt = u_kind >= 0.98

        p_stream = rng.uniform(0.0, 1.0, size=horizon)
        p_stream[is_cons_null] = rng.beta(3.0, 1.0, size=int(np.sum(is_cons_null)))
        z_breakthrough = rng.normal(4.10, 0.35, size=int(np.sum(is_alt)))
        p_stream[is_alt] = vec_erfc(z_breakthrough)

        early_sl = slice(0, 2000)
        late_sl = slice(8000, 10000)
        n_alt_all = max(1, int(np.sum(is_alt)))
        n_alt_early = max(1, int(np.sum(is_alt[early_sl])))
        n_alt_late = max(1, int(np.sum(is_alt[late_sl])))

        for name, factory in methods_factory.items():
            ctrl = factory()
            res = ctrl.run_stream(p_stream)
            rej = res.rejected

            n_rej = int(np.sum(rej))
            n_false = int(np.sum(rej & (~is_alt)))
            fdp = float(n_false) / float(max(1, n_rej))

            pow_all = float(np.sum(rej & is_alt)) / float(n_alt_all)
            pow_early = float(np.sum(rej[early_sl] & is_alt[early_sl])) / float(n_alt_early)
            pow_late = float(np.sum(rej[late_sl] & is_alt[late_sl])) / float(n_alt_late)

            stats[name]["fdr"].append(fdp)
            stats[name]["overall_power"].append(pow_all)
            stats[name]["early_power_1_2000"].append(pow_early)
            stats[name]["late_power_8001_10000"].append(pow_late)
            stats[name]["effective_counter_end"].append(float(res.counter_trace[-1]))
            stats[name]["late_mean_alpha"].append(float(np.mean(res.alpha_thresholds[late_sl])))

    summary: Dict[str, Any] = {}
    for name, s in stats.items():
        early_m = float(np.mean(s["early_power_1_2000"]))
        late_m = float(np.mean(s["late_power_8001_10000"]))
        summary[name] = {
            "empirical_fdr": round(float(np.mean(s["fdr"])), 5),
            "overall_power_pct": round(100.0 * float(np.mean(s["overall_power"])), 2),
            "early_power_1_2000_pct": round(100.0 * early_m, 2),
            "late_power_8001_10000_pct": round(100.0 * late_m, 2),
            "late_vs_early_retention_pct": round(100.0 * (late_m / max(early_m, 1e-9)), 2),
            "mean_effective_counter_at_10000": round(float(np.mean(s["effective_counter_end"])), 1),
            "mean_late_stage_alpha_threshold": float(f"{np.mean(s['late_mean_alpha']):.3e}"),
        }

    elapsed = time.perf_counter() - t0
    return {
        "config": {
            "n_seeds": n_seeds,
            "horizon": horizon,
            "alpha": alpha,
            "conservative_null_beta31_frac": 0.94,
            "uniform_null_frac": 0.04,
            "true_breakthrough_frac": 0.02,
            "addis_tau": 0.50,
            "addis_lambda": 0.25,
            "runtime_sec": round(elapsed, 3),
        },
        "methods": summary,
    }


def run_experiment_3_ascend_dvfs_gate(
    n_seeds: int = 20,
    n_commits_per_seed: int = 250,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """
    Experiment 3: NPU 910B/950DT +-6% DVFS Sinusoidal + AR(1) Thermal Drift Benchmark.
    Evaluates 20 seeds x 250 kernel mutations = 5,000 kernel commit decisions:
      - 85% zero-speedup or slight latency regressions (speedup in [-0.015, 0.000])
      - 15% genuine PANKO / KernelAgent-CAKE tiling speedups (speedup in [+0.030, +0.065])
    """
    t0 = time.perf_counter()

    protocols = [
        "Sequential_Naive_TTest",
        "ABBA_L2Flush_PeekingTTest",
        "ABBA_L2Flush_PACE",
        "ABBA_L2Flush_PACE_ADDIS",
    ]
    metrics: Dict[str, Dict[str, List[float]]] = {
        p: {
            "fcr": [],
            "fpr_per_null": [],
            "tpr": [],
            "hw_runs_saved_pct": [],
            "true_hap_gain_per_commit": [],
        }
        for p in protocols
    }

    t_inc_base = 100.0
    t_hw_roof = 40.0
    base_hap = compute_cann_bench_hap(t_inc_base, t_inc_base, t_hw_roof)
    assert base_hap is not None

    for seed in range(n_seeds):
        rng_prop = np.random.default_rng(50000 + seed)
        u_type = rng_prop.random(n_commits_per_seed)
        is_pos = u_type >= 0.85
        is_reg = (u_type >= 0.45) & (u_type < 0.85)

        true_rel_speedup = np.zeros(n_commits_per_seed, dtype=np.float64)
        true_rel_speedup[is_reg] = rng_prop.uniform(-0.015, -0.002, size=int(np.sum(is_reg)))
        true_rel_speedup[is_pos] = rng_prop.uniform(0.032, 0.065, size=int(np.sum(is_pos)))
        true_cand_lat = t_inc_base * (1.0 - true_rel_speedup)

        n_null = int(np.sum(~is_pos))
        n_pos = int(np.sum(is_pos))

        for proto in protocols:
            sim = AscendDVFSThermalSimulator(
                rng=np.random.default_rng(60000 + seed),
                sin_amplitude=0.042,
                sin_period_slots=90.0,
                ar1_rho=0.95,
                ar1_sigma=0.007,
                max_clock_drift=0.06,
                jitter_rel_std=0.008,
                unflushed_l2_bias=0.012,
            )
            gate = AscendInterleavedBenchGate(
                min_speedup_margin=0.005,
                worthwhile_speedup_min=0.018,
                speedup_clip_scale=0.10,
                alpha=alpha,
                beta_futility=0.10,
                min_blocks=6,
                use_addis_fdr=(proto == "ABBA_L2Flush_PACE_ADDIS"),
            )

            false_c = 0
            true_c = 0
            hw_used_tot = 0
            hw_max_tot = 0
            hap_deltas: List[float] = []

            for k in range(n_commits_per_seed):
                t_cand = float(true_cand_lat[k])
                if proto == "Sequential_Naive_TTest":
                    rep = gate.evaluate_sequential_naive(
                        sim, t_inc_base, t_cand, t_hw_roofline_us=t_hw_roof, runs_per_kernel=130, alpha=alpha
                    )
                elif proto == "ABBA_L2Flush_PeekingTTest":
                    rep = gate.evaluate_abba_peeking_ttest(
                        sim, t_inc_base, t_cand, t_hw_roofline_us=t_hw_roof, max_blocks=65, alpha=alpha
                    )
                else:
                    rep = gate.evaluate_abba_pace(
                        sim, t_inc_base, t_cand, t_hw_roofline_us=t_hw_roof, max_blocks=65
                    )

                hw_used_tot += rep.hardware_runs_used
                hw_max_tot += rep.max_hardware_runs
                if rep.committed:
                    true_hap = compute_cann_bench_hap(t_cand, t_inc_base, t_hw_roof)
                    if true_hap is not None:
                        hap_deltas.append(true_hap - base_hap)
                    if bool(is_pos[k]):
                        true_c += 1
                    else:
                        false_c += 1

            tot_c = false_c + true_c
            metrics[proto]["fcr"].append(float(false_c) / float(max(1, tot_c)))
            metrics[proto]["fpr_per_null"].append(float(false_c) / float(max(1, n_null)))
            metrics[proto]["tpr"].append(float(true_c) / float(max(1, n_pos)))
            metrics[proto]["hw_runs_saved_pct"].append(
                100.0 * (1.0 - float(hw_used_tot) / float(max(1, hw_max_tot)))
            )
            metrics[proto]["true_hap_gain_per_commit"].append(
                float(np.mean(hap_deltas)) if hap_deltas else 0.0
            )

    summary: Dict[str, Any] = {}
    for proto, m in metrics.items():
        summary[proto] = {
            "false_commit_rate_pct": round(100.0 * float(np.mean(m["fcr"])), 2),
            "per_null_fpr_pct": round(100.0 * float(np.mean(m["fpr_per_null"])), 2),
            "true_speedup_retention_pct": round(100.0 * float(np.mean(m["tpr"])), 2),
            "hardware_runs_saved_pct": round(float(np.mean(m["hw_runs_saved_pct"])), 2),
            "mean_true_hap_delta_of_commits": round(float(np.mean(m["true_hap_gain_per_commit"])), 5),
        }

    elapsed = time.perf_counter() - t0
    return {
        "config": {
            "n_seeds": n_seeds,
            "n_commits_per_seed": n_commits_per_seed,
            "total_kernel_trials": n_seeds * n_commits_per_seed,
            "max_clock_drift_pct": 6.0,
            "baseline_latency_us": t_inc_base,
            "hw_roofline_us": t_hw_roof,
            "runtime_sec": round(elapsed, 3),
        },
        "protocols": summary,
    }


def run_experiment_4_quant_v8_lifecycle(
    n_seeds: int = 20,
    n_candidates: int = 300,
    oos_days: int = 252,
) -> Dict[str, Any]:
    """
    Experiment 4: Quant Project V8 Streaming OOS Factor Gate + OnsLiveDecayBreaker Verification.
    """
    t0 = time.perf_counter()
    fdr_list: List[float] = []
    tpr_list: List[float] = []
    days_saved_pct_list: List[float] = []
    zero_wealth_discard_rates: List[float] = []
    decay_detect_days: List[float] = []
    healthy_survival_rates: List[float] = []

    for seed in range(n_seeds):
        rng = np.random.default_rng(70000 + seed)
        v8 = QuantV8InfiniteDiscoveryGate(
            fdr_alpha=0.05,
            pace_alpha=0.05,
            pace_beta_futility=0.10,
            ic_scale_b=0.06,
            delta_ic_margin=0.0,
            delta_ic_min=0.005,
            min_eval_days=20,
            decay_alpha=0.05,
        )
        inc_ic = rng.normal(0.010, 0.025, size=oos_days)

        false_adm = 0
        true_adm = 0
        n_pos = 0
        days_used = 0
        admitted_ids: List[str] = []

        for c_idx in range(n_candidates):
            u = rng.random()
            is_true = u >= 0.94
            if is_true:
                n_pos += 1
                delta_ic = rng.uniform(0.015, 0.024)
            else:
                delta_ic = rng.uniform(-0.009, 0.000)

            cand_ic = inc_ic + rng.normal(delta_ic, 0.018, size=oos_days)
            cid = f"S{seed}_F{c_idx}"
            rec = v8.evaluate_candidate(
                candidate_id=cid,
                cand_daily_ic=cand_ic,
                inc_daily_ic=inc_ic,
                skill=ContractedSkillSpec(f"Skill_{c_idx}", delta_lag_days=0, arrival_clock_hhmm=1500),
                ticket=GapTicketSpec(f"Gap_{c_idx}", "HighVol_MidCap", fwl_subspace_novelty=0.82, egraph_structural_novelty=0.75),
            )
            assert rec.pace_decision is not None
            days_used += rec.pace_decision.samples_used
            if rec.admitted_to_pool:
                admitted_ids.append(cid)
                if is_true:
                    true_adm += 1
                else:
                    false_adm += 1

        tot_adm = false_adm + true_adm
        fdr_list.append(float(false_adm) / float(max(1, tot_adm)))
        tpr_list.append(float(true_adm) / float(max(1, n_pos)))
        days_saved_pct_list.append(100.0 * (1.0 - float(days_used) / float(n_candidates * oos_days)))
        n_discarded = sum(
            1 for r in v8.ledger if r.fdr_step is not None and not r.fdr_step.selected_s
        )
        zero_wealth_discard_rates.append(float(n_discarded) / float(n_candidates))

        # Post-admission live monitoring: half experience crowding decay (-0.014/day), half stay healthy (+0.006/day)
        healthy_total = 0
        healthy_survived = 0
        for idx_a, cid in enumerate(admitted_ids):
            if idx_a % 2 == 0:
                live_ic = rng.normal(-0.014, 0.020, size=180)
                retired, r_day, _ = v8.monitor_live_factor(cid, live_ic)
                if retired and r_day is not None:
                    decay_detect_days.append(float(r_day))
            else:
                healthy_total += 1
                live_ic = rng.normal(0.006, 0.020, size=180)
                retired, _, _ = v8.monitor_live_factor(cid, live_ic)
                if not retired:
                    healthy_survived += 1
        if healthy_total > 0:
            healthy_survival_rates.append(float(healthy_survived) / float(healthy_total))

    elapsed = time.perf_counter() - t0
    return {
        "config": {
            "n_seeds": n_seeds,
            "n_candidates_per_seed": n_candidates,
            "oos_days": oos_days,
            "runtime_sec": round(elapsed, 3),
        },
        "metrics": {
            "empirical_admission_fdr": round(float(np.mean(fdr_list)), 5),
            "true_alpha_discovery_power_pct": round(100.0 * float(np.mean(tpr_list)), 2),
            "backtest_days_saved_pct": round(float(np.mean(days_saved_pct_list)), 2),
            "addis_zero_wealth_discard_rate_pct": round(
                100.0 * float(np.mean(zero_wealth_discard_rates)), 2
            ),
            "mean_live_decay_retirement_days": round(float(np.mean(decay_detect_days)), 2),
            "healthy_live_factor_survival_pct": round(100.0 * float(np.mean(healthy_survival_rates)), 2),
        },
    }


def _print_summary_tables(report: Dict[str, Any]) -> None:
    print("=" * 98)
    print("BATCH 1 #1 BENCHMARK REPORT: PACE (arXiv:2606.08106) + ADDIS (NeurIPS 2019) + e-BH + DUAL ADAPTERS")
    print("=" * 98)

    print("\n[Experiment 1] 300-Generation Self-Evolution RSI Loop (50 Seeds, 90% Null/Harmful, 10% Gain)")
    print("-" * 98)
    print(
        f"{'Method':<22} | {'FCR (%)':>8} | {'Null FPR%':>9} | {'TPR (%)':>8} | "
        f"{'Cum True Gain':>14} | {'Null Drift':>10} | {'Saved (%)':>9}"
    )
    print("-" * 98)
    for name, m in report["experiment_1_pace_rsi_drift"]["methods"].items():
        gain_str = f"{m['final_cumulative_true_gain_mean']:+.3f} +- {m['final_cumulative_true_gain_std']:.2f}"
        print(
            f"{name:<22} | {m['false_commit_rate_pct']:>8.2f} | {m['per_null_fpr_pct']:>9.2f} | "
            f"{m['true_positive_retention_pct']:>8.2f} | {gain_str:>14} | "
            f"{m['pure_null_cumulative_drift_mean']:>+10.4f} | {m['eval_samples_saved_pct']:>9.2f}"
        )

    print("\n[Experiment 2] 10,000-Round Infinite-Horizon RSI Survival (50 Seeds, 94% Beta(3,1) Nulls)")
    print("-" * 98)
    print(
        f"{'Online FDR Method':<24} | {'Emp FDR':>8} | {'Early 1..2k%':>12} | "
        f"{'Late 8k..10k%':>13} | {'Retention%':>10} | {'Eff Clock':>9}"
    )
    print("-" * 98)
    for name, m in report["experiment_2_addis_infinite_horizon"]["methods"].items():
        print(
            f"{name:<24} | {m['empirical_fdr']:>8.5f} | {m['early_power_1_2000_pct']:>12.2f} | "
            f"{m['late_power_8001_10000_pct']:>13.2f} | {m['late_vs_early_retention_pct']:>10.2f} | "
            f"{m['mean_effective_counter_at_10000']:>9.1f}"
        )

    print("\n[Experiment 3] Ascend 910B/950 +-6% DVFS Thermal Drift Kernel Gate (5,000 Commit Trials)")
    print("-" * 98)
    print(
        f"{'Timing & Gate Protocol':<26} | {'FCR (%)':>8} | {'Null FPR%':>9} | "
        f"{'Speedup TPR%':>12} | {'HAP Lift':>10} | {'Runs Saved%':>11}"
    )
    print("-" * 98)
    for name, m in report["experiment_3_ascend_dvfs_thermal_drift"]["protocols"].items():
        print(
            f"{name:<26} | {m['false_commit_rate_pct']:>8.2f} | {m['per_null_fpr_pct']:>9.2f} | "
            f"{m['true_speedup_retention_pct']:>12.2f} | {m['mean_true_hap_delta_of_commits']:>+10.5f} | "
            f"{m['hardware_runs_saved_pct']:>11.2f}"
        )

    q_m = report["experiment_4_quant_v8_lifecycle"]["metrics"]
    print("\n[Experiment 4] Quant Project V8 Streaming OOS Admission + OnsLiveDecayBreaker")
    print("-" * 98)
    print(
        f"Admission FDR: {q_m['empirical_admission_fdr']:.5f} (<= 0.05) | "
        f"Discovery Power: {q_m['true_alpha_discovery_power_pct']:.2f}% | "
        f"Backtest Days Saved: {q_m['backtest_days_saved_pct']:.2f}% | "
        f"Mean Decay Retire Day: {q_m['mean_live_decay_retirement_days']:.1f}d | "
        f"Healthy Survival: {q_m['healthy_live_factor_survival_pct']:.2f}%"
    )
    print("=" * 98)


def main() -> None:
    overall_t0 = time.perf_counter()
    exp1 = run_experiment_1_pace_rsi_drift(n_seeds=50, n_generations=300, max_budget=160, alpha=0.05)
    exp2 = run_experiment_2_addis_infinite_horizon(n_seeds=50, horizon=10000, alpha=0.05)
    exp3 = run_experiment_3_ascend_dvfs_gate(n_seeds=20, n_commits_per_seed=250, alpha=0.05)
    exp4 = run_experiment_4_quant_v8_lifecycle(n_seeds=20, n_candidates=300, oos_days=252)

    report = {
        "module": "mod1_pace_addis_accept_gate",
        "papers_reproduced": [
            "PACE: Anytime-Valid Acceptance Tests for Self-Evolving Agents (Shawn, arXiv:2606.08106)",
            "ADDIS: Adaptive Discarding Algorithm for Online FDR Control with Conservative Nulls (Tian & Ramdas, NeurIPS 2019)",
            "Estimating Means of Bounded Random Variables by Betting (Waudby-Smith & Ramdas, JRSSB 2024)",
            "False Discovery Rate Control with E-Values / e-BH (Wang & Ramdas, JRSSB 2022)",
            "Online Multiple Testing with E-Values / e-LOND (Xu & Ramdas, AISTATS 2024)",
        ],
        "total_benchmark_runtime_sec": round(time.perf_counter() - overall_t0, 3),
        "experiment_1_pace_rsi_drift": exp1,
        "experiment_2_addis_infinite_horizon": exp2,
        "experiment_3_ascend_dvfs_thermal_drift": exp3,
        "experiment_4_quant_v8_lifecycle": exp4,
    }

    _print_summary_tables(report)

    out_path = Path(__file__).resolve().parent / "artifacts" / "report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved structured benchmark report to: {out_path}")


if __name__ == "__main__":
    main()

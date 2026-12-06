"""
run_benchmarks.py
=================
Executes all controlled empirical ablations for Module 6 on RTX 5070 Ti CUDA GPU
(strictly < 80 MB VRAM via `torch.cuda.set_per_process_memory_fraction(0.05)`)
and writes reproducible results to `artifacts/report.json`.

Experiments:
  1. Experiment 1 (Sparse MoE RLVR on CUDA GPU):
     `Vanilla GRPO` vs `Unified ATRL + Kevin + Dr.GRPO + GSPO + TRLOO + AZR`
     on a 3-turn profiler-guided configuration synthesis POMDP.
  2. Experiment 2 (Adversarial Self-Play Process Critic on CUDA GPU):
     `Static Shallow Rule Critic` vs `SPC` across 3 minimax self-play rounds on
     subtle Ascend 950 sync/L2-flush hacks and subtle Quant 14:57/split/survivorship leaks.
  3. Experiment 3 (`CloudMatrix384 + MC2` Exact Branch-and-Bound Solver + `Trace` DAG Slicer):
     `Static Manual Heuristic Config` vs `Exact CloudMatrix384 + MC2 Configurator` across
     Prefill-heavy, Balanced, and Decode-heavy DeepSeek-V3/Pangu-MoE 671B serving workloads,
     plus `Trace / OptoPrime` backward DAG credit attribution vs terminal-log heuristics.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict

import torch

from src.dual_use_adapters import (
    AscendCANNRLVRConfigAdapter,
    GapTicketSpec,
    QuantProjectV8RSIAdapter,
)
from src.moe_rlvr_trainer_gpu import run_moe_rlvr_ablation_gpu, setup_courteous_cuda_device
from src.spc_adversarial_critic import SneakyBugCatalog, run_spc_self_play_benchmark
from src.trace_credit_and_cm384_solver import (
    TrafficProfile,
    run_cm384_mc2_benchmark,
    run_trace_credit_benchmark,
    simulate_workflow_execution,
)
import numpy as np


def print_banner(title: str) -> None:
    line = "=" * 88
    print(f"\n{line}\n{title}\n{line}")


def main() -> None:
    t0 = time.perf_counter()
    device = setup_courteous_cuda_device(prefer_cuda=True, max_vram_fraction=0.05)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU_Fallback"

    print_banner(
        f"MOD6 FRONTIER BENCHMARK SUITE | Device: {device} ({gpu_name}) | VRAM Cap: <= 5% (< 80 MB)"
    )

    # -----------------------------------------------------------------------
    # Experiment 1: Vanilla GRPO vs Dr.GRPO + GSPO + ATRL + Kevin + TRLOO
    # -----------------------------------------------------------------------
    t_exp1 = time.perf_counter()
    exp1 = run_moe_rlvr_ablation_gpu(seed=2026, outer_steps=64, prefer_cuda=True)
    exp1_sec = round(time.perf_counter() - t_exp1, 2)

    v_m = exp1["vanilla_grpo"]
    u_m = exp1["unified_atrl_drgrpo_gspo"]
    d_1 = exp1["comparative_deltas"]

    print_banner("EXPERIMENT 1: Sparse MoE (8E, Top-2) 3-Turn Profiler RLVR on GPU")
    print(
        f"{'Metric':<42} | {'Vanilla GRPO':>16} | {'ATRL+Dr.GRPO+GSPO':>18}"
    )
    print("-" * 84)
    print(
        f"{'Importance-Ratio Variance (Off-Policy MoE)':<42} | "
        f"{v_m['mean_importance_ratio_variance']:>16.6f} | "
        f"{u_m['mean_importance_ratio_variance']:>18.6f}"
    )
    print(
        f"{'Max Off-Policy Ratio Spike':<42} | "
        f"{v_m['max_importance_ratio_spike']:>16.4f} | "
        f"{u_m['max_importance_ratio_spike']:>18.4f}"
    )
    print(
        f"{'Wrong-Trajectory Length Drift (Tokens)':<42} | "
        f"{v_m['wrong_length_drift_tokens']:>+16.3f} | "
        f"{u_m['wrong_length_drift_tokens']:>+18.3f}"
    )
    print(
        f"{'Late-Turn Prompt Context Length (Tokens)':<42} | "
        f"{v_m['mean_late_turn_context_tokens']:>16.2f} | "
        f"{u_m['mean_late_turn_context_tokens']:>18.2f}"
    )
    print(
        f"{'Final Multi-Turn Task Solve Rate':<42} | "
        f"{100.0 * v_m['final_solve_rate']:>15.2f}% | "
        f"{100.0 * u_m['final_solve_rate']:>17.2f}%"
    )
    print("-" * 84)
    print(
        f"-> Variance Reduction: {d_1['importance_ratio_variance_reduction_x']:.2f}x | "
        f"Solve Gain: +{100.0 * d_1['solve_rate_gain_abs']:.2f} pp | "
        f"Peak CUDA VRAM: {exp1['peak_vram_mb']:.2f} MB ({exp1_sec}s)"
    )

    # -----------------------------------------------------------------------
    # Experiment 2: SPC Self-Play Critic vs Static Rule / Shallow Critic
    # -----------------------------------------------------------------------
    t_exp2 = time.perf_counter()
    exp2 = run_spc_self_play_benchmark(seed=2026, prefer_cuda=True)
    exp2_sec = round(time.perf_counter() - t_exp2, 2)

    st_m = exp2["static_shallow_critic"]
    r1_m = exp2["spc_rounds"]["round_1"]
    r2_m = exp2["spc_rounds"]["round_2"]
    r3_m = exp2["spc_rounds"]["round_3"]

    print_banner("EXPERIMENT 2: SPC Adversarial Self-Play Process Critic (Ascend + Quant)")
    print(
        f"{'Critic Variant':<28} | {'Step-Loc Acc':>13} | {'Subtle Recall':>14} | "
        f"{'Ascend Loc':>11} | {'Quant Loc':>10} | {'Clean FPR':>9}"
    )
    print("-" * 98)
    for label, m in [
        ("Static Shallow Critic", st_m),
        ("SPC Self-Play Round 1", r1_m),
        ("SPC Self-Play Round 2", r2_m),
        ("SPC Self-Play Round 3", r3_m),
    ]:
        print(
            f"{label:<28} | "
            f"{100.0 * m['subtle_step_localization_acc']:>12.2f}% | "
            f"{100.0 * m['subtle_bug_detection_recall']:>13.2f}% | "
            f"{100.0 * m['ascend_subtle_step_localization_acc']:>10.2f}% | "
            f"{100.0 * m['quant_subtle_step_localization_acc']:>9.2f}% | "
            f"{100.0 * m['clean_false_positive_rate']:>8.2f}%"
        )

    # -----------------------------------------------------------------------
    # Experiment 3: CloudMatrix384 + MC2 Exact Solver & Trace Credit Slicer
    # -----------------------------------------------------------------------
    t_exp3 = time.perf_counter()
    exp3_cm384 = run_cm384_mc2_benchmark()
    exp3_trace = run_trace_credit_benchmark(seed=2026, n_cases=120)
    exp3_sec = round(time.perf_counter() - t_exp3, 2)

    print_banner("EXPERIMENT 3A: CloudMatrix384 (950PR/950DT) + MC2 Exact Configurator")
    print(
        f"{'Workload':<24} | {'Manual Goodput':>15} | {'Exact Goodput':>15} | "
        f"{'Speedup':>8} | {'MC2 Comm Red.':>14} | {'Exact SLO'}"
    )
    print("-" * 96)
    for wl_name, w_data in exp3_cm384["workloads"].items():
        m_gp = w_data["static_manual"]["goodput_tok_s_npu"]
        e_gp = w_data["exact_cm384_mc2_solver"]["goodput_tok_s_npu"]
        sp = w_data["goodput_speedup_x"]
        cr = w_data["exposed_comm_reduction_pct"]
        slo_ok = w_data["exact_cm384_mc2_solver"]["slo_satisfied"]
        print(
            f"{wl_name:<24} | {m_gp:>11.2f} t/s | {e_gp:>11.2f} t/s | "
            f"{sp:>7.2f}x | {cr:>12.2f}% | {str(slo_ok):>9}"
        )
    print("-" * 96)
    print(
        f"-> Geomean Goodput Gain: {exp3_cm384['summary']['geomean_goodput_speedup_x']:.3f}x | "
        f"Mean MC2 Exposed Latency Reduction: {exp3_cm384['summary']['mean_exposed_comm_reduction_pct']:.2f}%"
    )

    print_banner("EXPERIMENT 3B: Trace / OptoPrime Backward Execution-DAG Credit Slicer")
    print(
        f"Trace/OptoPrime Root-Cause Attribution Acc : {100.0 * exp3_trace['trace_optoprime_attribution_acc']:.2f}%\n"
        f"Terminal-Symptom Heuristic Baseline Acc    : {100.0 * exp3_trace['terminal_symptom_baseline_acc']:.2f}%\n"
        f"Dead/Unconsumed Skill Branch Pruning Rate  : {100.0 * exp3_trace['dead_branch_pruning_rate']:.2f}%"
    )

    # -----------------------------------------------------------------------
    # Dual-Use Adapter End-to-End Verification Telemetry
    # -----------------------------------------------------------------------
    ascend_adapter = AscendCANNRLVRConfigAdapter()
    hap_demo = ascend_adapter.compute_cann_bench_hap_score(
        t_cand_us=46.0, t_baseline_us=120.0, t_hw_roofline_us=40.0
    )
    cm_manifest = ascend_adapter.export_mindie_cm384_serving_manifest(
        TrafficProfile("Balanced_4K_1K", isl=4096, osl=1024, target_qps=36.0)
    )

    quant_adapter = QuantProjectV8RSIAdapter()
    rng = np.random.default_rng(2026)
    oos_strong = rng.normal(loc=0.065, scale=0.09, size=180)
    wealth_strong = quant_adapter.compute_betting_eprocess_wealth(oos_strong)
    clean_q = SneakyBugCatalog.sample_clean_trace("quant", rng)
    wf_dag = simulate_workflow_execution("Inner_Hyperparams", rng)
    v8_audit = quant_adapter.audit_and_attribute_v8_candidate(
        ticket=GapTicketSpec("GAP-V8-042", "HighVol_LOB_Cancel", 5, 0.84, ("lob_cancel_skew",)),
        pcq_ir_trace=clean_q,
        workflow_dag=wf_dag,
        oos_ic_perp=oos_strong,
        alpha_fdr=0.05,
    )

    overall_peak_vram_mb = (
        round(float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)), 3)
        if device.type == "cuda"
        else 0.0
    )
    total_wall_sec = round(time.perf_counter() - t0, 2)

    report: Dict[str, object] = {
        "module": "mod6_rlvr_kevin_atrl_azr_spc",
        "runtime_environment": {
            "device": str(device),
            "gpu_name": gpu_name,
            "pytorch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "overall_peak_vram_mb": overall_peak_vram_mb,
            "courtesy_vram_limit_mb": 80.0,
            "total_benchmark_wall_seconds": total_wall_sec,
            "exp_durations_sec": {"exp1": exp1_sec, "exp2": exp2_sec, "exp3": exp3_sec},
        },
        "experiment_1_moe_rlvr_gpu": exp1,
        "experiment_2_spc_self_play": exp2,
        "experiment_3_cm384_mc2_solver": exp3_cm384,
        "experiment_3b_trace_dag_credit": exp3_trace,
        "dual_use_adapter_checks": {
            "ascend_cann_hap_sample": hap_demo,
            "ascend_mindie_manifest_verified_slo": cm_manifest["verified_slo_metrics"],
            "quant_v8_strong_alpha_terminal_e_wealth": round(float(wealth_strong[-1]), 4),
            "quant_v8_closed_loop_audit": v8_audit,
        },
    }

    artifacts_dir = Path(__file__).resolve().parent / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    report_path = artifacts_dir / "report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print_banner(
        f"ALL BENCHMARKS COMPLETE in {total_wall_sec}s | Peak CUDA VRAM: {overall_peak_vram_mb:.2f} MB | Saved -> {report_path}"
    )


if __name__ == "__main__":
    main()

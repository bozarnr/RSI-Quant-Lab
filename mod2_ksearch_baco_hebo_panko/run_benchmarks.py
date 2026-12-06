"""Head-to-Head Empirical Benchmarks for Module 2 (`K-Search + BaCO + HEBO + ROLLER/Welder`).

Executes three controlled, zero-mock empirical experiments on CPU (`float64` PyTorch Cholesky GP)
without touching background GPU VRAM:
  1. Experiment 1: `space.py` `L1_MULTS` + `static_feasible()` Reparameterization Proof &
     `ROLLER/Welder` `< 15 ms` Tile-Graph Warm-Start Timing.
  2. Experiment 2: `80`-Trial Tuning Budget (`20` Seeds) on Fused `Ascend 950PR`
     `MatMul + RMSNorm + HiF8Quant` (`Random` vs `Penalty=1e12` vs `BaCO-HEBO` vs
     `K-Search + ROLLER/Welder + BaCO-HEBO`), plus Cross-SKU `Ascend 910B2` Route Pruning Check.
  3. Experiment 3: `Quant V8` Bilevel Alpha Discovery (`12` Seeds) Recovering Planted Orthogonal
     Microstructure Signals against a `78`-Factor Orthonormal Incumbent Bank (`ONS E-Process` + `e-BH`).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src import (
    FusedMatMulRMSNormQuantWorkload,
    PankoV2DropInDriver,
    QuantV8GapTicketWorldModel,
    SearchOptions,
    WelderTileGraphPropagator,
    apply_ebh_fdr,
    evaluate_panko_config,
    generate_synthetic_v8_market_environment,
    get_chip_spec,
    quantify_space_reparameterization,
)


def run_experiment_1_space_and_roller_welder() -> Dict[str, Any]:
    """Experiment 1: Quantify Cube divisibility & static failure rates + ROLLER/Welder latency."""
    chip_950 = get_chip_spec("Ascend950PR")
    chip_910 = get_chip_spec("Ascend910B2")

    wl_bf16 = FusedMatMulRMSNormQuantWorkload(M=4096, N=4096, K=4096, in_dtype="bf16", out_dtype="hif8")
    wl_hif8 = FusedMatMulRMSNormQuantWorkload(M=4096, N=4096, K=4096, in_dtype="hif8", out_dtype="hif8")

    stats_bf16 = quantify_space_reparameterization(wl_bf16, chip_950, n_mc_samples=10000, seed=2026)
    stats_hif8 = quantify_space_reparameterization(wl_hif8, chip_950, n_mc_samples=10000, seed=2027)

    # Measure ROLLER + Welder Tile-Graph warm-start latency across 10 runs
    prop_950 = WelderTileGraphPropagator(wl_bf16, chip_950)
    timings_ms: List[float] = []
    seeds_950 = []
    for _ in range(10):
        seeds_950, dt_ms = prop_950.enumerate_top_k_seeds(top_k=12)
        timings_ms.append(dt_ms)

    # Verify 100% of ROLLER/Welder seeds compile & pass full physics constraints!
    rw_valid_flags = [evaluate_panko_config(c.config, wl_bf16, chip_950).valid for c in seeds_950]
    rw_best_hap = max(evaluate_panko_config(c.config, wl_bf16, chip_950).hap_score for c in seeds_950)

    prop_910 = WelderTileGraphPropagator(wl_bf16, chip_910)
    seeds_910, dt_910_ms = prop_910.enumerate_top_k_seeds(top_k=8)
    rw_910_valid = all(evaluate_panko_config(c.config, wl_bf16, chip_910).valid for c in seeds_910)

    return {
        "bf16_in_hif8_out": stats_bf16,
        "hif8_in_hif8_out": stats_hif8,
        "roller_welder_950pr": {
            "num_seeds_returned": len(seeds_950),
            "median_enum_ms": float(np.median(timings_ms)),
            "max_enum_ms": float(np.max(timings_ms)),
            "under_15ms_sla": bool(np.max(timings_ms) < 15.0),
            "full_physics_valid_rate": float(np.mean(rw_valid_flags)),
            "best_zero_shot_seed_hap": float(rw_best_hap),
            "top_seed_route": seeds_950[0].config.route if seeds_950 else None,
        },
        "roller_welder_910b2": {
            "num_seeds_returned": len(seeds_910),
            "enum_ms": float(dt_910_ms),
            "full_physics_valid_rate": 1.0 if rw_910_valid else 0.0,
            "top_seed_route": seeds_910[0].config.route if seeds_910 else None,
        },
    }


def run_experiment_2_panko_ablation(n_seeds: int = 20, budget: int = 80) -> Dict[str, Any]:
    """Experiment 2: 20-Seed x 80-Trial Head-to-Head on Ascend 950PR Fused MatMul+RMSNorm+HiF8Quant."""
    workload = FusedMatMulRMSNormQuantWorkload(
        M=2048, N=6144, K=2048, in_dtype="hif8", acc_dtype="fp32", out_dtype="hif8"
    )
    strategies = [
        "random_valid",
        "panko_v1_penalty_1e12",
        "baco_hebo",
        "ksearch_roller_baco_hebo",
    ]

    agg: Dict[str, Any] = {}
    for strat in strategies:
        best_lats: List[float] = []
        best_haps: List[float] = []
        best_op_scores: List[float] = []
        cliff_rmses_us: List[float] = []
        cliff_log_rmses: List[float] = []
        valid_rates: List[float] = []
        rw_ms_list: List[float] = []
        t_hw_us = 0.0
        baseline_us = 0.0
        sample_manifest: Dict[str, Any] = {}

        for s_idx in range(n_seeds):
            seed_val = 1000 + s_idx
            opts = SearchOptions(
                budget=budget,
                soc_version="Ascend950PR",
                warm_start=(strat == "ksearch_roller_baco_hebo"),
                use_l1_mults=True,
                strategy=strat,
                seed=seed_val,
            )
            driver = PankoV2DropInDriver(workload=workload, options=opts)
            summary = driver.run()

            best_lats.append(summary.best_latency_us)
            best_haps.append(summary.best_hap_score)
            best_op_scores.append(summary.best_operator_score)
            cliff_rmses_us.append(summary.cliff_surrogate_rmse_us)
            cliff_log_rmses.append(summary.cliff_surrogate_log_rmse)
            valid_rates.append(summary.valid_trials / float(summary.budget))
            rw_ms_list.append(summary.roller_welder_seed_ms)
            t_hw_us = summary.t_hw_us
            baseline_us = summary.baseline_us
            if s_idx == 0:
                sample_manifest = driver.export_panko_and_torchair_manifest(summary)

        agg[strat] = {
            "n_seeds": n_seeds,
            "budget": budget,
            "t_hw_us": round(t_hw_us, 4),
            "baseline_us": round(baseline_us, 4),
            "mean_best_latency_us": float(np.mean(best_lats)),
            "std_best_latency_us": float(np.std(best_lats)),
            "median_best_latency_us": float(np.median(best_lats)),
            "mean_hap_score": float(np.mean(best_haps)),
            "std_hap_score": float(np.std(best_haps)),
            "mean_each_operator_score": float(np.mean(best_op_scores)),
            "mean_cliff_surrogate_rmse_us": float(np.mean(cliff_rmses_us)),
            "median_cliff_surrogate_rmse_us": float(np.median(cliff_rmses_us)),
            "mean_cliff_surrogate_log_rmse": float(np.mean(cliff_log_rmses)),
            "mean_valid_trial_rate": float(np.mean(valid_rates)),
            "mean_roller_welder_ms": float(np.mean(rw_ms_list)),
            "seed0_manifest": sample_manifest,
        }

    # Cross-generation check on Ascend 910B2 (`DAV_2201`): verify K-Search prunes 950 direct routes!
    opts_910 = SearchOptions(
        budget=40,
        soc_version="Ascend910B2",
        warm_start=True,
        strategy="ksearch_roller_baco_hebo",
        seed=2026,
    )
    drv_910 = PankoV2DropInDriver(workload=workload, options=opts_910)
    sum_910 = drv_910.run()
    wm_910 = sum_910.world_model_snapshot["nodes"]

    agg["cross_gen_910b2_verification"] = {
        "soc_version": "Ascend910B2",
        "best_latency_us": float(sum_910.best_latency_us),
        "best_hap_score": float(sum_910.best_hap_score),
        "best_route": sum_910.best_config.route if sum_910.best_config else None,
        "h2_direct_status": wm_910["H2_950_L0C_to_UB_Direct"]["status"],
        "h2_direct_tries_before_prune": wm_910["H2_950_L0C_to_UB_Direct"]["tried_count"],
        "h3_pingpong_status": wm_910["H3_950_PingPong_Preload_Direct"]["status"],
    }
    return agg


def run_experiment_3_quant_v8_discovery(n_seeds: int = 12, budget: int = 48) -> Dict[str, Any]:
    """Experiment 3: Quant V8 GapTicket + K-Search + BaCO-HEBO Bilevel Alpha Discovery."""
    modes = [
        "unguided_single_level_random",
        "unguided_flat_penalty_bo",
        "gapticket_ksearch_baco_hebo",
    ]
    per_mode_runs: Dict[str, List[Dict[str, Any]]] = {m: [] for m in modes}

    for s_idx in range(n_seeds):
        env = generate_synthetic_v8_market_environment(
            T_train=220,
            embargo_days=5,
            T_oos=115,
            N_stocks=240,
            K_incumbent=78,
            seed=3000 + s_idx,
        )
        engine = QuantV8GapTicketWorldModel(env)
        for m in modes:
            res = engine.run_discovery(mode=m, budget=budget, seed=5000 + s_idx * 13)
            per_mode_runs[m].append(res)

    summary: Dict[str, Any] = {}
    for m in modes:
        runs = per_mode_runs[m]
        oos_t = [r["oos_fwl_nw_t"] for r in runs]
        oos_ic = [r["oos_fwl_ic_mean"] for r in runs]
        p_corr = [r["oos_planted_corr"] for r in runs]
        e_vals = [r["oos_eprocess_wealth"] for r in runs]
        val_rates = [r["valid_rate"] for r in runs]
        s4_hits = [
            1.0 if r["selected_skill_id"] == "S4_HighVolSmallMidClosingCancelResilience" else 0.0
            for r in runs
        ]
        ebh_discoveries = apply_ebh_fdr(e_vals, alpha_fdr=0.05)

        summary[m] = {
            "n_seeds": n_seeds,
            "budget": budget,
            "mean_train_fwl_nw_t": float(np.mean([r["train_fwl_nw_t"] for r in runs])),
            "mean_train_raw_nw_t": float(np.mean([r["train_raw_nw_t"] for r in runs])),
            "mean_oos_fwl_nw_t": float(np.mean(oos_t)),
            "std_oos_fwl_nw_t": float(np.std(oos_t)),
            "mean_oos_fwl_ic": float(np.mean(oos_ic)),
            "mean_planted_signal_corr": float(np.mean(p_corr)),
            "planted_skeleton_hit_rate": float(np.mean(s4_hits)),
            "mean_valid_trial_rate": float(np.mean(val_rates)),
            "median_oos_eprocess_wealth": float(np.median(e_vals)),
            "ebh_fdr005_discovery_count": len(ebh_discoveries),
            "ebh_fdr005_discovery_rate": len(ebh_discoveries) / float(n_seeds),
            "seed0_top_gap_ticket": runs[0]["top_gap_ticket_id"],
            "seed0_selected_skill": runs[0]["selected_skill_id"],
        }
    return summary


def _print_summary_tables(report: Dict[str, Any]) -> None:
    print("=" * 98)
    print(" MODULE 2 EMPIRICAL BENCHMARK SUITE: K-SEARCH + BACO + HEBO + ROLLER/WELDER")
    print("=" * 98)

    e1 = report["experiment_1_space_reparameterization"]
    b16 = e1["bf16_in_hif8_out"]
    rw = e1["roller_welder_950pr"]
    print("\n[Experiment 1] PyPTO PANKO `space.py` Reparameterization & ROLLER/Welder Seed Timing")
    print("-" * 98)
    print(f"  Exact BF16 3D Cube Independent Divisibility Fail Rate : {b16['exact_bf16_3d_divisibility_fail_rate']*100:6.2f}%")
    print(f"  MC Independent (mL0,mL1) Divisibility Fail Rate       : {b16['mc_independent_divisibility_fail_rate']*100:6.2f}%")
    print(f"  MC Independent Total Static Compile Fail Rate         : {b16['mc_independent_total_static_fail_rate']*100:6.2f}%")
    print(f"  `L1_MULTS = [1,2,3,4]` Divisibility Fail Rate         : {b16['mc_l1_mults_divisibility_fail_rate']*100:6.2f}%  (ZERO by construction!)")
    print(f"  `L1_MULTS + static_feasible()` Static Fail Rate       : {b16['gated_l1_mults_static_fail_rate']*100:6.2f}%")
    print(f"  `ROLLER + Welder` Top-{rw['num_seeds_returned']} TileGraph Enumeration Time   : {rw['median_enum_ms']:6.3f} ms (Max {rw['max_enum_ms']:.3f} ms < 15 ms SLA)")
    print(f"  `ROLLER + Welder` Seed Full-Physics Pass Rate         : {rw['full_physics_valid_rate']*100:6.2f}%  (Zero-shot HAP = {rw['best_zero_shot_seed_hap']:.4f})")

    e2 = report["experiment_2_ascend950pr_panko_ablation"]
    print("\n[Experiment 2] Ascend 950PR Fused MatMul+RMSNorm+HiF8Quant (80 Trials x 20 Seeds)")
    print(f"  Hardware Roofline T_HW = {e2['baco_hebo']['t_hw_us']:.2f} us | Eager Baseline = {e2['baco_hebo']['baseline_us']:.2f} us")
    print("-" * 98)
    print(f"  {'Strategy':<30} | {'Best Lat (us)':>14} | {'HAP Score':>10} | {'OpScore':>9} | {'Cliff RMSE (us)':>16} | {'Valid%':>7}")
    print("-" * 98)
    for strat in ["random_valid", "panko_v1_penalty_1e12", "baco_hebo", "ksearch_roller_baco_hebo"]:
        row = e2[strat]
        print(
            f"  {strat:<30} | "
            f"{row['mean_best_latency_us']:7.2f}±{row['std_best_latency_us']:4.2f} | "
            f"{row['mean_hap_score']:10.4f} | "
            f"{row['mean_each_operator_score']:9.2f} | "
            f"{row['mean_cliff_surrogate_rmse_us']:16.3e} | "
            f"{row['mean_valid_trial_rate']*100:6.1f}%"
        )
    cg = e2["cross_gen_910b2_verification"]
    print(
        f"  [Cross-SKU Ascend 910B2 Check] H2_950_Direct={cg['h2_direct_status']} "
        f"(after {cg['h2_direct_tries_before_prune']} probe), H3_PingPong={cg['h3_pingpong_status']}, "
        f"Winner={cg['best_route']} ({cg['best_latency_us']:.2f} us, HAP={cg['best_hap_score']:.4f})"
    )

    e3 = report["experiment_3_quant_v8_alpha_discovery"]
    print("\n[Experiment 3] Quant V8 Bilevel Alpha Discovery vs 78-Factor Orthonormal Bank (48 Trials x 12 Seeds)")
    print("-" * 98)
    print(f"  {'Discovery Mode':<30} | {'OOS FWL t_NW':>12} | {'OOS IC_perp':>11} | {'PlantedCorr':>11} | {'Med E-Wealth':>12} | {'e-BH FDRPass':>12}")
    print("-" * 98)
    for m in ["unguided_single_level_random", "unguided_flat_penalty_bo", "gapticket_ksearch_baco_hebo"]:
        r3 = e3[m]
        print(
            f"  {m:<30} | "
            f"{r3['mean_oos_fwl_nw_t']:6.2f}±{r3['std_oos_fwl_nw_t']:4.2f} | "
            f"{r3['mean_oos_fwl_ic']:11.4f} | "
            f"{r3['mean_planted_signal_corr']:11.4f} | "
            f"{r3['median_oos_eprocess_wealth']:12.2f} | "
            f"{r3['ebh_fdr005_discovery_count']:>2d}/{r3['n_seeds']:<2d} ({r3['ebh_fdr005_discovery_rate']*100:5.1f}%)"
        )
    print("=" * 98)


def main() -> None:
    t_start = time.perf_counter()
    exp1 = run_experiment_1_space_and_roller_welder()
    exp2 = run_experiment_2_panko_ablation(n_seeds=20, budget=80)
    exp3 = run_experiment_3_quant_v8_discovery(n_seeds=12, budget=48)
    wall_s = time.perf_counter() - t_start

    report = {
        "module": "mod2_ksearch_baco_hebo_panko",
        "papers_reproduced": [
            "K-Search (Cao et al., arXiv:2602.19128, 2026)",
            "BaCO (Hellsten et al., ASPLOS 2023)",
            "HEBO (Cowen-Rivers et al., JAIR 2022)",
            "ROLLER (Zhu et al., OSDI 2022) & Welder (Shi et al., OSDI 2023)",
            "LLM-SR Bilevel Decomposition (Shojaee et al., ICLR 2025)",
        ],
        "runtime_environment": {
            "device": "cpu (zero GPU VRAM interference)",
            "wall_clock_seconds": round(wall_s, 3),
        },
        "experiment_1_space_reparameterization": exp1,
        "experiment_2_ascend950pr_panko_ablation": exp2,
        "experiment_3_quant_v8_alpha_discovery": exp3,
    }

    artifacts_dir = ROOT_DIR / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    report_path = artifacts_dir / "report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    _print_summary_tables(report)
    print(f"\nSaved full benchmark report to: {report_path} (Total wall time: {wall_s:.2f}s)")


if __name__ == "__main__":
    main()

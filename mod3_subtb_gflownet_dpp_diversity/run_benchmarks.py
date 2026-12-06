"""
Head-to-Head Controlled Benchmark & Ablation Suite for Module 3:
  1. Experiment 1: Exact DAG Distribution & Mode Collapse Test
     (Entropy-Decayed PPO vs Path-Blind MaxEnt RL vs SubTB(lambda=0.9) GFlowNet)
  2. Experiment 2: Chen et al. (NeurIPS 2018) O(K^2 N) Cholesky k-DPP vs Top-K Greedy
     (N = 4,096 -> K = 32; Wall-Clock ms, Condition Number, Effective Rank, OOS Sharpe & HAP)
  3. Experiment 3: Online Refinement-Type / Hardware Masking Efficiency
     (Unmasked vs Syntax-Only RPN Mask vs Full PCQ-IR + AscendKernelGate Online Mask)
  4. Experiment 4: Dual-Use Adapters End-to-End Validation
     (Ascend K=4 C++17 Multi-Shape Portfolio + Quant V8 78 -> 100+ Factor Expansion)

Strictly respects GPU courtesy rules (< 25 MB VRAM, hidden_dim = 128, 5% VRAM cap).
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from src.dag_grammar_env import (
    ACTION_SPECS,
    ACT_ADD,
    ACT_DIV,
    ACT_MUL,
    ACT_STOP,
    ACT_SUB,
    COMMUTING_MODIFIERS,
    CanonicalDAGGrammarEnv,
    DAGState,
    NUM_ACTIONS,
    make_leaf_node,
)
from src.dual_adapters import AscendMultiShapePortfolioSelector, QuantV8SynergisticAlphaGenerator
from src.fast_greedy_kdpp import (
    FastGreedyCholeskyKDPP,
    compute_subset_diversity_metrics,
    naive_slogdet_greedy_kdpp,
    top_k_quality_selector,
)
from src.subtb_gflownet_gpu import (
    EntropyDecayedPPOTrainer,
    PathBlindMaxEntTrainer,
    SubTBGFlowNetTrainer,
    configure_courteous_device,
)


def run_experiment_1_dag_gflownet(device: torch.device, seed: int = 42) -> Dict[str, object]:
    """
    Experiment 1: Controlled comparison on identical CanonicalDAGGrammarEnv & neural trunk.
    """
    env = CanonicalDAGGrammarEnv(
        panel_dim=512,
        incumbent_dim=128,
        beta_reward=1.0,
        seed=seed,
        device=device,
    )

    # 1. Baseline A: Standard Clipped PPO with Entropy Decay
    t0 = time.perf_counter()
    ppo = EntropyDecayedPPOTrainer(
        env,
        hidden_dim=128,
        lr=3e-3,
        ppo_epochs=2,
        ent_coef_start=0.04,
        ent_coef_end=0.0005,
        seed=seed,
    )
    ppo_train_info = ppo.train(num_steps=420, batch_size=128)
    ppo_eval = ppo.evaluate_empirical_distribution(num_samples=24_576)
    ppo_ms = (time.perf_counter() - t0) * 1000.0

    # 2. Baseline B: Path-Blind Trajectory MaxEnt RL (ignores DAG P_B, log P_B = 0)
    t0 = time.perf_counter()
    maxent = PathBlindMaxEntTrainer(
        env,
        lam=0.9,
        pb_mode="uniform_dag",
        hidden_dim=128,
        lr_net=3e-3,
        lr_logz=3e-2,
        replay_ratio=0.35,
        seed=seed,
    )
    maxent_train_info = maxent.train(num_steps=1100, batch_size=128)
    maxent_eval = maxent.evaluate_empirical_distribution(num_samples=24_576)
    maxent_ms = (time.perf_counter() - t0) * 1000.0

    # 3. Reproduced Frontier: Exact SubTB(lambda=0.9) GFlowNet with DAG P_B + MAP-Elites Replay
    t0 = time.perf_counter()
    subtb = SubTBGFlowNetTrainer(
        env,
        lam=0.9,
        pb_mode="uniform_dag",
        hidden_dim=128,
        lr_net=3e-3,
        lr_logz=3e-2,
        replay_ratio=0.35,
        seed=seed,
    )
    subtb_train_info = subtb.train(num_steps=1100, batch_size=128)
    subtb_eval = subtb.evaluate_empirical_distribution(num_samples=24_576)
    subtb_ms = (time.perf_counter() - t0) * 1000.0

    # 4. Additional SubTB(lambda) Variant: Learned Neural Bilinear DAG P_B(s | s'; theta_B)
    t0 = time.perf_counter()
    subtb_learned_pb = SubTBGFlowNetTrainer(
        env,
        lam=0.9,
        pb_mode="learned_dag",
        hidden_dim=128,
        lr_net=3e-3,
        lr_logz=3e-2,
        replay_ratio=0.35,
        seed=seed,
    )
    subtb_lpb_train = subtb_learned_pb.train(num_steps=1100, batch_size=128)
    subtb_lpb_eval = subtb_learned_pb.evaluate_empirical_distribution(num_samples=24_576)
    subtb_lpb_ms = (time.perf_counter() - t0) * 1000.0

    # Ground-truth theoretical Path-Biased MaxEnt ratio for reference
    single_peaks = [env.mode_anchor_term_indices[m] for m in (1, 2, 3)]
    multi_peaks = [env.mode_anchor_term_indices[m] for m in (4, 5, 6, 7)]
    true_p_star_ratio = float(
        np.mean(env.exact_prob_dist[multi_peaks]) / np.mean(env.exact_prob_dist[single_peaks])
    )
    theoretical_maxent_bias_ratio = float(
        np.mean(env.exact_path_biased_dist[multi_peaks]) / np.mean(env.exact_path_biased_dist[single_peaks])
    )

    return {
        "dag_topology": {
            "total_canonical_states": len(env.all_states),
            "total_terminal_states": len(env.terminal_states),
            "max_path_multiplicity": int(np.max(env.terminal_path_counts)),
            "unique_path_multiplicities": [int(x) for x in np.unique(env.terminal_path_counts)],
            "incumbent_qr_basis_dim": env.orthogonalizer.num_factors,
            "incumbent_qr_orthogonality_defect": env.orthogonalizer.max_orthogonality_defect(),
            "exact_partition_Z": round(env.exact_Z, 4),
            "true_target_multipath_vs_singlepath_ratio": round(true_p_star_ratio, 4),
            "theoretical_tree_maxent_bias_ratio": round(theoretical_maxent_bias_ratio, 4),
        },
        "baseline_a_ppo_entropy_decayed": {
            **ppo_eval,
            "train_info": ppo_train_info,
            "wall_clock_ms": round(ppo_ms, 2),
        },
        "baseline_b_path_blind_maxent": {
            **maxent_eval,
            "train_info": maxent_train_info,
            "wall_clock_ms": round(maxent_ms, 2),
        },
        "frontier_subtb_gflownet_lambda_0_9": {
            **subtb_eval,
            "train_info": subtb_train_info,
            "wall_clock_ms": round(subtb_ms, 2),
        },
        "frontier_subtb_learned_dag_pb": {
            **subtb_lpb_eval,
            "train_info": subtb_lpb_train,
            "wall_clock_ms": round(subtb_lpb_ms, 2),
        },
    }


def run_experiment_2_fast_greedy_kdpp(device: torch.device, seed: int = 42) -> Dict[str, object]:
    """
    Experiment 2: Select K = 32 from N = 4,096 correlated candidates via Chen et al. (NeurIPS'18)
    O(K^2 N) Incremental Cholesky k-DPP vs Naive Top-K Quality Greedy.
    """
    rng = np.random.default_rng(seed + 2024)
    N = 4096
    K = 32
    D = 256
    T_oos = 252

    # Generate 32 mutually orthonormal latent alpha / hardware-regime axes in R^256
    raw_axes = rng.normal(0.0, 1.0, size=(D, K))
    Q_axes, _ = np.linalg.qr(raw_axes)  # [D, 32] orthonormal

    # Realistic imbalanced candidate zoo:
    # - First 960 candidates crowd into Cluster 0 ("crowded momentum / default dense tile")
    #   with slightly inflated in-sample scores q_i in [0.92, 1.00] and 0.985 collinearity!
    # - Remaining 3,136 candidates distribute across Clusters 1..31 with genuine orthogonal signal
    #   and slightly lower isolated IS scores q_i in [0.76, 0.91]!
    cluster_ids = np.zeros(N, dtype=np.int64)
    cluster_ids[:960] = 0
    cluster_ids[960:] = 1 + (np.arange(N - 960) % 31)

    features = np.zeros((N, D), dtype=np.float64)
    qualities = np.zeros(N, dtype=np.float64)
    for i in range(N):
        c = int(cluster_ids[i])
        noise = rng.normal(0.0, 0.012 if c == 0 else 0.045, size=(D,))
        vec = Q_axes[:, c] + noise
        features[i] = vec / np.linalg.norm(vec)
        if c == 0:
            qualities[i] = rng.uniform(0.92, 1.00)
        else:
            qualities[i] = rng.uniform(0.78, 0.91)

    # Out-of-sample daily return realizations for the 32 true orthogonal clusters:
    # Each orthogonal cluster has true daily Sharpe ~ 0.95/sqrt(252) (annualized ~ 1.05 individually,
    # so 32 independent factors achieve ~ sqrt(32) * 1.05 ~= 5.9x under diversification!).
    cluster_oos_rets = rng.normal(0.00068, 0.0102, size=(K, T_oos))
    cand_oos_rets = np.zeros((N, T_oos), dtype=np.float64)
    for i in range(N):
        c = int(cluster_ids[i])
        cand_oos_rets[i] = cluster_oos_rets[c] + rng.normal(0.0, 0.0018, size=(T_oos,))

    # Also construct 20-shape NPU-Bench utility profiles mapped to the 32 clusters
    cann_u = np.full((N, 20), 0.42, dtype=np.float64)
    for i in range(N):
        c = int(cluster_ids[i])
        specialty_shape = c % 20
        cann_u[i, specialty_shape] = 0.92 + rng.uniform(-0.02, 0.03)
        cann_u[i, (specialty_shape + 5) % 20] = 0.78 + rng.uniform(-0.02, 0.02)

    kdpp = FastGreedyCholeskyKDPP(quality_exponent=1.0, diag_jitter=1e-6)

    # Warmup GPU kernel once if CUDA is active
    q_t = torch.from_numpy(qualities).to(device)
    f_t = torch.from_numpy(features).to(device)
    if device.type == "cuda":
        _ = kdpp.select_torch(q_t[:128], f_t[:128], k=8, use_float64=False)

    # Run Torch (GPU/CPU) FastGreedy Cholesky k-DPP (average over 5 runs for clean sub-ms precision)
    torch_runs_ms = []
    dpp_torch_res = None
    for _ in range(5):
        res = kdpp.select_torch(q_t, f_t, k=K, use_float64=(device.type != "cuda"))
        torch_runs_ms.append(res.wall_clock_ms)
        dpp_torch_res = res
    assert dpp_torch_res is not None

    # Run NumPy float64 FastGreedy Cholesky k-DPP
    np_runs_ms = []
    dpp_np_res = None
    for _ in range(5):
        res = kdpp.select_numpy(qualities, features, k=K)
        np_runs_ms.append(res.wall_clock_ms)
        dpp_np_res = res
    assert dpp_np_res is not None

    # Baseline: Top-K Quality Greedy
    topk_indices, topk_ms = top_k_quality_selector(qualities, k=K)

    dpp_metrics = compute_subset_diversity_metrics(
        features,
        dpp_np_res.selected_indices,
        oos_return_matrix=cand_oos_rets,
        cann_shape_utilities=cann_u,
    )
    topk_metrics = compute_subset_diversity_metrics(
        features,
        topk_indices,
        oos_return_matrix=cand_oos_rets,
        cann_shape_utilities=cann_u,
    )

    # Exact verification against Naive O(K^4 N) slogdet greedy on N=160, K=20 submatrix
    sub_idx = np.linspace(0, N - 1, 160, dtype=np.int64)
    q_sub = qualities[sub_idx]
    Phi_sub = features[sub_idx]
    L_sub = (q_sub[:, None] * (Phi_sub @ Phi_sub.T)) * q_sub[None, :] + np.diag((q_sub ** 2) * 1e-6)
    exact_chol_sub = kdpp.select_from_explicit_kernel(L_sub, k=20)
    naive_slog_sub = naive_slogdet_greedy_kdpp(L_sub, k=20)

    clusters_covered_dpp = int(len(set(cluster_ids[dpp_np_res.selected_indices].tolist())))
    clusters_covered_topk = int(len(set(cluster_ids[topk_indices].tolist())))

    return {
        "problem_scale": {"N_candidates": N, "K_selected": K, "feature_dim": D},
        "baseline_topk_greedy": {
            "wall_clock_ms": round(topk_ms, 4),
            "clusters_covered_out_of_32": clusters_covered_topk,
            **{k_m: round(v_m, 4) for k_m, v_m in topk_metrics.items()},
        },
        "frontier_cholesky_kdpp": {
            "torch_wall_clock_ms": round(float(np.median(torch_runs_ms)), 3),
            "numpy_wall_clock_ms": round(float(np.median(np_runs_ms)), 3),
            "backend_torch": dpp_torch_res.backend,
            "clusters_covered_out_of_32": clusters_covered_dpp,
            "total_log_det": round(dpp_np_res.total_log_det, 4),
            **{k_m: round(v_m, 4) for k_m, v_m in dpp_metrics.items()},
        },
        "exactness_vs_naive_slogdet_N160_K20": {
            "exact_index_sequence_match": exact_chol_sub.selected_indices == naive_slog_sub.selected_indices,
            "abs_logdet_diff": float(abs(exact_chol_sub.total_log_det - naive_slog_sub.total_log_det)),
            "cholesky_ms": round(exact_chol_sub.wall_clock_ms, 3),
            "naive_slogdet_ms": round(naive_slog_sub.wall_clock_ms, 3),
            "speedup_factor": round(naive_slog_sub.wall_clock_ms / max(exact_chol_sub.wall_clock_ms, 1e-4), 1),
        },
    }


def _syntax_only_rpn_mask(env: CanonicalDAGGrammarEnv, stack_height: int, step: int) -> np.ndarray:
    """
    Baseline syntax-only RPN stack height + horizon mask WITHOUT PCQ-IR / AscendKernelGate
    refinement-type predicates (allows trap leaves, mismatched physical dimensions, and UB overflow!).
    """
    mask = np.zeros(NUM_ACTIONS, dtype=bool)
    if stack_height == 1 and env.min_steps <= step <= env.max_steps:
        mask[ACT_STOP] = True
    if step >= env.max_steps:
        return mask

    rem_after = env.max_steps - (step + 1)
    if stack_height + 1 <= env.max_stack and stack_height <= rem_after:
        mask[:8] = True  # All 8 leaves (including trap leaves 6 & 7!)
    if stack_height >= 1 and (stack_height - 1) <= rem_after:
        mask[12:16] = True  # Tanh + Modifiers without checking dimensionless or duplicate/UB
    if stack_height >= 2 and (stack_height - 2) <= rem_after:
        mask[8:12] = True  # Binary ops without checking dimensional homogeneity or UB
    return mask


def run_experiment_3_online_masking_efficiency(device: torch.device, seed: int = 42) -> Dict[str, object]:
    """
    Experiment 3: Quantifies invalid expression rates across 10,000 rollouts under:
      1. Unmasked Uniform Generation
      2. Syntax-Only RPN Arity Mask (AlphaGen-style stack counter without refinement types)
      3. Full Online Refinement-Type Mask (`PCQ-IR` + `AscendKernelGate`, 0.0% invalid!)
    """
    env = CanonicalDAGGrammarEnv(device=device, seed=seed)
    rng = np.random.default_rng(seed + 303)
    num_trials = 10_000
    max_len = env.max_steps + 1

    # 1. Completely Unmasked Rollouts
    unmasked_failures: Counter[str] = Counter()
    unmasked_valid = 0
    for _ in range(num_trials):
        seq: List[int] = []
        for _ in range(max_len):
            act = int(rng.integers(0, NUM_ACTIONS))
            seq.append(act)
            if act == ACT_STOP:
                break
        ok, reason, _ = env.evaluate_raw_trajectory(seq)
        if ok:
            unmasked_valid += 1
        else:
            unmasked_failures[reason] += 1

    # 2. Syntax-Only RPN Arity Mask (without PCQ-IR / AscendKernelGate refinement checks)
    syntax_failures: Counter[str] = Counter()
    syntax_valid = 0
    for _ in range(num_trials):
        seq = []
        h = 0
        for step in range(max_len):
            m = _syntax_only_rpn_mask(env, h, step)
            valid_acts = np.flatnonzero(m)
            act = int(valid_acts[int(rng.integers(0, len(valid_acts)))])
            seq.append(act)
            if act == ACT_STOP:
                break
            spec = ACTION_SPECS[act]
            if spec.kind == "leaf":
                h += 1
            elif spec.kind == "binary":
                h -= 1
        ok, reason, _ = env.evaluate_raw_trajectory(seq)
        if ok:
            syntax_valid += 1
        else:
            syntax_failures[reason] += 1

    # 3. Full Online Refinement-Type Masking (`PCQ-IR` + `AscendKernelGate`)
    masked_failures: Counter[str] = Counter()
    masked_valid = 0
    for _ in range(num_trials):
        seq = []
        state: DAGState = ()
        for _ in range(max_len):
            m = env.get_valid_action_mask(state, enforce_refinement_types=True)
            valid_acts = np.flatnonzero(m)
            act = int(valid_acts[int(rng.integers(0, len(valid_acts)))])
            seq.append(act)
            if act == ACT_STOP:
                break
            state, _ = env.step_canonical(state, act)
        ok, reason, _ = env.evaluate_raw_trajectory(seq)
        if ok:
            masked_valid += 1
        else:
            masked_failures[reason] += 1

    return {
        "num_rollouts_per_regime": num_trials,
        "unmasked_generation": {
            "valid_rate_pct": round(100.0 * unmasked_valid / num_trials, 2),
            "invalid_rate_pct": round(100.0 * (num_trials - unmasked_valid) / num_trials, 2),
            "failure_breakdown": dict(unmasked_failures),
        },
        "syntax_only_rpn_mask": {
            "valid_rate_pct": round(100.0 * syntax_valid / num_trials, 2),
            "invalid_rate_pct": round(100.0 * (num_trials - syntax_valid) / num_trials, 2),
            "failure_breakdown": dict(syntax_failures),
        },
        "online_refinement_type_mask_pcq_ascend": {
            "valid_rate_pct": round(100.0 * masked_valid / num_trials, 2),
            "invalid_rate_pct": round(100.0 * (num_trials - masked_valid) / num_trials, 4),
            "failure_breakdown": dict(masked_failures),
        },
    }


def run_experiment_4_dual_adapters(
    device: torch.device,
    artifacts_dir: Path,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Experiment 4: End-to-End Validation of Both Dual-Use Adapters:
      - AscendMultiShapePortfolioSelector (K=4 C++17 O(1) dispatcher over 20 NPU-Bench shapes)
      - QuantV8SynergisticAlphaGenerator (78 -> 100+ factor thin-QR + SubTB + k-DPP + e-BH)
    """
    # A. Ascend NPU-Bench Multi-Shape Submodular Portfolio Selector
    ascend_selector = AscendMultiShapePortfolioSelector()
    cands = ascend_selector.synthesize_candidate_pool(num_candidates=512, seed=seed)
    u_mat, _ = ascend_selector.evaluate_candidate_utility_matrix(cands)
    sel_res = ascend_selector.select_portfolio(u_mat, k=4, kdpp_prefilter_size=32)
    chosen_cands = [cands[idx] for idx in sel_res["portfolio_indices"]]
    cpp_src = ascend_selector.emit_cpp17_dispatcher_source(
        chosen_cands, sel_res["shape_to_portfolio_slot"]
    )
    cpp_verify = ascend_selector.compile_and_verify_cpp17_dispatcher(
        cpp_src,
        build_dir=artifacts_dir / "cpp_dispatch_build",
        expected_slots=sel_res["shape_to_portfolio_slot"],
    )

    # B. Quant Project V8 Synergistic Alpha Generator (78 -> 100+ factors)
    quant_gen = QuantV8SynergisticAlphaGenerator(
        initial_bank_size=78,
        seed=seed,
        device=device,
    )
    quant_res = quant_gen.run_synergistic_expansion(
        target_pool_size=104,
        max_rounds=6,
        gfn_train_steps_init=320,
        gfn_train_steps_update=120,
        batch_candidates_per_round=512,
        kdpp_finalists_per_round=14,
        alpha_fdr=0.05,
    )

    return {
        "ascend_cann_bench_portfolio": {
            "num_shapes": 20,
            "candidate_pool_size": len(cands),
            "portfolio_size_K": len(chosen_cands),
            "single_monolithic_eos": round(float(sel_res["single_monolithic_score"]), 3),
            "single_monolithic_shape_regressions": sel_res["single_monolithic_shape_regressions"],
            "naive_topk_eos": round(float(sel_res["naive_topk_envelope_score"]), 3),
            "submodular_kdpp_portfolio_eos": round(float(sel_res["portfolio_envelope_score"]), 3),
            "portfolio_shape_regressions": sel_res["portfolio_shape_regressions"],
            "selection_wall_clock_ms": round(float(sel_res["selection_wall_clock_ms"]), 3),
            "selected_schedules": [
                {
                    "cand_id": c.cand_id,
                    "dsl": c.dsl_backend,
                    "tile_mnk": [c.tile_m, c.tile_n, c.tile_k],
                    "split_k": c.split_k,
                    "datacopypad": c.uses_datacopypad,
                    "mc2_overlap": c.mc2_overlap,
                    "ub_bytes": c.ub_bytes,
                }
                for c in chosen_cands
            ],
            "cpp17_dispatcher_verification": cpp_verify,
        },
        "quant_v8_synergistic_alpha_generator": quant_res,
    }


def print_summary_tables(report: Dict[str, object]) -> None:
    print("=" * 94)
    print("MODULE 3 BENCHMARK REPORT — GRAMMAR-MASKED SubTB(lambda) GFlowNet + O(K^2 N) CHOLESKY k-DPP")
    print("=" * 94)
    hw = report["hardware_telemetry"]
    print(
        f"Device: {hw['selected_device']} ({hw['device_name']}) | "
        f"Peak PyTorch VRAM: {hw['peak_allocated_vram_mb']} MB (Courtesy Cap < 80 MB)"
    )
    print("-" * 94)

    exp1 = report["experiment_1_dag_distribution"]
    print("\n[Experiment 1] Exact Canonical DAG Stationary Law & Mode Coverage (|X| = "
          f"{exp1['dag_topology']['total_terminal_states']}, 8 Orthogonal Basins):")
    print(f"{'Algorithm':<36} | {'TV Dist':>8} | {'L1 Dist':>8} | {'Modes':>7} | {'Multi/Single Ratio':>18}")
    print("-" * 94)
    rows_e1 = [
        ("Baseline A: Entropy-Decayed PPO", exp1["baseline_a_ppo_entropy_decayed"]),
        ("Baseline B: Path-Blind MaxEnt RL", exp1["baseline_b_path_blind_maxent"]),
        ("Frontier: SubTB(0.9) Uniform DAG PB", exp1["frontier_subtb_gflownet_lambda_0_9"]),
        ("Frontier: SubTB(0.9) Learned DAG PB", exp1["frontier_subtb_learned_dag_pb"]),
    ]
    for label, d in rows_e1:
        print(
            f"{label:<36} | {d['tv_distance']:>8.4f} | {d['l1_distance']:>8.4f} | "
            f"{int(d['modes_discovered']):>4}/8  | {d['multipath_vs_singlepath_equal_reward_ratio']:>17.3f}x"
        )
    print(
        f"  * Ground-Truth Target Ratio = {exp1['dag_topology']['true_target_multipath_vs_singlepath_ratio']:.3f}x "
        f"| Theoretical Tree-MaxEnt Bias Ratio = {exp1['dag_topology']['theoretical_tree_maxent_bias_ratio']:.3f}x"
    )

    exp2 = report["experiment_2_cholesky_kdpp"]
    b_tk = exp2["baseline_topk_greedy"]
    f_dp = exp2["frontier_cholesky_kdpp"]
    print(f"\n[Experiment 2] O(K^2 N) Incremental Cholesky k-DPP vs Top-K Greedy (N=4,096 -> K=32):")
    print(f"{'Selector':<30} | {'Time (ms)':>9} | {'Cond Num':>10} | {'Eff Rank':>8} | {'OOS Sharpe':>10} | {'20-Shape HAP':>12}")
    print("-" * 94)
    print(
        f"{'Baseline: Top-K Quality Greedy':<30} | {b_tk['wall_clock_ms']:>9.3f} | "
        f"{b_tk['condition_number']:>10.2f} | {b_tk['effective_rank']:>8.2f} | "
        f"{b_tk['combined_oos_sharpe']:>10.3f} | {b_tk['cann_20shape_hap_envelope']:>12.2f}"
    )
    best_dpp_ms = min(float(f_dp["numpy_wall_clock_ms"]), float(f_dp["torch_wall_clock_ms"]))
    print(
        f"{'Frontier: FastGreedy k-DPP':<30} | {best_dpp_ms:>9.3f} | "
        f"{f_dp['condition_number']:>10.2f} | {f_dp['effective_rank']:>8.2f} | "
        f"{f_dp['combined_oos_sharpe']:>10.3f} | {f_dp['cann_20shape_hap_envelope']:>12.2f}"
    )

    exp3 = report["experiment_3_online_masking"]
    print(f"\n[Experiment 3] Online Refinement-Type & Hardware Masking Efficiency (10,000 Rollouts):")
    for reg_key, title in [
        ("unmasked_generation", "Unmasked Token Sampling"),
        ("syntax_only_rpn_mask", "Syntax-Only RPN Arity Mask (AlphaGen)"),
        ("online_refinement_type_mask_pcq_ascend", "Online PCQ-IR + AscendKernelGate Mask"),
    ]:
        r = exp3[reg_key]
        print(f"  - {title:<42}: Invalid = {r['invalid_rate_pct']:>6.2f}% | Valid = {r['valid_rate_pct']:>6.2f}%")

    exp4 = report["experiment_4_dual_adapters"]
    asc = exp4["ascend_cann_bench_portfolio"]
    qv8 = exp4["quant_v8_synergistic_alpha_generator"]
    print(f"\n[Experiment 4] Dual-Use Production Adapters:")
    print(
        f"  - Ascend K=4 Multi-Shape Portfolio : EOS = {asc['submodular_kdpp_portfolio_eos']:.2f} "
        f"(vs Single Kernel {asc['single_monolithic_eos']:.2f} w/ {asc['single_monolithic_shape_regressions']} regressions "
        f"-> {asc['portfolio_shape_regressions']} regressions; C++17 dispatch = "
        f"{asc['cpp17_dispatcher_verification'].get('ctypes_dispatch_ns_per_call', 'N/A')} ns/call)"
    )
    print(
        f"  - Quant V8 Synergistic Alpha Pool  : {qv8['initial_pool_size']} -> {qv8['final_pool_size']} orthogonal factors "
        f"| OOS Sharpe {qv8['initial_oos_sharpe']:.3f} -> {qv8['final_oos_sharpe']:.3f} "
        f"| QR Orth Defect = {qv8['max_qr_orthogonality_defect']:.2e}"
    )
    print("=" * 94)


def main() -> None:
    root_dir = Path(__file__).resolve().parent
    artifacts_dir = root_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    device, dev_info = configure_courteous_device(prefer_cuda=True, vram_fraction_cap=0.05)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t_start = time.perf_counter()
    exp1 = run_experiment_1_dag_gflownet(device=device, seed=42)
    exp2 = run_experiment_2_fast_greedy_kdpp(device=device, seed=42)
    exp3 = run_experiment_3_online_masking_efficiency(device=device, seed=42)
    exp4 = run_experiment_4_dual_adapters(device=device, artifacts_dir=artifacts_dir, seed=42)
    total_sec = time.perf_counter() - t_start

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 3)
        if device.type == "cuda"
        else 0.0
    )

    report = {
        "module": "mod3_subtb_gflownet_dpp_diversity",
        "seed": 42,
        "total_benchmark_seconds": round(total_sec, 3),
        "hardware_telemetry": {
            **dev_info,
            "peak_allocated_vram_mb": peak_vram_mb,
            "hidden_dim": 128,
        },
        "experiment_1_dag_distribution": exp1,
        "experiment_2_cholesky_kdpp": exp2,
        "experiment_3_online_masking": exp3,
        "experiment_4_dual_adapters": exp4,
    }

    report_path = artifacts_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print_summary_tables(report)
    print(f"\nSaved complete empirical metrics to: {report_path}")


if __name__ == "__main__":
    main()

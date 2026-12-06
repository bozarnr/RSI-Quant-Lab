"""
test_rlvr_spc_cm384.py
======================
46 rigorous unittest.TestCase verification tests covering:
  1. GPU Courtesy (< 80 MB VRAM) & Sparse MoE (8-expert, top-2) Causal Policy invariants
  2. Exact Dr.GRPO, GSPO, DAPO Clip-Higher, Kevin, ATRL Compaction, TRLOO, & AZR math
  3. SPC Adversarial Self-Play Process Critic & Execution-Flip Oracle (Ascend + Quant)
  4. Trace / OptoPrime Backward Execution-DAG Slicer & CloudMatrix384 + MC2 Exact Solver
  5. Dual-Use Production Adapters (NPU Compiler Stack/MindIE + Quant Project V8)
"""

from __future__ import annotations

import math
import unittest

import numpy as np
import torch

from src.dual_use_adapters import (
    AscendCANNRLVRConfigAdapter,
    GapTicketSpec,
    QuantProjectV8RSIAdapter,
)
from src.moe_rlvr_trainer_gpu import (
    BOS_ID,
    COMPACT_HDR_ID,
    EOS_ID,
    KNOB1_BASE_ID,
    KNOB2_BASE_ID,
    KNOB3_BASE_ID,
    RAW_LOG_BASE_ID,
    THINK_END_ID,
    THINK_START_ID,
    THINK_TOK_START,
    VOCAB_SIZE,
    MultiTurnProfilerConfigEnv,
    SparseMoECausalPolicy,
    SparseMoERouter,
    TurnSegmentTransition,
    compute_azr_proposer_learnability_reward,
    compute_dapo_overlong_penalty,
    compute_gspo_sequence_ratio,
    compute_kevin_atrl_trloo_advantages,
    run_moe_rlvr_ablation_gpu,
    set_all_seeds,
    setup_courteous_cuda_device,
    unified_atrl_drgrpo_gspo_loss,
    vanilla_grpo_step_loss,
)
from src.spc_adversarial_critic import (
    CLEAN_CLASS_IDX,
    NUM_TRACE_STEPS,
    STEP_FEAT_DIM,
    ExecutionFlipOracle,
    SneakyBugCatalog,
    SneakyBugInjectorPolicy,
    SPCSelfPlayArena,
    StaticShallowCritic,
    StepProcessCriticNet,
    build_heldout_subtle_benchmark_suite,
)
from src.trace_credit_and_cm384_solver import (
    AscendSoCSpec,
    CloudMatrix384ExactConfigurator,
    ExecutionNode,
    ExecutionTraceDAG,
    MoEModelSpec,
    OptoPrimeBackwardSlicer,
    ParallelConfig,
    SLOSpec,
    TraceParameterNode,
    TrafficProfile,
    build_static_manual_heuristic_plan,
    evaluate_mc2_candidate,
    run_trace_credit_benchmark,
    simulate_workflow_execution,
    solve_mc2_overlap_schedule,
)


class TestSparseMoEAndGPUCourtesy(unittest.TestCase):
    """Tests 01-09: GPU courtesy cap, Sparse MoE routing, causal masking, and grammar."""

    def test_01_courteous_cuda_device_and_vram_limit(self) -> None:
        dev = setup_courteous_cuda_device(prefer_cuda=True, max_vram_fraction=0.05)
        self.assertIn(dev.type, ("cuda", "cpu"))
        if dev.type == "cuda":
            alloc_mb = torch.cuda.memory_allocated(dev) / (1024.0 * 1024.0)
            self.assertLess(alloc_mb, 80.0)

    def test_02_sparse_moe_policy_rejects_excessive_hidden_dim(self) -> None:
        with self.assertRaises(ValueError):
            SparseMoECausalPolicy(hidden_dim=256)

    def test_03_sparse_moe_router_topk_exact_sparsity_and_normalization(self) -> None:
        set_all_seeds(42)
        router = SparseMoERouter(hidden_dim=32, num_experts=8, top_k=2)
        x = torch.randn(4, 10, 32)
        weights, indices, aux = router(x)
        self.assertEqual(weights.shape, (4, 10, 2))
        self.assertEqual(indices.shape, (4, 10, 2))
        self.assertTrue(torch.all((indices >= 0) & (indices < 8)))
        # Top-2 expert indices per token must be distinct
        self.assertTrue(torch.all(indices[:, :, 0] != indices[:, :, 1]))
        # Normalized top-2 routing weights sum to 1.0
        self.assertTrue(torch.allclose(weights.sum(dim=-1), torch.ones(4, 10), atol=1e-5))
        self.assertGreater(float(aux.item()), 0.0)

    def test_04_sparse_moe_causal_masking_no_future_leakage(self) -> None:
        set_all_seeds(101)
        policy = SparseMoECausalPolicy(hidden_dim=48, n_heads=4, n_layers=2)
        policy.eval()
        seq_a = torch.tensor([[BOS_ID, 2, 6, 10, 13, 15, 16, 14]], dtype=torch.long)
        seq_b = seq_a.clone()
        seq_b[0, 5:] = torch.tensor([20, 21, 22])  # Mutate future tokens >= 5
        with torch.no_grad():
            logits_a, _, _ = policy(seq_a)
            logits_b, _, _ = policy(seq_b)
        # Prefix positions 0..4 must be invariant to tokens at >= 5!
        self.assertTrue(torch.allclose(logits_a[:, :5, :], logits_b[:, :5, :], atol=1e-5))

    def test_05_moe_router_perturbation_triggers_discrete_expert_flips(self) -> None:
        set_all_seeds(7)
        router = SparseMoERouter(hidden_dim=32, num_experts=8, top_k=2)
        x = torch.randn(8, 16, 32)
        _, idx_before, _ = router(x)
        with torch.no_grad():
            router.gate.weight.add_(torch.randn_like(router.gate.weight) * 0.15)
        _, idx_after, _ = router(x)
        flip_rate = float((idx_before != idx_after).any(dim=-1).float().mean().item())
        self.assertGreater(flip_rate, 0.05)

    def test_06_grammar_phase_valid_next_token_masks(self) -> None:
        m0 = SparseMoECausalPolicy.valid_next_token_mask(0)
        self.assertEqual(int(m0.sum().item()), 1)
        self.assertTrue(bool(m0[THINK_START_ID].item()))

        m1 = SparseMoECausalPolicy.valid_next_token_mask(1)
        self.assertEqual(int(m1.sum().item()), 9)  # 8 THINK tokens + THINK_END

        for phase, base in [(2, KNOB1_BASE_ID), (3, KNOB2_BASE_ID), (4, KNOB3_BASE_ID)]:
            mp = SparseMoECausalPolicy.valid_next_token_mask(phase)
            self.assertEqual(int(mp.sum().item()), 4)
            self.assertTrue(bool(mp[base].item()))

        m5 = SparseMoECausalPolicy.valid_next_token_mask(5)
        self.assertEqual(int(m5.sum().item()), 1)
        self.assertTrue(bool(m5[EOS_ID].item()))

    def test_07_sample_turn_batch_context_overflow_left_truncation(self) -> None:
        set_all_seeds(11)
        policy = SparseMoECausalPolicy(hidden_dim=32, n_heads=4, n_layers=1)
        short_p = [BOS_ID, 2, 6, 10]
        bloated_p = [BOS_ID] + [RAW_LOG_BASE_ID] * 40 + [12]
        outs = policy.sample_turn_batch(
            [short_p, bloated_p], max_gen_tokens=16, context_window=30
        )
        self.assertFalse(bool(outs[0]["context_overflow"]))
        self.assertTrue(bool(outs[1]["context_overflow"]))
        # BOS_ID must remain anchored at index 0 after left-truncation
        self.assertEqual(outs[1]["prompt_ids"][0], BOS_ID)  # type: ignore[index]

    def test_08_action_logprobs_consistency_with_sampled_old_logprobs(self) -> None:
        set_all_seeds(19)
        policy = SparseMoECausalPolicy(hidden_dim=32, n_heads=4, n_layers=2)
        policy.eval()
        outs = policy.sample_turn_batch([[BOS_ID, 3, 7, 10]], max_gen_tokens=16, context_window=32)
        out = outs[0]
        full_t = torch.tensor([out["full_ids"]], dtype=torch.long)
        p_len = [len(out["prompt_ids"])]  # type: ignore[arg-type]
        g_len = [len(out["gen_ids"])]     # type: ignore[arg-type]
        with torch.no_grad():
            re_lp, _, _, _ = policy.compute_action_logprobs(full_t, p_len, g_len)
        self.assertTrue(torch.allclose(re_lp[0], out["old_logprobs"], atol=1e-5))  # type: ignore[arg-type]

    def test_09_env_parse_generated_knobs_valid_and_malformed(self) -> None:
        valid_seq = [
            THINK_START_ID,
            THINK_TOK_START,
            THINK_END_ID,
            KNOB1_BASE_ID + 2,
            KNOB2_BASE_ID + 1,
            KNOB3_BASE_ID + 3,
            EOS_ID,
        ]
        self.assertEqual(MultiTurnProfilerConfigEnv.parse_generated_knobs(valid_seq), (2, 1, 3))
        # Truncated without THINK_END / EOS -> None
        truncated = [THINK_START_ID] + [THINK_TOK_START] * 15
        self.assertIsNone(MultiTurnProfilerConfigEnv.parse_generated_knobs(truncated))
        # Wrong knob range -> None
        bad_knob = [THINK_START_ID, THINK_END_ID, KNOB2_BASE_ID, KNOB2_BASE_ID, KNOB3_BASE_ID, EOS_ID]
        self.assertIsNone(MultiTurnProfilerConfigEnv.parse_generated_knobs(bad_knob))


class TestRLVRMathematicalInvariants(unittest.TestCase):
    """Tests 10-22: Exact proofs & invariants for AZR, DAPO, Kevin, ATRL, TRLOO, Dr.GRPO, GSPO."""

    def test_10_azr_proposer_learnability_reward_zpd_boundary(self) -> None:
        self.assertEqual(compute_azr_proposer_learnability_reward(0.0), 0.0)
        self.assertEqual(compute_azr_proposer_learnability_reward(1.0), 0.0)
        self.assertAlmostEqual(compute_azr_proposer_learnability_reward(0.25), 0.75, places=6)
        self.assertAlmostEqual(compute_azr_proposer_learnability_reward(0.80), 0.20, places=6)

    def test_11_dapo_soft_overlong_punishment_piecewise_continuity(self) -> None:
        # max_len=22, cache_buffer=6 => threshold=16
        self.assertEqual(compute_dapo_overlong_penalty(10, max_len=22, cache_buffer=6), 0.0)
        self.assertEqual(compute_dapo_overlong_penalty(16, max_len=22, cache_buffer=6), 0.0)
        self.assertAlmostEqual(compute_dapo_overlong_penalty(19, max_len=22, cache_buffer=6), -0.5)
        self.assertAlmostEqual(compute_dapo_overlong_penalty(22, max_len=22, cache_buffer=6), -1.0)
        self.assertEqual(compute_dapo_overlong_penalty(25, max_len=22, cache_buffer=6), -1.0)

    def test_12_kevin_discounted_return_exact_gamma_04(self) -> None:
        dummy_t = torch.zeros(4)
        dummy_r = torch.zeros(4, 2, 2, dtype=torch.long)
        # Trajectory 0: r = [0.0, 0.0, 1.0] -> G_0 = 0.16, G_1 = 0.40, G_2 = 1.00
        # Trajectory 1: r = [0.0, 0.0, 0.0] -> G_0 = 0.00, G_1 = 0.00, G_2 = 0.00
        tr0 = [
            TurnSegmentTransition(0, h, [1], [13, 14, 23, 27, 31, 35], [1], dummy_t, dummy_t, dummy_r, r_val, False)
            for h, r_val in enumerate([0.0, 0.0, 1.0])
        ]
        tr1 = [
            TurnSegmentTransition(1, h, [1], [13, 14, 23, 27, 31, 35], [1], dummy_t, dummy_t, dummy_r, 0.0, False)
            for h in range(3)
        ]
        adv = compute_kevin_atrl_trloo_advantages([tr0, tr1], gamma_turn=0.4, overlong_weight=0.0)
        # With G=2 LOO, A_{0,0} = G_{0,0} - G_{1,0} = 0.16 - 0.0 = +0.16!
        self.assertAlmostEqual(adv[(0, 0)], 0.16, places=6)
        self.assertAlmostEqual(adv[(0, 1)], 0.40, places=6)
        self.assertAlmostEqual(adv[(0, 2)], 1.00, places=6)
        self.assertAlmostEqual(adv[(1, 0)], -0.16, places=6)

    def test_13_trloo_leave_one_out_zero_sum_and_self_exclusion(self) -> None:
        dummy_t = torch.zeros(4)
        dummy_r = torch.zeros(4, 1, 2, dtype=torch.long)
        rewards = [0.1, 0.4, 0.9, 0.2, 1.0]
        trajs = [
            [TurnSegmentTransition(i, 0, [1], [13, 14, 23, 27, 31, 35], [1], dummy_t, dummy_t, dummy_r, r, False)]
            for i, r in enumerate(rewards)
        ]
        adv = compute_kevin_atrl_trloo_advantages(trajs, gamma_turn=0.4, overlong_weight=0.0)
        total_adv = sum(adv[(i, 0)] for i in range(len(rewards)))
        self.assertAlmostEqual(total_adv, 0.0, places=6)
        # Check exact LOO formula for i=2 (r=0.9): 0.9 - (0.1+0.4+0.2+1.0)/4 = 0.9 - 0.425 = 0.475
        self.assertAlmostEqual(adv[(2, 0)], 0.475, places=6)

    def test_14_trloo_variable_horizon_early_termination_handling(self) -> None:
        dummy_t = torch.zeros(4)
        dummy_r = torch.zeros(4, 1, 2, dtype=torch.long)
        # Traj 0 solved on turn 0 (len=1); Traj 1 continues to turn 1 (singleton at turn 1 -> adv=0.0!)
        tr0 = [TurnSegmentTransition(0, 0, [1], [13, 14, 23, 27, 31, 35], [1], dummy_t, dummy_t, dummy_r, 1.0, True)]
        tr1 = [
            TurnSegmentTransition(1, 0, [1], [13, 14, 23, 27, 31, 35], [1], dummy_t, dummy_t, dummy_r, 0.2, False),
            TurnSegmentTransition(1, 1, [1], [13, 14, 23, 27, 31, 35], [1], dummy_t, dummy_t, dummy_r, 0.5, False),
        ]
        adv = compute_kevin_atrl_trloo_advantages([tr0, tr1], gamma_turn=0.4, overlong_weight=0.0)
        self.assertEqual(adv[(1, 1)], 0.0)  # Singleton active peer at turn 1 -> 0 advantage

    def test_15_atrl_kevin_compaction_strips_historical_think_tokens(self) -> None:
        env = MultiTurnProfilerConfigEnv(horizon=3)
        task = env.tasks[0]
        p0 = env.build_initial_prompt(task)
        prev_gen = [THINK_START_ID, 15, 16, 17, 18, THINK_END_ID, 23, 27, 31, EOS_ID]
        _, _, compact_s, raw_v = env.evaluate_turn(task, prev_gen)

        p_compact = env.build_next_turn_prompt(
            task, 1, p0, prev_gen, compact_s, raw_v, compaction_aware=True
        )
        p_raw = env.build_next_turn_prompt(
            task, 1, p0, prev_gen, compact_s, raw_v, compaction_aware=False
        )
        self.assertEqual(len(p_compact), 11)
        self.assertIn(COMPACT_HDR_ID, p_compact)
        self.assertNotIn(THINK_START_ID, p_compact)
        self.assertNotIn(RAW_LOG_BASE_ID, p_compact)
        self.assertIn(THINK_START_ID, p_raw)
        self.assertGreater(len(p_raw), 24)

    def test_16_gspo_sequence_ratio_exact_geometric_mean_identity(self) -> None:
        old_lp = torch.tensor([[-1.2, -0.8, -2.0, 0.0]])
        new_lp = torch.tensor([[-1.0, -1.1, -1.4, 0.0]])
        mask = torch.tensor([[1.0, 1.0, 1.0, 0.0]])
        s_gspo = compute_gspo_sequence_ratio(new_lp, old_lp, mask)

        r1 = math.exp(-1.0 - (-1.2))
        r2 = math.exp(-1.1 - (-0.8))
        r3 = math.exp(-1.4 - (-2.0))
        geom_mean = (r1 * r2 * r3) ** (1.0 / 3.0)
        self.assertAlmostEqual(float(s_gspo[0].item()), geom_mean, places=5)

    def test_17_gspo_suppresses_moe_token_ratio_variance_explosion(self) -> None:
        set_all_seeds(99)
        B, L = 32, 20
        old_lp = -torch.rand(B, L) * 2.0
        # Simulate Sparse MoE router-flip log-prob jitter N(0, 1.1^2) across tokens
        jitter = torch.randn(B, L) * 1.1
        new_lp = old_lp + jitter
        mask = torch.ones(B, L)

        tok_ratios = torch.exp(new_lp - old_lp)
        seq_ratios = compute_gspo_sequence_ratio(new_lp, old_lp, mask)

        var_tok = float(tok_ratios.var(unbiased=False).item())
        var_seq = float(seq_ratios.var(unbiased=False).item())
        self.assertGreater(var_tok / var_seq, 25.0)

    def test_18_vanilla_grpo_asymmetric_length_bias_gradient_proof(self) -> None:
        """
        Exact autograd verification of Liu et al. (Dr.GRPO, arXiv:2503.20783) Theorem 2.1:
        Given a short wrong response (len=6) and a long wrong response (len=24) with equal
        negative reward, Vanilla GRPO's per-token gradient on the long failure is 4x weaker
        than on the short failure, whereas Unified Dr.GRPO+GSPO applies equal weight!
        """
        old_lp = torch.full((3, 24), -1.5)
        new_lp_v = old_lp.clone().requires_grad_(True)
        mask = torch.zeros(3, 24)
        mask[0, :6] = 1.0     # Short wrong response (|o_0| = 6)
        mask[1, :24] = 1.0    # Long wrong response  (|o_1| = 24)
        mask[2, :12] = 1.0    # Correct response
        rewards = torch.tensor([0.0, 0.0, 1.0])

        loss_v, _ = vanilla_grpo_step_loss(new_lp_v, old_lp, mask, rewards)
        loss_v.backward()
        grad_short_v = abs(float(new_lp_v.grad[0, 0].item()))
        grad_long_v = abs(float(new_lp_v.grad[1, 0].item()))
        self.assertAlmostEqual(grad_short_v / grad_long_v, 4.0, places=4)

        # Now verify Unified Dr.GRPO + GSPO eliminates length bias completely (ratio == 1.0000!)
        new_lp_u = old_lp.clone().requires_grad_(True)
        trloo_adv = torch.tensor([-0.5, -0.5, 1.0])
        loss_u, _ = unified_atrl_drgrpo_gspo_loss(
            new_lp_u, old_lp, mask, trloo_adv, fixed_l_max=24, use_gspo_moe_ratio=True
        )
        loss_u.backward()
        grad_short_u = abs(float(new_lp_u.grad[0, 0].item()))
        grad_long_u = abs(float(new_lp_u.grad[1, 0].item()))
        self.assertAlmostEqual(grad_short_u / grad_long_u, 1.0, places=5)

    def test_19_dr_gspo_on_policy_gradient_matches_exact_dr_grpo(self) -> None:
        old_lp = torch.randn(4, 12)
        mask = torch.ones(4, 12)
        mask[0, 7:] = 0.0
        adv = torch.tensor([0.8, -0.4, 0.2, -0.6])

        lp_gspo = old_lp.clone().requires_grad_(True)
        loss_gspo, _ = unified_atrl_drgrpo_gspo_loss(
            lp_gspo, old_lp, mask, adv, fixed_l_max=20, use_gspo_moe_ratio=True
        )
        loss_gspo.backward()

        lp_dense = old_lp.clone().requires_grad_(True)
        loss_dense, _ = unified_atrl_drgrpo_gspo_loss(
            lp_dense, old_lp, mask, adv, fixed_l_max=20, use_gspo_moe_ratio=False
        )
        loss_dense.backward()

        # At on-policy point (new_lp == old_lp), gradients are algebraically identical!
        self.assertTrue(torch.allclose(lp_gspo.grad, lp_dense.grad, atol=1e-6))

    def test_20_dapo_asymmetric_clip_higher_behavior(self) -> None:
        old_lp = torch.zeros(2, 4)
        # Positive advantage pushed above 1.28 vs negative advantage pushed below 0.80
        new_lp = torch.tensor([[math.log(1.25), 0.0, 0.0, 0.0], [math.log(0.75), 0.0, 0.0, 0.0]])
        new_lp.requires_grad_(True)
        mask = torch.ones(2, 4)
        adv = torch.tensor([1.0, -1.0])
        loss, _ = unified_atrl_drgrpo_gspo_loss(
            new_lp, old_lp, mask, adv, fixed_l_max=4, eps_low=0.20, eps_high=0.28, use_gspo_moe_ratio=False
        )
        loss.backward()
        # 1.25 is inside [0.80, 1.28] -> non-zero gradient! (Symmetric 1.20 clip would have zeroed it!)
        self.assertNotAlmostEqual(float(new_lp.grad[0, 0].item()), 0.0, places=5)
        # 0.75 < 0.80 with negative advantage -> unclipped min branch active (0.75 * -1 < 0.80 * -1? Wait:
        # 0.75 * -1 = -0.75 > -0.80 = 0.80 * -1, so min(-0.75, -0.80) picks clipped -0.80 -> zero grad!)
        self.assertAlmostEqual(float(new_lp.grad[1, 0].item()), 0.0, places=6)

    def test_21_dense_drgrpo_vs_moe_gspo_mode_toggle(self) -> None:
        old_lp = torch.full((2, 6), -1.0)
        new_lp = (old_lp + 0.05).requires_grad_(True)
        mask = torch.ones(2, 6)
        adv = torch.tensor([0.5, -0.5])
        loss_d, st_d = unified_atrl_drgrpo_gspo_loss(
            new_lp, old_lp, mask, adv, use_gspo_moe_ratio=False
        )
        loss_m, st_m = unified_atrl_drgrpo_gspo_loss(
            new_lp, old_lp, mask, adv, use_gspo_moe_ratio=True
        )
        self.assertTrue(torch.isfinite(loss_d))
        self.assertTrue(torch.isfinite(loss_m))
        self.assertGreaterEqual(st_d["ratio_max"], 1.0)
        self.assertGreaterEqual(st_m["ratio_max"], 1.0)

    def test_22_mini_gpu_ablation_smoke_reproducibility(self) -> None:
        res = run_moe_rlvr_ablation_gpu(seed=1234, outer_steps=4, prefer_cuda=True)
        self.assertLess(float(res["peak_vram_mb"]), 80.0)
        self.assertGreater(
            float(res["comparative_deltas"]["importance_ratio_variance_reduction_x"]), 2.0
        )


class TestSPCAdversarialProcessCritic(unittest.TestCase):
    """Tests 23-31: SPC Self-Play Critic, Sneaky Bug Catalog, and ExecutionFlipOracle."""

    def test_23_clean_ascend_and_quant_traces_pass_execution_oracle(self) -> None:
        rng = np.random.default_rng(1)
        for dom in ("ascend", "quant"):
            clean = SneakyBugCatalog.sample_clean_trace(dom, rng)
            self.assertEqual(clean.corrupted_step, CLEAN_CLASS_IDX)
            self.assertTrue(ExecutionFlipOracle.execution_passes(clean))

    def test_24_all_eight_subtle_bugs_flip_execution_oracle(self) -> None:
        rng = np.random.default_rng(2)
        for bug_id in range(8):
            for obf in (0, 1):
                clean = SneakyBugCatalog.sample_clean_trace("ascend", rng)
                mut = SneakyBugCatalog.inject_subtle_bug(clean, bug_id, obf, rng)
                self.assertLess(mut.corrupted_step, NUM_TRACE_STEPS)
                self.assertFalse(
                    ExecutionFlipOracle.execution_passes(mut),
                    msg=f"Bug {mut.bug_name} (obf={obf}) failed to flip ExecutionFlipOracle",
                )

    def test_25_subtle_bugs_evade_static_shallow_critic(self) -> None:
        rng = np.random.default_rng(3)
        shallow_critic = StaticShallowCritic()
        # Catches 100% of Tier-0 shallow bugs
        for sh_id in range(4):
            clean = SneakyBugCatalog.sample_clean_trace("ascend", rng)
            sh = SneakyBugCatalog.inject_shallow_bug(clean, sh_id, rng)
            self.assertEqual(shallow_critic.predict_corrupted_step(sh), sh.corrupted_step)
        # Misses 100% of obfuscated (obf=1) subtle cross-step bugs!
        missed = 0
        for bug_id in range(8):
            clean = SneakyBugCatalog.sample_clean_trace("ascend", rng)
            snk = SneakyBugCatalog.inject_subtle_bug(clean, bug_id, 1, rng)
            if shallow_critic.predict_corrupted_step(snk) == CLEAN_CLASS_IDX:
                missed += 1
        self.assertEqual(missed, 8)

    def test_26_spc_zero_sum_minimax_payoff_invariants(self) -> None:
        # Non-flipping mutation penalizes sneaky generator
        r_s, r_c = SPCSelfPlayArena.compute_minimax_payoffs(False, 3, 6)
        self.assertEqual((r_s, r_c), (-1.0, 1.0))
        # Flipping + Critic fooled -> (+1, -1)
        r_s2, r_c2 = SPCSelfPlayArena.compute_minimax_payoffs(True, 4, 6)
        self.assertEqual((r_s2, r_c2), (1.0, -1.0))
        self.assertEqual(r_s2 + r_c2, 0.0)
        # Flipping + Critic localized exact step -> (-1, +1)
        r_s3, r_c3 = SPCSelfPlayArena.compute_minimax_payoffs(True, 4, 4)
        self.assertEqual((r_s3, r_c3), (-1.0, 1.0))

    def test_27_step_process_critic_net_output_shapes_and_prm_range(self) -> None:
        with self.assertRaises(ValueError):
            StepProcessCriticNet(hidden_dim=256)
        net = StepProcessCriticNet(feat_dim=STEP_FEAT_DIM, hidden_dim=48, n_heads=4)
        x = torch.randn(5, NUM_TRACE_STEPS, STEP_FEAT_DIM)
        logits, prm = net(x)
        self.assertEqual(logits.shape, (5, NUM_TRACE_STEPS + 1))
        self.assertEqual(prm.shape, (5, NUM_TRACE_STEPS))
        self.assertTrue(torch.all((prm > 0.0) & (prm < 1.0)))

    def test_28_sneaky_injector_policy_shifts_mass_toward_evasive_actions(self) -> None:
        set_all_seeds(55)
        inj = SneakyBugInjectorPolicy(feat_dim=STEP_FEAT_DIM, hidden_dim=32, num_actions=16)
        opt = torch.optim.AdamW(inj.parameters(), lr=2e-2)
        x = torch.randn(16, NUM_TRACE_STEPS, STEP_FEAT_DIM)
        p_init = float(torch.softmax(inj(x), dim=-1)[:, 7].mean().item())

        for _ in range(12):
            logits = inj(x)
            lp = torch.log_softmax(logits, dim=-1)
            # Reward action 7 strongly (+1.0)
            loss = -lp[:, 7].mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

        p_after = float(torch.softmax(inj(x), dim=-1)[:, 7].mean().item())
        self.assertGreater(p_after, p_init + 0.25)

    def test_29_spc_self_play_improves_localization_over_shallow_baseline(self) -> None:
        suite = build_heldout_subtle_benchmark_suite(seed=404, per_variant=6)
        arena = SPCSelfPlayArena(seed=2026)
        arena.warmup_shallow_critic(n_samples=120)
        r0 = arena.evaluate_critic_on_suite(suite)
        for r in (1, 2, 3):
            arena.run_self_play_round(round_idx=r, injector_steps=12, batch_size=24)
        r3 = arena.evaluate_critic_on_suite(suite)
        self.assertGreater(
            r3["subtle_step_localization_acc"],
            r0["subtle_step_localization_acc"] + 0.40,
        )
        self.assertGreater(r3["subtle_step_localization_acc"], 0.85)

    def test_30_spc_prm_monotonic_drop_at_corrupted_step(self) -> None:
        arena = SPCSelfPlayArena(seed=77)
        arena.warmup_shallow_critic(n_samples=100)
        for r in (1, 2, 3):
            arena.run_self_play_round(round_idx=r, injector_steps=12, batch_size=24)

        rng = np.random.default_rng(88)
        clean = SneakyBugCatalog.sample_clean_trace("ascend", rng)
        # Bug 2 corrupts boundary_tail_epilogue at step t* = 4
        buggy = SneakyBugCatalog.inject_subtle_bug(clean, bug_id=2, obfuscation_level=0, rng=rng)
        with torch.no_grad():
            x = torch.tensor(buggy.step_features[None, :, :], dtype=torch.float32, device=arena.device)
            _, prm = arena.critic(x)
            prm_np = prm[0].cpu().numpy()
        self.assertGreater(float(prm_np[0]), float(prm_np[4]) + 0.30)

    def test_31_heldout_benchmark_suite_class_balance(self) -> None:
        suite = build_heldout_subtle_benchmark_suite(seed=10, per_variant=5)
        # 8 bugs * 2 obf * 5 = 80 sneaky + 80 clean = 160
        self.assertEqual(len(suite), 160)
        n_sneaky = sum(1 for s in suite if s.bug_tier == "sneaky")
        n_clean = sum(1 for s in suite if s.bug_tier == "clean")
        self.assertEqual(n_sneaky, 80)
        self.assertEqual(n_clean, 80)


class TestTraceCreditAndCM384Solver(unittest.TestCase):
    """Tests 32-41: Trace/OptoPrime DAG Slicer and CloudMatrix384 + MC2 Exact Solver."""

    def test_32_trace_dag_rejects_missing_parent_or_invalid_stratum(self) -> None:
        dag = ExecutionTraceDAG()
        with self.assertRaises(ValueError):
            dag.register_parameter(TraceParameterNode("p0", "Invalid_Stratum", 1))
        dag.register_parameter(TraceParameterNode("p1", "Skill_Code", "code"))
        with self.assertRaises(KeyError):
            dag.record_op(ExecutionNode("n1", "FeatureSkill", ["nonexistent_parent"], ["p1"], "out"))

    def test_33_optoprime_minimal_causal_slice_prunes_dead_branches(self) -> None:
        rng = np.random.default_rng(12)
        dag = simulate_workflow_execution("Inner_Hyperparams", rng)
        slicer = OptoPrimeBackwardSlicer()
        causal_ids, pruned_ids, active_params = slicer.slice_minimal_causal_ancestors(
            dag, "backtest"
        )
        self.assertIn("aux_dead_skill", pruned_ids)
        self.assertNotIn("aux_dead_skill", causal_ids)
        self.assertNotIn("p_dead_skill", active_params)
        self.assertEqual(
            causal_ids, ["gap_ticket", "feature_skill", "skeleton_gen", "inner_fit", "backtest"]
        )

    def test_34_optoprime_attributes_skill_code_despite_downstream_cascade(self) -> None:
        rng = np.random.default_rng(34)
        dag = simulate_workflow_execution("Skill_Code", rng)
        credit = OptoPrimeBackwardSlicer().attribute_failure(dag, "backtest")
        self.assertEqual(credit.blamed_stratum, "Skill_Code")
        self.assertEqual(credit.blamed_param_id, "p_skill")
        self.assertEqual(credit.first_fault_node_id, "feature_skill")

    def test_35_optoprime_attributes_hypothesis_and_inner_hyperparams_accurately(self) -> None:
        stats = run_trace_credit_benchmark(seed=2026, n_cases=60)
        self.assertEqual(stats["trace_optoprime_attribution_acc"], 1.0)
        self.assertEqual(stats["dead_branch_pruning_rate"], 1.0)
        self.assertGreater(
            stats["trace_optoprime_attribution_acc"],
            stats["terminal_symptom_baseline_acc"] + 0.50,
        )

    def test_36_parallel_config_enforces_oproj_tp_equals_kvp_size_invariant(self) -> None:
        model = MoEModelSpec()
        bad_cfg = ParallelConfig(
            pool_role="decode",
            world_size=64,
            attn_tp=2,
            dense_tp=4,
            moe_tp=1,
            oproj_tp=4,
            kvp_size=8,  # Violates oproj_tp == kvp_size!
            cp=1,
            ep=64,
            mc2_path="AIV_UBMEM_MTE",
            mc2_tile_cnt=4,
        )
        with self.assertRaises(ValueError):
            bad_cfg.validate_invariants(model)

    def test_37_mc2_hardware_redlines_hccl_64kb_urma_512b_mte_2mb(self) -> None:
        soc = AscendSoCSpec.ascend_950dt()
        # HCCL_AICPU rejects < 64 KB per tile
        self.assertIsNone(
            evaluate_mc2_candidate(
                m_tokens=64,
                comm_bytes=16384.0,
                base_compute_us=50.0,
                soc=soc,
                backend_path="HCCL_AICPU",
                tile_cnt=1,
            )
        )
        # AIV_UBMEM_MTE rejects > 2 MB per tile
        self.assertIsNone(
            evaluate_mc2_candidate(
                m_tokens=256,
                comm_bytes=8e6,
                base_compute_us=100.0,
                soc=soc,
                backend_path="AIV_UBMEM_MTE",
                tile_cnt=1,
            )
        )
        # Cube MAC rejects M // tileCnt < 16 when tileCnt > 1
        self.assertIsNone(
            evaluate_mc2_candidate(
                m_tokens=32,
                comm_bytes=524288.0,
                base_compute_us=80.0,
                soc=soc,
                backend_path="IO_DIE_CCU",
                tile_cnt=4,
            )
        )
        # AIV_URMA_SHMEM sets mandatory L2 flush guard
        urma = evaluate_mc2_candidate(
            m_tokens=128,
            comm_bytes=262144.0,
            base_compute_us=80.0,
            soc=soc,
            backend_path="AIV_URMA_SHMEM",
            tile_cnt=2,
        )
        self.assertIsNotNone(urma)
        assert urma is not None
        self.assertTrue(urma.requires_l2_flush_guard)

    def test_38_mc2_pipelined_overlap_reduces_exposed_comm_latency(self) -> None:
        soc = AscendSoCSpec.ascend_950pr()
        c1 = evaluate_mc2_candidate(
            m_tokens=2048,
            comm_bytes=8.0 * 1024 * 1024,
            base_compute_us=150.0,
            soc=soc,
            backend_path="HCCL_AICPU",
            tile_cnt=1,
        )
        opt = solve_mc2_overlap_schedule(
            m_tokens=2048,
            comm_bytes=8.0 * 1024 * 1024,
            base_compute_us=150.0,
            soc=soc,
        )
        assert c1 is not None
        self.assertLess(opt.exposed_comm_us, c1.exposed_comm_us * 0.45)

    def test_39_cm384_solver_respects_384_npu_budget_and_slos(self) -> None:
        solver = CloudMatrix384ExactConfigurator()
        slo = SLOSpec(max_ttft_ms=800.0, max_tpot_ms=25.0, supernode_npu_budget=384)
        for wl in [
            TrafficProfile("P_Heavy", 16384, 256, 18.0),
            TrafficProfile("Balanced", 4096, 1024, 36.0),
            TrafficProfile("D_Heavy", 1024, 4096, 45.0),
        ]:
            plan = solver.solve_optimal_plan(wl, slo)
            self.assertLessEqual(plan.prefill_npus_total + plan.decode_npus_total, 384)
            self.assertLessEqual(plan.ttft_p99_ms, 800.0)
            self.assertLessEqual(plan.tpot_p99_ms, 25.0)
            self.assertTrue(plan.slo_satisfied)
            self.assertEqual(plan.prefill_config.oproj_tp, plan.prefill_config.kvp_size)
            self.assertEqual(plan.decode_config.oproj_tp, plan.decode_config.kvp_size)

    def test_40_cm384_exact_solver_beats_static_manual_across_all_workloads(self) -> None:
        solver = CloudMatrix384ExactConfigurator()
        slo = SLOSpec(max_ttft_ms=800.0, max_tpot_ms=25.0, supernode_npu_budget=384)
        for wl in [
            TrafficProfile("P_Heavy", 16384, 256, 18.0),
            TrafficProfile("Balanced", 4096, 1024, 36.0),
            TrafficProfile("D_Heavy", 1024, 4096, 45.0),
        ]:
            manual = build_static_manual_heuristic_plan(solver, wl, slo)
            exact = solver.solve_optimal_plan(wl, slo)
            self.assertGreater(
                exact.goodput_tokens_per_s_per_npu,
                manual.goodput_tokens_per_s_per_npu * 1.25,
            )
            self.assertLess(
                exact.total_mc2_exposed_comm_ms,
                manual.total_mc2_exposed_comm_ms * 0.65,
            )

    def test_41_cm384_branch_and_bound_matches_exhaustive_grid_global_optimum(self) -> None:
        solver = CloudMatrix384ExactConfigurator()
        slo = SLOSpec(max_ttft_ms=800.0, max_tpot_ms=25.0, supernode_npu_budget=384)
        wl = TrafficProfile("Balanced", 4096, 1024, 36.0)
        bnb_plan = solver.solve_optimal_plan(wl, slo)

        # Unpruned exhaustive integer grid verification
        p_cands = solver._enumerate_prefill_candidates(wl.isl, slo.max_ttft_ms)
        d_cands = solver._enumerate_decode_candidates(wl.isl + wl.osl // 2, wl.osl, slo.max_tpot_ms)
        brute_best_qps = -1.0
        for pc in p_cands:
            sp = pc["config"].world_size  # type: ignore[union-attr]
            for dc in d_cands:
                sd = dc["config"].world_size  # type: ignore[union-attr]
                for n_p in range(1, 384 // sp + 1):
                    n_d = (384 - n_p * sp) // sd
                    if n_d >= 1:
                        qps = min(n_p * float(pc["eff_qps"]), n_d * float(dc["max_mu_qps"]))
                        brute_best_qps = max(brute_best_qps, qps)

        self.assertAlmostEqual(bnb_plan.max_sustainable_qps, round(brute_best_qps, 3), places=3)


class TestDualUseProductionAdapters(unittest.TestCase):
    """Tests 42-46: NPU Compiler/Serving Adapter & Quant Project V8 Adapter."""

    def test_42_ascend_cann_bench_hap_exact_boundary_properties(self) -> None:
        adp = AscendCANNRLVRConfigAdapter()
        # Baseline parity: T_cand == T_base => HAP = 0.5, Score = 100*(0.2 + 0.3 + 0.25) = 75.0
        res_eq = adp.compute_cann_bench_hap_score(100.0, 100.0, 40.0)
        self.assertAlmostEqual(float(res_eq["hap"]), 0.5, places=6)  # type: ignore[arg-type]
        self.assertAlmostEqual(float(res_eq["operator_score"]), 75.0, places=4)  # type: ignore[arg-type]

        # Roofline convergence: T_cand == T_HW => HAP = 1.0, Score = 100.0
        res_opt = adp.compute_cann_bench_hap_score(40.0, 120.0, 40.0)
        self.assertAlmostEqual(float(res_opt["hap"]), 1.0, places=6)  # type: ignore[arg-type]
        self.assertAlmostEqual(float(res_opt["operator_score"]), 100.0, places=4)  # type: ignore[arg-type]

        # Whole-batch compile error => 0.0
        res_fail = adp.compute_cann_bench_hap_score(50.0, 120.0, 40.0, batch_compile_pass=False)
        self.assertEqual(res_fail["operator_score"], 0.0)

        # Physically impossible sub-roofline spoof => None
        res_spoof = adp.compute_cann_bench_hap_score(20.0, 120.0, 40.0)
        self.assertIsNone(res_spoof["hap"])

    def test_43_ascend_mindie_cm384_manifest_contract(self) -> None:
        adp = AscendCANNRLVRConfigAdapter()
        manifest = adp.export_mindie_cm384_serving_manifest(
            TrafficProfile("Decode_Heavy_1K_4K", isl=1024, osl=4096, target_qps=45.0)
        )
        p_pool = manifest["pdc_disaggregation"]["prefill_pool"]  # type: ignore[index]
        d_pool = manifest["pdc_disaggregation"]["decode_pool"]   # type: ignore[index]
        self.assertEqual(p_pool["soc"], "Ascend_950PR")
        self.assertEqual(d_pool["soc"], "Ascend_950DT")
        self.assertTrue(p_pool["torchair_backend"]["is_mla_backend"])
        self.assertEqual(d_pool["torchair_backend"]["mode"], "npugraph_ex")
        self.assertEqual(
            d_pool["parallelism"]["oproj_tp"], d_pool["parallelism"]["kvp_size"]
        )
        self.assertTrue(manifest["verified_slo_metrics"]["slo_satisfied"])  # type: ignore[index]

    def test_44_quant_v8_fwl_orthogonalization_crushes_collinear_factor(self) -> None:
        set_all_seeds(2026)
        T_bars, N_assets, K_lib = 30, 128, 32
        lib = torch.randn(T_bars, N_assets, K_lib)
        true_orth = torch.randn(T_bars, N_assets)
        fwd_ret = 0.25 * true_orth + 0.90 * torch.randn(T_bars, N_assets)

        # Candidate A: disguised linear combination of library factors 0, 3, 7
        collinear_cand = 0.6 * lib[:, :, 0] - 0.4 * lib[:, :, 3] + 0.5 * lib[:, :, 7]
        _, r2_col = QuantProjectV8RSIAdapter.compute_fwl_orthogonal_ic_series(
            collinear_cand, lib, fwd_ret
        )
        self.assertGreater(r2_col, 0.99)

        # Candidate B: genuinely orthogonal alpha factor
        ic_orth, r2_orth = QuantProjectV8RSIAdapter.compute_fwl_orthogonal_ic_series(
            true_orth, lib, fwd_ret
        )
        self.assertLess(r2_orth, 0.35)
        self.assertGreater(float(ic_orth.mean()), 0.15)

    def test_45_quant_v8_betting_eprocess_ville_supermartingale_validity(self) -> None:
        adp = QuantProjectV8RSIAdapter(clip_bound=0.25)
        rng = np.random.default_rng(12345)
        # Under H_0 (zero-mean noise), Ville's inequality guarantees P(sup_t M_t >= 20) <= 0.05!
        false_alarms = 0
        terminal_wealths = []
        n_trials = 400
        for _ in range(n_trials):
            null_ic = rng.normal(0.0, 0.08, size=150)
            w = adp.compute_betting_eprocess_wealth(null_ic)
            terminal_wealths.append(float(w[-1]))
            if float(w.max()) >= 20.0:
                false_alarms += 1

        self.assertLessEqual(false_alarms / float(n_trials), 0.05)
        self.assertLessEqual(float(np.mean(terminal_wealths)), 1.08)

        # Under H_1 (genuine orthogonal alpha), wealth grows past 20.0!
        alt_ic = rng.normal(0.065, 0.08, size=180)
        w_alt = adp.compute_betting_eprocess_wealth(alt_ic)
        self.assertGreater(float(w_alt[-1]), 20.0)

    def test_46_quant_v8_ebh_fdr_and_closed_loop_audit_contract(self) -> None:
        e_vals = np.array([0.4, 1.1, 180.0, 0.8, 95.0, 0.3])
        selected = QuantProjectV8RSIAdapter.select_ebh_discoveries(e_vals, alpha_fdr=0.05)
        self.assertEqual(set(selected), {2, 4})

        arena = SPCSelfPlayArena(seed=99)
        arena.warmup_shallow_critic(n_samples=80)
        for r in (1, 2, 3):
            arena.run_self_play_round(round_idx=r, injector_steps=10, batch_size=24)

        adp = QuantProjectV8RSIAdapter(spc_arena=arena)
        rng = np.random.default_rng(99)
        clean_q = SneakyBugCatalog.sample_clean_trace("quant", rng)
        leaked_q = SneakyBugCatalog.inject_subtle_bug(clean_q, bug_id=4, obfuscation_level=0, rng=rng)
        dag = simulate_workflow_execution("Skill_Code", rng)
        fake_high_ic = np.full(150, 0.12)

        verdict = adp.audit_and_attribute_v8_candidate(
            ticket=GapTicketSpec("GAP-V8-099", "Close_Auction", 1, 0.9, ("l2_imb",)),
            pcq_ir_trace=leaked_q,
            workflow_dag=dag,
            oos_ic_perp=fake_high_ic,
            alpha_fdr=0.05,
        )
        self.assertFalse(bool(verdict["pit_gate_pass"]))
        self.assertFalse(bool(verdict["admitted_to_v8_library"]))
        self.assertEqual(
            verdict["trace_repair_prescription"]["blamed_stratum"], "Skill_Code"  # type: ignore[index]
        )


if __name__ == "__main__":
    unittest.main()

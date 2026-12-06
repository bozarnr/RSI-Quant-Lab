"""
Comprehensive Rigorous Unit Test Suite (46 Test Cases) for Module 4:
  - AB-MCTS (arXiv:2503.04412) + QoMax-SDA (AISTATS 2022, arXiv:2203.10883)
  - ShinkaEvolve Novelty Rejection Filter + UCB1 Operator Bandit (arXiv:2509.19349)
  - SAGE Adoption-Traced Utility (ATU) + Utility-Gated Consolidation (UGC) (arXiv:2609.35568)
  - ASCENDEVOLVE 2D Hybrid External Knowledge-Slice Router (arXiv:2610.27588)
  - Dual-Use Adapters: TritonAscendAutoEvolveV2 & QuantV8SkillEvolutionHub
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.dual_adapters import (
    AscendDAV3510RooflineVerifier,
    ContractedSkill,
    QuantV8SkillEvolutionHub,
    TritonAscendAutoEvolveV2,
    TritonAutoEvolveV1Baseline,
    TritonGuardPolicy,
    TritonKernelSpec,
    build_default_64_quant_skills,
)
from src.qomax_ab_mcts import (
    ABMCTSQoMaxPlanner,
    CandidateArtifact,
    EvaluationOutcome,
    HeavyTailedDiscoveryBenchmarkEnv,
    HierarchicalMixedEffectsPosterior,
    MCTSNode,
    MeanUCTPlanner,
    NoveltyRejectionFilter,
    ProgressiveWideningUCTPlanner,
    QoMaxEstimator,
    QoMaxSDABandit,
    UCB1MutationBandit,
    embed_code_signature,
)
from src.sage_atu_and_ascendevolve import (
    AdoptionVerifier,
    AscendEvolveKnowledgeRouter,
    MemoryItem,
    NaiveExperienceMemory,
    SAGEAdoptionMemory,
    build_default_external_knowledge_corpus,
)


class TestEmbeddingAndShinkaNovelty(unittest.TestCase):
    """Tests 01-07: Deterministic Code Embedding & ShinkaEvolve Pre-Evaluation Novelty Gate."""

    def test_01_embed_code_signature_unit_norm_and_determinism(self) -> None:
        code = "def triton_kernel(Q, K): return FixPipe_L0C_UB(Q @ K)"
        e1 = embed_code_signature(code, dim=64)
        e2 = embed_code_signature(code, dim=64)
        self.assertEqual(e1.shape, (64,))
        self.assertAlmostEqual(float(np.linalg.norm(e1)), 1.0, places=10)
        np.testing.assert_allclose(e1, e2, atol=1e-12)

    def test_02_embed_code_signature_empty_and_whitespace(self) -> None:
        e_empty = embed_code_signature("   \n\t  ", dim=32)
        self.assertEqual(e_empty.shape, (32,))
        self.assertTrue(np.all(np.isfinite(e_empty)))
        self.assertAlmostEqual(float(np.linalg.norm(e_empty)), 1.0, places=10)

    def test_03_embed_code_signature_invalid_dim_raises(self) -> None:
        with self.assertRaises(ValueError):
            embed_code_signature("x + y", dim=0)
        with self.assertRaises(ValueError):
            embed_code_signature("x + y", dim=-8)

    def test_04_novelty_filter_rejects_identical_and_near_duplicate(self) -> None:
        nf = NoveltyRejectionFilter(delta_nov=0.10, dim=64)
        e_base = embed_code_signature("def f(X): return cs_rank(ts_delay(X, 5))", dim=64)
        accepted1, dist1 = nf.check_and_register(e_base)
        self.assertTrue(accepted1)
        self.assertAlmostEqual(dist1, 1.0, places=9)

        # Identical candidate must have cosine distance 0.0 and be rejected
        accepted2, dist2 = nf.check_and_register(e_base)
        self.assertFalse(accepted2)
        self.assertAlmostEqual(dist2, 0.0, places=9)
        self.assertEqual(nf.total_checked, 2)
        self.assertEqual(nf.total_rejected, 1)
        self.assertEqual(nf.archive_size, 1)

    def test_05_novelty_filter_accepts_structurally_distinct_candidates(self) -> None:
        nf = NoveltyRejectionFilter(delta_nov=0.12, dim=64)
        c1 = embed_code_signature("TQue<VECIN, 2>; DataCopyPad(ub, gm, 32)", dim=64)
        c2 = embed_code_signature("sheaf_curl_cycle(returns, adj) * hawkes_depletion(vol)", dim=64)
        ok1, _ = nf.check_and_register(c1)
        ok2, dist2 = nf.check_and_register(c2)
        self.assertTrue(ok1)
        self.assertTrue(ok2)
        self.assertGreaterEqual(dist2, 0.12)
        self.assertEqual(nf.archive_size, 2)

    def test_06_novelty_filter_mean_pairwise_cosine_distance_bounds(self) -> None:
        nf = NoveltyRejectionFilter(delta_nov=0.05, dim=32)
        self.assertEqual(nf.mean_pairwise_cosine_distance(), 0.0)
        nf.register(np.eye(32)[0])
        self.assertEqual(nf.mean_pairwise_cosine_distance(), 0.0)
        nf.register(np.eye(32)[1])
        # Orthogonal basis vectors have cosine similarity 0 -> cosine distance 1.0
        self.assertAlmostEqual(nf.mean_pairwise_cosine_distance(), 1.0, places=10)

    def test_07_novelty_filter_invalid_delta_raises(self) -> None:
        with self.assertRaises(ValueError):
            NoveltyRejectionFilter(delta_nov=-0.01)
        with self.assertRaises(ValueError):
            NoveltyRejectionFilter(delta_nov=2.5)


class TestUCB1MutationBandit(unittest.TestCase):
    """Tests 08-12: ShinkaEvolve UCB1 Multi-Armed Bandit over Mutation Operators."""

    def test_08_ucb1_bandit_round_robin_initial_exploration(self) -> None:
        ops = ["macro_rewrite", "tile_tune", "crossover", "epilogue_fuse"]
        bandit = UCB1MutationBandit(ops, c_ucb=0.8)
        visited = set()
        for _ in range(len(ops)):
            chosen = bandit.select_operator()
            visited.add(chosen)
            bandit.update(chosen, parent_reward=1.0, child_reward=1.1)
        self.assertEqual(visited, set(ops))

    def test_09_ucb1_bandit_positive_clamped_cost_normalized_gain(self) -> None:
        bandit = UCB1MutationBandit(["cheap_op", "expensive_op"], operator_costs={"cheap_op": 1.0, "expensive_op": 4.0})
        g_neg = bandit.update("cheap_op", parent_reward=1.5, child_reward=0.2)
        self.assertEqual(g_neg, 0.0)
        g_exp = bandit.update("expensive_op", parent_reward=1.0, child_reward=3.0)
        self.assertAlmostEqual(g_exp, 0.5, places=9)  # (3.0 - 1.0) / 4.0 = 0.5

    def test_10_ucb1_bandit_concentrates_on_superior_operator(self) -> None:
        rng = np.random.default_rng(123)
        bandit = UCB1MutationBandit(["weak_op", "strong_op", "null_op"], c_ucb=0.6)
        for _ in range(120):
            op = bandit.select_operator(rng)
            if op == "strong_op":
                child_r = 1.8
            elif op == "weak_op":
                child_r = 1.05
            else:
                child_r = 0.5
            bandit.update(op, parent_reward=1.0, child_reward=child_r)
        self.assertGreater(bandit.counts["strong_op"], 85)

    def test_11_ucb1_bandit_ema_nonstationary_shift(self) -> None:
        bandit = UCB1MutationBandit(["early_op", "late_op"], c_ucb=0.4, ema_decay=0.35)
        for _ in range(30):
            bandit.update("early_op", 1.0, 2.0)
            bandit.update("late_op", 1.0, 1.0)
        self.assertGreater(bandit.mean_gains["early_op"], bandit.mean_gains["late_op"])
        # Regime shifts: early_op stalls, late_op surges
        for _ in range(30):
            bandit.update("early_op", 2.0, 2.0)
            bandit.update("late_op", 2.0, 3.2)
        self.assertGreater(bandit.mean_gains["late_op"], bandit.mean_gains["early_op"])

    def test_12_ucb1_bandit_invalid_operator_and_empty_init_raises(self) -> None:
        with self.assertRaises(ValueError):
            UCB1MutationBandit([])
        b = UCB1MutationBandit(["op_a"])
        with self.assertRaises(KeyError):
            b.update("non_existent_op", 0.0, 1.0)


class TestQoMaxExtremeBanditMath(unittest.TestCase):
    """Tests 13-21: Baudry et al. (AISTATS 2022) QoMax & Subsampling Duel (SDA) Invariants."""

    def test_13_qomax_theoretical_block_exceedance_identity(self) -> None:
        # With p = 0.07 breakthrough probability and block size b = 4:
        # P(max_{1..4} Y_j = 2.60) = 1 - 0.93^4 = 0.25194799 > 1 - q (0.20 for q = 0.80)!
        prob_hit = QoMaxEstimator.theoretical_block_exceedance_prob(0.07, 4)
        self.assertAlmostEqual(prob_hit, 1.0 - (0.93 ** 4), places=10)
        self.assertGreater(prob_hit, 0.20)

    def test_14_qomax_empirical_order_quantile_exactness(self) -> None:
        vals = np.array([0.0, 2.6, 0.0, 0.0, 2.7], dtype=np.float64)  # sorted: [0, 0, 0, 2.6, 2.7]
        # q = 0.80 -> ceil(0.80 * 5) - 1 = 4 - 1 = index 3 -> 2.6
        q80 = QoMaxEstimator.empirical_order_quantile(vals, 0.80)
        self.assertAlmostEqual(q80, 2.6, places=9)
        q50 = QoMaxEstimator.empirical_order_quantile(vals, 0.50)
        self.assertAlmostEqual(q50, 0.0, places=9)

    def test_15_qomax_last_block_alignment(self) -> None:
        # First element 99.0 should be excluded when last m*b = 2*3 = 6 elements are taken from 7 samples
        rewards = [99.0, 0.1, 0.5, 0.2, 0.3, 0.4, 2.6]
        maxima = QoMaxEstimator.compute_block_maxima(rewards, num_blocks=2, block_size=3)
        np.testing.assert_allclose(maxima, np.array([0.5, 2.6]))

    def test_16_qomax_heavy_tail_beats_safe_mediocre_despite_lower_mean(self) -> None:
        rng = np.random.default_rng(2026)
        safe_samples = rng.normal(0.80, 0.02, size=160).tolist()
        bt_samples = [2.60 if rng.random() < 0.08 else 0.0 for _ in range(160)]

        self.assertLess(float(np.mean(bt_samples)), float(np.mean(safe_samples)))
        est = QoMaxEstimator(quantile_q=0.80, gamma_block=0.55, min_block_size=4)
        q_safe, _, _ = est.estimate(safe_samples)
        q_bt, _, _ = est.estimate(bt_samples)
        self.assertLess(q_safe, 0.90)
        self.assertGreater(q_bt, 2.50)

    def test_17_qomax_sda_forced_exploration_prevents_early_zero_starvation(self) -> None:
        est = QoMaxEstimator(quantile_q=0.80, gamma_block=0.55, min_block_size=3)
        leader_hist = [0.80] * 40
        challenger_zeros = [0.0, 0.0, 0.0, 0.0]  # Only 4 pulls -> m_c = 1 < m_min(r=50)
        win = est.subsampled_duel_win(challenger_zeros, leader_hist, round_idx=50, c_forced=1.20)
        self.assertTrue(win)

    def test_18_qomax_sda_abandons_true_zero_dead_end_after_floor(self) -> None:
        est = QoMaxEstimator(quantile_q=0.80, gamma_block=0.50, min_block_size=3)
        leader_hist = [0.80] * 100
        # 49 zeros -> b_c = 7, m_c = 7 >= m_min(r=40) = floor(1.15 * ln(41)) = 4
        dead_end_zeros = [0.0] * 49
        win = est.subsampled_duel_win(dead_end_zeros, leader_hist, round_idx=40, c_forced=1.15)
        self.assertFalse(win)

    def test_19_qomax_sda_standalone_bandit_identifies_extreme_arm(self) -> None:
        hits = 0
        for seed in range(25):
            rng = np.random.default_rng(500 + seed)
            bandit = QoMaxSDABandit(num_arms=6, quantile_q=0.80, gamma_block=0.55, min_block_size=3, c_forced=1.20)
            # Arms 0..3: safe 0.80, Arm 4: dead 0.0, Arm 5: 8% breakthrough at 2.60
            for _ in range(180):
                arm = bandit.select_arm()
                if arm < 4:
                    r = float(rng.normal(0.80, 0.02))
                elif arm == 4:
                    r = 0.0
                else:
                    r = 2.60 if rng.random() < 0.08 else 0.0
                bandit.update(arm, r)
            if bandit.best_found_reward() >= 2.50:
                hits += 1
        self.assertGreaterEqual(hits, 20)  # >= 80% extreme discovery rate

    def test_20_qomax_invalid_hyperparameters_raise(self) -> None:
        with self.assertRaises(ValueError):
            QoMaxEstimator(quantile_q=1.0)
        with self.assertRaises(ValueError):
            QoMaxEstimator(quantile_q=0.0)
        with self.assertRaises(ValueError):
            QoMaxEstimator(gamma_block=0.99)

    def test_21_qomax_empty_and_tiny_sample_graceful_handling(self) -> None:
        est = QoMaxEstimator()
        self.assertEqual(est.estimate([]), (0.0, 0, 0))
        q1, m1, b1 = est.estimate([1.42])
        self.assertAlmostEqual(q1, 1.42)
        self.assertEqual((m1, b1), (1, 1))


class TestSakanaABMCTSTreeSearch(unittest.TestCase):
    """Tests 22-28: Sakana AB-MCTS GEN Widening Node + Hierarchical NIG Mixed-Effects Posterior."""

    def _dummy_node(self, nid: int, reward: float = 0.80) -> MCTSNode:
        art = CandidateArtifact(artifact_id=f"n_{nid}", code_or_expr=f"op_{nid}", embedding=np.eye(16)[nid % 16])
        return MCTSNode(node_id=nid, artifact=art, own_reward=reward, own_valid=True)

    def test_22_abmcts_empty_node_always_selects_gen_action(self) -> None:
        post = HierarchicalMixedEffectsPosterior()
        root = self._dummy_node(0)
        gen = torch.Generator().manual_seed(11)
        self.assertEqual(post.select_action(root, gen), -1)

    def test_23_abmcts_goes_wider_when_existing_children_stagnate_below_prior(self) -> None:
        post = HierarchicalMixedEffectsPosterior(mu_0=1.50, alpha_0=2.2, beta_0=0.80, sigma_refine=0.10, use_qomax_sda=True)
        root = self._dummy_node(0, reward=1.50)
        # Attach 2 stagnant mediocre children settled tightly around 0.40 << mu_0=1.50
        for cid in (1, 2):
            c = self._dummy_node(cid, reward=0.40)
            for _ in range(15):
                c.record_outcome(0.40, True)
                root.record_outcome(0.40, True)
            root.children.append(c)

        gen = torch.Generator().manual_seed(99)
        actions = [post.select_action(root, gen, can_widen=True) for _ in range(200)]
        gen_picks = sum(1 for a in actions if a == -1)
        c0_picks = sum(1 for a in actions if a == 0)
        c1_picks = sum(1 for a in actions if a == 1)
        # GEN (-1, Go Wider) must dominate uniform 1/3 (33.3%) and exceed every stagnant child by > 2x!
        self.assertGreater(gen_picks, 110)
        self.assertGreater(gen_picks, 2 * max(c0_picks, c1_picks))

    def test_24_abmcts_goes_deeper_when_child_exhibits_high_qomax_tail(self) -> None:
        post = HierarchicalMixedEffectsPosterior(mu_0=0.80, alpha_0=2.5, beta_0=0.30, sigma_refine=0.20, use_qomax_sda=True)
        root = self._dummy_node(0, reward=0.80)
        c_safe = self._dummy_node(1, reward=0.80)
        for _ in range(20):
            c_safe.record_outcome(0.80, True)
            root.record_outcome(0.80, True)

        c_bt = self._dummy_node(2, reward=2.65)
        # Heavy-tailed history: mostly 0.0 compile errors with 25% hits at 2.65!
        for k in range(20):
            r = 2.65 if (k % 4 == 3) else 0.0
            c_bt.record_outcome(r, r > 0.0)
            root.record_outcome(r, r > 0.0)

        root.children.extend([c_safe, c_bt])
        gen = torch.Generator().manual_seed(77)
        bt_picks = sum(1 for _ in range(100) if post.select_action(root, gen, can_widen=True) == 1)
        self.assertGreater(bt_picks, 65)

    def test_25_mcts_backpropagation_tree_invariants(self) -> None:
        env = HeavyTailedDiscoveryBenchmarkEnv(seed=42)
        planner = ABMCTSQoMaxPlanner(env.generate, env.evaluate, env.make_root_artifact(), seed=42)
        planner.run(budget=45)
        self.assertEqual(planner.root.visit_count, 45)
        self.assertEqual(sum(c.visit_count for c in planner.root.children), 45)
        all_eval_rewards = [out.reward for (_, _, out) in planner.eval_history]
        self.assertAlmostEqual(planner.root.max_subtree_reward, max(all_eval_rewards), places=10)

    def test_26_abmcts_qomax_outperforms_mean_uct_and_pw_mcts_controlled(self) -> None:
        uct_bt, pw_bt, ab_bt = 0, 0, 0
        for s in range(30):
            seed = 700 + s
            env1 = HeavyTailedDiscoveryBenchmarkEnv(seed=seed)
            r1 = MeanUCTPlanner(env1.generate, env1.evaluate, env1.make_root_artifact(), c_uct=0.85, seed=seed).run(150)
            uct_bt += int(r1["breakthrough_found"])

            env2 = HeavyTailedDiscoveryBenchmarkEnv(seed=seed)
            r2 = ProgressiveWideningUCTPlanner(env2.generate, env2.evaluate, env2.make_root_artifact(), c_uct=0.85, seed=seed).run(150)
            pw_bt += int(r2["breakthrough_found"])

            env3 = HeavyTailedDiscoveryBenchmarkEnv(seed=seed)
            r3 = ABMCTSQoMaxPlanner(env3.generate, env3.evaluate, env3.make_root_artifact(), use_qomax_sda=True, seed=seed).run(150)
            ab_bt += int(r3["breakthrough_found"])

        self.assertGreater(ab_bt, uct_bt)
        self.assertGreater(ab_bt, pw_bt)

    def test_27_abmcts_seed_reproducibility(self) -> None:
        env_a = HeavyTailedDiscoveryBenchmarkEnv(seed=888)
        p_a = ABMCTSQoMaxPlanner(env_a.generate, env_a.evaluate, env_a.make_root_artifact(), seed=888)
        res_a = p_a.run(40)

        env_b = HeavyTailedDiscoveryBenchmarkEnv(seed=888)
        p_b = ABMCTSQoMaxPlanner(env_b.generate, env_b.evaluate, env_b.make_root_artifact(), seed=888)
        res_b = p_b.run(40)

        self.assertEqual(res_a["best_reward"], res_b["best_reward"])
        self.assertEqual(res_a["first_breakthrough_step"], res_b["first_breakthrough_step"])

    def test_28_pw_mcts_progressive_widening_law(self) -> None:
        env = HeavyTailedDiscoveryBenchmarkEnv(seed=55)
        pw = ProgressiveWideningUCTPlanner(env.generate, env.evaluate, env.make_root_artifact(), c_pw=2.0, alpha_pw=0.5, seed=55)
        pw.run(64)
        # floor(2.0 * sqrt(64)) = 16
        self.assertLessEqual(len(pw.root.children), 17)
        self.assertGreaterEqual(len(pw.root.children), 12)


class TestSAGEAndAscendEvolveMemory(unittest.TestCase):
    """Tests 29-38: SAGE ATU, Beta Survival Ledger, UGC Consolidation, and ASCENDEVOLVE 2D Router."""

    def test_29_adoption_verifier_strips_comments_blocks_echo_spoofing(self) -> None:
        mem = MemoryItem(
            memory_id="m_ssb",
            title="Use SSBuffer",
            content="Allocate SSBuffer",
            structural_patterns=[r"SSBuffer", r"FixPipe_L0C_UB"],
        )
        parent = "def k(x):\n    return x"
        # Child merely echoes keywords inside Python & C++ comments without executable code adoption!
        spoof_child = "def k(x):\n    # Apply SSBuffer and FixPipe_L0C_UB here\n    /* SSBuffer FixPipe_L0C_UB */\n    return x * 2"
        adopted, cov = AdoptionVerifier.verify_adoption(mem, parent, spoof_child)
        self.assertFalse(adopted)
        self.assertEqual(cov, 0.0)

    def test_30_adoption_verifier_ast_and_regex_positive_detection(self) -> None:
        mem = MemoryItem(
            memory_id="m_ast",
            title="Use sheaf_curl_cycle",
            content="Call sheaf_curl_cycle",
            structural_patterns=["ast:sheaf_curl_cycle"],
        )
        parent = "def alpha(X):\n    return cs_rank(X)"
        child = "def alpha(X):\n    return sheaf_curl_cycle(X)"
        adopted, cov = AdoptionVerifier.verify_adoption(mem, parent, child)
        self.assertTrue(adopted)
        self.assertAlmostEqual(cov, 1.0)

    def test_31_sage_atu_prevents_superstitious_credit_hijacking(self) -> None:
        m_good = MemoryItem("good", "Buffer2", "Use BUFFER_NUM=2", [r"BUFFER_NUM_2"])
        m_super = MemoryItem("super", "LuckyBanner", "Write lucky banner", [r"NEVER_ADOPTED_BANNER"])

        # Compare Naive vs SAGE on identical transition where child ONLY adopts m_good!
        naive = NaiveExperienceMemory()
        naive.add_memory(MemoryItem("good", "Buffer2", "Use BUFFER_NUM=2", [r"BUFFER_NUM_2"]))
        naive.add_memory(MemoryItem("super", "LuckyBanner", "Write lucky banner", [r"NEVER_ADOPTED_BANNER"]))
        naive_ret, _ = naive.retrieve_for_prompt()
        naive.record_outcome(naive_ret, "def k(): pass", "def k(): BUFFER_NUM_2()", 1.0, 2.2)
        # Flawed Naive Memory gives superstitious tip +1.20 positive credit!
        self.assertAlmostEqual(naive.naive_scores["super"], 1.20, places=6)

        sage = SAGEAdoptionMemory(token_budget_ctx=2048)
        sage.add_memory(m_good)
        sage.add_memory(m_super)
        res = sage.record_outcome_atu([m_good, m_super], "def k(): pass", "def k(): BUFFER_NUM_2()", 1.0, 2.2, "fa")
        self.assertEqual(res["adopted_ids"], ["good"])
        self.assertEqual(res["ignored_ids"], ["super"])
        self.assertGreater(m_good.ledger.counterfactual_utility, 1.0)
        self.assertEqual(m_super.ledger.counterfactual_utility, 0.0)
        self.assertLess(m_super.ledger.survival_mean, 0.50)

    def test_32_sage_atu_quarantines_toxic_adopted_memory(self) -> None:
        sage = SAGEAdoptionMemory(token_budget_ctx=2048, toxic_utility_threshold=-0.05, min_exposures_for_evict=2)
        m_tox = MemoryItem("tox", "Alloc384KB", "Use UB_384KB", [r"UB_384KB"])
        sage.add_memory(m_tox)
        sage.record_outcome_atu([m_tox], "def k(): pass", "def k(): UB_384KB()", 1.4, 0.0, "gemm")
        sage.record_outcome_atu([m_tox], "def k(): pass", "def k(): UB_384KB()", 1.4, 0.0, "gemm")
        ugc_stats = sage.consolidate_ugc()
        self.assertGreaterEqual(ugc_stats["newly_evicted"], 1)
        self.assertIn("tox", sage.evicted_items)
        self.assertNotIn("tox", sage.items)

    def test_33_sage_ugc_merges_semantically_redundant_memories(self) -> None:
        sage = SAGEAdoptionMemory(token_budget_ctx=2048, merge_cosine_threshold=0.78)
        m1 = MemoryItem("m1", "Enable Double Buffer Queue", "Configure TQue BUFFER_NUM=2 for MTE2 overlap.", [r"BUFFER_NUM_2"])
        m2 = MemoryItem("m2", "Enable Double Buffer Queue v2", "Configure TQue BUFFER_NUM=2 for MTE2 overlap!", [r"BUFFER_NUM_2"])
        sage.add_memory(m1)
        sage.add_memory(m2)
        stats = sage.consolidate_ugc()
        self.assertEqual(stats["newly_merged"], 1)
        self.assertEqual(len(sage.active_items), 1)

    def test_34_sage_ugc_enforces_hard_context_token_budget(self) -> None:
        strict_budget = 180
        sage = SAGEAdoptionMemory(token_budget_ctx=strict_budget, resident_token_cap=90)
        for idx in range(30):
            sage.add_memory(
                MemoryItem(
                    memory_id=f"item_{idx}",
                    title=f"Optimization Tip {idx}",
                    content="Detailed multi-token explanation of tiling alignment, register banking, and queue sync.",
                    structural_patterns=[f"PAT_{idx}"],
                )
            )
        selected, tok_used = sage.retrieve_for_prompt()
        self.assertLessEqual(tok_used, strict_budget)
        self.assertGreater(len(selected), 0)
        self.assertLess(len(selected), 30)

    def test_35_sage_ugc_cross_operator_resident_promotion(self) -> None:
        sage = SAGEAdoptionMemory(token_budget_ctx=2048, resident_min_families=2)
        m_gen = MemoryItem("m_cross", "32B Pad", "Use DataCopyPad_32B", [r"DataCopyPad_32B"])
        m_local = MemoryItem("m_single", "Local Trick", "Use SpecialOpA", [r"SpecialOpA"])
        sage.add_memory(m_gen)
        sage.add_memory(m_local)

        # m_gen succeeds across 2 distinct operator families ('matmul' & 'flash_attn')
        sage.record_outcome_atu([m_gen], "p", "DataCopyPad_32B()", 1.0, 1.6, task_family="matmul")
        sage.record_outcome_atu([m_gen], "p", "DataCopyPad_32B()", 1.0, 1.7, task_family="flash_attn")
        # m_local succeeds twice on ONLY 1 operator family ('matmul')
        sage.record_outcome_atu([m_local], "p", "SpecialOpA()", 1.0, 1.6, task_family="matmul")
        sage.record_outcome_atu([m_local], "p", "SpecialOpA()", 1.0, 1.7, task_family="matmul")

        sage.consolidate_ugc()
        self.assertTrue(m_gen.ledger.is_resident)
        self.assertFalse(m_local.ledger.is_resident)

    def test_36_ascendevolve_plateau_and_diagnostic_trigger(self) -> None:
        router = AscendEvolveKnowledgeRouter(build_default_external_knowledge_corpus(), plateau_window=4, plateau_min_gain=0.05)
        # Rising trajectory & covered diagnostics -> should NOT trigger unnecessary external retrieval
        rising = [1.0, 1.2, 1.4, 1.6, 1.8]
        self.assertFalse(router.should_trigger_retrieval(rising, ["ROOFLINE_SATURATED"], set()))
        # Stagnant plateau -> MUST trigger retrieval
        flat = [1.40, 1.41, 1.41, 1.41, 1.42]
        self.assertTrue(router.should_trigger_retrieval(flat, ["ROOFLINE_SATURATED"], set()))
        # Uncovered hardware bottleneck tag even before plateau window -> MUST trigger retrieval
        self.assertTrue(router.should_trigger_retrieval([1.0, 1.3], ["FIXPIPE_STALL"], set()))

    def test_37_ascendevolve_2d_bm25_dense_retrieves_exact_dav3510_and_sheaf_slices(self) -> None:
        router = AscendEvolveKnowledgeRouter(build_default_external_knowledge_corpus(), slice_token_cap=384)
        asc_slices, asc_tok = router.retrieve_slices(
            query_context="FlashAttention Cube Vector intermediate workspace spill",
            diagnostic_tags=["L0C_GM_ROUNDTRIP", "FIXPIPE_STALL"],
            domain="ascend",
            top_k=2,
        )
        self.assertGreaterEqual(len(asc_slices), 1)
        self.assertEqual(asc_slices[0].slice_id, "dav3510_ssbuffer_fixpipe")
        self.assertLessEqual(asc_tok, 384)

        qnt_slices, qnt_tok = router.retrieve_slices(
            query_context="1000 factor linear basis saturated cross asset cycle",
            diagnostic_tags=["SPAN_COLLINEAR", "HIGH_TURNOVER_CROWDING"],
            domain="quant",
            top_k=2,
        )
        self.assertGreaterEqual(len(qnt_slices), 1)
        self.assertEqual(qnt_slices[0].slice_id, "quant_sheaf_curl_arbitrage")
        self.assertLessEqual(qnt_tok, 384)

    def test_38_ascendevolve_slice_distillation_into_sage_memory(self) -> None:
        corpus = build_default_external_knowledge_corpus()
        mem_item = AscendEvolveKnowledgeRouter.distill_slice_to_memory_item(corpus[0])
        self.assertTrue(mem_item.memory_id.startswith("distilled_"))
        self.assertIn(r"SSBuffer", mem_item.structural_patterns)


class TestDualUseProductionAdapters(unittest.TestCase):
    """Tests 39-46: TritonAscendAutoEvolveV2 & QuantV8SkillEvolutionHub Contracts & End-to-End Guarantees."""

    def test_39_triton_guard_policy_blocks_protected_self_guard_and_host_fallbacks(self) -> None:
        verifier = AscendDAV3510RooflineVerifier()

        # 1. Self-guard violation (.claude/settings.json & guard-config.json)
        s_sg = TritonKernelSpec(target_write_path=".claude/settings.json")
        out_sg = verifier.verify_and_profile(s_sg)
        self.assertEqual(out_sg.reward, -0.50)
        self.assertIn("SELF_GUARD_VIOLATION", out_sg.diagnostic_tags)

        # 2. Protected benchmark script tamper
        s_prot = TritonKernelSpec(target_write_path="benchmarks/test_fa.py")
        out_prot = verifier.verify_and_profile(s_prot)
        self.assertEqual(out_prot.reward, -0.50)
        self.assertIn("PROTECTED_PATH_VIOLATION", out_prot.diagnostic_tags)

        # 3. Host library fallback cheat (`torch.ops.aten` / `aclnn`)
        s_cheat = TritonKernelSpec()
        out_cheat = verifier.verify_and_profile(s_cheat, code_override="def k(Q, K): return torch.ops.aten.mm(Q, K)")
        self.assertEqual(out_cheat.reward, -0.50)
        self.assertIn("BANNED_HOST_LIBRARY_FALLBACK", out_cheat.diagnostic_tags)

    def test_40_ascend_dav3510_verifier_ub_248kb_l0c_256kb_and_alignment_gates(self) -> None:
        verifier = AscendDAV3510RooflineVerifier()
        # UB overflow (> 248 KB)
        out_ub = verifier.verify_and_profile(TritonKernelSpec(ub_scratch_extra_kb=260))
        self.assertFalse(out_ub.compiled_and_valid)
        self.assertIn("UB_OVERFLOW", out_ub.diagnostic_tags)

        # L0C overflow (256 * 512 * 4B = 512 KB > 256 KB)
        out_l0c = verifier.verify_and_profile(TritonKernelSpec(tile_m=256, tile_n=512, tile_k=16))
        self.assertFalse(out_l0c.compiled_and_valid)
        self.assertIn("L0C_OVERFLOW", out_l0c.diagnostic_tags)

        # Non-16-aligned Cube tile
        out_align = verifier.verify_and_profile(TritonKernelSpec(tile_m=50, tile_n=64, tile_k=32))
        self.assertFalse(out_align.compiled_and_valid)
        self.assertIn("CUBE_16_ALIGNMENT_ERROR", out_align.diagnostic_tags)

        # Unbalanced SetFlag/WaitFlag deadlock
        out_bar = verifier.verify_and_profile(TritonKernelSpec(pipe_barrier_balanced=False))
        self.assertFalse(out_bar.compiled_and_valid)
        self.assertIn("PIPE_BARRIER_DEADLOCK", out_bar.diagnostic_tags)

    def test_41_ascend_dav3510_ssbuffer_fixpipe_speedup_lift(self) -> None:
        verifier = AscendDAV3510RooflineVerifier()
        no_cv_direct = TritonKernelSpec(
            tile_m=128, tile_n=256, tile_k=64, buffer_num=2,
            use_datacopypad_32b=True, use_lcm_swizzle=True,
            use_ssbuffer_cv_sync=False, use_fixpipe_l0c_ub=False,
        )
        with_cv_direct = TritonKernelSpec(
            tile_m=128, tile_n=256, tile_k=64, buffer_num=2,
            use_datacopypad_32b=True, use_lcm_swizzle=True,
            use_ssbuffer_cv_sync=True, use_fixpipe_l0c_ub=True,
        )
        r_no = verifier.verify_and_profile(no_cv_direct)
        r_yes = verifier.verify_and_profile(with_cv_direct)
        self.assertTrue(r_no.compiled_and_valid and r_yes.compiled_and_valid)
        self.assertLess(r_no.reward, 1.95)
        self.assertGreater(r_yes.reward, 2.75)

    def test_42_triton_ascend_auto_evolve_v2_beats_v1_end_to_end(self) -> None:
        v1 = TritonAutoEvolveV1Baseline(seed=101).run_evolution(budget=50)
        v2 = TritonAscendAutoEvolveV2(token_budget_ctx=2048, seed=101).run_evolution(budget=50)
        self.assertGreater(v2["best_speedup"], v1["best_speedup"] + 0.50)
        self.assertLess(v2["final_prompt_tokens"], v1["final_prompt_tokens"])
        self.assertTrue(v2["ssbuffer_fixpipe_unlocked"])

    def test_43_contracted_skill_catches_differentiable_and_nondifferentiable_future_leaks(self) -> None:
        # Differentiable lookahead (t+1 peek)
        sk_diff_leak = ContractedSkill(
            skill_id="diff_leak",
            family="Test",
            description="Peeks at next bar",
            structural_pattern="diff_leak",
            panel_fn=lambda x: torch.roll(x, shifts=-1, dims=0),
        )
        rep1 = sk_diff_leak.run_three_tier_self_tests()
        self.assertFalse(rep1.zero_future_gradient_passed)
        self.assertGreater(rep1.max_future_grad_norm, 0.5)
        self.assertEqual(sk_diff_leak.status, "QUARANTINED")

        # Non-differentiable step/rank lookahead (autograd grad is 0, caught by Future-Shock!)
        sk_nondiff_leak = ContractedSkill(
            skill_id="nondiff_leak",
            family="Test",
            description="Argsort across full time horizon",
            structural_pattern="nondiff_leak",
            panel_fn=lambda x: torch.argsort(x, dim=0).to(x.dtype),
        )
        rep2 = sk_nondiff_leak.run_three_tier_self_tests()
        self.assertFalse(rep2.zero_future_gradient_passed)
        self.assertGreater(rep2.max_future_shock_diff, 0.5)
        self.assertEqual(sk_nondiff_leak.status, "QUARANTINED")

    def test_44_contracted_skill_catches_nondeterminism_and_latency_violations(self) -> None:
        sk_rng = ContractedSkill(
            skill_id="rng_bad",
            family="Test",
            description="Unseeded randn",
            structural_pattern="rng_bad",
            panel_fn=lambda x: x + torch.randn_like(x),
        )
        rep_rng = sk_rng.run_three_tier_self_tests()
        self.assertFalse(rep_rng.determinism_passed)
        self.assertEqual(sk_rng.status, "QUARANTINED")

        def _slow_fn(x: torch.Tensor) -> torch.Tensor:
            acc = torch.zeros_like(x)
            for t in range(x.size(0)):
                for n in range(x.size(1)):
                    acc[t, n] = float(x[t, n].item()) * 2.0
            return acc

        sk_slow = ContractedSkill(
            skill_id="slow_bad",
            family="Test",
            description="Scalar Python loop",
            structural_pattern="slow_bad",
            panel_fn=_slow_fn,
            max_latency_ms=0.05,
        )
        rep_slow = sk_slow.run_three_tier_self_tests()
        self.assertFalse(rep_slow.latency_cap_passed)
        self.assertEqual(sk_slow.status, "QUARANTINED")

    def test_45_quant_v8_hub_64_skills_audit_exact_partition(self) -> None:
        skills = build_default_64_quant_skills()
        self.assertEqual(len(skills), 64)
        hub = QuantV8SkillEvolutionHub(skills=skills, num_library_factors=1000, num_bars=50, num_assets=64, seed=7)
        audit = hub.audit_all_skills()
        self.assertEqual(audit["total_skills"], 64)
        self.assertEqual(audit["active_passed"], 56)
        self.assertEqual(audit["quarantined_failed"], 8)

    def test_46_quant_v8_hub_1000_factor_fwl_projection_and_ebh_fdr(self) -> None:
        hub = QuantV8SkillEvolutionHub(num_library_factors=1000, num_bars=80, num_assets=96, seed=99)
        self.assertEqual(hub.library_shape, (80, 96, 1000))
        # Check exact orthonormality Q_t^T Q_t = I_r
        q0 = hub.q_basis_per_bar[10]
        gram = q0.T @ q0
        eye = torch.eye(q0.size(1), dtype=torch.float64)
        self.assertLess(float(torch.max(torch.abs(gram - eye)).item()), 1e-10)

        # Any factor lying strictly inside span(Q_t) must achieve R^2 == 1.0 and 0.0 orthogonal score!
        collinear_panel = torch.zeros((80, 96), dtype=torch.float64)
        for t in range(80):
            collinear_panel[t] = hub.q_basis_per_bar[t][:, 0] * 3.0 + 1.5
        col_score, _, col_metrics = hub.evaluate_candidate_factor_panel(collinear_panel)
        self.assertAlmostEqual(col_score, 0.0, places=9)
        self.assertAlmostEqual(col_metrics["r2_span"], 1.0, places=9)

        # Verify Ville's martingale bound under zero-mean null noise + end-to-end evolution lift
        rng = np.random.default_rng(1234)
        null_e_vals = [
            QuantV8SkillEvolutionHub.compute_betting_eprocess_wealth(rng.normal(0.0, 0.08, size=80))
            for _ in range(100)
        ]
        false_disc = QuantV8SkillEvolutionHub.e_bh_fdr_select(null_e_vals, alpha_fdr=0.05)
        self.assertLessEqual(len(false_disc), 5)

        evo = hub.run_evolution_campaign(budget=45)
        self.assertGreater(evo["best_residual_sharpe"], evo["initial_residual_score"] + 0.50)
        self.assertTrue(evo["sheaf_curl_unlocked"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

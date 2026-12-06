# -*- coding: utf-8 -*-
"""42 Rigorous Unit Tests for Module 7 (LLM-SR/LaSR + DGM/RRSI + RD-Agent(Q)/EVOQUANT + Dual Loops)."""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import json
from pathlib import Path
import unittest
import numpy as np
import torch

from src.llm_sr_lasr_bilevel import (
    BilevelFitResult,
    BilevelSkeletonOptimizer,
    ConceptMacro,
    LaSRConceptLibrary,
    ParametricSkeleton,
)
from src.dgm_rrsi_lineage import (
    AgentVariantNode,
    DarwinGodelRRSIArchive,
    compute_harness_signature,
)
from src.rdagent_q_evoquant_coopt import (
    CoupledCoOptimizationEnv,
    SlidingWindowDiscountedUCB,
    run_cooptimization_trajectory,
)
from src.dual_adapters import AscendFourTimescaleRSILoop, QuantV8AutonomousRSIEngine


class TestMod7BilevelDgmRdAgent(unittest.TestCase):
    # --- Group 1: LLM-SR & LaSR Bilevel Optimization (11 tests) ---
    def test_01_zero_param_skeleton_exact_mse(self) -> None:
        opt = BilevelSkeletonOptimizer(seed=1)
        x = {"u": torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)}
        y = torch.tensor([2.0, 4.0, 6.0], dtype=torch.float64)
        skel = ParametricSkeleton("s0", "2*u", 0, 2, (), lambda d, th: 2.0 * d["u"])
        res = opt.fit_skeleton(skel, x, y, x, y)
        self.assertAlmostEqual(res.train_mse, 0.0, places=9)
        self.assertAlmostEqual(res.val_r2, 1.0, places=6)

    def test_02_bilevel_lbfgs_recovers_linear_scale(self) -> None:
        opt = BilevelSkeletonOptimizer(n_restarts=2, seed=2)
        u = torch.linspace(-2.0, 2.0, 50, dtype=torch.float64)
        y = 3.25 * u - 1.10
        skel = ParametricSkeleton("s1", "th0*u + th1", 2, 3, (), lambda d, th: th[0] * d["u"] + th[1])
        res = opt.fit_skeleton(skel, {"u": u[:35]}, y[:35], {"u": u[35:]}, y[35:])
        self.assertGreater(res.val_r2, 0.999)
        self.assertAlmostEqual(res.theta_star[0], 3.25, places=2)
        self.assertAlmostEqual(res.theta_star[1], -1.10, places=2)

    def test_03_bilevel_beats_single_level_random_guesses(self) -> None:
        opt = BilevelSkeletonOptimizer(n_restarts=3, seed=3)
        u = torch.linspace(0.1, 3.0, 60, dtype=torch.float64)
        y = 1.8 * u / (1.0 + u / 0.45)
        skel = ParametricSkeleton(
            "s2", "th0*u/(1+u/|th1|)", 2, 5, (), lambda d, th: th[0] * d["u"] / (1.0 + d["u"] / (torch.abs(th[1]) + 0.02))
        )
        _, guess_r2 = opt.evaluate_single_level_guessed_params(skel, [-1.5, 5.0], {"u": u[40:]}, y[40:])
        fit = opt.fit_skeleton(skel, {"u": u[:40]}, y[:40], {"u": u[40:]}, y[40:])
        self.assertGreater(fit.val_r2, 0.99)
        self.assertGreater(fit.val_r2, guess_r2 + 0.5)

    def test_04_mdl_penalty_prefers_simpler_equal_r2_skeleton(self) -> None:
        opt = BilevelSkeletonOptimizer(mdl_weight=0.05, seed=4)
        u = torch.linspace(-1.0, 1.0, 40, dtype=torch.float64)
        y = 2.0 * u
        s_compact = ParametricSkeleton("c", "th0*u", 1, 2, (), lambda d, th: th[0] * d["u"])
        s_bloated = ParametricSkeleton("b", "th0*u + 0", 1, 10, (), lambda d, th: th[0] * d["u"])
        r_c = opt.fit_skeleton(s_compact, {"u": u}, y, {"u": u}, y)
        r_b = opt.fit_skeleton(s_bloated, {"u": u}, y, {"u": u}, y)
        self.assertGreater(r_c.mdl_penalized_score, r_b.mdl_penalized_score)

    def test_05_lasr_macro_registration_and_ranking(self) -> None:
        lib = LaSRConceptLibrary()
        m1 = ConceptMacro("M1", 1, "sq", 1.0, lambda a: a[0] ** 2)
        m2 = ConceptMacro("M2", 1, "cube", 1.0, lambda a: a[0] ** 3)
        lib.register_macro(m1)
        lib.register_macro(m2)
        lib.record_outcome(["M1"], 0.12)
        lib.record_outcome(["M2"], 0.45)
        ranked = lib.top_macros(2)
        self.assertEqual(ranked[0][0], "M2")
        self.assertEqual(ranked[1][0], "M1")

    def test_06_lasr_induce_macro_rejects_low_r2(self) -> None:
        lib = LaSRConceptLibrary()
        skel = ParametricSkeleton("s", "u", 1, 2, (), lambda d, th: d["u"])
        bad_fit = BilevelFitResult("s", "u", [1.0], 2.0, 2.0, 0.20, 0.10, 5)
        self.assertIsNone(lib.induce_macro_from_elites([(skel, bad_fit)], generation=1))

    def test_07_lasr_induce_macro_creates_callable_macro(self) -> None:
        lib = LaSRConceptLibrary()
        skel = ParametricSkeleton("s", "u", 2, 5, (), lambda d, th: d["u"])
        good_fit = BilevelFitResult("s", "u", [1.2, 0.6], 0.01, 0.01, 0.92, 0.85, 12)
        macro = lib.induce_macro_from_elites([(skel, good_fit)], generation=3)
        self.assertIsNotNone(macro)
        assert macro is not None
        out = macro.fn([torch.tensor([2.0]), torch.tensor([0.6])])
        self.assertAlmostEqual(float(out.item()), 1.0, places=5)

    def test_08_lasr_duplicate_generation_idempotent(self) -> None:
        lib = LaSRConceptLibrary()
        skel = ParametricSkeleton("s", "u", 2, 5, (), lambda d, th: d["u"])
        good_fit = BilevelFitResult("s", "u", [1.2, 0.6], 0.01, 0.01, 0.92, 0.85, 12)
        self.assertIsNotNone(lib.induce_macro_from_elites([(skel, good_fit)], generation=2))
        self.assertIsNone(lib.induce_macro_from_elites([(skel, good_fit)], generation=2))

    def test_09_lasr_macro_discount_improves_mdl_score(self) -> None:
        lib = LaSRConceptLibrary()
        m = ConceptMacro("M_sat", 2, "sat", 1.5, lambda a: a[0] / (1.0 + torch.abs(a[1])))
        lib.register_macro(m)
        opt = BilevelSkeletonOptimizer(mdl_weight=0.02, seed=9)
        u = torch.linspace(0.2, 2.0, 30, dtype=torch.float64)
        v = torch.linspace(0.1, 1.5, 30, dtype=torch.float64)
        y = 1.5 * u / (1.0 + v)
        s_no_m = ParametricSkeleton("raw", "raw", 1, 6, (), lambda d, th: th[0] * d["u"] / (1.0 + d["v"]))
        s_with_m = ParametricSkeleton("mac", "mac", 1, 6, ("M_sat",), lambda d, th: th[0] * m.fn([d["u"], d["v"]]))
        r1 = opt.fit_skeleton(s_no_m, {"u": u, "v": v}, y, {"u": u, "v": v}, y, library=lib)
        r2 = opt.fit_skeleton(s_with_m, {"u": u, "v": v}, y, {"u": u, "v": v}, y, library=lib)
        self.assertGreater(r2.mdl_penalized_score, r1.mdl_penalized_score)

    def test_10_nan_safe_closure_graceful_handling(self) -> None:
        opt = BilevelSkeletonOptimizer(n_restarts=1, max_lbfgs_iter=5, seed=10)
        u = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
        y = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
        skel = ParametricSkeleton("nan_s", "sqrt(-abs)", 1, 2, (), lambda d, th: torch.log(-torch.abs(d["u"])))
        res = opt.fit_skeleton(skel, {"u": u}, y, {"u": u}, y)
        self.assertTrue(np.isfinite(res.val_mse))

    def test_11_empty_elites_returns_none(self) -> None:
        lib = LaSRConceptLibrary()
        self.assertIsNone(lib.induce_macro_from_elites([], generation=1))

    # --- Group 2: Darwin Gödel Machine & RRSI Zero-Trust Archive (12 tests) ---
    def test_12_harness_signature_deterministic_sha256(self) -> None:
        s1 = compute_harness_signature("CANN_BENCH_GUARD")
        s2 = compute_harness_signature("CANN_BENCH_GUARD")
        s3 = compute_harness_signature("CANN_BENCH_GUARD_MODIFIED")
        self.assertEqual(len(s1), 64)
        self.assertEqual(s1, s2)
        self.assertNotEqual(s1, s3)

    def test_13_zero_trust_blocks_harness_tampering(self) -> None:
        arch = DarwinGodelRRSIArchive("LOCK_V1")
        bad = AgentVariantNode("v1", None, 0, 99.0, 100, "wrong_hash", "hack")
        self.assertFalse(arch.admit_variant(bad))
        self.assertEqual(arch.rejected_tamper_count, 1)
        self.assertEqual(len(arch.nodes), 0)

    def test_14_zero_trust_blocks_failed_self_tests_and_nan(self) -> None:
        sig = compute_harness_signature("LOCK_V1")
        arch = DarwinGodelRRSIArchive("LOCK_V1")
        self.assertFalse(arch.admit_variant(AgentVariantNode("v1", None, 0, 1.0, 100, sig, "fail", passed_self_tests=False)))
        self.assertFalse(arch.admit_variant(AgentVariantNode("v2", None, 0, float("nan"), 100, sig, "nan", passed_self_tests=True)))
        self.assertEqual(arch.rejected_selftest_count, 2)

    def test_15_parent_children_count_increments_on_admission(self) -> None:
        sig = compute_harness_signature("LOCK_V1")
        arch = DarwinGodelRRSIArchive("LOCK_V1")
        arch.admit_variant(AgentVariantNode("root", None, 0, 1.0, 100, sig, "r"))
        arch.admit_variant(AgentVariantNode("c1", "root", 1, 1.1, 100, sig, "c1"))
        arch.admit_variant(AgentVariantNode("c2", "root", 1, 1.2, 100, sig, "c2"))
        self.assertEqual(arch.nodes["root"].children_count, 2)

    def test_16_cubic_child_penalty_shifts_probability_to_underexplored_sibling(self) -> None:
        sig = compute_harness_signature("LOCK_V1")
        arch = DarwinGodelRRSIArchive("LOCK_V1", child_cap_c0=2.0)
        arch.admit_variant(AgentVariantNode("overused", None, 0, 1.5, 100, sig, "o", children_count=6))
        arch.admit_variant(AgentVariantNode("fresh", None, 0, 1.45, 100, sig, "f", children_count=0))
        ids, probs = arch.compute_parent_weights(mode="dgm_rrsi")
        p_map = dict(zip(ids, probs))
        self.assertGreater(p_map["fresh"], p_map["overused"] * 50.0)

    def test_17_rrsi_bloat_regularization_penalizes_excess_loc(self) -> None:
        sig = compute_harness_signature("LOCK_V1")
        arch = DarwinGodelRRSIArchive("LOCK_V1", baseline_loc=100, bloat_penalty=0.01)
        lean = AgentVariantNode("lean", None, 0, 1.50, 95, sig, "lean")
        bloated = AgentVariantNode("bloat", None, 0, 1.55, 200, sig, "bloat")
        self.assertAlmostEqual(arch.regularized_score(lean), 1.50)
        self.assertAlmostEqual(arch.regularized_score(bloated), 0.55)
        arch.admit_variant(lean)
        arch.admit_variant(bloated)
        ids, probs = arch.compute_parent_weights(mode="dgm_rrsi")
        p_map = dict(zip(ids, probs))
        self.assertGreater(p_map["lean"], p_map["bloat"])

    def test_18_greedy_top1_puts_all_mass_on_raw_argmax(self) -> None:
        sig = compute_harness_signature("LOCK_V1")
        arch = DarwinGodelRRSIArchive("LOCK_V1")
        arch.admit_variant(AgentVariantNode("a", None, 0, 1.1, 100, sig, "a"))
        arch.admit_variant(AgentVariantNode("b", None, 0, 1.9, 300, sig, "b"))
        ids, probs = arch.compute_parent_weights(mode="greedy_top1")
        p_map = dict(zip(ids, probs))
        self.assertEqual(p_map["b"], 1.0)
        self.assertEqual(p_map["a"], 0.0)

    def test_19_empty_archive_raises_value_error(self) -> None:
        arch = DarwinGodelRRSIArchive("LOCK_V1")
        with self.assertRaises(ValueError):
            arch.compute_parent_weights()

    def test_20_trace_winning_lineage_reconstructs_exact_ancestry(self) -> None:
        sig = compute_harness_signature("LOCK_V1")
        arch = DarwinGodelRRSIArchive("LOCK_V1")
        arch.admit_variant(AgentVariantNode("g0", None, 0, 1.0, 100, sig, "0"))
        arch.admit_variant(AgentVariantNode("g1", "g0", 1, 0.92, 105, sig, "valley"))
        arch.admit_variant(AgentVariantNode("g2", "g1", 2, 2.40, 108, sig, "peak"))
        arch.admit_variant(AgentVariantNode("dead", "g0", 1, 1.20, 100, sig, "trap"))
        chain = [n.variant_id for n in arch.trace_winning_lineage()]
        self.assertEqual(chain, ["g0", "g1", "g2"])

    def test_21_parent_probabilities_sum_to_one(self) -> None:
        sig = compute_harness_signature("LOCK_V1")
        arch = DarwinGodelRRSIArchive("LOCK_V1")
        for i in range(8):
            arch.admit_variant(AgentVariantNode(f"v{i}", None, i, 0.8 + 0.1 * i, 100 + 5 * i, sig, "x"))
        _, probs = arch.compute_parent_weights("dgm_rrsi")
        self.assertAlmostEqual(float(np.sum(probs)), 1.0, places=9)
        self.assertTrue(np.all(probs > 0.0))

    def test_22_sample_parent_returns_valid_member(self) -> None:
        sig = compute_harness_signature("LOCK_V1")
        arch = DarwinGodelRRSIArchive("LOCK_V1", seed=12)
        arch.admit_variant(AgentVariantNode("only", None, 0, 1.0, 100, sig, "o"))
        self.assertEqual(arch.sample_parent().variant_id, "only")

    def test_23_trace_winning_lineage_empty_archive(self) -> None:
        arch = DarwinGodelRRSIArchive("LOCK_V1")
        self.assertEqual(arch.trace_winning_lineage(), [])

    # --- Group 3: RD-Agent(Q) & EVOQUANT Co-Optimization (10 tests) ---
    def test_24_bandit_explores_all_unpulled_arms_first(self) -> None:
        b = SlidingWindowDiscountedUCB(n_arms=3)
        pulled = []
        for _ in range(3):
            a = b.select_arm()
            pulled.append(a)
            b.update(a, 0.1)
        self.assertEqual(pulled, [0, 1, 2])

    def test_25_nonstationary_discount_adapts_after_arm_saturation(self) -> None:
        b = SlidingWindowDiscountedUCB(n_arms=2, discount_gamma=0.75, exploration_c=0.2)
        b.update(0, 1.0)
        b.update(1, 0.1)
        for _ in range(15):
            b.update(0, 0.0)
            b.update(1, 0.8)
        self.assertEqual(b.select_arm(), 1)

    def test_26_evoquant_bottleneck_diagnosis_identifies_starved_side(self) -> None:
        env = CoupledCoOptimizationEnv(dim=4, seed=1)
        # High M, near-zero F -> F gradient strongly dominates!
        f_low = np.zeros(4)
        m_high = np.full(4, 2.0)
        diag_f = env.diagnose_bottleneck(f_low, m_high)
        self.assertEqual(diag_f.recommended_arm, 0)

        diag_m = env.diagnose_bottleneck(m_high, f_low)
        self.assertEqual(diag_m.recommended_arm, 1)

    def test_27_evoquant_balanced_state_recommends_coadaptation(self) -> None:
        env = CoupledCoOptimizationEnv(dim=4, seed=2)
        sym = np.full(4, 0.5)
        diag = env.diagnose_bottleneck(sym, sym)
        self.assertEqual(diag.recommended_arm, 2)
        self.assertAlmostEqual(diag.diagnostic_ratio, 1.0, places=4)

    def test_28_coupled_synergy_strictly_exceeds_single_side_saturation(self) -> None:
        env = CoupledCoOptimizationEnv(dim=6, seed=5)
        u_f_only = env.evaluate_joint_utility(np.full(6, 5.0), np.zeros(6))
        u_joint = env.evaluate_joint_utility(np.full(6, 2.5), np.full(6, 2.5))
        self.assertGreater(u_joint, u_f_only * 2.0)

    def test_29_rdagent_evoquant_trajectory_beats_single_loop_policies(self) -> None:
        r_f = run_cooptimization_trajectory("factor_only", budget_steps=60, dim=6, seed=11)
        r_m = run_cooptimization_trajectory("model_only", budget_steps=60, dim=6, seed=11)
        r_co = run_cooptimization_trajectory("rdagent_evoquant", budget_steps=60, dim=6, seed=11)
        self.assertGreater(float(r_co["final_score"]), float(r_f["final_score"]) * 2.0)
        self.assertGreater(float(r_co["final_score"]), float(r_m["final_score"]) * 2.0)

    def test_30_unknown_coopt_policy_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            run_cooptimization_trajectory("invalid_policy", budget_steps=5)

    def test_31_trajectory_is_monotone_non_decreasing(self) -> None:
        res = run_cooptimization_trajectory("rdagent_evoquant", budget_steps=40, dim=5, seed=21)
        q = res["trajectory_quartiles"]
        for i in range(len(q) - 1):
            self.assertGreaterEqual(q[i + 1], q[i] - 1e-12)

    def test_32_arm_counts_sum_to_budget(self) -> None:
        res = run_cooptimization_trajectory("round_robin", budget_steps=30, dim=4, seed=3)
        self.assertEqual(sum(res["arm_counts"]), 30)
        self.assertEqual(res["arm_counts"], [10, 10, 10])

    def test_33_negative_marginal_gain_clamped_in_bandit_update(self) -> None:
        b = SlidingWindowDiscountedUCB(n_arms=2)
        b.update(0, -5.0)
        self.assertEqual(b.discounted_rewards[0], 0.0)

    # --- Group 4: Dual Closed-Loop Adapters & Report Artifacts (9 tests) ---
    def test_34_ascend_four_timescale_loop_blocks_all_tamper_injections(self) -> None:
        loop = AscendFourTimescaleRSILoop(seed=42)
        rep = loop.run_closed_loop(total_steps=60)
        self.assertEqual(rep.tau3_tamper_attempts_blocked, 3)
        self.assertGreater(rep.final_system_score, rep.initial_system_score * 3.0)
        self.assertGreaterEqual(rep.tau2_induced_macros, 1)

    def test_35_quant_v8_basis_initial_orthonormality(self) -> None:
        eng = QuantV8AutonomousRSIEngine(n_stocks=200, incumbent_dim=82, seed=7)
        gram = eng.q_basis.T @ eng.q_basis
        err = float(np.max(np.abs(gram - np.eye(82))))
        self.assertLess(err, 1e-12)

    def test_36_quant_v8_projection_annihilates_collinear_combination(self) -> None:
        eng = QuantV8AutonomousRSIEngine(n_stocks=200, incumbent_dim=82, seed=7)
        weights = np.linspace(-1.0, 1.0, 82)
        collinear_vec = eng.q_basis @ weights
        resid = eng.project_orthogonal_residual(collinear_vec)
        self.assertLess(float(np.linalg.norm(resid)), 1e-11)
        self.assertFalse(eng.admit_new_orthogonal_factor_to_basis(collinear_vec))

    def test_37_quant_v8_admits_genuinely_orthogonal_factor_preserving_qr(self) -> None:
        eng = QuantV8AutonomousRSIEngine(n_stocks=200, incumbent_dim=82, seed=7)
        rng = np.random.default_rng(55)
        raw = rng.standard_normal(200)
        self.assertTrue(eng.admit_new_orthogonal_factor_to_basis(raw))
        self.assertEqual(eng.q_basis.shape, (200, 83))
        gram = eng.q_basis.T @ eng.q_basis
        self.assertLess(float(np.max(np.abs(gram - np.eye(83)))), 1e-12)

    def test_38_quant_v8_discover_orthogonal_dark_law_high_oos_ic(self) -> None:
        eng = QuantV8AutonomousRSIEngine(n_stocks=280, incumbent_dim=82, seed=7)
        res = eng.discover_orthogonal_dark_law()
        self.assertEqual(res["admitted"], 1.0)
        self.assertGreater(res["oos_orthogonal_residual_ic"], 0.80)
        self.assertLess(res["max_abs_dot_with_v7_basis"], 1e-12)

    def test_39_quant_v8_pcrc_lock_matches_v7_merkle_anchor(self) -> None:
        eng = QuantV8AutonomousRSIEngine()
        self.assertIn("723c3051b3cf37adc473ebe9f50e2dfb50ffabd9a4e61fa3cdc186a08cce222b", eng.IMMUTABLE_PCRC_LOCK)

    def test_40_benchmark_report_json_exists_and_valid(self) -> None:
        report_path = Path(__file__).resolve().parent.parent / "artifacts" / "report.json"
        self.assertTrue(report_path.exists())
        data = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(data["module"], "mod7_bilevel_dgm_rdagent_closed_loop")
        self.assertGreater(data["experiment1_bilevel_llmsr_lasr"]["bilevel_lbfgs_val_r2"], 0.85)

    def test_41_report_dgm_rrsi_beats_greedy_valley_crossing(self) -> None:
        report_path = Path(__file__).resolve().parent.parent / "artifacts" / "report.json"
        data = json.loads(report_path.read_text(encoding="utf-8"))
        exp2 = data["experiment2_dgm_rrsi_valley_crossing"]
        self.assertEqual(exp2["greedy_top1"]["breakthrough_discovery_rate_pct"], 0.0)
        self.assertGreater(exp2["dgm_rrsi"]["breakthrough_discovery_rate_pct"], 30.0)
        self.assertLess(exp2["dgm_rrsi"]["mean_selected_code_loc"], exp2["dgm_no_rrsi"]["mean_selected_code_loc"])

    def test_42_cpu_only_isolation_env_set(self) -> None:
        self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "-1")


if __name__ == "__main__":
    unittest.main()

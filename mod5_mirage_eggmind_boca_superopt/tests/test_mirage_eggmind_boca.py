"""
test_mirage_eggmind_boca.py
===========================
44 rigorous unittest.TestCase tests verifying:
  1. Native GCC 16.1 C++17 AVX2 `Mirage` Dual-Prime F_p Verifier (ABI, Mersenne/Crandall
     arithmetic, Fermat inverse, 2-Sylow character affine invariance, online FlashAttention
     rescaling, Split-K tile bugs, FP16 non-associativity vs F_p exactness).
  2. `EggMind` (arXiv:2604.17364) Phased Strategy Equality Saturation, E-Class Compaction,
     PCQ-IR Causal Lattices, Strategy Synthesis, and Multi-Root CSE Acyclic DAG Extraction.
  3. `BOCA` (ICSE'21) Binary Random Forest Gini Decomposition, Expected Improvement,
     and 120-Switch NPU `GE fusion_switch.cfg` Auto-Tuning.
  4. Dual-Use Adapters (`AscendGraphFusionAndSwitchTuner` & `QuantV8ZeroBacktestDeduplicator`).
"""

from __future__ import annotations

import json
import math
import os
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.boca_pass_autotuner import (
    ALL_120_GE_PASSES,
    BOCAPassAutoTuner,
    BinaryRandomForestSurrogate,
    GEFusionSwitchBenchmark,
    NUM_GE_SWITCHES,
    expected_improvement_min,
    run_coordinate_hill_climbing,
    run_random_search,
)
from src.dual_adapters import (
    AscendGraphFusionAndSwitchTuner,
    QuantV8ZeroBacktestDeduplicator,
    build_synthetic_v8_1000_factor_library,
    generate_disguised_broker_clone,
)
from src.eggmind_eqsat import (
    EGraph,
    ENode,
    EggMindStrategySynthesizer,
    ascend_op_cost,
    build_ascend_tensor_ruleset,
    build_quant_factor_ruleset,
    call,
    dag_unique_nodes_and_cost,
    default_eggmind_strategy,
    extract_optimal_multi_root_dag,
    lit,
    quant_op_cost,
    run_eggmind_saturation,
    run_naive_saturation,
    sym,
)
from src.mirage_fp import (
    CSDemean,
    CSRank,
    CSZScore,
    Const,
    DEFAULT_SEED1,
    DEFAULT_SEED2,
    Log,
    MirageDualPrimeVerifier,
    P1,
    P2,
    TSDecay,
    TSDelay,
    TSDelta,
    TSMean,
    TensorMuGraph,
    Var,
    eval_ast_python_reference,
    get_mirage_dll,
)


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


# ============================================================================
# 1. Native C++17 Mirage Dual-Prime Verifier Tests (14 tests)
# ============================================================================
class TestMirageCpp17AlgebraicVerifier(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.verifier = MirageDualPrimeVerifier()
        cls.dll = get_mirage_dll()

    def test_01_primes_and_dll_abi(self) -> None:
        self.assertEqual(P1, 2147483647)
        self.assertEqual(P2, 2147483629)
        self.assertTrue(_is_prime(P1))
        self.assertTrue(_is_prime(P2))
        self.assertEqual(int(self.dll.mirage_get_prime1()), P1)
        self.assertEqual(int(self.dll.mirage_get_prime2()), P2)

    def test_02_crandall_mersenne_mod_mul_exactness(self) -> None:
        for p in (P1, P2):
            edge_vals = [0, 1, 2, 19, 65537, (p - 1) // 2, p - 2, p - 1]
            for a in edge_vals:
                for b in edge_vals:
                    got = int(self.dll.mirage_mod_mul_test(a, b, p))
                    expected = (a * b) % p
                    self.assertEqual(got, expected, f"Mismatch for ({a} * {b}) mod {p}")

    def test_03_fermat_modular_inverse(self) -> None:
        for p in (P1, P2):
            for a in [1, 2, 3, 7, 19, 1234567, p - 2, p - 1]:
                inv_a = int(self.dll.mirage_mod_inv_test(a, p))
                self.assertEqual((a * inv_a) % p, 1)
            self.assertEqual(int(self.dll.mirage_mod_inv_test(0, p)), 0)

    def test_04_cpp17_matches_python_reference_bit_for_bit(self) -> None:
        x, y, z = Var("close"), Var("vwap"), Var("volume")
        expr = TSMean((x + y) * z - y * z, 5) / CSDemean(x + Const(4.25)) + TSDelta(y, 3)
        p1_cpp, p2_cpp, fp = self.verifier.eval_single_panel(expr, scale_invariant=False)
        p1_py = eval_ast_python_reference(expr, p=P1, seed=DEFAULT_SEED1, scale_invariant=False)
        p2_py = eval_ast_python_reference(expr, p=P2, seed=DEFAULT_SEED2, scale_invariant=False)
        self.assertFalse(fp.div_zero)
        np.testing.assert_array_equal(p1_cpp, p1_py)
        np.testing.assert_array_equal(p2_cpp, p2_py)

    def test_05_rational_constants_exact_ring_identities(self) -> None:
        x = Var("close")
        self.assertTrue(self.verifier.verify_expr_equivalence(Const(0.5) * x + Const(0.5) * x, x))
        self.assertTrue(self.verifier.verify_expr_equivalence((Const(0.25) * x) / Const(0.25), x))
        from fractions import Fraction
        e_third = Const(Fraction(1, 3)) * x + Const(Fraction(2, 3)) * x
        self.assertTrue(self.verifier.verify_expr_equivalence(e_third, x))

    def test_06_projective_scale_and_sign_invariance(self) -> None:
        x, y = Var("close"), Var("open")
        base = (x - y) / (x + y)
        variants = [
            base,
            -base,
            Const(3.75) * base,
            Const(-0.125) * base,
            Const(1000) * (y - x) / (x + y),
        ]
        fps_proj, _ = self.verifier.fingerprint_exprs(variants, scale_invariant=True)
        self.assertEqual(len({f.hex128() for f in fps_proj}), 1)
        fps_exact, _ = self.verifier.fingerprint_exprs(variants, scale_invariant=False)
        self.assertEqual(len({f.hex128() for f in fps_exact}), len(variants))

    def test_07_polynomial_and_rational_algebraic_identities(self) -> None:
        x, y = Var("high"), Var("low")
        self.assertTrue(self.verifier.verify_expr_equivalence((x + y) ** 2, x ** 2 + 2 * x * y + y ** 2))
        self.assertTrue(self.verifier.verify_expr_equivalence((x ** 2 - y ** 2) / (x - y), x + y))
        self.assertFalse(self.verifier.verify_expr_equivalence(x - y, x + y))

    def test_08_cross_sectional_affine_invariance_2sylow(self) -> None:
        x, y = Var("close"), Var("vwap")
        # 2-Sylow torsion character guarantees exact sign & scale covariance across BOTH P1 and P2!
        self.assertTrue(self.verifier.verify_expr_equivalence(CSZScore(-x + 7.5), -CSZScore(x)))
        self.assertTrue(self.verifier.verify_expr_equivalence(CSZScore(CSDemean(x)), CSZScore(x)))
        self.assertTrue(self.verifier.verify_expr_equivalence(CSRank(-x + 12.0) + CSRank(x), Const(1)))
        clones = [
            CSZScore(x - y),
            Const(-4.5) * CSZScore(Const(2.75) * (x - y) + Const(19.0)),
            Const(0.2) * CSZScore(CSDemean(y - x)),
        ]
        fps, _ = self.verifier.fingerprint_exprs(clones, scale_invariant=True)
        self.assertEqual(len({f.hex128() for f in fps}), 1)

    def test_09_time_series_linearity_and_log_return_identities(self) -> None:
        x, y = Var("close"), Var("volume")
        self.assertTrue(
            self.verifier.verify_expr_equivalence(
                TSMean(2 * x + 3 * y, 5),
                2 * TSMean(x, 5) + 3 * TSMean(y, 5),
            )
        )
        self.assertTrue(self.verifier.verify_expr_equivalence(TSDelta(x, 4), x - TSDelay(x, 4)))
        self.assertTrue(self.verifier.verify_expr_equivalence(TSDelta(Log(x), 4), Log(x / TSDelay(x, 4))))
        self.assertTrue(self.verifier.verify_expr_equivalence(TSDecay(Const(5) * x, 4), Const(5) * TSDecay(x, 4)))

    def test_10_division_by_zero_detected_safely(self) -> None:
        x, y = Var("close"), Var("open")
        bad = x / (y - y)
        _, _, fp = self.verifier.eval_single_panel(bad, scale_invariant=False)
        self.assertTrue(fp.div_zero)
        self.assertFalse(self.verifier.verify_expr_equivalence(bad, x))

    def test_11_schwartz_zippel_collision_bound_and_uniqueness(self) -> None:
        bound = self.verifier.schwartz_zippel_bound(20)
        self.assertLess(bound, 1e-16)
        x, y = Var("close"), Var("volume")
        distinct_exprs = [x * Const(i + 1) + (y ** ((i % 4) + 1)) * Const(i * 3 + 2) for i in range(200)]
        fps, _ = self.verifier.fingerprint_exprs(distinct_exprs, scale_invariant=True)
        self.assertEqual(len({f.hex128() for f in fps}), 200)

    def test_12_mugraph_splitk_and_off_by_1_bug(self) -> None:
        g_ref = TensorMuGraph("ref")
        out_ref = g_ref.matmul(g_ref.input(0, 8, 16), g_ref.input(1, 16, 8))

        g_ok = TensorMuGraph("ok")
        A, B = g_ok.input(0, 8, 16), g_ok.input(1, 16, 8)
        out_ok = g_ok.add(
            g_ok.matmul(g_ok.slice(A, 0, 8, 0, 8), g_ok.slice(B, 0, 8, 0, 8)),
            g_ok.matmul(g_ok.slice(A, 0, 8, 8, 16), g_ok.slice(B, 8, 16, 0, 8)),
        )
        self.assertTrue(self.verifier.verify_tensor_mugraphs(g_ref, out_ref, g_ok, out_ok)["equivalent"])

        g_bug = TensorMuGraph("bug")
        Ab, Bb = g_bug.input(0, 8, 16), g_bug.input(1, 16, 8)
        out_bug = g_bug.add(
            g_bug.matmul(g_bug.slice(Ab, 0, 8, 0, 8), g_bug.slice(Bb, 0, 8, 0, 8)),
            g_bug.matmul(g_bug.slice(Ab, 0, 8, 8, 15, out_rows=8, out_cols=8), g_bug.slice(Bb, 8, 16, 0, 8)),
        )
        res_bug = self.verifier.verify_tensor_mugraphs(g_ref, out_ref, g_bug, out_bug)
        self.assertFalse(res_bug["equivalent"])
        self.assertGreater(res_bug["mismatches_p1"], 0)
        self.assertGreater(res_bug["mismatches_p2"], 0)

    def test_13_mugraph_online_flash_attention_and_rescale_bug(self) -> None:
        g_ref = TensorMuGraph("fa_ref")
        Q, KT, V = g_ref.input(0, 8, 8), g_ref.input(1, 8, 16), g_ref.input(2, 16, 8)
        mg = g_ref.const_scalar(3, 8, 1)
        P = g_ref.exp_hom(g_ref.sub(g_ref.matmul(Q, KT), mg))
        o_ref = g_ref.div(g_ref.matmul(P, V), g_ref.reduce_sum_cols(P))

        g_fa = TensorMuGraph("fa_tiled")
        Qf, KTf, Vf = g_fa.input(0, 8, 8), g_fa.input(1, 8, 16), g_fa.input(2, 16, 8)
        m1, m2 = g_fa.const_scalar(5, 8, 1), g_fa.const_scalar(2, 8, 1)
        P1_b = g_fa.exp_hom(g_fa.sub(g_fa.matmul(Qf, g_fa.slice(KTf, 0, 8, 0, 8)), m1))
        P2_b = g_fa.exp_hom(g_fa.sub(g_fa.matmul(Qf, g_fa.slice(KTf, 0, 8, 8, 16)), m2))
        alpha = g_fa.exp_hom(g_fa.sub(m1, m2))
        num = g_fa.add(g_fa.mul(alpha, g_fa.matmul(P1_b, g_fa.slice(Vf, 0, 8, 0, 8))), g_fa.matmul(P2_b, g_fa.slice(Vf, 8, 16, 0, 8)))
        den = g_fa.add(g_fa.mul(alpha, g_fa.reduce_sum_cols(P1_b)), g_fa.reduce_sum_cols(P2_b))
        o_fa = g_fa.div(num, den)
        self.assertTrue(self.verifier.verify_tensor_mugraphs(g_ref, o_ref, g_fa, o_fa)["equivalent"])

        # Missing alpha rescale on denominator l1 -> Mirage catches immediately!
        g_bad = TensorMuGraph("fa_bad")
        Qb, KTb, Vb = g_bad.input(0, 8, 8), g_bad.input(1, 8, 16), g_bad.input(2, 16, 8)
        m1b, m2b = g_bad.const_scalar(5, 8, 1), g_bad.const_scalar(2, 8, 1)
        P1b = g_bad.exp_hom(g_bad.sub(g_bad.matmul(Qb, g_bad.slice(KTb, 0, 8, 0, 8)), m1b))
        P2b = g_bad.exp_hom(g_bad.sub(g_bad.matmul(Qb, g_bad.slice(KTb, 0, 8, 8, 16)), m2b))
        ab = g_bad.exp_hom(g_bad.sub(m1b, m2b))
        num_b = g_bad.add(g_bad.mul(ab, g_bad.matmul(P1b, g_bad.slice(Vb, 0, 8, 0, 8))), g_bad.matmul(P2b, g_bad.slice(Vb, 8, 16, 0, 8)))
        den_b = g_bad.add(g_bad.reduce_sum_cols(P1b), g_bad.reduce_sum_cols(P2b))  # BUG: omitted ab * l1!
        o_bad = g_bad.div(num_b, den_b)
        self.assertFalse(self.verifier.verify_tensor_mugraphs(g_ref, o_ref, g_bad, o_bad)["equivalent"])

    def test_14_fp16_non_associativity_vs_mirage_soundness(self) -> None:
        g_seq = TensorMuGraph("seq")
        As, Bs = g_seq.input(0, 12, 24), g_seq.input(1, 24, 8)
        o_seq = g_seq.matmul(As, Bs)

        g_tree = TensorMuGraph("tree")
        At, Bt = g_tree.input(0, 12, 24), g_tree.input(1, 24, 8)
        p0 = g_tree.matmul(g_tree.slice(At, 0, 12, 0, 6), g_tree.slice(Bt, 0, 6, 0, 8))
        p1 = g_tree.matmul(g_tree.slice(At, 0, 12, 6, 12), g_tree.slice(Bt, 6, 12, 0, 8))
        p2 = g_tree.matmul(g_tree.slice(At, 0, 12, 12, 18), g_tree.slice(Bt, 12, 18, 0, 8))
        p3 = g_tree.matmul(g_tree.slice(At, 0, 12, 18, 24), g_tree.slice(Bt, 18, 24, 0, 8))
        o_tree = g_tree.add(g_tree.add(p0, p2), g_tree.add(p1, p3))

        fp16_diff = float(torch.max(torch.abs(g_seq.eval_torch(o_seq, torch.float16).float() - g_tree.eval_torch(o_tree, torch.float16).float())).item())
        self.assertGreater(fp16_diff, 1e-3)
        self.assertTrue(self.verifier.verify_tensor_mugraphs(g_seq, o_seq, g_tree, o_tree)["equivalent"])


# ============================================================================
# 2. EggMind Strategy-Synthesized Equality Saturation Tests (12 tests)
# ============================================================================
class TestEggMindEqualitySaturation(unittest.TestCase):
    def test_15_union_find_and_congruence_closure(self) -> None:
        eg = EGraph()
        a = eg.add_sexpr(sym("a"))
        b = eg.add_sexpr(sym("b"))
        fa = eg.add_sexpr(call("RMSNorm", sym("a")))
        fb = eg.add_sexpr(call("RMSNorm", sym("b")))
        self.assertNotEqual(eg.find(fa), eg.find(fb))
        eg.union(a, b)
        eg.rebuild()
        self.assertEqual(eg.find(fa), eg.find(fb))

    def test_16_constant_folding_lattice_analysis(self) -> None:
        eg = EGraph()
        expr = call("Sub", call("Mul", call("Add", lit(2.0), lit(3.0)), lit(4.0)), lit(20.0))
        cid = eg.add_sexpr(expr)
        eg.rebuild()
        self.assertEqual(eg.classes[eg.find(cid)].const_val, 0.0)

    def test_17_pcq_ir_causal_min_lag_lattice(self) -> None:
        eg = EGraph()
        leak = call("Add", sym("close"), call("TSDelay", sym("vwap"), attr=-2))
        cid = eg.add_sexpr(leak)
        eg.rebuild()
        self.assertEqual(eg.classes[eg.find(cid)].min_lag, -2)

    def test_18_ascend_cast_chain_and_identity_simplification(self) -> None:
        eg = EGraph()
        rules = build_ascend_tensor_ruleset()
        expr = call("Transpose", call("Transpose", call("Cast", call("Cast", sym("W"), attr="fp32"), attr="bf16")))
        rid = eg.add_sexpr(expr)
        eg.rebuild()
        run_eggmind_saturation(eg, rules, root_cids=[rid])
        ext = extract_optimal_multi_root_dag(eg, [rid], ascend_op_cost)
        self.assertEqual(repr(ext.roots[0]), "Cast[bf16](Var(W))")

    def test_19_ascend_cross_layer_fusions(self) -> None:
        eg = EGraph()
        rules = build_ascend_tensor_ruleset()
        q = call("Quant", call("RMSNorm", call("Add", sym("X"), sym("Res"))), sym("Scale"))
        mm_ar = call("AllReduce", call("MatMul", q, sym("W")))
        rid = eg.add_sexpr(mm_ar)
        eg.rebuild()
        run_eggmind_saturation(eg, rules, root_cids=[rid])
        ext = extract_optimal_multi_root_dag(eg, [rid], ascend_op_cost)
        self.assertEqual(
            repr(ext.roots[0]),
            "MC2MatMulAllReduce(FusedAddRMSNormQuant(Var(X), Var(Res), Var(Scale)), Var(W))",
        )

    def test_20_ascend_allreduce_matmul_factorization_motif(self) -> None:
        eg = EGraph()
        rules = build_ascend_tensor_ruleset()
        expr = call(
            "Add",
            call("AllReduce", call("MatMul", sym("X"), sym("W1"))),
            call("AllReduce", call("MatMul", sym("X"), sym("W2"))),
        )
        rid = eg.add_sexpr(expr)
        eg.rebuild()
        run_eggmind_saturation(eg, rules, root_cids=[rid])
        ext = extract_optimal_multi_root_dag(eg, [rid], ascend_op_cost)
        self.assertEqual(repr(ext.roots[0]), "MC2MatMulAllReduce(Var(X), Add(Var(W1), Var(W2)))")

    def test_21_quant_pcq_ir_canonicalization_and_fusion(self) -> None:
        eg = EGraph()
        rules = build_quant_factor_ruleset()
        expr = call("CSRank", call("Add", call("Sub", sym("close"), call("TSDelay", sym("close"), attr=5)), lit(4.0)))
        rid = eg.add_sexpr(expr)
        eg.rebuild()
        run_eggmind_saturation(eg, rules, root_cids=[rid])
        ext = extract_optimal_multi_root_dag(eg, [rid], quant_op_cost)
        self.assertEqual(repr(ext.roots[0]), "FusedMomentumRank[5](Var(close))")

    def test_22_multi_root_dag_cse_beats_unshared_tree_cost(self) -> None:
        eg = EGraph()
        rules = build_ascend_tensor_ruleset()
        shared = call("Quant", call("RMSNorm", call("Add", sym("X"), sym("Res"))), sym("S"))
        roots = [
            call("AllReduce", call("MatMul", shared, sym("W1"))),
            call("MatMul", call("AllGather", shared), sym("W2")),
            call("Mul", call("MatMul", shared, sym("Wg")), call("SiLU", call("MatMul", shared, sym("Wu")))),
        ]
        rids = [eg.add_sexpr(r) for r in roots]
        eg.rebuild()
        run_eggmind_saturation(eg, rules, root_cids=rids)
        ext = extract_optimal_multi_root_dag(eg, rids, ascend_op_cost)
        self.assertLess(ext.shared_dag_cost, ext.unshared_tree_cost)
        self.assertGreater(ext.cse_savings_pct, 15.0)

    def test_23_acyclic_extraction_under_cyclic_eclass_merges(self) -> None:
        eg = EGraph(enable_const_fold=False)
        x_cid = eg.add_sexpr(sym("x"))
        zero_cid = eg.add_sexpr(lit(0.0))
        cycle_cid = eg.add_enode(ENode("Add", (x_cid, zero_cid), None))
        eg.union(x_cid, cycle_cid)  # Intentional self-cycle x == Add(x, 0) in e-class!
        eg.rebuild()
        ext = extract_optimal_multi_root_dag(eg, [x_cid], ascend_op_cost)
        self.assertEqual(repr(ext.roots[0]), "Var(x)")
        self.assertEqual(ext.shared_dag_cost, 0.0)

    def test_24_eggmind_dramatic_enode_reduction_vs_naive(self) -> None:
        rules = build_ascend_tensor_ruleset()
        A, B, C, D = sym("A"), sym("B"), sym("C"), sym("D")
        dead = call("Mul", call("Add", call("Add", A, B), call("Add", C, D)), lit(0.0))
        q = call("Quant", call("RMSNorm", call("Add", sym("X"), call("Add", sym("Res"), dead))), sym("S"))
        roots = [
            call("AllReduce", call("MatMul", q, sym("W1"))),
            call("Mul", call("MatMul", q, sym("Wg")), call("SiLU", call("MatMul", q, sym("Wu")))),
        ]

        eg_n = EGraph()
        c_n = [eg_n.add_sexpr(r) for r in roots]
        eg_n.rebuild()
        rep_n = run_naive_saturation(eg_n, rules, max_iters=6, node_limit=5000)
        ext_n = extract_optimal_multi_root_dag(eg_n, c_n, ascend_op_cost)

        eg_e = EGraph()
        c_e = [eg_e.add_sexpr(r) for r in roots]
        eg_e.rebuild()
        rep_e = run_eggmind_saturation(eg_e, rules, node_limit=5000, root_cids=c_e)
        ext_e = extract_optimal_multi_root_dag(eg_e, c_e, ascend_op_cost)

        reduction_pct = (1.0 - rep_e.peak_enodes / rep_n.peak_enodes) * 100.0
        self.assertGreater(reduction_pct, 55.0)
        self.assertLessEqual(ext_e.shared_dag_cost, ext_n.shared_dag_cost + 1e-9)

    def test_25_phase_compaction_garbage_collects_dead_orphans(self) -> None:
        eg = EGraph()
        rules = build_ascend_tensor_ruleset()
        orphan = call("Add", call("Add", sym("u"), sym("v")), sym("w"))
        root_expr = call("Add", sym("keep"), call("Mul", orphan, lit(0.0)))
        rid = eg.add_sexpr(root_expr)
        eg.rebuild()
        before = eg.num_eclasses()
        # Phase 1 folds Mul(orphan, 0.0) -> Const(0.0) and Add(keep, 0.0) -> keep; compaction drops orphan!
        run_eggmind_saturation(eg, rules, root_cids=[rid])
        after = eg.num_eclasses()
        self.assertLess(after, before)

    def test_26_strategy_synthesizer_selects_tractable_eqsatl(self) -> None:
        rules = build_ascend_tensor_ruleset()
        dead = call("Mul", call("Add", call("Add", sym("A"), sym("B")), call("Add", sym("C"), sym("D"))), lit(0.0))
        q = call("Quant", call("RMSNorm", call("Add", sym("X"), call("Add", sym("Res"), dead))), sym("S"))
        cal_graph = [call("AllReduce", call("MatMul", q, sym("W")))]
        synth = EggMindStrategySynthesizer(lambda_mem=0.25, node_budget=3000)
        best_strat, board = synth.synthesize([cal_graph], rules, ascend_op_cost)
        self.assertNotEqual(best_strat.name, "Cand_Unbounded_SinglePhase")
        self.assertIn("strategy", best_strat.to_eqsatl_source())
        self.assertEqual(len(board), 4)


# ============================================================================
# 3. BOCA 120-Switch Compiler Auto-Tuner Tests (10 tests)
# ============================================================================
class TestBOCACompilerPassAutoTuner(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.env = GEFusionSwitchBenchmark()

    def test_27_ge_benchmark_120_switches_and_epistasis(self) -> None:
        self.assertEqual(len(ALL_120_GE_PASSES), 120)
        self.assertEqual(NUM_GE_SWITCHES, 120)

        base = np.zeros(120, dtype=np.int8)
        lat_base = self.env.evaluate(base).latency_ms

        # Enable AddRmsNorm (0) + QuantBatchMatmul (1) with LegacyCastInsert (2) = off -> -28%
        fused = base.copy()
        fused[0] = 1
        fused[1] = 1
        fused[2] = 0
        lat_fused = self.env.evaluate(fused).latency_ms
        self.assertAlmostEqual(lat_fused / lat_base, 0.72, places=5)

        # Turn LegacyCastInsert (2) = on -> +45% regression!
        regressed = fused.copy()
        regressed[2] = 1
        lat_reg = self.env.evaluate(regressed).latency_ms
        self.assertAlmostEqual(lat_reg / lat_base, 1.45, places=5)

    def test_28_fusion_switch_cfg_json_schema(self) -> None:
        cfg_dict = self.env.export_fusion_switch_cfg(self.env.oracle_config)
        self.assertIn("Switch", cfg_dict)
        self.assertEqual(len(cfg_dict["Switch"]["GraphFusion"]), 72)
        self.assertEqual(len(cfg_dict["Switch"]["UBFusion"]), 48)
        self.assertEqual(cfg_dict["Switch"]["GraphFusion"]["AddRmsNormFusionGraphPass"], "on")
        self.assertEqual(cfg_dict["Switch"]["GraphFusion"]["LegacyCastInsertPass"], "off")
        json_str = self.env.export_fusion_switch_json_str(self.env.oracle_config)
        parsed = json.loads(json_str)
        self.assertEqual(parsed, cfg_dict)

    def test_29_hap_score_mathematical_invariants(self) -> None:
        self.assertAlmostEqual(self.env.hap_score(self.env.all_on_latency_ms), 0.5, places=6)
        self.assertGreater(self.env.hap_score(self.env.oracle_latency_ms), 0.90)
        self.assertAlmostEqual(self.env.hap_score(self.env.hw_roofline_ms), 1.0, places=6)
        self.assertLess(self.env.hap_score(self.env.all_on_latency_ms * 1.5), 0.5)

    def test_30_binary_random_forest_gini_identifies_true_switches(self) -> None:
        rng = np.random.RandomState(42)
        X = rng.randint(0, 2, size=(96, 120), dtype=np.int8)
        y = np.array([self.env.evaluate(row).latency_ms for row in X], dtype=np.float64)
        rf = BinaryRandomForestSurrogate(n_estimators=32, max_depth=7, max_features=120, seed=42)
        rf.fit(X, y)
        top6 = set(np.argsort(-rf.feature_importances_)[:6].tolist())
        true_epistatic = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 72, 73, 74}
        self.assertGreaterEqual(len(top6 & true_epistatic), 4)

    def test_31_rf_predictive_mean_and_uncertainty_calibration(self) -> None:
        rng = np.random.RandomState(7)
        X = rng.randint(0, 2, size=(24, 120), dtype=np.int8)
        y = np.array([self.env.evaluate(row).latency_ms for row in X], dtype=np.float64)
        rf = BinaryRandomForestSurrogate(n_estimators=24, max_depth=6, max_features=120, seed=7).fit(X, y)
        mu, sigma = rf.predict_mean_std(X[:5])
        self.assertEqual(mu.shape, (5,))
        self.assertTrue(np.all(sigma > 0.0))
        self.assertTrue(np.all(np.isfinite(mu)))

    def test_32_expected_improvement_monotonicity(self) -> None:
        mu = np.array([9.0, 10.0, 12.0, 20.0], dtype=np.float64)
        sigma = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
        ei = expected_improvement_min(mu, sigma, y_best=11.0, xi=0.01)
        self.assertGreater(ei[0], ei[1])
        self.assertGreater(ei[1], ei[2])
        self.assertGreater(ei[2], ei[3])
        ei_far = expected_improvement_min(np.array([25.0]), np.array([1e-6]), y_best=10.0)
        self.assertAlmostEqual(float(ei_far[0]), 0.0, places=9)

    def test_33_boca_exhaustive_2_pow_k_grid(self) -> None:
        boca = BOCAPassAutoTuner(top_k=8)
        self.assertEqual(boca._exhaustive_grid.shape, (256, 8))
        unique_rows = np.unique(boca._exhaustive_grid, axis=0)
        self.assertEqual(unique_rows.shape[0], 256)

    def test_34_boca_beats_default_random_and_coord_hc(self) -> None:
        boca = BOCAPassAutoTuner(top_k=8)
        boca_lats = [boca.optimize(self.env, budget=60, seed=s).best_latency_ms for s in range(3)]
        rand_lats = [run_random_search(self.env, budget=60, seed=s).best_latency_ms for s in range(3)]
        hc_lats = [run_coordinate_hill_climbing(self.env, budget=60, seed=s).best_latency_ms for s in range(3)]
        self.assertLess(float(np.mean(boca_lats)), self.env.all_on_latency_ms)
        self.assertLess(float(np.mean(boca_lats)), float(np.mean(rand_lats)))
        self.assertLess(float(np.mean(boca_lats)), float(np.mean(hc_lats)))

    def test_35_boca_reproducibility_under_fixed_seed(self) -> None:
        boca = BOCAPassAutoTuner(top_k=8)
        r1 = boca.optimize(self.env, budget=25, seed=19)
        r2 = boca.optimize(self.env, budget=25, seed=19)
        np.testing.assert_array_equal(r1.best_config, r2.best_config)
        self.assertEqual(r1.latency_curve, r2.latency_curve)

    def test_36_coordinate_hill_climbing_epistatic_trap(self) -> None:
        r_hc = run_coordinate_hill_climbing(self.env, budget=60, seed=0)
        self.assertEqual(len(r_hc.latency_curve), 60)
        # Cannot reach oracle within 60 single-bit flips over 120 epistatic switches
        self.assertGreater(r_hc.best_latency_ms, self.env.oracle_latency_ms + 1.5)


# ============================================================================
# 4. Dual-Use Production Adapters Tests (8 tests)
# ============================================================================
class TestDualUseAdapters(unittest.TestCase):
    def test_37_ascend_adapter_end_to_end_bundle(self) -> None:
        tuner = AscendGraphFusionAndSwitchTuner()
        q = call("Quant", call("RMSNorm", call("Add", sym("X"), sym("Res"))), sym("Scale"))
        roots = [
            call("AllReduce", call("MatMul", q, sym("W1"))),
            call("Mul", call("MatMul", q, sym("Wg")), call("SiLU", call("MatMul", q, sym("Wu")))),
        ]
        g1 = TensorMuGraph("s")
        o1 = g1.matmul(g1.input(0, 8, 16), g1.input(1, 16, 8))
        g2 = TensorMuGraph("f")
        A, B = g2.input(0, 8, 16), g2.input(1, 16, 8)
        o2 = g2.add(
            g2.matmul(g2.slice(A, 0, 8, 0, 8), g2.slice(B, 0, 8, 0, 8)),
            g2.matmul(g2.slice(A, 0, 8, 8, 16), g2.slice(B, 8, 16, 0, 8)),
        )
        bundle = tuner.compile_and_tune(roots, g1, o1, g2, o2, boca_budget=40, seed=3)
        self.assertTrue(bundle.mirage_verified)
        self.assertGreater(bundle.eggmind_report["cost_reduction_pct"], 25.0)
        self.assertGreater(bundle.boca_summary["tuned_hap_score"], 0.70)
        self.assertIn("GraphFusion", bundle.fusion_switch_cfg["Switch"])
        self.assertTrue(len(bundle.torchair_optimization_switch_str) > 0)

    def test_38_ascend_adapter_rejects_buggy_fused_kernel(self) -> None:
        tuner = AscendGraphFusionAndSwitchTuner()
        roots = [call("RMSNorm", call("Add", sym("X"), sym("Res")))]
        g1 = TensorMuGraph("s")
        o1 = g1.matmul(g1.input(0, 8, 16), g1.input(1, 16, 8))
        g_bug = TensorMuGraph("bug")
        A, B = g_bug.input(0, 8, 16), g_bug.input(1, 16, 8)
        o_bug = g_bug.add(
            g_bug.matmul(g_bug.slice(A, 0, 8, 0, 8), g_bug.slice(B, 0, 8, 0, 8)),
            g_bug.matmul(g_bug.slice(A, 0, 8, 8, 15, out_rows=8, out_cols=8), g_bug.slice(B, 8, 16, 0, 8)),
        )
        with self.assertRaises(ValueError):
            tuner.compile_and_tune(roots, g1, o1, g_bug, o_bug, boca_budget=16, seed=1)

    def test_39_quant_v8_1000_library_indexing(self) -> None:
        lib = build_synthetic_v8_1000_factor_library()
        self.assertEqual(len(lib), 1000)
        dedup = QuantV8ZeroBacktestDeduplicator()
        ms = dedup.index_production_library(lib)
        self.assertEqual(dedup.library_count, 1000)
        self.assertGreaterEqual(len(dedup.fp_index), 990)
        self.assertLess(ms, 500.0)

    def test_40_quant_v8_catches_all_5_disguise_families(self) -> None:
        lib = build_synthetic_v8_1000_factor_library()[:50]
        dedup = QuantV8ZeroBacktestDeduplicator()
        dedup.index_production_library(lib)
        clones = [generate_disguised_broker_clone(lib[i % 50][1], clone_kind=i % 5, salt=i) for i in range(100)]
        rep = dedup.screen_candidates(clones, compress_novel_skills=False)
        self.assertEqual(rep.exact_clones_caught, 100)
        self.assertEqual(rep.novel_candidates_admitted, 0)
        self.assertEqual(rep.backtests_saved, 100)

    def test_41_quant_v8_intra_batch_duplicate_deduplication(self) -> None:
        dedup = QuantV8ZeroBacktestDeduplicator()
        x, y = Var("close"), Var("turnover")
        novel_base = (x ** 3 + y ** 2) / (x + Const(7.0))
        cands = [novel_base, -Const(4.25) * novel_base, (novel_base * (x + y) - novel_base * y) / x]
        rep = dedup.screen_candidates(cands, compress_novel_skills=True)
        self.assertEqual(rep.novel_candidates_admitted, 1)
        self.assertEqual(rep.exact_clones_caught, 2)

    def test_42_quant_v8_blocks_pcq_ir_future_leakage(self) -> None:
        dedup = QuantV8ZeroBacktestDeduplicator()
        x, y = Var("close"), Var("vwap")
        cands = [TSDelay(x, -1) - y, TSDelta(y, -3) * x, TSDelta(x, 2) + y]
        rep = dedup.screen_candidates(cands, compress_novel_skills=True)
        self.assertEqual(rep.causal_violations_caught, 2)
        self.assertEqual(rep.novel_candidates_admitted, 1)
        self.assertEqual(len(rep.gap_tickets), 1)

    def test_43_quant_v8_emits_contracted_skills_and_ebh_multiplier(self) -> None:
        lib = build_synthetic_v8_1000_factor_library()[:20]
        dedup = QuantV8ZeroBacktestDeduplicator()
        dedup.index_production_library(lib)
        x = Var("close")
        # Redundant shift inside CSRank(x - TSDelay(x, 4) + 9.0) -> FusedMomentumRank[4](Var(close))!
        novel = CSRank((x - TSDelay(x, 4)) + Const(9.0))
        batch = [generate_disguised_broker_clone(lib[i][1], i % 5, i) for i in range(9)] + [novel]
        rep = dedup.screen_candidates(batch, compress_novel_skills=True)
        self.assertEqual(rep.novel_candidates_admitted, 1)
        self.assertAlmostEqual(rep.ebh_threshold_reduction_factor, 10.0, places=4)
        ticket = rep.gap_tickets[0]
        self.assertLess(ticket.contracted_skill.compressed_cost, ticket.contracted_skill.initial_cost)
        self.assertIn("FusedMomentumRank", ticket.contracted_skill.canonical_sexpr)

    def test_44_artifacts_report_json_integrity_if_present(self) -> None:
        report_path = ROOT_DIR / "artifacts" / "report.json"
        if report_path.exists():
            with open(report_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.assertEqual(data["experiment_1_mirage_fp"]["alpha_5000_dedup"]["clones_caught"], 4000)
            self.assertEqual(data["experiment_1_mirage_fp"]["ascend_50_tensor_mugraphs"]["mirage_dual_prime"]["false_positives"], 0)
            self.assertEqual(data["experiment_1_mirage_fp"]["ascend_50_tensor_mugraphs"]["mirage_dual_prime"]["false_negatives"], 0)
            self.assertGreater(data["experiment_2_eggmind_eqsat"]["overall_peak_enode_reduction_pct"], 55.0)
            self.assertEqual(data["experiment_3_boca_120_switches"]["num_seeds"], 20)


if __name__ == "__main__":
    unittest.main()

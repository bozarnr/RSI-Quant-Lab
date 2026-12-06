"""Comprehensive Unit Test Suite for Module 2 (`K-Search + BaCO + HEBO + ROLLER/Welder`).

45 rigorous `unittest.TestCase` tests verifying:
  - NPU PyPTO KernelTuner `space.py` knob invariants, `L1_MULTS` exact combinatorics,
    `DAV_2201` vs `DAV_3510` SRAM/route physics, UB 32-bank conflicts, and `NPU-Bench` `HAP`.
  - `ROLLER` (`OSDI'22`) `rTile` constructive enumeration & `Welder` (`OSDI'23`) `TileGraph`
    backward subspace propagation (`< 15 ms` SLA).
  - `HEBO` (`JAIR'22`) Kumaraswamy bijectivity, Yeo-Johnson profile MLE & invertibility,
    Cholesky Warped GP stability, `LogEI` asymptotic tail accuracy, and `NSGA-II` Pareto front.
  - `BaCO` (`ASPLOS'23`) hyperplane-tree feasibility calibration, non-negative `cAcq` vanishing,
    and controlled proof of `Penalty=1e12` surrogate cliff distortion.
  - `K-Search` (`arXiv:2602.19128`) co-evolving World-Model tree edits & bilevel decoupling.
  - Dual-Use Adapters: `PankoV2DropInDriver` & `QuantV8GapTicketWorldModel` (`FWL`, `GapTicket`,
    `PCQ-IR`, `ONS Betting E-Process`, and `e-BH` FDR control).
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

from src import (
    CUBE_CHOICES,
    GLOBAL_DOMAINS,
    L1_MULTS,
    O_ROUTE_CHOICES,
    PASS_DOMAINS,
    UPSTREAM_PANKO_PENALTY,
    VEC_CHOICES,
    VEC_TRAILING_CHOICES,
    BaCOHEBOOptimizer,
    CalibratedFeasibilityClassifier,
    FusedMatMulRMSNormQuantWorkload,
    HEBOWarpedGP,
    KSearchWorldModelTree,
    PankoTileConfig,
    PankoV2DropInDriver,
    PenaltySurrogateBO,
    QuantV8GapTicketWorldModel,
    SearchOptions,
    WelderTileGraphPropagator,
    WorldModelHypothesisNode,
    YeoJohnsonTransform,
    apply_ebh_fdr,
    build_v8_skill_catalog,
    check_cube_divisibility,
    compute_bank_conflict_free_pad_elems,
    compute_each_operator_score,
    compute_fwl_orthogonal_residual,
    compute_hap_score,
    compute_ons_betting_eprocess,
    compute_theoretical_t_hw_us,
    compute_ub_bank_conflict_way,
    construct_roller_cube_rtiles,
    evaluate_panko_config,
    generate_synthetic_v8_market_environment,
    get_chip_spec,
    kumaraswamy_inverse_warp,
    kumaraswamy_warp,
    log_expected_improvement_min,
    nsga2_crowding_select,
    pareto_non_dominated_indices,
    quantify_space_reparameterization,
    resolve_safe_torch_device,
    static_feasible,
    verify_pcq_ir_skill,
)


class TestAscendPankoPhysicsAndSpace(unittest.TestCase):
    """Tests 1-11: Ascend hardware profiles, PANKO `space.py` reparameterization, and HAP physics."""

    def test_01_verbatim_panko_knob_domains(self) -> None:
        self.assertEqual(L1_MULTS, [1, 2, 3, 4])
        self.assertEqual(CUBE_CHOICES, [16, 32, 48, 64, 96, 128, 192, 256, 384, 512])
        self.assertTrue(all(c % 16 == 0 for c in CUBE_CHOICES))
        self.assertTrue(all(c % 16 == 0 for c in VEC_TRAILING_CHOICES))
        self.assertGreater(len(VEC_CHOICES), len(VEC_TRAILING_CHOICES))
        self.assertEqual(GLOBAL_DOMAINS["device_sched_mode"], [0, 1, 2])
        self.assertIn("cube_nbuffer_setting", PASS_DOMAINS)
        self.assertIn("cube_l1_reuse_setting", PASS_DOMAINS)

    def test_02_chip_profiles_dav2201_vs_dav3510(self) -> None:
        c910 = get_chip_spec("Ascend910B2")
        c950pr = get_chip_spec("Ascend950PR")
        c950dt = get_chip_spec("Ascend950DT")

        self.assertEqual(c910.arch_code, "DAV_2201")
        self.assertEqual(c910.ub_bytes, 192 * 1024)
        self.assertEqual(c910.l0c_bytes, 128 * 1024)
        self.assertEqual(c910.aiv_cores, 2 * c910.aic_cores)
        self.assertFalse(c910.supports_l0c_to_ub)
        self.assertFalse(c910.dual_issue_vec)

        self.assertEqual(c950pr.arch_code, "DAV_3510")
        self.assertEqual(c950pr.ub_bytes, 248 * 1024)
        self.assertEqual(c950pr.l0c_bytes, 256 * 1024)
        self.assertEqual(c950pr.l1_bytes, 512 * 1024)
        self.assertEqual(c950pr.l0a_bytes, 64 * 1024)
        self.assertEqual(c950pr.aiv_cores, 2 * c950pr.aic_cores)
        self.assertTrue(c950pr.supports_l0c_to_ub)
        self.assertTrue(c950pr.dual_issue_vec)
        self.assertGreater(c950dt.hbm_bw_gbps, c950pr.hbm_bw_gbps)

    def test_03_unknown_soc_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            get_chip_spec("NonExistentAscend999")

    def test_04_exact_combinatorial_divisibility_failure_rate(self) -> None:
        stats = quantify_space_reparameterization(n_mc_samples=4000, seed=123)
        # 41/100 valid 1D pairs => 1 - 0.41^3 = 0.931079 exact 3D failure rate
        self.assertAlmostEqual(stats["exact_1d_divisibility_valid_rate"], 0.41, places=6)
        self.assertAlmostEqual(stats["exact_bf16_3d_divisibility_fail_rate"], 1.0 - 0.41 ** 3, places=6)
        self.assertGreater(stats["mc_independent_divisibility_fail_rate"], 0.91)
        self.assertEqual(stats["mc_l1_mults_divisibility_fail_rate"], 0.0)
        self.assertEqual(stats["gated_l1_mults_static_fail_rate"], 0.0)

    def test_05_static_feasible_alignment_and_capacity_gates(self) -> None:
        wl = FusedMatMulRMSNormQuantWorkload()
        chip = get_chip_spec("Ascend950PR")

        bad_align = PankoTileConfig(mL0=20, kL0=64, nL0=64, mL1=40, kL1=64, nL1=64)
        ok, code = static_feasible(bad_align, wl, chip)
        self.assertFalse(ok)
        self.assertEqual(code, "ERR_CONFIG_ALIGNMENT_CUBE")

        bad_vec = PankoTileConfig(mL0=64, kL0=64, nL0=64, mL1=64, kL1=64, nL1=64, vec_n=24)
        ok, code = static_feasible(bad_vec, wl, chip)
        self.assertFalse(ok)
        self.assertEqual(code, "ERR_CONFIG_ALIGNMENT_VEC")

        bad_div = PankoTileConfig(mL0=64, kL0=64, nL0=64, mL1=96, kL1=64, nL1=64)
        ok, code = static_feasible(bad_div, wl, chip)
        self.assertFalse(ok)
        self.assertEqual(code, "ERR_CONFIG_TILE_DIVISIBILITY")

        bad_l0c = PankoTileConfig(mL0=512, kL0=16, nL0=512, mL1=512, kL1=16, nL1=512)
        ok, code = static_feasible(bad_l0c, wl, chip)
        self.assertFalse(ok)
        self.assertEqual(code, "ERR_STATIC_L0C_OVERFLOW")

    def test_06_cann_bench_hap_mathematical_invariants(self) -> None:
        wl = FusedMatMulRMSNormQuantWorkload()
        chip = get_chip_spec("Ascend950PR")
        t_hw = compute_theoretical_t_hw_us(wl, chip)
        self.assertGreater(t_hw, 1.0)

        t_base = 3.0 * t_hw
        # Baseline parity => HAP == 0.5
        self.assertAlmostEqual(compute_hap_score(t_base, t_base, t_hw) or 0.0, 0.5, places=9)
        # Approaching Roofline => HAP -> 1.0
        self.assertAlmostEqual(compute_hap_score(t_hw, t_base, t_hw) or 0.0, 1.0, places=9)
        # Monotonicity
        h_fast = compute_hap_score(1.2 * t_hw, t_base, t_hw)
        h_slow = compute_hap_score(2.2 * t_hw, t_base, t_hw)
        self.assertIsNotNone(h_fast)
        self.assertIsNotNone(h_slow)
        self.assertGreater(h_fast or 0.0, h_slow or 0.0)
        # Degenerate guards
        self.assertIsNone(compute_hap_score(-1.0, t_base, t_hw))
        self.assertIsNone(compute_hap_score(t_base, 0.8 * t_hw, t_hw))
        # Batch compile failure zeroes entire operator score
        self.assertEqual(compute_each_operator_score(False, [True, True], [0.8, 0.9]), 0.0)
        self.assertAlmostEqual(compute_each_operator_score(True, [True], [0.5]), 75.0, places=6)

    def test_07_dav2201_rejects_950_direct_routes(self) -> None:
        wl = FusedMatMulRMSNormQuantWorkload()
        c910 = get_chip_spec("Ascend910B2")
        c950 = get_chip_spec("Ascend950PR")
        cfg = PankoTileConfig.from_l1_mults(
            128, 64, 128, 1, 1, 1, vec_m=64, vec_n=128, buffer_num=2, route="950_L0C_to_UB_Direct"
        )
        r910 = evaluate_panko_config(cfg, wl, c910)
        r950 = evaluate_panko_config(cfg, wl, c950)
        self.assertFalse(r910.valid)
        self.assertEqual(r910.error_code, "ERR_ARCH_UNSUPPORTED_L0C_TO_UB")
        self.assertTrue(r950.valid)

    def test_08_hidden_constraints_ub_l1_and_event_id_exhaustion(self) -> None:
        wl = FusedMatMulRMSNormQuantWorkload()
        c950 = get_chip_spec("Ascend950PR")

        # Passes 1-buffer static_feasible, fails 2-buffer L0C double-buffering on PingPong_Preload!
        cfg_l0c = PankoTileConfig.from_l1_mults(
            256, 64, 256, 1, 1, 1, vec_m=64, vec_n=128, buffer_num=2, route="950_PingPong_Preload_Direct"
        )
        st_ok, _ = static_feasible(cfg_l0c, wl, c950)
        self.assertTrue(st_ok)
        res_l0c = evaluate_panko_config(cfg_l0c, wl, c950)
        self.assertFalse(res_l0c.valid)
        self.assertEqual(res_l0c.error_code, "ALLOC_FAILED_L0C")

        # Event ID exhaustion (> 8 pipe event IDs)
        cfg_ev = PankoTileConfig.from_l1_mults(
            64, 64, 64, 1, 1, 1,
            vec_m=32, vec_n=64,
            buffer_num=2,
            cube_nbuffer_setting=16,
            stitch_function_max_num=256,
            route="950_PingPong_Preload_Direct",
        )
        res_ev = evaluate_panko_config(cfg_ev, wl, c950)
        self.assertFalse(res_ev.valid)
        self.assertEqual(res_ev.error_code, "ERR_EVENT_ID_EXHAUSTED")

    def test_09_ub_32bank_conflict_and_padding_resolution(self) -> None:
        wl = FusedMatMulRMSNormQuantWorkload()
        c950 = get_chip_spec("Ascend950PR")
        # vec_n=128 FP32 = 512 bytes = 16 * 32B words => gcd(16, 32) = 16-way conflict!
        self.assertEqual(compute_ub_bank_conflict_way(128 * 4, 0, c950), 16)
        # With 32B padding: 544 bytes = 17 * 32B words => gcd(17, 32) = 1 (conflict-free!)
        self.assertEqual(compute_ub_bank_conflict_way(128 * 4, 1, c950), 1)

        cfg_unpadded = PankoTileConfig.from_l1_mults(
            128, 64, 128, 2, 1, 1, vec_m=64, vec_n=128, pad_32b_banks=0, route="950_L0C_to_UB_Direct"
        )
        cfg_padded = PankoTileConfig.from_l1_mults(
            128, 64, 128, 2, 1, 1, vec_m=64, vec_n=128, pad_32b_banks=1, route="950_L0C_to_UB_Direct"
        )
        r_unpad = evaluate_panko_config(cfg_unpadded, wl, c950)
        r_pad = evaluate_panko_config(cfg_padded, wl, c950)
        self.assertTrue(r_unpad.valid and r_pad.valid)
        self.assertLess(r_pad.breakdown_us["vec_us"], r_unpad.breakdown_us["vec_us"])

    def test_10_o_route_hierarchy_latency_ordering(self) -> None:
        wl = FusedMatMulRMSNormQuantWorkload()
        c950 = get_chip_spec("Ascend950PR")
        lats = {}
        for rt in O_ROUTE_CHOICES:
            cfg = PankoTileConfig.from_l1_mults(
                128, 64, 128, 2, 2, 2,
                vec_m=64, vec_n=128,
                buffer_num=2,
                cube_nbuffer_setting=2,
                cube_l1_reuse_setting=4,
                device_sched_mode=1,
                pad_32b_banks=1,
                route=rt,
            )
            res = evaluate_panko_config(cfg, wl, c950)
            self.assertTrue(res.valid, f"Route {rt} unexpectedly invalid: {res.error_code}")
            lats[rt] = res.latency_us

        self.assertGreater(lats["GM_Roundtrip"], lats["L2_Rotating_Workspace"])
        self.assertGreater(lats["L2_Rotating_Workspace"], lats["950_L0C_to_UB_Direct"])
        self.assertGreater(lats["950_L0C_to_UB_Direct"], lats["950_PingPong_Preload_Direct"])

    def test_11_penalty_value_propagation_on_invalid_config(self) -> None:
        wl = FusedMatMulRMSNormQuantWorkload()
        c950 = get_chip_spec("Ascend950PR")
        bad = PankoTileConfig(mL0=15, kL0=16, nL0=16, mL1=15, kL1=16, nL1=16)
        res = evaluate_panko_config(bad, wl, c950)
        self.assertFalse(res.valid)
        self.assertEqual(res.latency_us, UPSTREAM_PANKO_PENALTY)
        self.assertTrue(math.isnan(res.true_cliff_latency_us))


class TestRollerWelderRTileAndTileGraph(unittest.TestCase):
    """Tests 12-19: ROLLER `rTile` alignment/padding & Welder `TileGraph` backward propagation."""

    def test_12_bank_conflict_free_padding_law(self) -> None:
        for elems in VEC_TRAILING_CHOICES:
            for b_dtype in (1, 2, 4):
                pad_elems, flag = compute_bank_conflict_free_pad_elems(elems, b_dtype)
                self.assertIn(flag, (0, 1))
                total_bytes = (elems + pad_elems) * b_dtype
                self.assertEqual(total_bytes % 32, 0)
                words = total_bytes // 32
                self.assertEqual(math.gcd(words, 32), 1)

    def test_13_roller_cube_rtile_sram_and_quantum_alignment(self) -> None:
        wl = FusedMatMulRMSNormQuantWorkload(in_dtype="hif8", out_dtype="hif8")
        c950 = get_chip_spec("Ascend950PR")
        rtiles = construct_roller_cube_rtiles(wl, c950, buffer_num=2, require_double_l0c=False)
        self.assertGreater(len(rtiles), 5)
        for m, k, n, score in rtiles:
            self.assertEqual(m % 16, 0)
            self.assertEqual(n % 16, 0)
            self.assertEqual(k % 32, 0)  # HiF8 K0=32!
            self.assertLessEqual(2 * m * k * 1, c950.l0a_bytes)
            self.assertLessEqual(2 * k * n * 1, c950.l0b_bytes)
            self.assertLessEqual(m * n * 4, c950.l0c_bytes)
            self.assertGreater(score, 0.0)

    def test_14_roller_double_l0c_cap_vs_single_l0c(self) -> None:
        wl = FusedMatMulRMSNormQuantWorkload(in_dtype="bf16", out_dtype="hif8")
        c950 = get_chip_spec("Ascend950PR")
        single_l0c = construct_roller_cube_rtiles(wl, c950, buffer_num=2, require_double_l0c=False)
        double_l0c = construct_roller_cube_rtiles(wl, c950, buffer_num=2, require_double_l0c=True)
        max_mn_single = max(m * n for m, _, n, _ in single_l0c)
        max_mn_double = max(m * n for m, _, n, _ in double_l0c)
        self.assertEqual(max_mn_single, 256 * 256)
        self.assertLessEqual(max_mn_double * 8, c950.l0c_bytes)

    def test_15_welder_backward_subspace_1to2_aic_aiv_mapping(self) -> None:
        prop = WelderTileGraphPropagator()
        cand = prop.propagate_sink_to_producer(
            sink_vec_m=64,
            sink_vec_n=128,
            kL0=64,
            mult_m=2,
            mult_k=2,
            mult_n=2,
            route="950_PingPong_Preload_Direct",
        )
        self.assertIsNotNone(cand)
        assert cand is not None
        self.assertEqual(cand.config.mL0, 128)  # 2 * sink_vec_m (1:2 AIC:AIV)
        self.assertEqual(cand.config.nL0, 128)
        self.assertEqual(cand.config.mL1, 256)

    def test_16_welder_tile_graph_edge_memory_placements(self) -> None:
        prop = WelderTileGraphPropagator()
        e_ub = prop.build_tile_graph_edges("950_L0C_to_UB_Direct")
        e_l2 = prop.build_tile_graph_edges("L2_Rotating_Workspace")
        e_gm = prop.build_tile_graph_edges("GM_Roundtrip")
        self.assertEqual(e_ub[0].memory_level, "UB")
        self.assertEqual(e_l2[0].memory_level, "L2")
        self.assertEqual(e_gm[0].memory_level, "GM")

    def test_17_welder_top_k_enumeration_under_15ms_sla(self) -> None:
        prop = WelderTileGraphPropagator(chip=get_chip_spec("Ascend950PR"))
        seeds, elapsed_ms = prop.enumerate_top_k_seeds(top_k=10)
        self.assertEqual(len(seeds), 10)
        self.assertLess(elapsed_ms, 15.0)

    def test_18_welder_seeds_100_percent_physics_valid(self) -> None:
        wl = FusedMatMulRMSNormQuantWorkload()
        c950 = get_chip_spec("Ascend950PR")
        prop = WelderTileGraphPropagator(wl, c950)
        seeds, _ = prop.enumerate_top_k_seeds(top_k=12)
        for s in seeds:
            res = evaluate_panko_config(s.config, wl, c950)
            self.assertTrue(res.valid, f"Seed invalid: {res.error_code}")
            self.assertGreater(res.hap_score, 0.70)

    def test_19_welder_dav2201_excludes_950_routes(self) -> None:
        wl = FusedMatMulRMSNormQuantWorkload()
        c910 = get_chip_spec("Ascend910B2")
        prop = WelderTileGraphPropagator(wl, c910)
        seeds, _ = prop.enumerate_top_k_seeds(top_k=8)
        self.assertGreater(len(seeds), 0)
        for s in seeds:
            self.assertNotIn(s.config.route, ("950_L0C_to_UB_Direct", "950_PingPong_Preload_Direct"))
            self.assertTrue(evaluate_panko_config(s.config, wl, c910).valid)


class TestHEBOWarpedGPAndBaCOFeasibility(unittest.TestCase):
    """Tests 20-31: Exact HEBO Warped GP, LogEI, NSGA-II Pareto, and BaCO Feasibility Coupling."""

    def test_20_kumaraswamy_bijectivity_and_boundary_grad_safety(self) -> None:
        x = torch.linspace(0.0, 1.0, 21, dtype=torch.float64)
        ones = torch.ones_like(x)
        w_id = kumaraswamy_warp(x, ones, ones)
        self.assertTrue(torch.allclose(w_id[1:-1], x[1:-1], atol=1.0e-7))

        x_in = torch.linspace(0.02, 0.98, 15, dtype=torch.float64)
        a = torch.full_like(x_in, 2.3, requires_grad=True)
        b = torch.full_like(x_in, 0.45, requires_grad=True)
        w = kumaraswamy_warp(x_in, a, b)
        x_rec = kumaraswamy_inverse_warp(w, a, b)
        self.assertTrue(torch.allclose(x_rec, x_in, atol=1.0e-9))

        # Verify boundary gradient finiteness at exact 0.0 and 1.0
        x_edge = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64)
        la = torch.tensor([0.5, -0.4, 1.1], dtype=torch.float64, requires_grad=True)
        lb = torch.tensor([-0.6, 0.8, 0.3], dtype=torch.float64, requires_grad=True)
        loss = torch.sum(kumaraswamy_warp(x_edge, torch.exp(la), torch.exp(lb)))
        loss.backward()
        self.assertTrue(torch.all(torch.isfinite(la.grad)))
        self.assertTrue(torch.all(torch.isfinite(lb.grad)))

    def test_21_kumaraswamy_strict_monotonicity(self) -> None:
        x = torch.linspace(0.001, 0.999, 100, dtype=torch.float64)
        for av, bv in [(0.3, 3.2), (2.8, 0.4), (3.5, 3.5)]:
            a = torch.tensor(av, dtype=torch.float64)
            b = torch.tensor(bv, dtype=torch.float64)
            w = kumaraswamy_warp(x, a, b)
            diffs = w[1:] - w[:-1]
            self.assertTrue(torch.all(diffs > 0.0))

    def test_22_yeo_johnson_invertibility_across_regimes(self) -> None:
        rng = np.random.default_rng(7)
        y_mixed = rng.normal(0.0, 5.0, size=80)
        yj = YeoJohnsonTransform().fit(y_mixed)
        z = yj.transform(y_mixed)
        y_back = yj.inverse_transform(z)
        np.testing.assert_allclose(y_back, y_mixed, rtol=1.0e-7, atol=1.0e-7)

        # Test exact special limits lambda = 0.0 and lambda = 2.0
        for special_lmb in (0.0, 2.0):
            yj.lmbda = special_lmb
            z_sp = yj.transform(y_mixed)
            y_sp = yj.inverse_transform(z_sp)
            np.testing.assert_allclose(y_sp, y_mixed, rtol=1.0e-7, atol=1.0e-7)

    def test_23_yeo_johnson_reduces_skewness_on_lognormal_latencies(self) -> None:
        rng = np.random.default_rng(42)
        y_skewed = np.exp(rng.normal(3.0, 1.1, size=200))

        def _skew(v: np.ndarray) -> float:
            m = np.mean(v)
            s = np.std(v)
            return float(np.mean(((v - m) / s) ** 3))

        yj = YeoJohnsonTransform().fit(y_skewed)
        z = yj.transform(y_skewed)
        self.assertLess(abs(_skew(z)), 0.35 * abs(_skew(y_skewed)))

    def test_24_hebo_warped_gp_cholesky_duplicate_points_stability(self) -> None:
        X = np.array([[0.2, 0.3], [0.2, 0.3], [0.2, 0.3], [0.7, 0.8], [0.5, 0.1], [0.9, 0.4]])
        y = np.array([10.0, 10.02, 9.99, 25.0, 14.0, 30.0])
        gp = HEBOWarpedGP(input_dim=2, train_steps=10)
        gp.fit(X, y)
        mu, std, _ = gp.predict_warped(np.array([[0.2, 0.3], [0.6, 0.5]]))
        self.assertTrue(np.all(np.isfinite(mu)))
        self.assertTrue(np.all(std > 0.0))

    def test_25_hebo_warped_gp_cliff_accuracy_vs_stationary_gp(self) -> None:
        rng = np.random.default_rng(101)
        X_tr = np.linspace(0.02, 0.98, 28).reshape(-1, 1)
        # Sharp non-stationary cache cliff near x = 0.85 with heavy skewed jump
        y_tr = 15.0 + 4.0 * (1.0 - X_tr[:, 0]) + 180.0 * (X_tr[:, 0] ** 14)
        X_te = np.linspace(0.05, 0.97, 40).reshape(-1, 1)
        y_te = 15.0 + 4.0 * (1.0 - X_te[:, 0]) + 180.0 * (X_te[:, 0] ** 14)

        gp_warped = HEBOWarpedGP(input_dim=1, use_input_warp=True, use_output_warp=True, train_steps=45, lr=0.06)
        gp_stat = HEBOWarpedGP(input_dim=1, use_input_warp=False, use_output_warp=False, train_steps=45, lr=0.06)
        gp_warped.fit(X_tr, y_tr)
        gp_stat.fit(X_tr, y_tr)

        rmse_warped = float(np.sqrt(np.mean((gp_warped.predict_physical_median(X_te) - y_te) ** 2)))
        rmse_stat = float(np.sqrt(np.mean((gp_stat.predict_physical_median(X_te) - y_te) ** 2)))
        self.assertLess(rmse_warped, rmse_stat)

    def test_26_log_ei_asymptotic_tail_no_underflow(self) -> None:
        mu = np.array([-1.0, 0.0, 2.0, 10.0, 50.0, 120.0])
        sigma = np.ones_like(mu)
        ei, log_ei = log_expected_improvement_min(mu, sigma, best_z=0.0)
        # Moderate regime agreement
        np.testing.assert_allclose(np.log(ei[:3]), log_ei[:3], rtol=1.0e-6, atol=1.0e-6)
        # Deep tail u = -50, -120: standard float64 EI underflows to 0, while LogEI stays finite & monotonic!
        self.assertTrue(np.all(np.isfinite(log_ei)))
        self.assertGreater(log_ei[3], log_ei[4])
        self.assertGreater(log_ei[4], log_ei[5])

    def test_27_nsga2_non_dominated_pareto_front_exactness(self) -> None:
        objs = np.array([
            [1.0, 0.2, 0.2],   # Front 1
            [0.2, 1.0, 0.2],   # Front 1
            [0.2, 0.2, 1.0],   # Front 1
            [0.1, 0.1, 0.1],   # Strictly dominated by all 3 above!
            [0.15, 0.15, 0.15] # Strictly dominated!
        ])
        front = pareto_non_dominated_indices(objs)
        self.assertEqual(set(front.tolist()), {0, 1, 2})
        sel = nsga2_crowding_select(objs, batch_size=3)
        self.assertEqual(set(sel.tolist()), {0, 1, 2})

    def test_28_baco_feasibility_classifier_hyperplane_cliff_calibration(self) -> None:
        rng = np.random.default_rng(55)
        X = rng.uniform(0.0, 1.0, size=(140, 3))
        # Diagonal SRAM capacity boundary: x0 + x1 <= 1.05
        s = ((X[:, 0] + X[:, 1]) <= 1.05).astype(np.float64)
        clf = CalibratedFeasibilityClassifier(n_trees=32, max_depth=4, seed=55).fit(X, s)

        X_te = rng.uniform(0.0, 1.0, size=(100, 3))
        s_te = ((X_te[:, 0] + X_te[:, 1]) <= 1.05).astype(np.float64)
        p_te = clf.predict_proba(X_te)
        brier = float(np.mean((p_te - s_te) ** 2))
        acc = float(np.mean((p_te >= 0.5) == (s_te == 1.0)))
        self.assertLess(brier, 0.14)
        self.assertGreater(acc, 0.84)

    def test_29_baco_coupled_acquisitions_vanish_in_infeasible_zone(self) -> None:
        opt = BaCOHEBOOptimizer(input_dim=2, seed=11)
        rng = np.random.default_rng(11)
        for _ in range(36):
            x = rng.uniform(0.0, 1.0, size=2)
            # Sample valid points in [0, 0.52] and infeasible points in [0.60, 1.0]
            if x[0] > 0.52 and x[0] < 0.62:
                x[0] = 0.72
            valid = bool(x[0] <= 0.60)
            y = (5.0 - 2.0 * x[0]) if valid else float("nan")
            opt.observe(x, y, valid)

        # Frontier feasible point x=0.53 beats all observed x<=0.52, while x=0.95 is deeply infeasible!
        scores = opt.score_candidates(np.array([[0.53, 0.50], [0.95, 0.50]]))
        for key in ("cEI", "cUCB", "cTS"):
            self.assertGreater(scores[key][0], 0.0)
            self.assertGreaterEqual(scores[key][1], 0.0)
            self.assertGreater(scores[key][0], scores[key][1])

    def test_30_penalty_1e12_corrupts_cliff_rmse_vs_baco_hebo(self) -> None:
        rng = np.random.default_rng(99)
        baco = BaCOHEBOOptimizer(input_dim=2, seed=99)
        pen = PenaltySurrogateBO(input_dim=2, penalty_value=1.0e12, seed=99)

        for _ in range(36):
            x = rng.uniform(0.0, 1.0, size=2)
            valid = bool(x[0] + x[1] <= 1.25)
            lat = 40.0 - 15.0 * (x[0] + x[1]) if valid else 1.0e12
            baco.observe(x, lat if valid else float("nan"), valid)
            pen.observe(x, lat, valid)

        X_cliff = np.array([[0.55, 0.55], [0.60, 0.58], [0.62, 0.60], [0.50, 0.70]])
        y_true = 40.0 - 15.0 * (X_cliff[:, 0] + X_cliff[:, 1])

        rmse_baco = float(np.sqrt(np.mean((baco.predict_latency_us(X_cliff) - y_true) ** 2)))
        rmse_pen = float(np.sqrt(np.mean((pen.predict_latency_us(X_cliff) - y_true) ** 2)))
        self.assertLess(rmse_baco, 5.0)
        self.assertGreater(rmse_pen, 1.0e8)

    def test_31_safe_cpu_default_device_guard(self) -> None:
        dev = resolve_safe_torch_device("cpu")
        self.assertEqual(dev.type, "cpu")
        gp = HEBOWarpedGP(input_dim=3)
        self.assertEqual(gp.device.type, "cpu")


class TestKSearchWorldModelTree(unittest.TestCase):
    """Tests 32-38: K-Search (`arXiv:2602.19128`) Co-Evolving World Model & Bilevel Decoupling."""

    def test_32_tree_insert_duplicate_and_missing_parent_guards(self) -> None:
        wm = KSearchWorldModelTree()
        wm.insert_hypothesis(WorldModelHypothesisNode("H0", "Root", "Base"))
        with self.assertRaises(ValueError):
            wm.insert_hypothesis(WorldModelHypothesisNode("H0", "Dup", "Dup"))
        with self.assertRaises(KeyError):
            wm.insert_hypothesis(WorldModelHypothesisNode("H1", "Child", "Intent", parent_id="MISSING"))

    def test_33_hard_structural_violation_immediate_prune_and_cascade(self) -> None:
        wm = KSearchWorldModelTree()
        wm.insert_hypothesis(WorldModelHypothesisNode("H_950", "Direct", "L0C->UB", status="OPEN"))
        wm.insert_hypothesis(
            WorldModelHypothesisNode(
                "H_PP", "PingPong", "Preload", parent_id="H_950", status="HELD", prerequisite_ids=["H_950"]
            )
        )
        st = wm.record_instantiation_outcome(
            "H_950", valid=False, utility=0.0, error_code="ERR_ARCH_UNSUPPORTED_L0C_TO_UB"
        )
        self.assertEqual(st, "PRUNED_INFEASIBLE")
        self.assertEqual(wm.nodes["H_950"].belief_v, 0.0)
        # Held child depending on pruned prerequisite must cascade to PRUNED_INFEASIBLE!
        self.assertEqual(wm.nodes["H_PP"].status, "PRUNED_INFEASIBLE")

    def test_34_tunable_capacity_overflow_preserves_skeleton_belief(self) -> None:
        wm = KSearchWorldModelTree(infeasible_k=5)
        wm.insert_hypothesis(WorldModelHypothesisNode("H_TILE", "Tile", "Intent", belief_v=0.80))
        wm.record_instantiation_outcome("H_TILE", valid=False, utility=0.0, error_code="ALLOC_FAILED_UB")
        self.assertEqual(wm.nodes["H_TILE"].status, "OPEN")
        self.assertAlmostEqual(wm.nodes["H_TILE"].belief_v, 0.80, places=6)
        self.assertEqual(wm.nodes["H_TILE"].infeasible_count, 1)

        # Exceeding infeasible_k with 0 valid runs prunes cleanly
        for _ in range(4):
            wm.record_instantiation_outcome("H_TILE", valid=False, utility=0.0, error_code="ALLOC_FAILED_UB")
        self.assertEqual(wm.nodes["H_TILE"].status, "PRUNED_INFEASIBLE")

    def test_35_held_to_open_promotion_on_valid_prerequisite(self) -> None:
        wm = KSearchWorldModelTree()
        wm.insert_hypothesis(WorldModelHypothesisNode("H1", "Parent", "Intent", status="OPEN"))
        wm.insert_hypothesis(
            WorldModelHypothesisNode("H2", "Child", "Intent", parent_id="H1", status="HELD", prerequisite_ids=["H1"])
        )
        self.assertEqual(wm.nodes["H2"].status, "HELD")
        wm.record_instantiation_outcome("H1", valid=True, utility=0.72)
        self.assertEqual(wm.nodes["H2"].status, "OPEN")

    def test_36_stagnation_k_transitions_to_verified(self) -> None:
        wm = KSearchWorldModelTree(stagnation_k=3)
        wm.insert_hypothesis(WorldModelHypothesisNode("H0", "Root", "Intent"))
        wm.record_instantiation_outcome("H0", valid=True, utility=0.80, params={"m": 128})
        self.assertEqual(wm.nodes["H0"].status, "OPEN")
        for _ in range(3):
            wm.record_instantiation_outcome("H0", valid=True, utility=0.75, params={"m": 64})
        self.assertEqual(wm.nodes["H0"].status, "VERIFIED")
        self.assertAlmostEqual(wm.nodes["H0"].best_utility, 0.80, places=6)
        self.assertEqual(wm.nodes["H0"].best_params, {"m": 128})

    def test_37_bilevel_upper_envelope_belief_resists_bad_inner_draw(self) -> None:
        wm = KSearchWorldModelTree(utility_squash_scale=1.0)
        wm.insert_hypothesis(WorldModelHypothesisNode("H_FAST", "Fast", "Intent", belief_v=0.82))
        wm.record_instantiation_outcome("H_FAST", valid=True, utility=0.90)
        # Subsequent exploratory sub-optimal draw (0.35) must NOT drag belief_v down to 0.35!
        wm.record_instantiation_outcome("H_FAST", valid=True, utility=0.35)
        self.assertGreater(wm.nodes["H_FAST"].belief_v, 0.80)

    def test_38_world_model_json_serialization_contract(self) -> None:
        wm = KSearchWorldModelTree()
        wm.insert_hypothesis(WorldModelHypothesisNode("H0", "Root", "Intent"))
        wm.record_instantiation_outcome("H0", valid=True, utility=0.77)
        snap = wm.to_dict()
        self.assertEqual(snap["schema"], "ksearch_world_model_v2")
        self.assertEqual(snap["best_node_id"], "H0")
        self.assertIn("H0", snap["nodes"])
        self.assertGreaterEqual(snap["num_edits"], 2)


class TestDualUseAdaptersPankoV2AndQuantV8(unittest.TestCase):
    """Tests 39-45: `PankoV2DropInDriver` & `QuantV8GapTicketWorldModel` End-to-End Contracts."""

    def test_39_panko_v2_driver_beats_penalty_1e12_and_exports_manifest(self) -> None:
        wl = FusedMatMulRMSNormQuantWorkload()
        drv_v2 = PankoV2DropInDriver(
            wl, SearchOptions(budget=40, soc_version="Ascend950PR", strategy="ksearch_roller_baco_hebo", seed=42)
        )
        drv_v1 = PankoV2DropInDriver(
            wl, SearchOptions(budget=40, soc_version="Ascend950PR", strategy="panko_v1_penalty_1e12", seed=42)
        )
        sum_v2 = drv_v2.run()
        sum_v1 = drv_v1.run()

        self.assertLessEqual(sum_v2.best_latency_us, sum_v1.best_latency_us)
        self.assertGreaterEqual(sum_v2.best_hap_score, sum_v1.best_hap_score)
        self.assertLess(sum_v2.cliff_surrogate_rmse_us, 0.5 * sum_v2.baseline_us)
        self.assertLess(sum_v2.cliff_surrogate_log_rmse, 0.65)
        self.assertGreater(sum_v1.cliff_surrogate_rmse_us, 1.0e8)
        self.assertGreater(sum_v1.cliff_surrogate_log_rmse, 12.0)

        manifest = drv_v2.export_panko_and_torchair_manifest(sum_v2)
        self.assertEqual(manifest["schema"], "pypto_panko_v2_manifest")
        self.assertIn("torchair_npugraph_ex_options", manifest)
        self.assertIsNotNone(manifest["best_panko_knobs"])

    def test_40_fwl_orthogonal_residual_exact_projection_annihilation(self) -> None:
        env = generate_synthetic_v8_market_environment(T_train=40, T_oos=20, N_stocks=120, K_incumbent=78, seed=7)
        e_perp = compute_fwl_orthogonal_residual(env["y_std"], env["Q_bank"])
        # Q_t^T e_t^perp must be strictly 0 (< 1e-11) across ALL timestamps and ALL 78 factors!
        inner_prods = np.einsum("tnk,tn->tk", env["Q_bank"], e_perp)
        self.assertLess(float(np.max(np.abs(inner_prods))), 1.0e-11)

    def test_41_gap_ticket_compiler_pinpoints_planted_closing_session_hotspot(self) -> None:
        env = generate_synthetic_v8_market_environment(seed=2026)
        v8 = QuantV8GapTicketWorldModel(env)
        tickets = v8.compile_gap_tickets(top_k=3)
        self.assertEqual(len(tickets), 3)
        # Top GapTicket must isolate High-Vol (vol_regime == 2) & Closing-Call (session_regime == 2)!
        self.assertEqual(tickets[0].vol_regime, 2)
        self.assertEqual(tickets[0].session_regime, 2)
        self.assertIn("closing_cancel", tickets[0].required_primitives)

    def test_42_pcq_ir_static_gate_blocks_future_lookahead_skill(self) -> None:
        skills = {s.skill_id: s for s in build_v8_skill_catalog()}
        ok, code = verify_pcq_ir_skill(skills["S0_PostCloseLookaheadTrap"], exec_clock_hhmm=1500)
        self.assertFalse(ok)
        self.assertEqual(code, "PIT_LEAK_FUTURE_DATE_OFFSET")

        env = generate_synthetic_v8_market_environment(T_train=60, T_oos=30, N_stocks=100, seed=19)
        v8 = QuantV8GapTicketWorldModel(env)
        ev = v8.evaluate_candidate("S0_PostCloseLookaheadTrap", np.full(5, 0.5))
        self.assertFalse(ev.valid)
        self.assertEqual(ev.error_code, "PIT_LEAK_FUTURE_DATE_OFFSET")

    def test_43_incumbent_clone_collapses_under_fwl_projection(self) -> None:
        env = generate_synthetic_v8_market_environment(seed=2026)
        v8 = QuantV8GapTicketWorldModel(env)
        ev_clone = v8.evaluate_candidate(
            "S1_LinearOrderImbalanceClone", np.array([0.57, 0.09, 0.5, 0.5, 0.4])
        )
        self.assertTrue(ev_clone.valid)
        # Raw single-factor t-stat looks strongly positive (> 2.5), yet orthogonal FWL alpha is ZERO!
        self.assertGreater(abs(ev_clone.train_raw_nw_t), 2.5)
        self.assertEqual(ev_clone.train_fwl_nw_t, 0.0)
        self.assertEqual(ev_clone.oos_fwl_nw_t, 0.0)

    def test_44_ons_betting_eprocess_null_supermartingale_and_ebh(self) -> None:
        rng = np.random.default_rng(314)
        null_finals = []
        null_anytime_exceed = 0
        for _ in range(200):
            noise = rng.normal(0.0, 0.02, size=120)
            m_end, path = compute_ons_betting_eprocess(noise, mu_0=0.0)
            null_finals.append(m_end)
            if np.max(path) >= 20.0:  # alpha = 0.05 => 1/alpha = 20
                null_anytime_exceed += 1

        # Supermartingale property: E_H0[M_T] <= 1 (with small finite-MC margin) & Ville <= 0.05
        self.assertLessEqual(float(np.mean(null_finals)), 1.05)
        self.assertLessEqual(null_anytime_exceed / 200.0, 0.06)

        # Under genuine positive alpha drift, wealth explodes >> 20
        pos_drift = rng.normal(0.008, 0.018, size=120)
        m_pos, _ = compute_ons_betting_eprocess(pos_drift, mu_0=0.0)
        self.assertGreater(m_pos, 25.0)

        # e-BH test
        disc = apply_ebh_fdr([0.4, 0.9, 120.0, 85.0, 1.1], alpha_fdr=0.05)
        self.assertEqual(disc, [2, 3])

    def test_45_quant_v8_bilevel_discovery_recovers_planted_signal_oos(self) -> None:
        env = generate_synthetic_v8_market_environment(seed=3001)
        v8 = QuantV8GapTicketWorldModel(env)
        res_bilevel = v8.run_discovery(mode="gapticket_ksearch_baco_hebo", budget=42, seed=5001)
        res_random = v8.run_discovery(mode="unguided_single_level_random", budget=42, seed=5001)

        self.assertEqual(res_bilevel["selected_skill_id"], "S4_HighVolSmallMidClosingCancelResilience")
        self.assertEqual(
            res_bilevel["world_model"]["nodes"]["S0_PostCloseLookaheadTrap"]["status"],
            "PRUNED_INFEASIBLE",
        )
        self.assertGreater(res_bilevel["oos_fwl_nw_t"], 2.5)
        self.assertGreater(res_bilevel["oos_fwl_nw_t"], res_random["oos_fwl_nw_t"] + 1.5)


if __name__ == "__main__":
    unittest.main()

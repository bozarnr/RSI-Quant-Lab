r"""
Comprehensive Mathematical Invariant, Monte Carlo Validity, Edge-Case & Dual-Adapter
Unit Test Suite (>= 40 tests; 46 tests total) for mod1_pace_addis_accept_gate.

Run from module root via:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from src import (
    AddisOnlineFDR,
    AscendDVFSThermalSimulator,
    AscendInterleavedBenchGate,
    BonferroniOnlineFDR,
    ContractedSkillSpec,
    ELondOnlineFDR,
    EmpiricalBernsteinCS,
    GammaSchedule,
    GapTicketSpec,
    GreedyAcceptGate,
    LordPlusPlusOnlineFDR,
    OnsBettingProcess,
    OnsLiveDecayBreaker,
    PaceConfig,
    PaceMartingaleGate,
    PeekingTTestGate,
    QuantV8InfiniteDiscoveryGate,
    clip_paired_array,
    clip_paired_difference,
    compute_cann_bench_hap,
    e_to_p_deterministic,
    e_to_p_randomized,
    ebh_discoveries,
    riemann_zeta_euler_maclaurin,
    student_t_pvalue_one_sided,
)


class TestPaceMartingaleFoundations(unittest.TestCase):
    """Tests 01-20: Paired clipping, Student-t exactness, ONS predictability, Ville's inequality, EB-CS, PACE."""

    def test_01_clip_paired_difference_symmetric_and_asymmetric(self) -> None:
        self.assertAlmostEqual(clip_paired_difference(1.5, 1.0, scale_b=2.0), 0.25, places=12)
        self.assertAlmostEqual(clip_paired_difference(10.0, 1.0, scale_b=2.0), 1.0, places=12)
        self.assertAlmostEqual(clip_paired_difference(-10.0, 1.0, scale_b=2.0), -1.0, places=12)
        # Asymmetric [-0.4, 0.8]
        self.assertAlmostEqual(
            clip_paired_difference(0.0, 1.0, scale_b=1.0, lower=0.4, upper=0.8), -0.4, places=12
        )
        self.assertAlmostEqual(
            clip_paired_difference(2.0, 1.0, scale_b=1.0, lower=0.4, upper=0.8), 0.8, places=12
        )

    def test_02_clip_paired_array_shape_mismatch_and_invalid_bounds(self) -> None:
        arr = clip_paired_array([2.0, -3.0, 0.5], [1.0, 0.0, 0.5], scale_b=2.0)
        np.testing.assert_allclose(arr, np.array([0.5, -1.0, 0.0]), atol=1e-12)
        with self.assertRaises(ValueError):
            clip_paired_array([1.0, 2.0], [1.0], scale_b=1.0)
        with self.assertRaises(ValueError):
            clip_paired_difference(1.0, 0.0, scale_b=0.0)
        with self.assertRaises(ValueError):
            clip_paired_difference(1.0, 0.0, scale_b=1.0, lower=-0.5, upper=1.0)

    def test_03_student_t_exact_cauchy_df1_and_df2_identities(self) -> None:
        # For df=1 (standard Cauchy): P(T_1 >= t) = 0.5 - arctan(t) / pi
        for t_val in [-4.0, -1.0, 0.0, 1.0, 3.5]:
            expected_df1 = 0.5 - math.atan(t_val) / math.pi
            self.assertAlmostEqual(student_t_pvalue_one_sided(t_val, df=1), expected_df1, places=13)
            # For df=2: P(T_2 >= t) = 0.5 * (1 - t / sqrt(2 + t^2))
            expected_df2 = 0.5 * (1.0 - t_val / math.sqrt(2.0 + t_val * t_val))
            self.assertAlmostEqual(student_t_pvalue_one_sided(t_val, df=2), expected_df2, places=13)
            # Complementary symmetry: p(t) + p(-t) == 1
            self.assertAlmostEqual(
                student_t_pvalue_one_sided(t_val, df=15) + student_t_pvalue_one_sided(-t_val, df=15),
                1.0,
                places=13,
            )

    def test_04_student_t_extremes_nan_inf_and_invalid_df(self) -> None:
        self.assertEqual(student_t_pvalue_one_sided(float("inf"), df=10), 0.0)
        self.assertEqual(student_t_pvalue_one_sided(float("-inf"), df=10), 1.0)
        self.assertEqual(student_t_pvalue_one_sided(float("nan"), df=10), 1.0)
        with self.assertRaises(ValueError):
            student_t_pvalue_one_sided(1.0, df=0)

    def test_05_predictable_lambda_strictly_f_t_minus_1_measurable(self) -> None:
        """Non-cheating check: lambda_t used on D_t must depend ONLY on D_1..D_{t-1}, NEVER on D_t."""
        prefix = [0.3, -0.1, 0.4, 0.2, -0.2, 0.5]
        ons_a = OnsBettingProcess(delta_margin=0.05)
        ons_b = OnsBettingProcess(delta_margin=0.05)
        for x in prefix:
            ons_a.step(x)
            ons_b.step(x)

        pre_committed_a = ons_a.next_predictable_lambda
        pre_committed_b = ons_b.next_predictable_lambda
        self.assertEqual(pre_committed_a, pre_committed_b)

        # Feed diametrically opposite D_7 (+1.0 vs -1.0)
        ons_a.step(1.0)
        ons_b.step(-1.0)
        # The lambda_7 ACTUALLY applied at step 7 must equal the pre-committed value in BOTH branches!
        self.assertEqual(ons_a.lambda_history[-1], pre_committed_a)
        self.assertEqual(ons_b.lambda_history[-1], pre_committed_b)
        # Only lambda_8 (for step 8) diverges after observing D_7
        self.assertGreater(ons_a.next_predictable_lambda, ons_b.next_predictable_lambda)

    def test_06_ons_wealth_exact_product_formula_verification(self) -> None:
        """Verify M_t == prod_{i=1}^t (1 + lambda_i * (D_i - delta_margin)) to machine precision."""
        rng = np.random.default_rng(101)
        diffs = rng.uniform(-0.8, 0.9, size=40)
        margin = 0.07
        ons = OnsBettingProcess(delta_margin=margin, lower=0.8, upper=0.9, lambda_max=0.5, lambda_init=0.1)
        manual_prod = 1.0
        for d_i in diffs:
            lam_i = ons.next_predictable_lambda
            m_t = ons.step(float(d_i))
            manual_prod *= 1.0 + lam_i * (float(d_i) - margin)
            self.assertAlmostEqual(m_t, manual_prod, places=12)

    def test_07_ons_strict_positivity_under_adversarial_boundary_sequences(self) -> None:
        """Even if an adversary pushes lambda_t near lambda_max then slams D_t = -lower, M_t stays > 0."""
        ons = OnsBettingProcess(delta_margin=0.4, lower=1.0, upper=1.0, lambda_max=0.9)
        for _ in range(50):
            ons.step(1.0)  # drives lambda_t to upper cap
        for _ in range(50):
            w = ons.step(-1.0)  # worst-case crash D_t = -1.0
            self.assertGreater(w, 0.0)
            self.assertFalse(math.isnan(w))
            self.assertLessEqual(ons.lambda_history[-1], ons.lambda_max_eff + 1e-15)

    def test_08_ons_supermartingale_conditional_expectation_bound(self) -> None:
        """Exact 1-step conditional expectation E[M_t | F_{t-1}] <= M_{t-1} under any null distribution."""
        ons = OnsBettingProcess(delta_margin=0.1, lower=1.0, upper=1.0, lambda_init=0.2)
        for x in [0.6, 0.4, 0.8]:
            ons.step(x)
        m_prev = ons.wealth
        # Construct discrete distribution on [-1, 1] with mean = 0.08 <= delta_margin = 0.10
        support = np.array([-1.0, -0.2, 0.3, 1.0])
        probs = np.array([0.20, 0.30, 0.20, 0.30])  # mean = -0.20 - 0.06 + 0.06 + 0.30 = 0.10 <= 0.10
        self.assertLessEqual(float(np.dot(support, probs)), 0.10 + 1e-15)

        expected_m_next = 0.0
        for val, p in zip(support, probs):
            clone = OnsBettingProcess(delta_margin=0.1, lower=1.0, upper=1.0, lambda_init=0.2)
            for x in [0.6, 0.4, 0.8]:
                clone.step(x)
            expected_m_next += float(p) * clone.step(float(val))
        self.assertLessEqual(expected_m_next, m_prev + 1e-13)

    def test_09_villes_inequality_monte_carlo_continuous_peeking_bound(self) -> None:
        """
        Monte Carlo check of Ville's inequality P_{H_0}(exists t >= 1: M_t >= 1/alpha) <= alpha
        and Optional Stopping E_{H_0}[M_tau] <= 1 under maximum-variance Rademacher +-1 null.
        """
        rng = np.random.default_rng(20260606)
        alpha = 0.05
        threshold = 1.0 / alpha
        n_trials = 2500
        horizon = 150
        samples = rng.choice([-1.0, 1.0], size=(n_trials, horizon))

        ever_crossed = 0
        stopped_wealths = np.empty(n_trials, dtype=np.float64)
        ons = OnsBettingProcess(delta_margin=0.0, lambda_max=0.5)
        for trial in range(n_trials):
            ons.reset()
            crossed = False
            for t in range(horizon):
                w = ons.step(float(samples[trial, t]))
                if w >= threshold:
                    crossed = True
                    break
            if crossed:
                ever_crossed += 1
            stopped_wealths[trial] = ons.wealth

        empirical_fpr = ever_crossed / float(n_trials)
        mean_stopped_e = float(np.mean(stopped_wealths))
        # Ville's inequality guarantees true probability <= 0.05 (typically ~0.012-0.025 due to overshoot)
        self.assertLessEqual(empirical_fpr, alpha)
        # Optional stopping guarantees true E[M_tau] <= 1.0 (allow 3 MC standard errors)
        se = float(np.std(stopped_wealths, ddof=1)) / math.sqrt(float(n_trials))
        self.assertLessEqual(mean_stopped_e, 1.0 + 3.0 * se)

    def test_10_peeking_ttest_violates_type1_error_while_pace_holds(self) -> None:
        """Demonstrate naive peeking t-test inflates Type-I error >3x above alpha while PACE holds."""
        rng = np.random.default_rng(777)
        alpha = 0.05
        n_trials = 600
        horizon = 120
        peek_gate = PeekingTTestGate(alpha=alpha, allow_peeking=True, min_samples=8, peek_every=4)
        pace_gate = PaceMartingaleGate(PaceConfig(alpha=alpha, futility_mode="none"))

        peek_fp = 0
        pace_fp = 0
        for _ in range(n_trials):
            stream = np.clip(rng.normal(0.0, 0.4, size=horizon), -1.0, 1.0)
            if peek_gate.evaluate_bounded_diffs(stream).accepted:
                peek_fp += 1
            if pace_gate.evaluate_bounded_diffs(stream).accepted:
                pace_fp += 1

        self.assertGreater(peek_fp / float(n_trials), 0.16)  # Severe p-hacking inflation (>16% vs 5%)
        self.assertLessEqual(pace_fp / float(n_trials), alpha)  # Strictly <= 5%

    def test_11_ons_asymmetric_support_and_positive_margin_power(self) -> None:
        rng = np.random.default_rng(42)
        # True mean 0.35 > delta_margin=0.10 on asymmetric support [-0.3, 0.7]
        ons = OnsBettingProcess(delta_margin=0.10, lower=0.3, upper=0.7, lambda_max=0.5)
        data = np.clip(rng.normal(0.35, 0.15, size=80), -0.3, 0.7)
        for x in data:
            ons.step(float(x))
        self.assertGreater(ons.wealth, 20.0)

    def test_12_kelly_plugin_strategy_validity_and_growth(self) -> None:
        rng = np.random.default_rng(99)
        kelly = OnsBettingProcess(delta_margin=0.0, strategy="kelly_plugin")
        for x in np.clip(rng.normal(0.25, 0.30, size=80), -1.0, 1.0):
            kelly.step(float(x))
        self.assertGreater(kelly.wealth, 20.0)

    def test_13_empirical_bernstein_cs_monotonic_intersection_and_bounds(self) -> None:
        rng = np.random.default_rng(123)
        cs = EmpiricalBernsteinCS(lower=1.0, upper=1.0, alpha_lower=0.05, beta_upper=0.05)
        prev_l, prev_u = cs.lcb, cs.ucb
        for x in np.clip(rng.normal(0.1, 0.25, size=100), -1.0, 1.0):
            lcb, ucb = cs.update(float(x))
            self.assertGreaterEqual(lcb, prev_l - 1e-15)
            self.assertLessEqual(ucb, prev_u + 1e-15)
            self.assertLessEqual(lcb, ucb)
            prev_l, prev_u = lcb, ucb

    def test_14_empirical_bernstein_cs_time_uniform_coverage_monte_carlo(self) -> None:
        rng = np.random.default_rng(2024)
        true_mu = 0.20
        alpha_l, beta_u = 0.05, 0.05
        n_trials = 500
        horizon = 100
        ucb_violations = 0
        lcb_violations = 0
        cs = EmpiricalBernsteinCS(lower=1.0, upper=1.0, alpha_lower=alpha_l, beta_upper=beta_u)
        for _ in range(n_trials):
            cs.reset()
            # Bernoulli on {-1, +1} with mean 0.20 => P(+1) = 0.60
            draws = rng.choice([-1.0, 1.0], size=horizon, p=[0.40, 0.60])
            bad_u = False
            bad_l = False
            for d in draws:
                lcb, ucb = cs.update(float(d))
                if ucb < true_mu:
                    bad_u = True
                if lcb > true_mu:
                    bad_l = True
            if bad_u:
                ucb_violations += 1
            if bad_l:
                lcb_violations += 1
        self.assertLessEqual(ucb_violations / float(n_trials), beta_u)
        self.assertLessEqual(lcb_violations / float(n_trials), alpha_l)

    def test_15_pace_bidirectional_early_commit_saves_budget_on_strong_gain(self) -> None:
        rng = np.random.default_rng(11)
        gate = PaceMartingaleGate(PaceConfig(alpha=0.05, beta_futility=0.10, delta_margin=0.0, delta_min=0.05))
        strong_diffs = np.clip(rng.normal(0.30, 0.25, size=200), -1.0, 1.0)
        dec = gate.evaluate_bounded_diffs(strong_diffs)
        self.assertTrue(dec.accepted)
        self.assertEqual(dec.status, "COMMIT")
        self.assertLess(dec.samples_used, 80)
        self.assertGreater(dec.budget_saved_fraction, 0.60)
        self.assertLessEqual(dec.anytime_p_value, 0.05)

    def test_16_pace_bidirectional_futility_stop_saves_budget_on_regression(self) -> None:
        rng = np.random.default_rng(22)
        gate = PaceMartingaleGate(
            PaceConfig(alpha=0.05, beta_futility=0.10, delta_margin=0.0, delta_min=0.06, min_samples=8)
        )
        harmful_diffs = np.clip(rng.normal(-0.20, 0.25, size=200), -1.0, 1.0)
        dec = gate.evaluate_bounded_diffs(harmful_diffs)
        self.assertFalse(dec.accepted)
        self.assertEqual(dec.status, "REJECT_FUTILITY")
        self.assertLess(dec.samples_used, 60)
        self.assertGreater(dec.budget_saved_fraction, 0.70)

    def test_17_pace_reverse_ons_protects_worthwhile_improvements_from_false_futility(self) -> None:
        """Under H_1: mu >= delta_min, futility early-rejection rate must not exceed beta_futility."""
        rng = np.random.default_rng(333)
        beta_fut = 0.10
        delta_min = 0.12
        gate = PaceMartingaleGate(
            PaceConfig(
                alpha=0.05,
                beta_futility=beta_fut,
                delta_margin=0.0,
                delta_min=delta_min,
                min_samples=10,
                futility_mode="both",
            )
        )
        n_trials = 400
        false_futility = 0
        for _ in range(n_trials):
            # True mean 0.14 >= delta_min=0.12
            stream = np.clip(rng.normal(0.14, 0.25, size=140), -1.0, 1.0)
            dec = gate.evaluate_bounded_diffs(stream)
            if dec.status == "REJECT_FUTILITY":
                false_futility += 1
        self.assertLessEqual(false_futility / float(n_trials), beta_fut)

    def test_18_pace_futility_modes_ablation_reverse_only_ucs_only_none(self) -> None:
        rng = np.random.default_rng(55)
        bad_stream = np.clip(rng.normal(-0.35, 0.20, size=150), -1.0, 1.0)
        dec_rev = PaceMartingaleGate(
            PaceConfig(futility_mode="reverse_ons", delta_min=0.05, min_samples=6)
        ).evaluate_bounded_diffs(bad_stream)
        dec_ucs = PaceMartingaleGate(
            PaceConfig(futility_mode="eb_ucs", min_samples=6)
        ).evaluate_bounded_diffs(bad_stream)
        dec_none = PaceMartingaleGate(
            PaceConfig(futility_mode="none")
        ).evaluate_bounded_diffs(bad_stream)

        self.assertEqual(dec_rev.status, "REJECT_FUTILITY")
        self.assertEqual(dec_ucs.status, "REJECT_FUTILITY")
        self.assertEqual(dec_none.status, "REJECT_MAX_BUDGET")
        self.assertEqual(dec_none.samples_used, 150)

    def test_19_pace_invalid_config_and_double_step_after_termination_guard(self) -> None:
        with self.assertRaises(ValueError):
            PaceConfig(alpha=0.0)
        with self.assertRaises(ValueError):
            PaceConfig(delta_margin=0.2, delta_min=0.1, futility_mode="both")
        with self.assertRaises(ValueError):
            PaceConfig(futility_mode="invalid")

        gate = PaceMartingaleGate(PaceConfig(alpha=0.20, futility_mode="none"))
        for _ in range(50):
            st = gate.step_bounded_diff(1.0)
            if st.status == "COMMIT":
                break
        self.assertTrue(gate.terminated)
        with self.assertRaises(RuntimeError):
            gate.step_bounded_diff(0.5)

    def test_20_pace_anytime_pvalue_superuniformity_under_null(self) -> None:
        rng = np.random.default_rng(808)
        gate = PaceMartingaleGate(PaceConfig(alpha=0.05, beta_futility=0.10, delta_margin=0.0, delta_min=0.08))
        p_vals = []
        for _ in range(600):
            # Conservative / boundary null (mu = -0.02 <= 0)
            s = np.clip(rng.normal(-0.02, 0.30, size=80), -1.0, 1.0)
            p_vals.append(gate.evaluate_bounded_diffs(s).anytime_p_value)
        p_arr = np.asarray(p_vals)
        for level in [0.05, 0.10, 0.25]:
            self.assertLessEqual(float(np.mean(p_arr <= level)), level)
        # Vast majority of slightly negative proposals yield p_j > 0.5 (conservative null for ADDIS!)
        self.assertGreater(float(np.mean(p_arr > 0.5)), 0.70)


class TestAddisOnlineFDRAndEBH(unittest.TestCase):
    """Tests 21-35: Zeta exactness, ADDIS zero-wealth-loss on p > tau, LORD++ starvation, e-LOND, e-BH."""

    def test_21_riemann_zeta_euler_maclaurin_exactness_at_pi_sq_over_6_and_pi4_over_90(self) -> None:
        z2 = riemann_zeta_euler_maclaurin(2.0)
        z4 = riemann_zeta_euler_maclaurin(4.0)
        self.assertAlmostEqual(z2, (math.pi**2) / 6.0, places=14)
        self.assertAlmostEqual(z4, (math.pi**4) / 90.0, places=14)
        with self.assertRaises(ValueError):
            riemann_zeta_euler_maclaurin(1.0)

    def test_22_gamma_schedule_monotonicity_positivity_and_unit_infinite_sum(self) -> None:
        for stype in ("zeta", "log_smooth"):
            sched = GammaSchedule(q=1.6, schedule_type=stype)
            arr = sched.prefix_array(50000)
            self.assertTrue(np.all(arr > 0.0))
            self.assertTrue(np.all(np.diff(arr) <= 1e-16))
            self.assertLessEqual(float(np.sum(arr)), 1.0 + 1e-14)
            if stype == "zeta":
                self.assertGreater(float(np.sum(arr)), 0.998)

    def test_23_addis_zero_wealth_loss_and_counter_invariance_on_p_gt_tau(self) -> None:
        """
        Core ADDIS Invariant: ANY sequence of conservative nulls p_j > tau must NOT advance
        candidate counter t_j = sum_{i<=j} S_i and must spend STRICTLY 0.0 alpha-wealth!
        """
        for mask_mode in (False, True):
            addis = AddisOnlineFDR(alpha=0.05, tau=0.5, lam=0.25, candidate_masking=mask_mode)
            alpha_before = addis.peek_next_alpha()

            rng = np.random.default_rng(2019)
            conservative_stream = rng.uniform(0.500001, 1.0, size=10000)
            for p_j in conservative_stream:
                res = addis.step(float(p_j))
                self.assertFalse(res.selected_s)
                self.assertFalse(res.candidate_c)
                self.assertFalse(res.rejected)
                self.assertEqual(res.candidate_counter_t, 0)
                self.assertEqual(res.wealth_spent, 0.0)

            self.assertEqual(addis.t_selected, 0)
            self.assertEqual(addis.cumulative_wealth_spent, 0.0)
            # Bit-for-bit identical prospective threshold after 10,000 discarded conservative nulls!
            self.assertEqual(addis.peek_next_alpha(), alpha_before)

    def test_24_addis_exact_threshold_formula_hand_verification(self) -> None:
        """
        Hand-verify exact ADDIS recurrence:
            alpha_j = (tau - lambda) * (W_0 * gamma_{t_j} + (alpha - W_0) * sum_{k: R_k=1} gamma_{t_j - tau_k^*})
        """
        alpha, tau, lam, w0 = 0.05, 0.50, 0.25, 0.02
        addis = AddisOnlineFDR(alpha=alpha, tau=tau, lam=lam, w0=w0, q=1.6, candidate_masking=False)
        g = addis.gamma

        # Step 1: p_1 = 0.80 > tau => discarded, t_1 = 0, prospective tested against t=1
        r1 = addis.step(0.80)
        self.assertAlmostEqual(r1.alpha_j, (tau - lam) * w0 * g(1), places=15)
        self.assertEqual(r1.candidate_counter_t, 0)

        # Step 2: p_2 = 0.0001 <= alpha_2 => discovery! t_2 = 1, tau_1^* = 1
        r2 = addis.step(0.0001)
        self.assertAlmostEqual(r2.alpha_j, (tau - lam) * w0 * g(1), places=15)
        self.assertTrue(r2.rejected)
        self.assertEqual(r2.candidate_counter_t, 1)

        # Step 3: p_3 = 0.90 > tau => discarded, t_3 stays 1!
        r3 = addis.step(0.90)
        expected_a3 = (tau - lam) * (w0 * g(2) + (alpha - w0) * g(2 - 1))
        self.assertAlmostEqual(r3.alpha_j, expected_a3, places=15)
        self.assertEqual(r3.candidate_counter_t, 1)

        # Step 4: p_4 = 0.35 in (lam, tau] => selected non-discovery, t_4 becomes 2
        r4 = addis.step(0.35)
        self.assertAlmostEqual(r4.alpha_j, expected_a3, places=15)
        self.assertFalse(r4.rejected)
        self.assertEqual(r4.candidate_counter_t, 2)

        # Step 5: p_5 = 0.0001 => 2nd discovery! Tested at t_5 = 3, lag from tau_1^*=1 is 2
        r5 = addis.step(0.0001)
        expected_a5 = (tau - lam) * (w0 * g(3) + (alpha - w0) * g(3 - 1))
        self.assertAlmostEqual(r5.alpha_j, expected_a5, places=15)
        self.assertTrue(r5.rejected)
        self.assertEqual(r5.candidate_counter_t, 3)

    def test_25_addis_step_by_step_matches_vectorized_run_stream_bit_for_bit(self) -> None:
        rng = np.random.default_rng(618)
        p_stream = rng.beta(0.6, 1.5, size=500)
        for mask_mode in (False, True):
            a_seq = AddisOnlineFDR(alpha=0.05, tau=0.5, lam=0.25, candidate_masking=mask_mode)
            a_vec = AddisOnlineFDR(alpha=0.05, tau=0.5, lam=0.25, candidate_masking=mask_mode)

            seq_alphas = []
            seq_rej = []
            seq_cnt = []
            for p in p_stream:
                st = a_seq.step(float(p))
                seq_alphas.append(st.alpha_j)
                seq_rej.append(st.rejected)
                seq_cnt.append(st.candidate_counter_t)

            batch = a_vec.run_stream(p_stream)
            np.testing.assert_allclose(batch.alpha_thresholds, np.asarray(seq_alphas), rtol=0.0, atol=1e-15)
            np.testing.assert_array_equal(batch.rejected, np.asarray(seq_rej))
            np.testing.assert_array_equal(batch.counter_trace, np.asarray(seq_cnt))

    def test_26_addis_testable_candidate_cap_enforces_rj_implies_cj(self) -> None:
        # Even under aggressive parameters (alpha=0.9, tau=0.9, lam=0.05) and 30 consecutive discoveries,
        # alpha_j is strictly capped at lam, so R_j=1 ALWAYS implies C_j=1 (p_j <= lam).
        addis = AddisOnlineFDR(alpha=0.90, tau=0.90, lam=0.05, w0=0.45, candidate_masking=True)
        for _ in range(30):
            res = addis.step(1e-8)
            self.assertLessEqual(res.alpha_j, 0.05)
            self.assertTrue(res.rejected)
            self.assertTrue(res.candidate_c)
        # A hypothesis with p = 0.06 > lam = 0.05 can NEVER be rejected
        res_above_lam = addis.step(0.06)
        self.assertFalse(res_above_lam.candidate_c)
        self.assertFalse(res_above_lam.rejected)

    def test_27_addis_finite_sample_fdr_control_under_uniform_and_conservative_nulls(self) -> None:
        rng = np.random.default_rng(9001)
        alpha = 0.05
        n_mc = 400
        j_len = 600
        fdps_mixed = []
        fdps_global_null = []
        addis = AddisOnlineFDR(alpha=alpha, tau=0.5, lam=0.25)

        for _ in range(n_mc):
            # Stream 1: 100% Uniform[0,1] global null
            p_null = rng.uniform(0.0, 1.0, size=j_len)
            res_null = addis.run_stream(p_null)
            fdps_global_null.append(1.0 if res_null.num_discoveries > 0 else 0.0)

            # Stream 2: 85% Beta(3,1) conservative null, 10% Unif(0,1) null, 5% Beta(0.15, 20) signal
            u_type = rng.random(j_len)
            is_alt = u_type >= 0.95
            is_cons = u_type < 0.85
            p_mix = rng.uniform(0.0, 1.0, size=j_len)
            p_mix[is_cons] = rng.beta(3.0, 1.0, size=int(np.sum(is_cons)))
            p_mix[is_alt] = rng.beta(0.15, 20.0, size=int(np.sum(is_alt)))
            res_mix = addis.run_stream(p_mix)
            n_rej = int(np.sum(res_mix.rejected))
            n_false = int(np.sum(res_mix.rejected & (~is_alt)))
            fdps_mixed.append(float(n_false) / float(max(1, n_rej)))

        self.assertLessEqual(float(np.mean(fdps_global_null)), alpha)
        self.assertLessEqual(float(np.mean(fdps_mixed)), alpha)

    def test_28_addis_beats_lord_pp_late_stage_power_under_conservative_nulls(self) -> None:
        rng = np.random.default_rng(31415)
        j_len = 4000
        addis_late = []
        lord_late = []
        bonf_late = []

        addis = AddisOnlineFDR(alpha=0.05, tau=0.5, lam=0.25)
        lord = LordPlusPlusOnlineFDR(alpha=0.05)
        bonf = BonferroniOnlineFDR(alpha=0.05)

        for _ in range(25):
            u_type = rng.random(j_len)
            is_alt = u_type >= 0.98
            is_cons = u_type < 0.94
            p = rng.uniform(0.0, 1.0, size=j_len)
            p[is_cons] = rng.beta(3.0, 1.0, size=int(np.sum(is_cons)))
            # Breakthroughs: z ~ N(3.75, 0.35^2), one-sided normal tail via erfc
            z_alt = rng.normal(3.75, 0.35, size=int(np.sum(is_alt)))
            p[is_alt] = np.array([0.5 * math.erfc(float(z) / math.sqrt(2.0)) for z in z_alt])

            late_slice = slice(3000, 4000)
            alt_late = is_alt[late_slice]
            denom = max(1, int(np.sum(alt_late)))

            r_addis = addis.run_stream(p).rejected[late_slice]
            r_lord = lord.run_stream(p).rejected[late_slice]
            r_bonf = bonf.run_stream(p).rejected[late_slice]

            addis_late.append(float(np.sum(r_addis & alt_late)) / denom)
            lord_late.append(float(np.sum(r_lord & alt_late)) / denom)
            bonf_late.append(float(np.sum(r_bonf & alt_late)) / denom)

        self.assertGreater(float(np.mean(addis_late)), float(np.mean(lord_late)) + 0.15)
        self.assertGreater(float(np.mean(addis_late)), float(np.mean(bonf_late)) + 0.30)

    def test_29_addis_parameter_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            AddisOnlineFDR(alpha=1.2)
        with self.assertRaises(ValueError):
            AddisOnlineFDR(tau=0.4, lam=0.5)  # lam must be < tau
        with self.assertRaises(ValueError):
            AddisOnlineFDR(alpha=0.05, w0=0.06)  # w0 must be < alpha
        addis = AddisOnlineFDR()
        with self.assertRaises(ValueError):
            addis.step(-0.01)
        with self.assertRaises(ValueError):
            addis.step(1.01)

    def test_30_e_to_p_deterministic_and_randomized_superuniformity(self) -> None:
        self.assertEqual(e_to_p_deterministic(0.4), 1.0)
        self.assertAlmostEqual(float(e_to_p_deterministic(25.0)), 0.04, places=12)
        arr_p = e_to_p_deterministic([0.0, 0.8, 2.0, 50.0])
        np.testing.assert_allclose(arr_p, np.array([1.0, 1.0, 0.5, 0.02]), atol=1e-12)

        # Randomized e-to-p super-uniformity on valid e-variable E with E[E] = 1 (Exponential(1))
        rng = np.random.default_rng(5150)
        e_null = rng.exponential(scale=1.0, size=5000)
        p_rand = e_to_p_randomized(e_null, rng=rng)
        for u in [0.05, 0.10, 0.25]:
            # Exact P(U / Exp(1) <= u) = E[min(1, u E)] = 1 - exp(-u) ? Wait: int_0^{1/u} u*x*e^{-x} dx + int_{1/u}^inf e^{-x} dx
            # = u * (1 - e^{-1/u}*(1 + 1/u)) + e^{-1/u} = u * (1 - e^{-1/u}) < u!
            self.assertLessEqual(float(np.mean(p_rand <= u)), u + 0.01)

    def test_31_addis_step_evalue_integration_zero_waste_on_stopped_null_martingales(self) -> None:
        addis = AddisOnlineFDR(alpha=0.05, tau=0.5, lam=0.25)
        # Stopped null martingales with E_j <= 1.5 map to p_j = min(1, 1/E_j) >= 0.6667 > tau=0.5
        for ev in [0.2, 0.8, 1.0, 1.4, 1.9]:
            res = addis.step_evalue(ev, calibration="deterministic")
            self.assertEqual(res.wealth_spent, 0.0)
            self.assertEqual(res.candidate_counter_t, 0)
        # Strong discovery E_j = 1000 => p_j = 0.001 <= alpha_1 => rejected!
        res_win = addis.step_evalue(1000.0, calibration="deterministic")
        self.assertTrue(res_win.rejected)
        self.assertEqual(res_win.candidate_counter_t, 1)

    def test_32_ebh_threshold_exactness_boundary_and_tie_handling(self) -> None:
        # K = 4, alpha = 0.05 => threshold is k * E_{(k)} >= K / alpha = 80
        # Sorted: [100, 35, 27, 5]:
        # k=1: 1 * 100 = 100 >= 80 (OK)
        # k=2: 2 * 35  = 70  <  80 (NO)
        # k=3: 3 * 27  = 81  >= 80 (OK! Step-up property of e-BH rescues k=2 via k*=3!)
        # k=4: 4 * 5   = 20  <  80 (NO)
        res = ebh_discoveries([27.0, 5.0, 100.0, 35.0], alpha=0.05)
        self.assertEqual(res.k_star, 3)
        self.assertEqual(res.rejected_indices, [0, 2, 3])
        self.assertAlmostEqual(res.min_rejected_evalue, 27.0, places=12)

        # Exact boundary equality: K = 2, alpha = 0.05 => K / alpha = 40; E = [20.0, 20.0] => k=2: 2*20 = 40 >= 40
        res_eq = ebh_discoveries([20.0, 20.0], alpha=0.05)
        self.assertEqual(res_eq.k_star, 2)
        res_below = ebh_discoveries([19.999, 19.999], alpha=0.05)
        self.assertEqual(res_below.k_star, 0)

    def test_33_ebh_fdr_control_under_extreme_adversarial_perfect_correlation(self) -> None:
        """
        Verify Wang & Ramdas (2022) Theorem 2: e-BH controls exact FDR <= alpha * |H_0| / K
        under arbitrary adversarial dependence (e.g., negative / anti-PRDS dependence where
        null e-values concentrate on a common two-point distribution achieving the worst-case Markov bound).
        """
        rng = np.random.default_rng(2022)
        alpha = 0.05
        k_total = 20
        n_null = 16
        n_mc = 4000
        fdps = []

        for _ in range(n_mc):
            e_vec = np.zeros(k_total, dtype=np.float64)
            # Adversarial worst-case correlated nulls: with prob p_spike = alpha / 1.5, ALL 16 nulls
            # spike simultaneously to 1 / p_spike (so E[E_i] = 1.0 exactly!), otherwise 0.
            p_spike = 0.04
            if rng.random() < p_spike:
                e_vec[:n_null] = 1.0 / p_spike  # E_i = 25.0, E[E_i] = 1.0
            # 4 true alternatives with high e-value
            e_vec[n_null:] = 120.0
            out = ebh_discoveries(e_vec, alpha=alpha)
            if out.k_star == 0:
                fdps.append(0.0)
            else:
                n_false = int(np.sum(out.rejected_mask[:n_null]))
                fdps.append(float(n_false) / float(out.k_star))

        # Exact theoretical bound is alpha * (16 / 20) = 0.04
        self.assertLessEqual(float(np.mean(fdps)), alpha * (n_null / k_total) + 0.005)

    def test_34_ebh_empty_and_invalid_input_guards(self) -> None:
        empty = ebh_discoveries([], alpha=0.05)
        self.assertEqual(empty.k_star, 0)
        self.assertEqual(empty.rejected_indices, [])
        with self.assertRaises(ValueError):
            ebh_discoveries([-1.0, 5.0], alpha=0.05)
        with self.assertRaises(ValueError):
            ebh_discoveries([1.0, 5.0], alpha=0.0)

    def test_35_elond_online_fdr_under_adaptive_adversarial_evalues(self) -> None:
        rng = np.random.default_rng(202401)
        alpha = 0.05
        n_mc = 500
        horizon = 150
        fdps = []
        for _ in range(n_mc):
            elond = ELondOnlineFDR(alpha=alpha)
            n_rej = 0
            n_false = 0
            for j in range(horizon):
                is_alt = (j % 25 == 0)
                if is_alt:
                    ev = 2500.0
                else:
                    # Adaptive adversarial null: bets everything on hitting exact current threshold 1/alpha_j!
                    next_aj = min(1.0, elond.alpha * elond.gamma(j + 1) * float(elond.num_discoveries + 1))
                    ev = (1.0 / next_aj) if (rng.random() < next_aj) else 0.0  # E[E_j | F_{j-1}] == 1.0!
                rej, _ = elond.step_evalue(ev)
                if rej:
                    n_rej += 1
                    if not is_alt:
                        n_false += 1
            fdps.append(float(n_false) / float(max(1, n_rej)))
        self.assertLessEqual(float(np.mean(fdps)), alpha + 0.008)


class TestDualUseAdapters(unittest.TestCase):
    """Tests 36-46: Ascend NPU-Bench HAP & ABBA+PACE DVFS Gate, Quant V8 Discovery Gate & Decay Breaker."""

    def test_36_cann_bench_hap_roofline_identities_and_degenerate_guards(self) -> None:
        # Baseline parity: T_cand == T_base => HAP = 0.5
        self.assertAlmostEqual(compute_cann_bench_hap(100.0, 100.0, 40.0), 0.5, places=12)
        # Roofline convergence: T_cand == T_hw => HAP = 1.0
        self.assertAlmostEqual(compute_cann_bench_hap(40.0, 100.0, 40.0), 1.0, places=12)
        # 2x headroom cut: T_base=100, T_hw=40 (gap 60), T_cand=70 (gap 30) => 60 / (30 + 60) = 2/3
        self.assertAlmostEqual(compute_cann_bench_hap(70.0, 100.0, 40.0), 2.0 / 3.0, places=12)
        # Degenerate guards
        self.assertIsNone(compute_cann_bench_hap(0.0, 100.0, 40.0))
        self.assertIsNone(compute_cann_bench_hap(80.0, 100.0, 0.0))
        self.assertIsNone(compute_cann_bench_hap(80.0, 35.0, 40.0))

    def test_37_abba_exact_cancellation_of_constant_and_linear_thermal_ramp(self) -> None:
        """
        Mathematical Taylor Proof Verification:
        Under deterministic linear clock drift T(s) = mu * (1 + d_0 + d_1 * s),
        ABBA block mean(A_1, A_2) - mean(B_1, B_2) equals 0.0 identically, whereas
        Sequential and ABAB both suffer non-zero linear thermal bias!
        """
        mu = 100.0
        d0, d1 = 0.03, -0.002  # Cooling ramp (-0.2% per launch slot)
        lat = lambda s: mu * (1.0 + d0 + d1 * float(s))

        # Sequential (slots 0,1 for A; slots 2,3 for B): B looks artificially faster!
        seq_bias = 0.5 * (lat(0) + lat(1)) - 0.5 * (lat(2) + lat(3))
        self.assertGreater(abs(seq_bias), 0.35)

        # ABAB (slots 0,2 for A; slots 1,3 for B): still has non-zero linear bias!
        abab_bias = 0.5 * (lat(0) + lat(2)) - 0.5 * (lat(1) + lat(3))
        self.assertGreater(abs(abab_bias), 0.09)

        # ABBA (slots 0,3 for A; slots 1,2 for B): exact 0.0 bias!
        abba_bias = 0.5 * (lat(0) + lat(3)) - 0.5 * (lat(1) + lat(2))
        self.assertAlmostEqual(abba_bias, 0.0, places=12)

    def test_38_ascend_dvfs_simulator_bounded_drift_and_l2_flush_behavior(self) -> None:
        rng = np.random.default_rng(910)
        sim = AscendDVFSThermalSimulator(rng=rng, max_clock_drift=0.06, jitter_rel_std=0.0, unflushed_l2_bias=0.02)
        vals = [sim.measure_kernel_us(100.0, "k1", flush_l2=True) for _ in range(200)]
        self.assertTrue(all(94.0 - 1e-9 <= v <= 106.0 + 1e-9 for v in vals))

        # Verify unflushed L2 cache creates artificial warm-hit speedup on consecutive identical tags
        rng_a = np.random.default_rng(950)
        rng_b = np.random.default_rng(950)
        sim_flushed = AscendDVFSThermalSimulator(rng=rng_a, jitter_rel_std=0.0, unflushed_l2_bias=0.02)
        sim_unflushed = AscendDVFSThermalSimulator(rng=rng_b, jitter_rel_std=0.0, unflushed_l2_bias=0.02)
        _ = sim_flushed.measure_kernel_us(100.0, "k1", flush_l2=True)
        _ = sim_unflushed.measure_kernel_us(100.0, "k1", flush_l2=False)
        t_flush_2 = sim_flushed.measure_kernel_us(100.0, "k1", flush_l2=True)
        t_noflush_2 = sim_unflushed.measure_kernel_us(100.0, "k1", flush_l2=False)
        self.assertAlmostEqual(t_flush_2 - t_noflush_2, 2.0, places=10)

    def test_39_ascend_gate_eliminates_false_speedup_commits_under_dvfs_drift(self) -> None:
        rng_seq = np.random.default_rng(4242)
        rng_abba = np.random.default_rng(4242)
        sim_seq = AscendDVFSThermalSimulator(rng=rng_seq)
        sim_abba = AscendDVFSThermalSimulator(rng=rng_abba)
        gate = AscendInterleavedBenchGate(alpha=0.05)

        seq_fp = 0
        abba_fp = 0
        n_commits = 120
        for _ in range(n_commits):
            # Identical true latency 100.0 us (0.0% true speedup!)
            r_seq = gate.evaluate_sequential_naive(sim_seq, 100.0, 100.0, runs_per_kernel=40)
            r_abba = gate.evaluate_abba_pace(sim_abba, 100.0, 100.0, max_blocks=20)
            if r_seq.committed:
                seq_fp += 1
            if r_abba.committed:
                abba_fp += 1

        self.assertGreater(seq_fp / float(n_commits), 0.25)  # Sequential badly fooled by DVFS drift
        self.assertLessEqual(abba_fp / float(n_commits), 0.05)  # ABBA + PACE strictly <= alpha

    def test_40_ascend_gate_commits_genuine_kernel_speedup_with_early_stopping(self) -> None:
        rng = np.random.default_rng(9501)
        sim = AscendDVFSThermalSimulator(rng=rng)
        gate = AscendInterleavedBenchGate(alpha=0.05, min_speedup_margin=0.005, worthwhile_speedup_min=0.015)
        # Candidate achieves genuine 5.0% latency reduction (100.0 us -> 95.0 us)
        rep = gate.evaluate_abba_pace(sim, true_inc_us=100.0, true_cand_us=95.0, max_blocks=40)
        self.assertTrue(rep.committed)
        self.assertGreater(rep.measured_hap, 0.52)
        self.assertGreater(rep.runs_saved_fraction, 0.25)

    def test_41_ascend_gate_with_addis_online_fdr_integration(self) -> None:
        rng = np.random.default_rng(12345)
        sim = AscendDVFSThermalSimulator(rng=rng)
        gate = AscendInterleavedBenchGate(alpha=0.05, use_addis_fdr=True)
        # 20 bad slower kernels (100 us -> 104 us): should be killed early and spend 0 ADDIS wealth!
        for _ in range(20):
            rep = gate.evaluate_abba_pace(sim, true_inc_us=100.0, true_cand_us=104.0, max_blocks=25)
            self.assertFalse(rep.committed)
            self.assertGreaterEqual(rep.runs_saved_fraction, 0.40)
        self.assertEqual(gate.addis.t_selected, 0)
        self.assertEqual(gate.addis.cumulative_wealth_spent, 0.0)

    def test_42_quant_v8_pcq_ir_lookahead_and_clock_refinement_checks(self) -> None:
        ok_skill = ContractedSkillSpec("Skill_Clean", delta_lag_days=0, arrival_clock_hhmm=1455)
        self.assertTrue(ok_skill.verify_pcq_ir()[0])

        leak_lag = ContractedSkillSpec("Skill_Lookahead", delta_lag_days=1, arrival_clock_hhmm=1500)
        self.assertFalse(leak_lag.verify_pcq_ir()[0])

        leak_clock = ContractedSkillSpec("Skill_NightSession", delta_lag_days=0, arrival_clock_hhmm=2100)
        self.assertFalse(leak_clock.verify_pcq_ir()[0])

    def test_43_quant_v8_gate_a_novelty_clone_rejection_preserves_addis_wealth(self) -> None:
        v8 = QuantV8InfiniteDiscoveryGate()
        alpha_init = v8.addis_fdr.peek_next_alpha()
        inc_ic = np.zeros(200)
        cand_ic = np.full(200, 0.02)

        # Clone fails Gate A (fwl_subspace_novelty = 0.10 < 0.35)
        clone_ticket = GapTicketSpec("T_clone", "CapDecile_10", fwl_subspace_novelty=0.10, egraph_structural_novelty=0.80)
        rec = v8.evaluate_candidate("F_clone", cand_ic, inc_ic, ticket=clone_ticket)
        self.assertFalse(rec.admitted_to_pool)
        self.assertFalse(rec.gate_a_novel)
        self.assertIsNone(rec.pace_decision)
        # ADDIS step_count and prospective threshold completely untouched!
        self.assertEqual(v8.addis_fdr.step_count, 0)
        self.assertEqual(v8.addis_fdr.peek_next_alpha(), alpha_init)

    def test_44_quant_v8_streaming_oos_factor_admission_and_noise_discarding(self) -> None:
        rng = np.random.default_rng(8888)
        v8 = QuantV8InfiniteDiscoveryGate(fdr_alpha=0.05, pace_alpha=0.05)
        t_days = 250
        inc_ic = rng.normal(0.01, 0.03, size=t_days)

        # 30 degraded noise factors (residual delta = -0.008)
        for idx in range(30):
            bad_cand = inc_ic + rng.normal(-0.008, 0.02, size=t_days)
            rec = v8.evaluate_candidate(f"F_bad_{idx}", bad_cand, inc_ic)
            self.assertFalse(rec.admitted_to_pool)
            assert rec.pace_decision is not None
            self.assertGreater(rec.pace_decision.budget_saved_fraction, 0.30)

        # Strong orthogonal alpha discovery (residual delta = +0.025)
        good_cand = inc_ic + rng.normal(0.025, 0.018, size=t_days)
        rec_win = v8.evaluate_candidate(
            "F_alpha_sheaf_curl",
            good_cand,
            inc_ic,
            skill=ContractedSkillSpec("Skill_SheafCurl", delta_lag_days=0, arrival_clock_hhmm=1500),
            ticket=GapTicketSpec("T_01", "ChiQuake_High", fwl_subspace_novelty=0.91, egraph_structural_novelty=0.88),
        )
        self.assertTrue(rec_win.admitted_to_pool)
        self.assertIn("F_alpha_sheaf_curl", v8.active_breakers)

        ebh_finalists = v8.audit_cohort_ebh(alpha=0.05, selected_only=True)
        self.assertGreaterEqual(ebh_finalists.k_star, 1)

    def test_45_ons_live_decay_breaker_trips_rapidly_on_regime_crowding_decay(self) -> None:
        rng = np.random.default_rng(2026)
        breaker = OnsLiveDecayBreaker(alpha_decay=0.05, mu_floor_norm=0.0, scale_b=0.05)
        # Crowded factor decays to negative net residual IC (-0.018/day)
        decayed_stream = rng.normal(-0.018, 0.020, size=180)
        retired, day, wealth = breaker.observe_stream(decayed_stream)
        self.assertTrue(retired)
        self.assertIsNotNone(day)
        assert day is not None
        self.assertLess(day, 90)
        self.assertGreaterEqual(wealth, 20.0)

    def test_46_ons_live_decay_breaker_protects_healthy_live_alpha_within_alpha_bound(self) -> None:
        rng = np.random.default_rng(7070)
        alpha_decay = 0.05
        n_factors = 300
        false_retirements = 0
        for _ in range(n_factors):
            breaker = OnsLiveDecayBreaker(alpha_decay=alpha_decay, mu_floor_norm=0.0, scale_b=0.05)
            # Healthy factor with mu = +0.003 >= 0.0 over 250 live trading days
            healthy_stream = rng.normal(0.003, 0.025, size=250)
            retired, _, _ = breaker.observe_stream(healthy_stream)
            if retired:
                false_retirements += 1
        self.assertLessEqual(false_retirements / float(n_factors), alpha_decay)


if __name__ == "__main__":
    unittest.main(verbosity=2)

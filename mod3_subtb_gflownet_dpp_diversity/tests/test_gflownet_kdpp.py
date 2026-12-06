"""
Comprehensive Unit Test Suite (>= 46 rigorous test cases) for Module 3:
  - Group 1 (01..12): Canonical DAG Grammar, Commutativity, Analytic Parents,
                      and Online Refinement-Type Masking (`PCQ-IR` & `AscendKernelGate`)
  - Group 2 (13..18): Streaming Thin-QR Frisch-Waugh-Lovell Orthogonalizer (`Q30`)
  - Group 3 (19..30): Vectorized `SubTB(lambda)` Loss, Flow Conservation, Replay Buffer,
                      Mode Collapse (`PPO`) & Path-Multiplicity Bias (`MaxEnt`)
  - Group 4 (31..38): `Chen et al. (NeurIPS 2018)` O(K^2 N) Cholesky `k-DPP` Selector
  - Group 5 (39..46): Dual-Use Adapters (`AscendMultiShapePortfolioSelector` w/ C++17 DLL
                      & `QuantV8SynergisticAlphaGenerator` w/ Betting E-Process + e-BH)
"""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from src.dag_grammar_env import (
    ACTION_SPECS,
    ACT_ADD,
    ACT_DIV,
    ACT_L0,
    ACT_L1,
    ACT_L2,
    ACT_L3,
    ACT_L4,
    ACT_L5,
    ACT_MOD_A,
    ACT_MOD_B,
    ACT_MOD_C,
    ACT_MUL,
    ACT_STOP,
    ACT_SUB,
    ACT_TANH,
    ACT_TRAP_CAUSAL_ALIGN,
    ACT_TRAP_CLOCK_UB,
    ASCEND_950DT_UB_LIMIT_BYTES,
    CanonicalDAGGrammarEnv,
    DAGState,
    NUM_ACTIONS,
    StreamingThinQROrthogonalizer,
)
from src.dual_adapters import (
    AscendMultiShapePortfolioSelector,
    PredictableBettingEProcessGate,
    QuantV8SynergisticAlphaGenerator,
    build_cann_bench_20_shapes,
)
from src.fast_greedy_kdpp import (
    FastGreedyCholeskyKDPP,
    compute_subset_diversity_metrics,
    naive_slogdet_greedy_kdpp,
    top_k_quality_selector,
)
from src.subtb_gflownet_gpu import (
    DAGPolicyFlowNet,
    EntropyDecayedPPOTrainer,
    PathBlindMaxEntTrainer,
    PrioritizedMAPElitesReplayBuffer,
    SubTBGFlowNetTrainer,
    configure_courteous_device,
    sample_vectorized_rollouts,
    subtb_lambda_loss_vectorized,
)


class TestModule3GFlowNetAndKDPP(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cpu_device = torch.device("cpu")
        cls.env = CanonicalDAGGrammarEnv(
            panel_dim=512,
            incumbent_dim=128,
            min_steps=3,
            max_steps=4,
            beta_reward=1.0,
            seed=42,
            device=cls.cpu_device,
        )

    # =========================================================================
    # Group 1: Canonical DAG Grammar & Online Refinement-Type Masking (01..12)
    # =========================================================================

    def test_01_dag_graded_step_invariant(self) -> None:
        """Every constructive edge (s -> s') increases Phi(s) by +1 (strictly acyclic graded DAG)."""
        for s_idx, ch_list in self.env.children_map.items():
            phi_s = self.env.state_step_count(self.env.all_states[s_idx])
            for _, nxt_idx in ch_list:
                phi_nxt = self.env.state_step_count(self.env.all_states[nxt_idx])
                self.assertEqual(phi_nxt, phi_s + 1)
                self.assertNotEqual(s_idx, nxt_idx)

    def test_02_dag_zero_dead_ends(self) -> None:
        """Every reachable state s in S has at least one valid outgoing action."""
        for s_idx, s in enumerate(self.env.all_states):
            mask = self.env.get_valid_action_mask(s, enforce_refinement_types=True)
            self.assertTrue(bool(mask.any()), f"Dead end at state index {s_idx}")

    def test_03_commutative_binary_canonical_merge(self) -> None:
        """Add(L0, L1) == Add(L1, L0) and Mul(L2, L5) == Mul(L5, L2) merge in DAG (N_paths = 2)."""
        for a, b, op in [(ACT_L0, ACT_L1, ACT_ADD), (ACT_L2, ACT_L5, ACT_MUL)]:
            s1: DAGState = ()
            for act in (a, b, op):
                s1, _ = self.env.step_canonical(s1, act)
            s2: DAGState = ()
            for act in (b, a, op):
                s2, _ = self.env.step_canonical(s2, act)
            self.assertEqual(s1, s2)
            idx = self.env.state_to_idx[s1]
            self.assertEqual(int(self.env.state_path_counts[idx]), 2)

    def test_04_noncommutative_binary_distinction(self) -> None:
        """Sub(L0, L1) != Sub(L1, L0) and Div(L0, L1) != Div(L1, L0) stay distinct (N_paths = 1)."""
        for op in (ACT_SUB, ACT_DIV):
            s1: DAGState = ()
            for act in (ACT_L0, ACT_L1, op):
                s1, _ = self.env.step_canonical(s1, act)
            s2: DAGState = ()
            for act in (ACT_L1, ACT_L0, op):
                s2, _ = self.env.step_canonical(s2, act)
            self.assertNotEqual(s1, s2)
            self.assertEqual(int(self.env.state_path_counts[self.env.state_to_idx[s1]]), 1)
            self.assertEqual(int(self.env.state_path_counts[self.env.state_to_idx[s2]]), 1)

    def test_05_factorial_modifier_canonical_merge(self) -> None:
        """All 3! = 6 permutations of {MOD_A, MOD_B, MOD_C} merge into one canonical state."""
        perms = [
            (ACT_MOD_A, ACT_MOD_B, ACT_MOD_C),
            (ACT_MOD_A, ACT_MOD_C, ACT_MOD_B),
            (ACT_MOD_B, ACT_MOD_A, ACT_MOD_C),
            (ACT_MOD_B, ACT_MOD_C, ACT_MOD_A),
            (ACT_MOD_C, ACT_MOD_A, ACT_MOD_B),
            (ACT_MOD_C, ACT_MOD_B, ACT_MOD_A),
        ]
        end_states: Set[DAGState] = set()
        for p in perms:
            s: DAGState = ()
            for act in (ACT_L0,) + p:
                s, _ = self.env.step_canonical(s, act)
            end_states.add(s)
        self.assertEqual(len(end_states), 1)
        merged = next(iter(end_states))
        self.assertEqual(int(self.env.state_path_counts[self.env.state_to_idx[merged]]), 6)

    def test_06_evaluation_homomorphism_across_equivalent_paths(self) -> None:
        """Uncanonicalized equivalent trajectories evaluate to identical R^512 panel tensors."""
        traj_pairs = [
            (
                [ACT_L0, ACT_MOD_A, ACT_MOD_B, ACT_MOD_C, ACT_STOP],
                [ACT_L0, ACT_MOD_C, ACT_MOD_A, ACT_MOD_B, ACT_STOP],
            ),
            (
                [ACT_L2, ACT_L5, ACT_MUL, ACT_MOD_C, ACT_STOP],
                [ACT_L5, ACT_L2, ACT_MUL, ACT_MOD_C, ACT_STOP],
            ),
            (
                [ACT_L0, ACT_L1, ACT_ADD, ACT_STOP],
                [ACT_L1, ACT_L0, ACT_ADD, ACT_STOP],
            ),
        ]
        for t1, t2 in traj_pairs:
            ok1, _, v1 = self.env.evaluate_raw_trajectory(t1)
            ok2, _, v2 = self.env.evaluate_raw_trajectory(t2)
            self.assertTrue(ok1 and ok2)
            assert v1 is not None and v2 is not None
            max_diff = float(torch.max(torch.abs(v1 - v2)).item())
            self.assertLess(max_diff, 1e-5)

    def test_07_analytic_parents_exact_match_enumerated_dag(self) -> None:
        """Analytic O(1) parent recovery matches enumerated DAG parents_map on ALL states."""
        for s_idx, s in enumerate(self.env.all_states):
            analytic = {
                (self.env.state_to_idx[p_state], act_id)
                for p_state, act_id in self.env.get_valid_parents_analytic(s)
            }
            enumerated = set(self.env.parents_map[s_idx])
            self.assertEqual(analytic, enumerated, f"Parent mismatch at state {s_idx}")

    def test_08_pcq_ir_trap_leaves_hard_masked(self) -> None:
        """Causal-leak / unaligned-tile and clock-leak / UB-overflow traps are masked everywhere."""
        for s in self.env.all_states:
            mask = self.env.get_valid_action_mask(s, enforce_refinement_types=True)
            self.assertFalse(bool(mask[ACT_TRAP_CAUSAL_ALIGN]))
            self.assertFalse(bool(mask[ACT_TRAP_CLOCK_UB]))

    def test_09_dimensional_homogeneity_and_transcendental_dimless_gate(self) -> None:
        """Forbids adding Return + Volume and forbids Tanh on dimensional Return leaves."""
        s_ret_vol: DAGState = ()
        s_ret_vol, _ = self.env.step_canonical(s_ret_vol, ACT_L0)  # dim=(1, 0)
        mask_1 = self.env.get_valid_action_mask(s_ret_vol, enforce_refinement_types=True)
        self.assertFalse(bool(mask_1[ACT_TANH]))  # Not dimensionless!

        s_ret_vol, _ = self.env.step_canonical(s_ret_vol, ACT_L3)  # dim=(0, 1)
        mask_2 = self.env.get_valid_action_mask(s_ret_vol, enforce_refinement_types=True)
        self.assertFalse(bool(mask_2[ACT_ADD]))
        self.assertFalse(bool(mask_2[ACT_SUB]))
        self.assertFalse(bool(mask_2[ACT_DIV]))
        self.assertTrue(bool(mask_2[ACT_MUL]))  # Mul of distinct dimensions is valid!

        # Div of two homogeneous return leaves produces dimensionless (0,0) -> enables Tanh!
        s_ratio: DAGState = ()
        for act in (ACT_L0, ACT_L1, ACT_DIV):
            s_ratio, _ = self.env.step_canonical(s_ratio, act)
        mask_3 = self.env.get_valid_action_mask(s_ratio, enforce_refinement_types=True)
        self.assertTrue(bool(mask_3[ACT_TANH]))

    def test_10_ascend_dynamic_ub_sram_overflow_mask(self) -> None:
        """Tight UB SRAM limit dynamically masks 48KB Ping-Pong modifier while keeping 16KB modifiers."""
        tight_env = CanonicalDAGGrammarEnv(
            panel_dim=128,
            incumbent_dim=32,
            min_steps=3,
            max_steps=4,
            ub_limit_bytes=92_000,  # Tight 90 KiB UB budget
            device=self.cpu_device,
        )
        s: DAGState = ()
        s, _ = tight_env.step_canonical(s, ACT_L3)  # 49,152 B
        mask = tight_env.get_valid_action_mask(s, enforce_refinement_types=True)
        # MOD_A adds 49,152 B -> 98,304 > 92,000 B -> MUST be masked!
        self.assertFalse(bool(mask[ACT_MOD_A]))
        # MOD_B adds 16,384 B -> 65,536 <= 92,000 B -> remains valid!
        self.assertTrue(bool(mask[ACT_MOD_B]))
        # Every state in tight_env remains dead-end-free and respects UB <= 92,000 B
        for term_s in tight_env.terminal_states:
            self.assertLessEqual(term_s[0].ref_type.ub_bytes, 92_000)

    def test_11_bijective_canonical_state_feature_encoding(self) -> None:
        """All reachable canonical states map to unique feature vectors (zero collisions)."""
        feats_np = self.env.all_state_features.cpu().numpy()
        row_bytes = {feats_np[i].tobytes() for i in range(feats_np.shape[0])}
        self.assertEqual(len(row_bytes), len(self.env.all_states))

    def test_12_eight_orthogonal_basins_orthonormality(self) -> None:
        """8 basin axes are mutually orthonormal AND orthogonal to all 128 incumbent factors."""
        B = self.env.B_modes
        Q = self.env.orthogonalizer.Q_bank
        gram_8 = B.T @ B
        defect_8 = float(torch.max(torch.abs(gram_8 - torch.eye(8))).item())
        cross_q = float(torch.max(torch.abs(Q.T @ B)).item())
        self.assertLess(defect_8, 1e-5)
        self.assertLess(cross_q, 1e-5)
        # Mode 0 peak = 14.0, Modes 1..7 equal-reward peaks = 10.0
        peaks = [float(self.env.terminal_rewards[i]) for i in self.env.mode_anchor_term_indices]
        self.assertAlmostEqual(peaks[0], 14.0, places=3)
        for m in range(1, 8):
            self.assertAlmostEqual(peaks[m], 10.0, places=3)

    # =========================================================================
    # Group 2: Streaming Thin-QR Frisch-Waugh-Lovell Orthogonalizer (13..18)
    # =========================================================================

    def test_13_thin_qr_initial_orthonormality(self) -> None:
        gen = torch.Generator().manual_seed(11)
        raw_78 = torch.randn(256, 78, generator=gen)
        orth = StreamingThinQROrthogonalizer(raw_78, device=self.cpu_device)
        self.assertEqual(orth.num_factors, 78)
        self.assertLess(orth.max_orthogonality_defect(), 1e-5)

    def test_14_fwl_projection_idempotence_and_orthogonality(self) -> None:
        gen = torch.Generator().manual_seed(12)
        cands = torch.randn(16, 512, generator=gen)
        f_perp, r2 = self.env.orthogonalizer.project_batch(cands)
        # Orthogonal to Q_bank
        cross = torch.abs(f_perp @ self.env.orthogonalizer.Q_bank)
        self.assertLess(float(torch.max(cross).item()), 1e-5)
        # Energy conservation: ||f_perp||^2 + R^2_explained == 1.0
        perp_sq = (f_perp * f_perp).sum(dim=-1)
        err = float(torch.max(torch.abs(perp_sq + r2 - 1.0)).item())
        self.assertLess(err, 1e-5)

    def test_15_collinear_factor_annihilation_and_rejection(self) -> None:
        Q = self.env.orthogonalizer.Q_bank
        weights = torch.linspace(-1.0, 1.0, Q.shape[1])
        clone = (Q @ weights).unsqueeze(0)
        f_perp, r2 = self.env.orthogonalizer.project_batch(clone)
        self.assertGreater(float(r2[0].item()), 0.9999)
        self.assertLess(float(torch.linalg.vector_norm(f_perp[0]).item()), 1e-3)

        orth_copy = StreamingThinQROrthogonalizer(Q.clone(), device=self.cpu_device)
        admitted, energy = orth_copy.append_factor_streaming(clone.squeeze(0))
        self.assertFalse(admitted)
        self.assertLess(energy, 1e-6)

    def test_16_streaming_mgs_expansion_preserves_orthonormality(self) -> None:
        gen = torch.Generator().manual_seed(19)
        orth = StreamingThinQROrthogonalizer(torch.randn(256, 40, generator=gen), device=self.cpu_device)
        for _ in range(25):
            ok, _ = orth.append_factor_streaming(torch.randn(256, generator=gen))
            self.assertTrue(ok)
        self.assertEqual(orth.num_factors, 65)
        self.assertLess(orth.max_orthogonality_defect(), 1e-5)

    def test_17_rank_deficient_initial_input_handling(self) -> None:
        gen = torch.Generator().manual_seed(21)
        base = torch.randn(128, 10, generator=gen)
        dup = torch.cat([base, base[:, :4] * 2.5], dim=1)  # 14 cols, rank 10
        orth = StreamingThinQROrthogonalizer(dup, device=self.cpu_device, tol=1e-4)
        self.assertEqual(orth.num_factors, 10)
        self.assertLess(orth.max_orthogonality_defect(), 1e-5)

    def test_18_zero_vector_graceful_rejection(self) -> None:
        gen = torch.Generator().manual_seed(23)
        orth = StreamingThinQROrthogonalizer(torch.randn(128, 8, generator=gen), device=self.cpu_device)
        ok_zero, e_zero = orth.append_factor_streaming(torch.zeros(128))
        ok_const, e_const = orth.append_factor_streaming(torch.full((128,), 5.0))
        self.assertFalse(ok_zero)
        self.assertFalse(ok_const)
        self.assertEqual(e_zero, 0.0)
        self.assertEqual(e_const, 0.0)

    # =========================================================================
    # Group 3: Vectorized SubTB(lambda) Loss & GFlowNet Invariants (19..30)
    # =========================================================================

    def _compute_analytical_dag_flow(self) -> Tuple[np.ndarray, Dict[Tuple[int, int], float]]:
        """Exact backward Kirchhoff flow DP F*(s) from R_perp(x)^beta under uniform DAG P_B."""
        num_s = len(self.env.all_states)
        F_star = np.zeros(num_s, dtype=np.float64)
        edge_flow: Dict[Tuple[int, int], float] = {}

        # Process states in reverse topological order (decreasing step count)
        rev_order = sorted(
            range(num_s),
            key=lambda idx: self.env.state_step_count(self.env.all_states[idx]),
            reverse=True,
        )
        for s_idx in rev_order:
            out_sum = 0.0
            if s_idx in self.env.state_idx_to_term_idx:
                t_idx = self.env.state_idx_to_term_idx[s_idx]
                r_b = float(self.env.terminal_rewards[t_idx] ** self.env.beta_reward)
                edge_flow[(s_idx, ACT_STOP)] = r_b
                out_sum += r_b
            for act_id, nxt_idx in self.env.children_map[s_idx]:
                # Incoming flow at nxt_idx split uniformly across its parents
                p_cnt = len(self.env.parents_map[nxt_idx])
                ef = F_star[nxt_idx] / float(p_cnt)
                edge_flow[(s_idx, act_id)] = ef
                out_sum += ef
            F_star[s_idx] = out_sum
        return F_star, edge_flow

    def test_19_subtb_exact_zero_loss_at_analytical_flow_solution(self) -> None:
        """At exact Kirchhoff flow F*(s) and P_F*, SubTB(lambda) loss == 0 for ALL lambda!"""
        F_star, edge_flow = self._compute_analytical_dag_flow()
        self.assertAlmostEqual(F_star[0], self.env.exact_Z, places=6)

        # Build 4 trajectories of varying lengths & path multiplicities
        trajs = [
            [ACT_L0, ACT_L1, ACT_ADD, ACT_STOP],
            [ACT_L5, ACT_TANH, ACT_MOD_B, ACT_STOP],
            [ACT_L0, ACT_MOD_A, ACT_MOD_B, ACT_MOD_C, ACT_STOP],
            [ACT_L2, ACT_L5, ACT_MUL, ACT_MOD_C, ACT_STOP],
        ]
        B = len(trajs)
        N_max = 5
        log_F = torch.zeros((B, N_max + 1), dtype=torch.float64)
        log_pf = torch.zeros((B, N_max), dtype=torch.float64)
        log_pb = torch.zeros((B, N_max), dtype=torch.float64)
        lengths = torch.zeros(B, dtype=torch.long)

        for b, seq in enumerate(trajs):
            n_b = len(seq)
            lengths[b] = n_b
            cur = 0
            for t, act in enumerate(seq):
                log_F[b, t] = math.log(F_star[cur])
                pf = edge_flow[(cur, act)] / F_star[cur]
                log_pf[b, t] = math.log(pf)
                if act == ACT_STOP:
                    log_pb[b, t] = 0.0
                    t_idx = self.env.state_idx_to_term_idx[cur]
                    log_F[b, n_b] = math.log(self.env.terminal_rewards[t_idx] ** self.env.beta_reward)
                else:
                    nxt = int(self.env.transition_table_gpu[cur, act].item())
                    log_pb[b, t] = -math.log(len(self.env.parents_map[nxt]))
                    cur = nxt

        for lam in (0.0, 0.5, 0.9, 1.0):
            loss = subtb_lambda_loss_vectorized(log_F, log_pf, log_pb, lengths, lam=lam)
            self.assertLess(float(loss.item()), 1e-12)

    def test_20_subtb_lambda_zero_matches_detailed_balance(self) -> None:
        """At lambda = 0.0, SubTB(0) reduces identically to mean 1-step Detailed Balance."""
        gen = torch.Generator().manual_seed(31)
        log_F = torch.randn(6, 6, generator=gen, dtype=torch.float64)
        log_pf = torch.randn(6, 5, generator=gen, dtype=torch.float64)
        log_pb = torch.randn(6, 5, generator=gen, dtype=torch.float64)
        lengths = torch.tensor([4, 5, 4, 5, 3, 5], dtype=torch.long)

        loss_subtb0 = float(subtb_lambda_loss_vectorized(log_F, log_pf, log_pb, lengths, lam=0.0).item())
        db_per_traj = []
        for b in range(6):
            n_b = int(lengths[b].item())
            errs = []
            for t in range(n_b):
                res = log_F[b, t] + log_pf[b, t] - log_F[b, t + 1] - log_pb[b, t]
                errs.append(float((res * res).item()))
            db_per_traj.append(sum(errs) / len(errs))
        self.assertAlmostEqual(loss_subtb0, sum(db_per_traj) / 6.0, places=10)

    def test_21_subtb_matches_explicit_double_loop_reference(self) -> None:
        """Vectorized prefix-sum SubTB matches explicit O(n^2) nested-loop formula exactly."""
        gen = torch.Generator().manual_seed(37)
        log_F = torch.randn(5, 6, generator=gen, dtype=torch.float64)
        log_pf = torch.randn(5, 5, generator=gen, dtype=torch.float64)
        log_pb = torch.randn(5, 5, generator=gen, dtype=torch.float64)
        lengths = torch.tensor([4, 5, 3, 5, 4], dtype=torch.long)
        lam = 0.87

        vec_loss = float(subtb_lambda_loss_vectorized(log_F, log_pf, log_pb, lengths, lam=lam).item())
        ref_losses = []
        for b in range(5):
            n_b = int(lengths[b].item())
            num = 0.0
            den = 0.0
            for i in range(n_b):
                for j in range(i + 1, n_b + 1):
                    w = lam ** (j - i - 1)
                    step_sum = float(torch.sum(log_pf[b, i:j] - log_pb[b, i:j]).item())
                    delta = float(log_F[b, i].item()) + step_sum - float(log_F[b, j].item())
                    num += w * (delta ** 2)
                    den += w
            ref_losses.append(num / den)
        self.assertAlmostEqual(vec_loss, sum(ref_losses) / 5.0, places=10)

    def test_22_subtb_padding_invariance(self) -> None:
        """Extreme values in padded columns t >= n_b have strictly zero effect on loss & gradients."""
        log_F1 = torch.ones((2, 6), dtype=torch.float64, requires_grad=True)
        log_pf1 = torch.full((2, 5), -0.5, dtype=torch.float64, requires_grad=True)
        log_pb = torch.zeros((2, 5), dtype=torch.float64)
        lengths = torch.tensor([3, 4], dtype=torch.long)

        loss1 = subtb_lambda_loss_vectorized(log_F1, log_pf1, log_pb, lengths, lam=0.9)
        loss1.backward()

        log_F2_data = log_F1.detach().clone()
        log_pf2_data = log_pf1.detach().clone()
        log_F2_data[0, 4:] = 1e6
        log_F2_data[1, 5:] = -1e6
        log_pf2_data[0, 3:] = 9e5
        log_pf2_data[1, 4:] = -9e5
        log_F2 = log_F2_data.requires_grad_(True)
        log_pf2 = log_pf2_data.requires_grad_(True)

        loss2 = subtb_lambda_loss_vectorized(log_F2, log_pf2, log_pb, lengths, lam=0.9)
        loss2.backward()

        self.assertAlmostEqual(float(loss1.item()), float(loss2.item()), places=11)
        assert log_F1.grad is not None and log_F2.grad is not None
        self.assertLess(float(torch.max(torch.abs(log_F1.grad - log_F2.grad)).item()), 1e-11)

    def test_23_masked_logits_assign_zero_prob_to_invalid_actions(self) -> None:
        model = DAGPolicyFlowNet(self.env.state_feat_dim, NUM_ACTIONS, hidden_dim=64)
        feats = self.env.all_state_features[:32]
        masks = self.env.all_valid_masks[:32]
        masked_logits, _ = model.forward_masked_logits_and_flow(feats, masks)
        probs = F.softmax(masked_logits, dim=-1)
        invalid_probs = probs[~masks]
        self.assertLess(float(torch.max(invalid_probs).item()), 1e-12)

    def test_24_learned_dag_pb_exact_normalization(self) -> None:
        model = DAGPolicyFlowNet(self.env.state_feat_dim, NUM_ACTIONS, hidden_dim=64)
        # State with 3 parents (MOD_A, MOD_B, MOD_C) and state with 1 parent
        multi_term_s_idx = self.env.terminal_state_indices[self.env.mode_anchor_term_indices[4]]
        single_term_s_idx = self.env.terminal_state_indices[self.env.mode_anchor_term_indices[0]]

        p_multi = [p for p, _ in self.env.parents_map[multi_term_s_idx]]
        p_single = [p for p, _ in self.env.parents_map[single_term_s_idx]]
        self.assertEqual(len(p_multi), 3)
        self.assertEqual(len(p_single), 1)

        child_f = self.env.all_state_features[[multi_term_s_idx, single_term_s_idx]]
        par_f = torch.zeros((2, 3, self.env.state_feat_dim))
        par_m = torch.zeros((2, 3), dtype=torch.bool)
        for j, pid in enumerate(p_multi):
            par_f[0, j] = self.env.all_state_features[pid]
            par_m[0, j] = True
        par_f[1, 0] = self.env.all_state_features[p_single[0]]
        par_m[1, 0] = True

        log_pb = model.score_learned_pb(child_f, par_f, par_m)
        sum_multi = float(torch.exp(log_pb[0, :3]).sum().item())
        self.assertAlmostEqual(sum_multi, 1.0, places=6)
        self.assertAlmostEqual(float(log_pb[1, 0].item()), 0.0, places=6)

    def test_25_dag_pb_path_probabilities_sum_to_unity_on_every_terminal(self) -> None:
        """Theorem 4.2 invariant: sum_{tau -> x} P_B(tau | x) == 1.0 identically for all x in X!"""
        # Backward probability mass propagation from every terminal x -> s_0
        for term_idx in self.env.mode_anchor_term_indices:
            s_root_x = self.env.terminal_state_indices[term_idx]
            mass: Dict[int, float] = {s_root_x: 1.0}
            cur_level = {s_root_x}
            while cur_level != {0}:
                nxt_mass: Dict[int, float] = {}
                for u in cur_level:
                    if u == 0:
                        nxt_mass[0] = nxt_mass.get(0, 0.0) + mass[u]
                        continue
                    plist = self.env.parents_map[u]
                    share = mass[u] / float(len(plist))
                    for p_idx, _ in plist:
                        nxt_mass[p_idx] = nxt_mass.get(p_idx, 0.0) + share
                mass = nxt_mass
                cur_level = set(mass.keys())
            self.assertAlmostEqual(mass[0], 1.0, places=12)

    def test_26_replay_buffer_backward_trajectory_validity(self) -> None:
        buf = PrioritizedMAPElitesReplayBuffer(self.env, seed=99)
        for t_idx in self.env.mode_anchor_term_indices:
            rec = buf._reconstruct_backward_trajectory(t_idx)
            self.assertEqual(rec.state_indices[0], 0)
            self.assertEqual(rec.actions[-1], ACT_STOP)
            # Replay forward and verify exact canonical terminal match
            cur = 0
            for act in rec.actions[:-1]:
                cur = int(self.env.transition_table_gpu[cur, act].item())
                self.assertGreaterEqual(cur, 0)
            self.assertEqual(int(self.env.state_to_term_gpu[cur].item()), t_idx)

    def test_27_replay_buffer_deduplicates_multi_path_terminals(self) -> None:
        buf = PrioritizedMAPElitesReplayBuffer(self.env, seed=7)
        t_multi = self.env.mode_anchor_term_indices[4]
        recs = [buf._reconstruct_backward_trajectory(t_multi) for _ in range(16)]
        s_mat = np.zeros((16, 5), dtype=np.int64)
        a_mat = np.zeros((16, 5), dtype=np.int64)
        lens = np.full(16, 5, dtype=np.int64)
        terms = np.full(16, t_multi, dtype=np.int64)
        for i, r in enumerate(recs):
            s_mat[i, :5] = r.state_indices
            a_mat[i, :5] = r.actions
        buf.add_batch(s_mat, a_mat, lens, terms)
        self.assertEqual(len(buf), 1)

    def test_28_subtb_beats_ppo_in_mode_coverage_and_tv_distance(self) -> None:
        ppo = EntropyDecayedPPOTrainer(self.env, hidden_dim=64, lr=3e-3, seed=42)
        ppo.train(num_steps=260, batch_size=96)
        ppo_m = ppo.evaluate_empirical_distribution(num_samples=8192)

        subtb = SubTBGFlowNetTrainer(self.env, lam=0.9, hidden_dim=64, lr_net=3e-3, seed=42)
        subtb.train(num_steps=420, batch_size=96)
        subtb_m = subtb.evaluate_empirical_distribution(num_samples=8192)

        self.assertLessEqual(int(ppo_m["modes_discovered"]), 3)
        self.assertGreaterEqual(int(subtb_m["modes_discovered"]), 7)
        self.assertLess(float(subtb_m["tv_distance"]), float(ppo_m["tv_distance"]) * 0.45)

    def test_29_path_blind_maxent_exhibits_multipath_oversampling(self) -> None:
        maxent = PathBlindMaxEntTrainer(self.env, lam=0.9, hidden_dim=64, lr_net=3e-3, seed=42)
        maxent.train(num_steps=450, batch_size=96)
        maxent_m = maxent.evaluate_empirical_distribution(num_samples=8192)

        subtb = SubTBGFlowNetTrainer(self.env, lam=0.9, hidden_dim=64, lr_net=3e-3, seed=42)
        subtb.train(num_steps=450, batch_size=96)
        subtb_m = subtb.evaluate_empirical_distribution(num_samples=8192)

        ratio_maxent = float(maxent_m["multipath_vs_singlepath_equal_reward_ratio"])
        ratio_subtb = float(subtb_m["multipath_vs_singlepath_equal_reward_ratio"])
        self.assertGreater(ratio_maxent, 2.2)
        self.assertGreater(ratio_maxent, ratio_subtb * 1.8)

    def test_30_courteous_device_vram_budget_compliance(self) -> None:
        model = DAGPolicyFlowNet(self.env.state_feat_dim, NUM_ACTIONS, hidden_dim=128)
        param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        self.assertLess(param_bytes, 2 * 1024 * 1024)  # < 2 MB model parameters!
        dev, info = configure_courteous_device(prefer_cuda=False)
        self.assertEqual(dev.type, "cpu")
        self.assertIn("cuda_available", info)

    # =========================================================================
    # Group 4: Chen et al. (NeurIPS 2018) O(K^2 N) Cholesky k-DPP (31..38)
    # =========================================================================

    def test_31_fast_greedy_exact_match_naive_slogdet(self) -> None:
        """FastGreedy Cholesky matches O(K^4 N) brute-force slogdet to 1e-10 precision."""
        rng = np.random.default_rng(123)
        N, D, K = 84, 32, 14
        Phi = rng.normal(size=(N, D))
        Phi /= np.linalg.norm(Phi, axis=1, keepdims=True)
        q = rng.uniform(0.5, 2.5, size=(N,))
        jitter = 1e-5
        L = (q[:, None] * (Phi @ Phi.T)) * q[None, :] + np.diag((q ** 2) * jitter)

        kdpp = FastGreedyCholeskyKDPP(quality_exponent=1.0, diag_jitter=jitter)
        res_fast_imp = kdpp.select_numpy(q, Phi, k=K)
        res_fast_exp = kdpp.select_from_explicit_kernel(L, k=K)
        res_naive = naive_slogdet_greedy_kdpp(L, k=K)

        self.assertEqual(res_fast_imp.selected_indices, res_naive.selected_indices)
        self.assertEqual(res_fast_exp.selected_indices, res_naive.selected_indices)
        self.assertAlmostEqual(res_fast_imp.total_log_det, res_naive.total_log_det, places=9)
        for g1, g2 in zip(res_fast_imp.marginal_log_gains, res_naive.marginal_log_gains):
            self.assertAlmostEqual(g1, g2, places=9)

    def test_32_numpy_and_torch_backends_exact_agreement(self) -> None:
        rng = np.random.default_rng(456)
        Phi = rng.normal(size=(256, 48))
        q = rng.uniform(0.3, 1.8, size=(256,))
        kdpp = FastGreedyCholeskyKDPP(diag_jitter=1e-6)

        res_np = kdpp.select_numpy(q, Phi, k=16)
        res_pt = kdpp.select_torch(torch.from_numpy(q), torch.from_numpy(Phi), k=16, use_float64=True)
        self.assertEqual(res_np.selected_indices, res_pt.selected_indices)
        self.assertAlmostEqual(res_np.total_log_det, res_pt.total_log_det, places=9)

    def test_33_monotone_diminishing_returns_submodularity(self) -> None:
        """With uniform quality q_i == 1, marginal log-det gains strictly decrease."""
        rng = np.random.default_rng(789)
        Phi = rng.normal(size=(128, 32))
        q = np.ones(128, dtype=np.float64)
        kdpp = FastGreedyCholeskyKDPP(diag_jitter=1e-6)
        res = kdpp.select_numpy(q, Phi, k=20)
        for i in range(len(res.marginal_log_gains) - 1):
            self.assertGreaterEqual(res.marginal_log_gains[i] + 1e-10, res.marginal_log_gains[i + 1])

    def test_34_duplicate_collinear_clone_rejection(self) -> None:
        rng = np.random.default_rng(101)
        orth_axes, _ = np.linalg.qr(rng.normal(size=(32, 8)))  # 8 orthonormal vectors
        # 40 exact clones of axis 0 with huge quality 5.0 + 7 distinct axes with quality 1.0
        Phi = np.vstack([np.repeat(orth_axes[:, 0:1].T, 40, axis=0), orth_axes[:, 1:].T])
        q = np.concatenate([np.full(40, 5.0), np.ones(7)])

        kdpp = FastGreedyCholeskyKDPP(diag_jitter=0.0, min_det_gain=1e-9)
        res = kdpp.select_numpy(q, Phi, k=8)
        self.assertEqual(len(res.selected_indices), 8)
        clones_picked = [idx for idx in res.selected_indices if idx < 40]
        self.assertEqual(len(clones_picked), 1)

    def test_35_rank_exhaustion_early_termination(self) -> None:
        rng = np.random.default_rng(202)
        low_rank_basis = rng.normal(size=(5, 32))
        coeffs = rng.normal(size=(30, 5))
        Phi = coeffs @ low_rank_basis  # 30 vectors spanning rank 5
        q = np.ones(30)
        kdpp = FastGreedyCholeskyKDPP(diag_jitter=0.0, min_det_gain=1e-9)
        res = kdpp.select_numpy(q, Phi, k=15)
        self.assertEqual(len(res.selected_indices), 5)
        self.assertTrue(math.isfinite(res.total_log_det))

    def test_36_n4096_k32_latency_under_25ms(self) -> None:
        rng = np.random.default_rng(303)
        Phi = rng.normal(size=(4096, 128))
        q = rng.uniform(0.5, 1.5, size=(4096,))
        kdpp = FastGreedyCholeskyKDPP(diag_jitter=1e-6)
        _ = kdpp.select_numpy(q[:64], Phi[:64], k=4)  # warmup
        res = kdpp.select_numpy(q, Phi, k=32)
        self.assertEqual(len(res.selected_indices), 32)
        self.assertLess(res.wall_clock_ms, 25.0)

    def test_37_kdpp_condition_number_and_effective_rank_superiority(self) -> None:
        rng = np.random.default_rng(404)
        axes, _ = np.linalg.qr(rng.normal(size=(64, 16)))
        Phi = np.zeros((256, 64))
        q = np.zeros(256)
        for i in range(256):
            c = 0 if i < 64 else (1 + (i % 15))
            v = axes[:, c] + rng.normal(0.0, 0.02, size=(64,))
            Phi[i] = v / np.linalg.norm(v)
            q[i] = 1.0 if c == 0 else 0.85

        kdpp = FastGreedyCholeskyKDPP(diag_jitter=1e-6)
        dpp_idx = kdpp.select_numpy(q, Phi, k=16).selected_indices
        tk_idx, _ = top_k_quality_selector(q, k=16)

        m_dpp = compute_subset_diversity_metrics(Phi, dpp_idx)
        m_tk = compute_subset_diversity_metrics(Phi, tk_idx)
        self.assertLess(m_dpp["condition_number"], m_tk["condition_number"] * 0.05)
        self.assertGreater(m_dpp["effective_rank"], m_tk["effective_rank"] * 5.0)

    def test_38_empty_or_zero_k_edge_case(self) -> None:
        Phi = np.eye(8)
        q = np.ones(8)
        kdpp = FastGreedyCholeskyKDPP()
        res = kdpp.select_numpy(q, Phi, k=0)
        self.assertEqual(res.selected_indices, [])
        self.assertEqual(res.total_log_det, 0.0)

    # =========================================================================
    # Group 5: Dual-Use Adapters (Ascend NPU-Bench & Quant Project V8) (39..46)
    # =========================================================================

    def test_39_cann_bench_20_shapes_taxonomy_and_roofline_bounds(self) -> None:
        shapes = build_cann_bench_20_shapes()
        self.assertEqual(len(shapes), 20)
        pairs = {(s.scale_bin, s.regime_bin) for s in shapes}
        self.assertEqual(len(pairs), 20)
        for s in shapes:
            self.assertGreater(s.t_hw_us, 0.0)
            self.assertGreater(s.t_base_us, s.t_hw_us)

    def test_40_ascend_kernel_gate_ragged_tail_datacopypad_enforcement(self) -> None:
        selector = AscendMultiShapePortfolioSelector()
        cands = selector.synthesize_candidate_pool(num_candidates=64, seed=17)
        u_mat, _ = selector.evaluate_candidate_utility_matrix(cands)
        ragged_cols = [i for i, sh in enumerate(selector.shapes) if sh.has_ragged_tail]
        self.assertEqual(len(ragged_cols), 5)
        for g_idx, c in enumerate(cands):
            self.assertTrue(c.passes_ascend_kernel_gate(ASCEND_950DT_UB_LIMIT_BYTES))
            if not c.uses_datacopypad:
                for col in ragged_cols:
                    self.assertEqual(u_mat[g_idx, col], 0.0)

    def test_41_submodular_portfolio_monotonicity_and_zero_regression(self) -> None:
        selector = AscendMultiShapePortfolioSelector()
        cands = selector.synthesize_candidate_pool(num_candidates=256, seed=42)
        u_mat, _ = selector.evaluate_candidate_utility_matrix(cands)
        res = selector.select_portfolio(u_mat, k=4, kdpp_prefilter_size=32)

        trace = res["step_envelope_trace"]
        self.assertEqual(len(trace), 4)
        for i in range(3):
            self.assertGreaterEqual(trace[i + 1], trace[i] - 1e-12)
        self.assertGreater(res["portfolio_envelope_score"], res["single_monolithic_score"])
        self.assertEqual(res["portfolio_shape_regressions"], 0)

    def test_42_cpp17_dispatcher_codegen_and_native_gpp_execution(self) -> None:
        selector = AscendMultiShapePortfolioSelector()
        cands = selector.synthesize_candidate_pool(num_candidates=128, seed=42)
        u_mat, _ = selector.evaluate_candidate_utility_matrix(cands)
        res = selector.select_portfolio(u_mat, k=4, kdpp_prefilter_size=32)
        chosen = [cands[i] for i in res["portfolio_indices"]]
        cpp_src = selector.emit_cpp17_dispatcher_source(chosen, res["shape_to_portfolio_slot"])
        self.assertIn("kShapeSlotLUT[20]", cpp_src)

        tmp_base = Path(__file__).resolve().parent.parent / "artifacts" / "test_cpp_tmp"
        verify = selector.compile_and_verify_cpp17_dispatcher(
            cpp_src, build_dir=tmp_base, expected_slots=res["shape_to_portfolio_slot"]
        )
        if verify.get("compiled", False):
            self.assertEqual(verify["exact_matches"], 20)
            self.assertGreater(float(verify["ctypes_dispatch_ns_per_call"]), 0.0)

    def test_43_betting_e_process_supermartingale_null_calibration(self) -> None:
        """Ville's inequality check: under zero-mean H_0, E[E_T] <= 1.05 and P(E_T >= 20) <= 0.05."""
        rng = np.random.default_rng(808)
        gate = PredictableBettingEProcessGate(clip_bound=0.25)
        e_vals = []
        for _ in range(400):
            null_series = rng.normal(0.0, 0.08, size=(60,))
            e_vals.append(gate.compute_terminal_e_value(null_series))
        arr = np.asarray(e_vals)
        self.assertLessEqual(float(np.mean(arr)), 1.05)
        false_pos_rate = float(np.mean(arr >= 20.0))
        self.assertLessEqual(false_pos_rate, 0.05)

    def test_44_ebh_arbitrary_dependence_fdr_control(self) -> None:
        # 16 null hypotheses with e-values in [0.1, 1.8] and 4 genuine discoveries with e >= 120
        e_values = np.array([0.4] * 16 + [150.0, 220.0, 180.0, 310.0], dtype=np.float64)
        rejected = PredictableBettingEProcessGate.e_bh_filter(e_values, alpha_fdr=0.05)
        self.assertEqual(sorted(rejected), [16, 17, 18, 19])

    def test_45_quant_v8_gap_ticket_and_78_to_100_plus_expansion(self) -> None:
        gen = QuantV8SynergisticAlphaGenerator(initial_bank_size=78, seed=42, device=self.cpu_device)
        res = gen.run_synergistic_expansion(
            target_pool_size=102,
            max_rounds=5,
            gfn_train_steps_init=180,
            gfn_train_steps_update=80,
            batch_candidates_per_round=384,
            kdpp_finalists_per_round=12,
            alpha_fdr=0.05,
        )
        self.assertEqual(res["initial_pool_size"], 78)
        self.assertGreaterEqual(int(res["final_pool_size"]), 100)
        self.assertGreater(float(res["final_oos_sharpe"]), float(res["initial_oos_sharpe"]))
        self.assertLess(float(res["max_qr_orthogonality_defect"]), 1e-5)
        self.assertEqual(float(res["pcq_invalid_rate"]), 0.0)
        self.assertGreaterEqual(len(gen.gap_tickets), 1)

    def test_46_contracted_skill_sha256_certificate_integrity(self) -> None:
        gen = QuantV8SynergisticAlphaGenerator(initial_bank_size=78, seed=42, device=self.cpu_device)
        _ = gen.run_synergistic_expansion(
            target_pool_size=88,
            max_rounds=2,
            gfn_train_steps_init=120,
            gfn_train_steps_update=60,
            batch_candidates_per_round=256,
            kdpp_finalists_per_round=10,
        )
        self.assertGreater(len(gen.admitted_skills), 0)
        for sk in gen.admitted_skills:
            self.assertLessEqual(sk.pcq_lag, 0)
            self.assertEqual(len(sk.certificate_sha256), 64)
            self.assertGreater(sk.oos_e_value, 1.0)
            self.assertGreater(len(sk.canonical_formula), 3)


if __name__ == "__main__":
    unittest.main()

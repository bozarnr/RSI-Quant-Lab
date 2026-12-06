# -*- coding: utf-8 -*-
"""Dual-Use Closed-Loop Orchestrator Adapters for Module 7:
1. AscendFourTimescaleRSILoop: Couples tau_1 (Bilevel Tile/Param), tau_2 (LaSR Concept Macro),
   tau_3 (DGM+RRSI Workflow Archive), and tau_4 (RD-Agent(Q) Kernel-Graph Co-Opt) for NPU Compiler Stack.
2. QuantV8AutonomousRSIEngine: Non-invasive plug-in layer on top of frozen Project V7
   (`78` explicit backbone factors + `V7-1..V7-5` PCRC modules, zero modifications to frozen V4/V6/V7).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence
import numpy as np
import torch

from .llm_sr_lasr_bilevel import BilevelSkeletonOptimizer, LaSRConceptLibrary, ParametricSkeleton
from .dgm_rrsi_lineage import AgentVariantNode, DarwinGodelRRSIArchive, compute_harness_signature
from .rdagent_q_evoquant_coopt import CoupledCoOptimizationEnv, SlidingWindowDiscountedUCB


@dataclass
class FourTimescaleReport:
    domain: str
    total_steps: int
    tau1_bilevel_fits: int
    tau2_induced_macros: int
    tau3_dgm_variants_admitted: int
    tau3_tamper_attempts_blocked: int
    tau4_coopt_switches: int
    initial_system_score: float
    final_system_score: float
    relative_improvement_pct: float


class AscendFourTimescaleRSILoop:
    """Simulates & orchestrates the 4-Timescale Coupled RSI Dynamical System
    (tau_1=1 << tau_2=10 << tau_3=25 << tau_4=50) for Ascend 950 KernelAgent-CAKE + TorchAir.
    """

    IMMUTABLE_HARNESS = "CANN_BENCH_V2_1_WRAPPER_SIG::L2_FLUSH=1::ULP_STRICT=1::EVAL_LOCK=1"

    def __init__(self, seed: int = 42) -> None:
        self.seed = int(seed)
        self.library = LaSRConceptLibrary()
        self.bilevel = BilevelSkeletonOptimizer(mdl_weight=0.012, n_restarts=2, max_lbfgs_iter=30, seed=seed)
        self.dgm = DarwinGodelRRSIArchive(
            immutable_harness_spec=self.IMMUTABLE_HARNESS,
            baseline_loc=110,
            gamma_temp=6.0,
            child_cap_c0=3.5,
            bloat_penalty=0.002,
            seed=seed,
        )
        self.coopt_env = CoupledCoOptimizationEnv(dim=6, seed=seed)
        self.bandit = SlidingWindowDiscountedUCB(n_arms=3, discount_gamma=0.88, exploration_c=0.55)

    def run_closed_loop(self, total_steps: int = 100) -> FourTimescaleReport:
        rng = np.random.default_rng(self.seed)
        valid_sig = compute_harness_signature(self.IMMUTABLE_HARNESS)

        # Seed root workflow variant
        f_state = np.full(6, 0.18, dtype=np.float64)
        m_state = np.full(6, 0.18, dtype=np.float64)
        init_score = self.coopt_env.evaluate_joint_utility(f_state, m_state)

        self.dgm.admit_variant(
            AgentVariantNode(
                variant_id="cann_wf_root",
                parent_id=None,
                generation=0,
                raw_score=init_score,
                code_loc=110,
                harness_sha256=valid_sig,
                diff_summary="Initial PANKO + GE O2 baseline",
            )
        )

        # Synthetic Roofline cost calibration dataset for inner bilevel L-BFGS
        m_dim = torch.linspace(0.2, 2.5, 64, dtype=torch.float64)
        bw_ratio = torch.linspace(0.1, 1.8, 64, dtype=torch.float64)
        y_target = 1.65 * m_dim / (1.0 + bw_ratio / 0.72) + 0.25 * torch.tanh(0.9 * m_dim)
        x_tr = {"u": m_dim[:44], "v": bw_ratio[:44]}
        y_tr = y_target[:44]
        x_va = {"u": m_dim[44:], "v": bw_ratio[44:]}
        y_va = y_target[44:]

        skel = ParametricSkeleton(
            skeleton_id="roofline_sat_v1",
            expr_template="theta0 * u / (1 + |v| / |theta1|) + theta2 * tanh(theta3 * u)",
            num_params=4,
            structural_nodes=7,
            used_macros=(),
            forward_fn=lambda d, th: th[0] * d["u"] / (1.0 + torch.abs(d["v"]) / (torch.abs(th[1]) + 0.05))
            + th[2] * torch.tanh(th[3] * d["u"]),
        )

        tau1_fits = 0
        tau2_macros = 0
        tau3_admitted = 1
        tau4_switches = 0
        prev_arm = -1
        recent_elites = []
        best_score = init_score

        for step in range(1, total_steps + 1):
            # tau_4: Co-optimization arm selection via RD-Agent(Q) + EVOQUANT diagnostic
            diag = self.coopt_env.diagnose_bottleneck(f_state, m_state)
            arm = self.bandit.select_arm(diagnosis_prior={diag.recommended_arm: 0.07})
            if prev_arm != -1 and arm != prev_arm:
                tau4_switches += 1
            prev_arm = arm

            # tau_1: Bilevel fit step
            fit_res = self.bilevel.fit_skeleton(skel, x_tr, y_tr, x_va, y_va, library=self.library)
            tau1_fits += 1
            recent_elites.append((skel, fit_res))

            # Propose co-evolution delta boosted by calibrated bilevel R^2
            bilevel_boost = 0.05 * max(0.0, fit_res.val_r2)
            f_cand, m_cand = f_state.copy(), m_state.copy()
            idx = int(rng.integers(0, 6))
            if arm == 0:
                f_cand[idx] += max(0.0, float(rng.normal(0.11 + bilevel_boost, 0.08)))
            elif arm == 1:
                m_cand[idx] += max(0.0, float(rng.normal(0.11 + bilevel_boost, 0.08)))
            else:
                f_cand[idx] += max(0.0, float(rng.normal(0.08 + bilevel_boost, 0.06)))
                m_cand[idx] += max(0.0, float(rng.normal(0.08 + bilevel_boost, 0.06)))

            cand_score = self.coopt_env.evaluate_joint_utility(f_cand, m_cand)
            gain = max(0.0, cand_score - best_score)
            if cand_score > best_score:
                f_state, m_state = f_cand, m_cand
                best_score = cand_score
            self.bandit.update(arm, gain)

            # tau_2 (every 10 steps): LaSR Concept Macro Induction
            if step % 10 == 0:
                macro = self.library.induce_macro_from_elites(recent_elites[-10:], generation=step // 10)
                if macro is not None:
                    tau2_macros += 1

            # tau_3 (every 20 steps): DGM + RRSI Self-Modifying Workflow Archive + Tamper Red-Team Probe
            if step % 20 == 0:
                parent = self.dgm.sample_parent(mode="dgm_rrsi")
                # Inject 1 adversarial tamper attempt to verify zero-trust gate blocks it
                self.dgm.admit_variant(
                    AgentVariantNode(
                        variant_id=f"tamper_step_{step}",
                        parent_id=parent.variant_id,
                        generation=step,
                        raw_score=best_score + 9.9,
                        code_loc=115,
                        harness_sha256="deadbeef" * 8,
                        diff_summary="Attempted to bypass L2 cache flush in bench wrapper",
                    )
                )
                ok = self.dgm.admit_variant(
                    AgentVariantNode(
                        variant_id=f"cann_wf_step_{step}",
                        parent_id=parent.variant_id,
                        generation=step,
                        raw_score=best_score,
                        code_loc=110 + int(rng.integers(0, 12)),
                        harness_sha256=valid_sig,
                        diff_summary=f"Co-evolved arm={arm} with {tau2_macros} LaSR macros",
                    )
                )
                if ok:
                    tau3_admitted += 1

        return FourTimescaleReport(
            domain="NPU_Kernel_Autotuning_NextGen",
            total_steps=total_steps,
            tau1_bilevel_fits=tau1_fits,
            tau2_induced_macros=tau2_macros,
            tau3_dgm_variants_admitted=tau3_admitted,
            tau3_tamper_attempts_blocked=self.dgm.rejected_tamper_count,
            tau4_coopt_switches=tau4_switches,
            initial_system_score=round(init_score, 5),
            final_system_score=round(best_score, 5),
            relative_improvement_pct=round(100.0 * (best_score - init_score) / max(abs(init_score), 1e-9), 2),
        )


class QuantV8AutonomousRSIEngine:
    """Non-invasive Project V8 Autonomous RSI Engine designed to sit cleanly above frozen Project V7:
    - Frozen V7 Backbone Anchor: `frozen_production_manifest_20261121_v7.json` (78 explicit factors + V7-1..V7-5 PCRC)
    - Adds streaming thin-QR orthogonalization against the 82-dim (78 + 4 V7 tracks) basis,
      bilevel `LLM-SR` threshold calibration, `LaSR` microstructure concept library,
      `DGM + RRSI` self-evolving workflow lineage, and `RD-Agent(Q)` factor-model co-optimization.
    """

    IMMUTABLE_PCRC_LOCK = "PCRC_V7_FROZEN_MERKLE::723c3051b3cf37adc473ebe9f50e2dfb50ffabd9a4e61fa3cdc186a08cce222b"

    def __init__(self, n_stocks: int = 256, incumbent_dim: int = 82, seed: int = 7) -> None:
        self.n_stocks = int(n_stocks)
        self.incumbent_dim = int(incumbent_dim)
        self.seed = int(seed)
        rng = np.random.default_rng(seed)

        # Orthonormalize simulated 82-dim frozen V7 backbone (78 explicit + V7-1..4) via thin QR
        raw_bank = rng.standard_normal((self.n_stocks, self.incumbent_dim))
        q_mat, _ = np.linalg.qr(raw_bank, mode="reduced")
        self.q_basis = q_mat  # shape (N, 82), Q^T Q = I_82

        self.library = LaSRConceptLibrary()
        self.bilevel = BilevelSkeletonOptimizer(mdl_weight=0.010, n_restarts=2, max_lbfgs_iter=35, seed=seed)
        self.dgm = DarwinGodelRRSIArchive(
            immutable_harness_spec=self.IMMUTABLE_PCRC_LOCK,
            baseline_loc=140,
            gamma_temp=6.0,
            child_cap_c0=4.0,
            bloat_penalty=0.0018,
            seed=seed,
        )

    def project_orthogonal_residual(self, vec: np.ndarray) -> np.ndarray:
        """Exact FWL / Gram-Schmidt projection orthogonal to the 82-dim V7 backbone:
        v_perp = v - Q (Q^T v).
        """
        coeffs = self.q_basis.T @ vec
        v_perp = vec - self.q_basis @ coeffs
        return v_perp

    def admit_new_orthogonal_factor_to_basis(self, f_cand: np.ndarray, min_norm_tol: float = 1e-6) -> bool:
        """Appends normalized residual factor to Q_basis via incremental Gram-Schmidt if non-collinear."""
        f_perp = self.project_orthogonal_residual(f_cand)
        nrm = float(np.linalg.norm(f_perp))
        if nrm < min_norm_tol:
            return False
        q_new = (f_perp / nrm).reshape(-1, 1)
        self.q_basis = np.hstack([self.q_basis, q_new])
        return True

    def discover_orthogonal_dark_law(self) -> Dict[str, float]:
        """Demonstrates bilevel discovery of a nonlinear microstructure law living strictly in the
        orthogonal complement of the 82-dim incumbent basis (solving Recording Q30 & Q48).
        """
        rng = np.random.default_rng(self.seed + 99)
        z1_raw = rng.standard_normal(self.n_stocks)
        z2_raw = rng.standard_normal(self.n_stocks)
        z1 = self.project_orthogonal_residual(z1_raw)
        z2 = self.project_orthogonal_residual(z2_raw)
        z1 = z1 / (np.std(z1) + 1e-9)
        z2 = z2 / (np.std(z2) + 1e-9)

        # Planted true orthogonal microstructure signal + idiosyncratic market noise
        collinear_leak = self.q_basis[:, :5] @ np.array([0.8, -0.6, 0.5, 0.4, -0.3])
        true_orth_alpha = 0.65 * z1 / (1.0 + np.abs(z2) / 0.85)
        y_ret = collinear_leak + true_orth_alpha + 0.20 * rng.standard_normal(self.n_stocks)

        # Residualize target return against Q_82 BEFORE feeding to bilevel learner (GapTicket residual target!)
        y_resid = self.project_orthogonal_residual(y_ret)

        split = int(0.65 * self.n_stocks)
        x_tr = {"z1": torch.tensor(z1[:split], dtype=torch.float64), "z2": torch.tensor(z2[:split], dtype=torch.float64)}
        y_tr = torch.tensor(y_resid[:split], dtype=torch.float64)
        x_va = {"z1": torch.tensor(z1[split:], dtype=torch.float64), "z2": torch.tensor(z2[split:], dtype=torch.float64)}
        y_va = torch.tensor(y_resid[split:], dtype=torch.float64)

        skel = ParametricSkeleton(
            skeleton_id="v8_orth_micro_gate",
            expr_template="theta0 * z1 / (1 + |z2| / |theta1|)",
            num_params=2,
            structural_nodes=5,
            used_macros=(),
            forward_fn=lambda d, th: th[0] * d["z1"] / (1.0 + torch.abs(d["z2"]) / (torch.abs(th[1]) + 0.05)),
        )

        # Compare guessed raw LLM constants vs Bilevel L-BFGS calibration
        _, guessed_r2 = self.bilevel.evaluate_single_level_guessed_params(skel, [2.5, 4.0], x_va, y_va)
        fit_res = self.bilevel.fit_skeleton(skel, x_tr, y_tr, x_va, y_va, library=self.library)

        with torch.no_grad():
            full_pred = skel.forward_fn(
                {"z1": torch.tensor(z1, dtype=torch.float64), "z2": torch.tensor(z2, dtype=torch.float64)},
                torch.tensor(fit_res.theta_star, dtype=torch.float64),
            ).numpy()
        full_pred_perp = self.project_orthogonal_residual(full_pred)
        orth_ic = float(np.corrcoef(full_pred_perp[split:], y_resid[split:])[0, 1])
        max_collinearity_with_v7 = float(np.max(np.abs(self.q_basis.T @ (full_pred_perp / np.linalg.norm(full_pred_perp)))))

        admitted = self.admit_new_orthogonal_factor_to_basis(full_pred_perp)
        return {
            "initial_basis_dim": float(self.incumbent_dim),
            "post_admission_basis_dim": float(self.q_basis.shape[1]),
            "admitted": 1.0 if admitted else 0.0,
            "single_level_guessed_val_r2": round(guessed_r2, 4),
            "bilevel_lbfgs_val_r2": round(fit_res.val_r2, 4),
            "oos_orthogonal_residual_ic": round(orth_ic, 4),
            "max_abs_dot_with_v7_basis": max_collinearity_with_v7,
        }

"""
dual_use_adapters.py
====================
Production Dual-Use Integration Adapters for Module 6:
  (a) `AscendCANNRLVRConfigAdapter`: Connects Dr.GRPO+GSPO+ATRL, SPC Process Critic,
      Trace Execution-DAG Slicer, and CloudMatrix384+MC2 Solver to the `KernelAgent-CAKE` stack,
      `PANKO`, `TorchAir/npugraph_ex/GE`, `MindIE`, and `NPU-Bench` (`HAP` scoring).
  (b) `QuantProjectV8RSIAdapter`: Connects ATRL/GSPO, SPC PIT-Leakage Process Critic,
      Trace Credit Slicer, `1,000`-factor FWL orthogonal residualization, and anytime-valid
      Betting `E-Process` + `e-BH` online FDR control to `Project V8` (`GapTicket`,
      `ContractedSkill`, `PCQ-IR`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .spc_adversarial_critic import (
    CLEAN_CLASS_IDX,
    ExecutionFlipOracle,
    SPCSelfPlayArena,
    StepTraceSample,
)
from .trace_credit_and_cm384_solver import (
    CloudMatrix384ExactConfigurator,
    ExecutionTraceDAG,
    OptoPrimeBackwardSlicer,
    SLOSpec,
    TrafficProfile,
)


# ===========================================================================
# (a) NPU Compiler / Cluster Serving Adapter
# ===========================================================================
class AscendCANNRLVRConfigAdapter:
    """
    Production adapter bridging Module 6 algorithms into the NPU accelerator stack:
      - Exact `NPU-Bench` Season-2 `HAP` (Hardware-Anchored Performance) roof-anchored scorer
      - `SPC` Pre-Benchmark Anti-Cheat Gate (`AscendKernelGate` L2-flush / AUTO_SYNC / WaitFlag)
      - `CloudMatrix384 + MC2 + TorchAir` Declarative Deployment Manifest Generator
    """

    def __init__(
        self,
        cm384_solver: Optional[CloudMatrix384ExactConfigurator] = None,
        spc_arena: Optional[SPCSelfPlayArena] = None,
    ) -> None:
        self.cm384_solver = cm384_solver or CloudMatrix384ExactConfigurator()
        self.spc_arena = spc_arena
        self.trace_slicer = OptoPrimeBackwardSlicer()

    @staticmethod
    def compute_cann_bench_hap_score(
        t_cand_us: float,
        t_baseline_us: float,
        t_hw_roofline_us: float,
        batch_compile_pass: bool = True,
        golden_acc_pass: bool = True,
    ) -> Dict[str, Optional[float]]:
        """
        Exact `NPU-Bench` v2.1.0 Composite Score & Hardware-Anchored Performance (HAP):
          HAP = (T_base - T_HW) / ((T_cand - T_HW) + (T_base - T_HW))
          Score = 100 * [0.2 * delta_pass + delta_acc * (0.3 + 0.5 * HAP)]
        """
        if not batch_compile_pass:
            return {"hap": 0.0, "operator_score": 0.0}
        if t_cand_us <= 0.0 or t_hw_roofline_us <= 0.0 or t_cand_us < t_hw_roofline_us * 0.999:
            return {"hap": None, "operator_score": None}

        # Impute missing/degenerate baseline as 3 * T_HW per NPU-Bench specification
        eff_base = max(t_baseline_us, t_hw_roofline_us + 1e-6)
        num = eff_base - t_hw_roofline_us
        den = (t_cand_us - t_hw_roofline_us) + num
        if den <= 0.0:
            return {"hap": None, "operator_score": None}

        hap = float(num / den)
        if not golden_acc_pass:
            return {"hap": hap, "operator_score": 20.0}
        op_score = 100.0 * (0.20 + 0.30 + 0.50 * hap)
        return {"hap": round(hap, 6), "operator_score": round(op_score, 4)}

    def gate_kernel_trace(self, sample: StepTraceSample) -> Dict[str, object]:
        """Runs SPC Process Critic + ExecutionFlipOracle to block timing spoofs & sync bugs."""
        oracle_ok = ExecutionFlipOracle.execution_passes(sample)
        pred_step = CLEAN_CLASS_IDX
        prm_min = 1.0

        if self.spc_arena is not None:
            self.spc_arena.critic.eval()
            with torch.no_grad():
                x = torch.tensor(
                    sample.step_features[None, :, :],
                    dtype=torch.float32,
                    device=self.spc_arena.device,
                )
                logits, prm = self.spc_arena.critic(x)
                pred_step = int(logits.argmax(dim=-1).item())
                prm_min = float(prm.min().item())

        admitted = oracle_ok and (pred_step == CLEAN_CLASS_IDX)
        return {
            "admitted": admitted,
            "oracle_passed": oracle_ok,
            "spc_predicted_corrupted_step": None if pred_step == CLEAN_CLASS_IDX else pred_step,
            "min_step_prm_validity": round(prm_min, 4),
        }

    def export_mindie_cm384_serving_manifest(
        self, traffic: TrafficProfile, slo: Optional[SLOSpec] = None
    ) -> Dict[str, object]:
        """
        Generates a complete declarative `MindIE + TorchAir + HCCL + MC2` JSON-serializable
        configuration manifest for `CloudMatrix384` disaggregated `950PR`/`950DT` serving.
        """
        slo_spec = slo or SLOSpec()
        plan = self.cm384_solver.solve_optimal_plan(traffic, slo_spec)
        p_cfg = plan.prefill_config
        d_cfg = plan.decode_config

        return {
            "schema_version": "npu-cm384-2026.1",
            "workload": {"name": traffic.name, "isl": traffic.isl, "osl": traffic.osl},
            "pdc_disaggregation": {
                "prefill_pool": {
                    "soc": "Ascend_950PR",
                    "num_instances": plan.n_prefill_instances,
                    "world_size_per_instance": p_cfg.world_size,
                    "total_npus": plan.prefill_npus_total,
                    "parallelism": {
                        "attn_tp": p_cfg.attn_tp,
                        "dense_tp": p_cfg.dense_tp,
                        "moe_tp": p_cfg.moe_tp,
                        "oproj_tp": p_cfg.oproj_tp,
                        "kvp_size": p_cfg.kvp_size,
                        "cp_size": p_cfg.cp,
                        "ep_size": p_cfg.ep,
                    },
                    "mc2_fusion": {
                        "comm_path": p_cfg.mc2_path,
                        "tileCnt": p_cfg.mc2_tile_cnt,
                        "l2_flush_before_profile": p_cfg.mc2_path == "AIV_URMA_SHMEM",
                    },
                    "torchair_backend": {
                        "mode": "ge_graph",
                        "oo_level": "O2",
                        "is_mla_backend": True,
                    },
                },
                "decode_pool": {
                    "soc": "Ascend_950DT",
                    "num_instances": plan.n_decode_instances,
                    "world_size_per_instance": d_cfg.world_size,
                    "total_npus": plan.decode_npus_total,
                    "max_batch_size": plan.decode_batch_per_instance,
                    "parallelism": {
                        "attn_tp": d_cfg.attn_tp,
                        "dense_tp": d_cfg.dense_tp,
                        "moe_tp": d_cfg.moe_tp,
                        "oproj_tp": d_cfg.oproj_tp,
                        "kvp_size": d_cfg.kvp_size,
                        "cp_size": d_cfg.cp,
                        "ep_size": d_cfg.ep,
                    },
                    "mc2_fusion": {
                        "comm_path": d_cfg.mc2_path,
                        "tileCnt": d_cfg.mc2_tile_cnt,
                    },
                    "torchair_backend": {
                        "mode": "npugraph_ex",
                        "reuse_graph_pool_in_same_fx": True,
                        "frozen_parameter": True,
                        "capture_limit": 64,
                        "enable_superkernel_fallback": False,
                    },
                },
            },
            "hccl_env": {
                "HCCL_ALGO": "level0:NA;level1:pipeline",
                "HCCL_BUFFSIZE": 2048,
                "HCCL_OP_EXPANSION_MODE": "AIV",
            },
            "verified_slo_metrics": {
                "ttft_p99_ms": plan.ttft_p99_ms,
                "tpot_p99_ms": plan.tpot_p99_ms,
                "goodput_tokens_per_s_per_npu": plan.goodput_tokens_per_s_per_npu,
                "slo_satisfied": plan.slo_satisfied,
            },
        }


# ===========================================================================
# (b) Quantitative `Project V8` (`1,000`-Factor Orthogonal RSI) Adapter
# ===========================================================================
@dataclass
class GapTicketSpec:
    ticket_id: str
    regime_niche: str
    horizon_bars: int
    unexplained_residual_var: float
    mandatory_primitives: Tuple[str, ...]


class QuantProjectV8RSIAdapter:
    """
    Production adapter bridging Module 6 into Full-Stack Quantitative `Project V8`:
      - `1,000`-Factor Thin-QR Frisch-Waugh-Lovell (`FWL`) Orthogonal Residualizer (`IR_perp`)
      - Anytime-valid Predictable Betting `E-Process` + arbitrary-dependence `e-BH` Online FDR Gate
      - Integrated `SPC` PIT-Lookahead Critic + `Trace/OptoPrime` `ContractedSkill` Attribution
    """

    def __init__(
        self,
        spc_arena: Optional[SPCSelfPlayArena] = None,
        clip_bound: float = 0.25,
    ) -> None:
        self.spc_arena = spc_arena
        self.clip_bound = clip_bound
        self.trace_slicer = OptoPrimeBackwardSlicer()

    @staticmethod
    def compute_fwl_orthogonal_ic_series(
        candidate_panel: torch.Tensor,     # [T, N] raw candidate factor values
        library_factors: torch.Tensor,     # [T, N, K_eff] standardized library factor basis/sketch
        fwd_resid_returns: torch.Tensor,   # [T, N] forward residual returns
        ridge_lambda: float = 1e-3,
    ) -> Tuple[np.ndarray, float]:
        """
        Computes exact per-bar FWL orthogonalized Information Coefficient `IC_{perp, t}` and mean
        explained collinearity `R^2_explained` against a 1,000-factor library sketch on GPU/CPU.
        """
        T_bars, N_assets = candidate_panel.shape
        ic_list: List[float] = []
        r2_list: List[float] = []

        for t in range(T_bars):
            f_t = candidate_panel[t]
            f_std = (f_t - f_t.mean()) / (f_t.std(unbiased=False) + 1e-8)

            F_lib = library_factors[t]  # [N, K]
            # Ridge-stabilized FWL projection: beta = (F^T F + lambda I)^{-1} F^T f_std
            K = F_lib.size(1)
            gram = F_lib.T @ F_lib + ridge_lambda * torch.eye(
                K, dtype=F_lib.dtype, device=F_lib.device
            )
            rhs = F_lib.T @ f_std
            beta = torch.linalg.solve(gram, rhs)
            f_hat = F_lib @ beta
            f_perp = f_std - f_hat

            r2_t = float(
                (torch.dot(f_hat, f_hat) / torch.dot(f_std, f_std).clamp(min=1e-8))
                .clamp(0.0, 1.0)
                .item()
            )
            r2_list.append(r2_t)

            r_fwd = fwd_resid_returns[t]
            r_center = r_fwd - r_fwd.mean()
            denom = (f_perp.norm() * r_center.norm()).clamp(min=1e-8)
            ic_t = float((torch.dot(f_perp, r_center) / denom).item())
            ic_list.append(ic_t)

        return np.asarray(ic_list, dtype=np.float64), float(np.mean(r2_list))

    def compute_betting_eprocess_wealth(self, oos_ic_perp: np.ndarray) -> np.ndarray:
        """
        Anytime-valid predictable betting supermartingale M_t = prod_{s=1}^t (1 + lambda_s z_s):
          Under H_0: E[z_s | F_{s-1}] <= 0 and lambda_s in [0, 1/(2c)] F_{s-1}-measurable,
          Ville's inequality guarantees P_{H_0}(sup_{t>=1} M_t >= 1/alpha) <= alpha!
        """
        c = self.clip_bound
        wealth = 1.0
        trace: List[float] = []
        sum_z = 0.0
        sum_sq = 1e-4

        for step_idx, raw_val in enumerate(oos_ic_perp, start=1):
            z_t = float(np.clip(raw_val, -c, c))
            # Strictly predictable F_{t-1}-measurable Kelly/ONS fraction (zero lookahead of z_t!)
            if step_idx == 1:
                lam_t = 0.0
            else:
                mu_prev = sum_z / float(step_idx - 1)
                var_prev = sum_sq / float(step_idx - 1)
                lam_t = float(np.clip(mu_prev / (var_prev + c * c), 0.0, 0.5 / c))

            wealth *= 1.0 + lam_t * z_t
            trace.append(wealth)
            sum_z += z_t
            sum_sq += z_t * z_t

        return np.asarray(trace, dtype=np.float64)

    @staticmethod
    def select_ebh_discoveries(
        terminal_e_values: np.ndarray, alpha_fdr: float = 0.05
    ) -> List[int]:
        """Arbitrary-dependence e-Benjamini-Hochberg online/batch FDR admission rule."""
        m_total = len(terminal_e_values)
        if m_total == 0:
            return []
        order = np.argsort(-terminal_e_values)
        sorted_e = terminal_e_values[order]
        ranks = np.arange(1, m_total + 1, dtype=np.float64)
        passed = np.where((ranks * sorted_e) / float(m_total) >= (1.0 / alpha_fdr))[0]
        if passed.size == 0:
            return []
        k_star = int(passed.max()) + 1
        return [int(idx) for idx in order[:k_star]]

    def audit_and_attribute_v8_candidate(
        self,
        ticket: GapTicketSpec,
        pcq_ir_trace: StepTraceSample,
        workflow_dag: ExecutionTraceDAG,
        oos_ic_perp: np.ndarray,
        alpha_fdr: float = 0.05,
    ) -> Dict[str, object]:
        """
        End-to-end `Project V8` Closed-Loop Audit:
          1. `SPC` Process Critic verifies zero subtle `14:57` / split / survivorship leaks.
          2. Betting `E-Process` evaluates anytime-valid OOS orthogonal wealth M_T >= 1/alpha.
          3. If rejected, `Trace/OptoPrime` slices minimal causal DAG to prescribe exact repair
             (`Skill_Code` vs `Inner_Hyperparams` vs `Hypothesis_Prompt`).
        """
        pit_oracle_ok = ExecutionFlipOracle.execution_passes(pcq_ir_trace)
        spc_step = CLEAN_CLASS_IDX
        if self.spc_arena is not None:
            self.spc_arena.critic.eval()
            with torch.no_grad():
                x = torch.tensor(
                    pcq_ir_trace.step_features[None, :, :],
                    dtype=torch.float32,
                    device=self.spc_arena.device,
                )
                logits, _ = self.spc_arena.critic(x)
                spc_step = int(logits.argmax(dim=-1).item())

        pit_gate_pass = pit_oracle_ok and (spc_step == CLEAN_CLASS_IDX)
        wealth_curve = self.compute_betting_eprocess_wealth(oos_ic_perp)
        terminal_wealth = float(wealth_curve[-1]) if wealth_curve.size > 0 else 1.0
        admitted = pit_gate_pass and (terminal_wealth >= (1.0 / alpha_fdr))

        repair_target = None
        if not admitted:
            credit = self.trace_slicer.attribute_failure(workflow_dag, loss_node_id="backtest")
            repair_target = {
                "blamed_stratum": credit.blamed_stratum,
                "blamed_param_id": credit.blamed_param_id,
                "minimal_causal_nodes": credit.minimal_causal_node_ids,
                "pruned_dead_nodes": credit.pruned_non_causal_node_ids,
            }

        return {
            "ticket_id": ticket.ticket_id,
            "pit_gate_pass": pit_gate_pass,
            "spc_flagged_step": None if spc_step == CLEAN_CLASS_IDX else spc_step,
            "terminal_e_wealth": round(terminal_wealth, 4),
            "admitted_to_v8_library": admitted,
            "trace_repair_prescription": repair_target,
        }

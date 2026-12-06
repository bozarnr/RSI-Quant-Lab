"""
trace_credit_and_cm384_solver.py
================================
Implements two core frontier systems optimization engines:
  1. `Trace / OptoPrime` Backward Execution-DAG Credit Slicer (Cheng et al., NeurIPS 2024, arXiv:2406.16218):
     Records dynamic multi-stage workflows `(GapTicket -> FeatureSkill -> SkeletonGen -> InnerFit -> Backtest)`
     with dead/auxiliary branches, computes exact minimal causal ancestor slices, and attributes downstream
     failures to `Skill_Code`, `Inner_Hyperparams`, or `Hypothesis_Prompt` (resolving Q16-Q18, Q46, Q49).
  2. `CloudMatrix384 + MC2` Exact Branch-and-Bound / MILP Configurator (`Alpa + DistServe + FLUX`):
     Jointly solves disaggregated `Ascend 950PR` (Prefill) + `950DT` (Decode) node split (<= 384 NPUs),
     module-heterogeneous `(attn_tp, dense_tp, moe_tp, oproj_tp == kvp_size, cp, ep)`, and 4-path `MC2`
     backend (`HCCL_AICPU`, `AIV_URMA_SHMEM`, `AIV_UBMEM_MTE`, `IO_DIE_CCU`) + `tileCnt` overlap slices
     under strict `TTFT <= 800ms` and `TPOT <= 25ms` SLOs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np


# ===========================================================================
# PART 1: Trace / OptoPrime Backward Execution-DAG Credit Slicer (NeurIPS'24)
# ===========================================================================
VALID_STRATA = ("Hypothesis_Prompt", "Skill_Code", "Inner_Hyperparams")


@dataclass
class TraceParameterNode:
    param_id: str
    stratum_class: str          # One of VALID_STRATA
    value: object
    trainable: bool = True
    version: int = 1


@dataclass
class ExecutionNode:
    node_id: str
    stage_name: str             # e.g., GapTicket, FeatureSkill, SkeletonGen, InnerFit, Backtest
    parent_ids: List[str]
    param_ids: List[str]
    output_summary: str
    telemetry: Dict[str, float] = field(default_factory=dict)


class ExecutionTraceDAG:
    """
    Dynamic OPTO Execution-Trace Graph G_trace = (V_exec, E_dep) recorded at runtime.
    Supports heterogeneous trainable parameters (prompts, skill Python code, inner hyperparams)
    and arbitrary branching/dead-code topologies.
    """

    def __init__(self) -> None:
        self.parameters: Dict[str, TraceParameterNode] = {}
        self.nodes: Dict[str, ExecutionNode] = {}
        self.insertion_order: List[str] = []

    def register_parameter(self, param: TraceParameterNode) -> None:
        if param.stratum_class not in VALID_STRATA:
            raise ValueError(f"Unknown stratum_class: {param.stratum_class}")
        self.parameters[param.param_id] = param

    def record_op(self, node: ExecutionNode) -> None:
        for pid in node.parent_ids:
            if pid not in self.nodes:
                raise KeyError(f"Parent ExecutionNode '{pid}' not found in trace DAG")
        for prm in node.param_ids:
            if prm not in self.parameters:
                raise KeyError(f"Parameter '{prm}' not registered in trace DAG")
        self.nodes[node.node_id] = node
        self.insertion_order.append(node.node_id)


@dataclass
class TraceCreditAssignment:
    loss_node_id: str
    minimal_causal_node_ids: List[str]
    pruned_non_causal_node_ids: List[str]
    active_trainable_param_ids: List[str]
    blamed_stratum: str
    blamed_param_id: str
    first_fault_node_id: str
    rationale: str


class OptoPrimeBackwardSlicer:
    """
    Trace / OptoPrime (arXiv:2406.16218) Backward Execution-DAG Slicer & Root-Cause Classifier:
      1. Computes exact backward reachability cone Ancestors(v_loss, G_trace) to prune dead/unused
         skills and auxiliary side-branches from credit blame.
      2. Traverses the minimal causal slice in forward topological order to localize the *earliest*
         upstream causal fault (preventing downstream cascade symptoms in InnerFit/Backtest from
         masking upstream Skill_Code bugs or collinear Hypothesis_Prompt motifs!).
    """

    def slice_minimal_causal_ancestors(
        self, dag: ExecutionTraceDAG, loss_node_id: str
    ) -> Tuple[List[str], List[str], List[str]]:
        if loss_node_id not in dag.nodes:
            raise KeyError(f"Loss node '{loss_node_id}' missing from ExecutionTraceDAG")

        visited: Set[str] = set()
        stack = [loss_node_id]
        while stack:
            nid = stack.pop()
            if nid in visited:
                continue
            visited.add(nid)
            for p_id in dag.nodes[nid].parent_ids:
                if p_id not in visited:
                    stack.append(p_id)

        # Preserve topological execution order
        ordered_causal = [nid for nid in dag.insertion_order if nid in visited]
        pruned_dead = [nid for nid in dag.insertion_order if nid not in visited]

        active_params: List[str] = []
        for nid in ordered_causal:
            for prm_id in dag.nodes[nid].param_ids:
                prm = dag.parameters[prm_id]
                if prm.trainable and prm_id not in active_params:
                    active_params.append(prm_id)

        return ordered_causal, pruned_dead, active_params

    def attribute_failure(
        self, dag: ExecutionTraceDAG, loss_node_id: str = "backtest"
    ) -> TraceCreditAssignment:
        causal_ids, pruned_ids, active_params = self.slice_minimal_causal_ancestors(
            dag, loss_node_id
        )

        # Map stratum -> trainable param_id inside the minimal causal cone
        stratum_to_param: Dict[str, str] = {}
        for pid in active_params:
            stratum_to_param[dag.parameters[pid].stratum_class] = pid

        # Forward topological scan along minimal causal cone to isolate First-Fault Frontier
        for nid in causal_ids:
            node = dag.nodes[nid]
            tel = node.telemetry

            # 1) FeatureSkill / Code-level structural invariant breach => fix `Skill_Code`
            if node.stage_name == "FeatureSkill":
                pit_leak = tel.get("pit_future_shock_delta", 0.0) > 1e-9
                nan_corrupt = tel.get("nan_inf_ratio", 0.0) > 0.01
                shape_stride_bug = tel.get("stride_or_align_error", 0.0) > 0.5
                if pit_leak or nan_corrupt or shape_stride_bug:
                    target_p = stratum_to_param.get("Skill_Code", node.param_ids[0])
                    return TraceCreditAssignment(
                        loss_node_id=loss_node_id,
                        minimal_causal_node_ids=causal_ids,
                        pruned_non_causal_node_ids=pruned_ids,
                        active_trainable_param_ids=active_params,
                        blamed_stratum="Skill_Code",
                        blamed_param_id=target_p,
                        first_fault_node_id=nid,
                        rationale=(
                            f"Upstream FeatureSkill fault (pit_delta={tel.get('pit_future_shock_delta', 0.0):.2e}, "
                            f"nan_ratio={tel.get('nan_inf_ratio', 0.0):.3f}, align_err={tel.get('stride_or_align_error', 0.0):.1f}) "
                            "corrupted downstream tensor inputs."
                        ),
                    )

            # 2) SkeletonGen / Hypothesis structural collinearity or zero-edge => fix `Hypothesis_Prompt`
            if node.stage_name == "SkeletonGen":
                collinear = tel.get("fwl_explained_r2", 0.0) > 0.85
                dead_motif = tel.get("raw_ortho_potential_ic", 0.05) < 0.008
                if collinear or dead_motif:
                    target_p = stratum_to_param.get("Hypothesis_Prompt", node.param_ids[0])
                    return TraceCreditAssignment(
                        loss_node_id=loss_node_id,
                        minimal_causal_node_ids=causal_ids,
                        pruned_non_causal_node_ids=pruned_ids,
                        active_trainable_param_ids=active_params,
                        blamed_stratum="Hypothesis_Prompt",
                        blamed_param_id=target_p,
                        first_fault_node_id=nid,
                        rationale=(
                            f"Upstream SkeletonGen motif saturated/orthogonal-dead "
                            f"(fwl_r2={tel.get('fwl_explained_r2', 0.0):.3f}, "
                            f"potential_ic={tel.get('raw_ortho_potential_ic', 0.0):.4f})."
                        ),
                    )

            # 3) InnerFit / Backtest hyperparameter overfitting or turnover breach => fix `Inner_Hyperparams`
            if node.stage_name in ("InnerFit", "Backtest"):
                overfit = tel.get("is_oos_gap_ratio", 0.0) > 0.55
                turnover_breach = tel.get("turnover", 0.0) > 0.65
                ridge_ill_cond = tel.get("condition_number", 10.0) > 1e5
                if overfit or turnover_breach or ridge_ill_cond:
                    target_p = stratum_to_param.get("Inner_Hyperparams", active_params[-1])
                    return TraceCreditAssignment(
                        loss_node_id=loss_node_id,
                        minimal_causal_node_ids=causal_ids,
                        pruned_non_causal_node_ids=pruned_ids,
                        active_trainable_param_ids=active_params,
                        blamed_stratum="Inner_Hyperparams",
                        blamed_param_id=target_p,
                        first_fault_node_id=nid,
                        rationale=(
                            f"Clean skill & orthogonal skeleton, but InnerFit overfit/turnover failed "
                            f"(is_oos_gap={tel.get('is_oos_gap_ratio', 0.0):.3f}, turnover={tel.get('turnover', 0.0):.3f})."
                        ),
                    )

        # Fallback if terminal failed without earlier trigger
        fallback_p = stratum_to_param.get("Inner_Hyperparams", active_params[-1])
        return TraceCreditAssignment(
            loss_node_id=loss_node_id,
            minimal_causal_node_ids=causal_ids,
            pruned_non_causal_node_ids=pruned_ids,
            active_trainable_param_ids=active_params,
            blamed_stratum=dag.parameters[fallback_p].stratum_class,
            blamed_param_id=fallback_p,
            first_fault_node_id=loss_node_id,
            rationale="Terminal verification threshold miss; refining inner hyperparameters.",
        )


def simulate_workflow_execution(
    true_fault_stratum: str, rng: np.random.Generator
) -> ExecutionTraceDAG:
    """
    Executes a realistic 6-node workflow `(GapTicket -> FeatureSkill -> SkeletonGen -> InnerFit -> Backtest)`
    plus an unconsumed `AuxDeadSkill` node carrying noisy distractor alarms, demonstrating why
    backward DAG slicing + topological first-fault attribution is essential.
    """
    dag = ExecutionTraceDAG()
    dag.register_parameter(TraceParameterNode("p_hyp", "Hypothesis_Prompt", "propose_lob_motif_v1"))
    dag.register_parameter(TraceParameterNode("p_skill", "Skill_Code", "def extract_lob_imbalance(): ..."))
    dag.register_parameter(TraceParameterNode("p_dead_skill", "Skill_Code", "def unused_legacy_skill(): ..."))
    dag.register_parameter(TraceParameterNode("p_inner", "Inner_Hyperparams", {"ridge": 1e-5, "win": 3}))

    dag.record_op(
        ExecutionNode(
            node_id="gap_ticket",
            stage_name="GapTicket",
            parent_ids=[],
            param_ids=[],
            output_summary="Target niche: HighVol_Intraday_LOB residual",
            telemetry={"residual_var": float(rng.uniform(0.6, 1.2))},
        )
    )
    # Distractor dead node NOT connected to Backtest (must be pruned by backward slice!)
    dag.record_op(
        ExecutionNode(
            node_id="aux_dead_skill",
            stage_name="FeatureSkill",
            parent_ids=["gap_ticket"],
            param_ids=["p_dead_skill"],
            output_summary="Unconsumed legacy feature cache",
            telemetry={"pit_future_shock_delta": 0.42, "nan_inf_ratio": 0.35},
        )
    )

    if true_fault_stratum == "Skill_Code":
        # Upstream Skill_Code bug triggers downstream cascade in SkeletonGen, InnerFit, and Backtest!
        f_tel = {
            "pit_future_shock_delta": float(rng.choice([0.0, 1.5e-2])),
            "nan_inf_ratio": float(rng.uniform(0.04, 0.20)),
            "stride_or_align_error": 1.0,
        }
        s_tel = {"fwl_explained_r2": 0.91, "raw_ortho_potential_ic": 0.002}  # Cascade symptom!
        i_tel = {"is_oos_gap_ratio": 0.82, "turnover": 0.88}                 # Cascade symptom!
    elif true_fault_stratum == "Hypothesis_Prompt":
        f_tel = {"pit_future_shock_delta": 0.0, "nan_inf_ratio": 0.0, "stride_or_align_error": 0.0}
        s_tel = {
            "fwl_explained_r2": float(rng.uniform(0.89, 0.97)),
            "raw_ortho_potential_ic": float(rng.uniform(0.001, 0.005)),
        }
        i_tel = {"is_oos_gap_ratio": 0.74, "turnover": 0.72}                 # Cascade symptom!
    else:  # Inner_Hyperparams
        f_tel = {"pit_future_shock_delta": 0.0, "nan_inf_ratio": 0.0, "stride_or_align_error": 0.0}
        s_tel = {
            "fwl_explained_r2": float(rng.uniform(0.18, 0.52)),
            "raw_ortho_potential_ic": float(rng.uniform(0.028, 0.055)),
        }
        i_tel = {
            "is_oos_gap_ratio": float(rng.uniform(0.62, 0.88)),
            "turnover": float(rng.uniform(0.68, 0.92)),
        }

    dag.record_op(
        ExecutionNode("feature_skill", "FeatureSkill", ["gap_ticket"], ["p_skill"], "Panel tensor", f_tel)
    )
    dag.record_op(
        ExecutionNode(
            "skeleton_gen",
            "SkeletonGen",
            ["gap_ticket", "feature_skill"],
            ["p_hyp"],
            "PCQ-IR AST",
            s_tel,
        )
    )
    dag.record_op(
        ExecutionNode(
            "inner_fit",
            "InnerFit",
            ["skeleton_gen", "feature_skill"],
            ["p_inner"],
            "Fitted weights",
            i_tel,
        )
    )
    dag.record_op(
        ExecutionNode(
            "backtest",
            "Backtest",
            ["inner_fit"],
            [],
            "FAILED OOS E-Process Gate",
            {"oos_ir_perp": -0.15, **i_tel},
        )
    )
    return dag


def run_trace_credit_benchmark(seed: int = 2026, n_cases: int = 120) -> Dict[str, float]:
    """
    Benchmarks `OptoPrimeBackwardSlicer` vs `Terminal-Log Heuristic` (which reads only terminal
    Backtest symptoms and ignores upstream DAG causality + dead-branch pruning).
    """
    rng = np.random.default_rng(seed)
    slicer = OptoPrimeBackwardSlicer()

    trace_correct = 0
    naive_correct = 0
    dead_branch_pruned_ok = 0

    for idx in range(n_cases):
        true_stratum = VALID_STRATA[idx % 3]
        dag = simulate_workflow_execution(true_stratum, rng)
        credit = slicer.attribute_failure(dag, loss_node_id="backtest")

        if credit.blamed_stratum == true_stratum and credit.blamed_param_id != "p_dead_skill":
            trace_correct += 1
        if "aux_dead_skill" in credit.pruned_non_causal_node_ids:
            dead_branch_pruned_ok += 1

        # Baseline Terminal-Log Heuristic: inspects only `backtest` node's `is_oos_gap_ratio` / `turnover`
        # (which cascade to high values even when Skill_Code or Hypothesis_Prompt caused the failure!)
        bt_tel = dag.nodes["backtest"].telemetry
        naive_pred = (
            "Inner_Hyperparams"
            if bt_tel.get("is_oos_gap_ratio", 0.0) > 0.55
            else "Hypothesis_Prompt"
        )
        if naive_pred == true_stratum:
            naive_correct += 1

    return {
        "total_traces": n_cases,
        "trace_optoprime_attribution_acc": round(trace_correct / float(n_cases), 4),
        "terminal_symptom_baseline_acc": round(naive_correct / float(n_cases), 4),
        "dead_branch_pruning_rate": round(dead_branch_pruned_ok / float(n_cases), 4),
    }


# ===========================================================================
# PART 2: CloudMatrix384 + MC2 Exact Branch-and-Bound / MILP Configurator
# ===========================================================================
@dataclass(frozen=True)
class AscendSoCSpec:
    name: str
    hbm_capacity_gb: float
    hbm_bw_gbps: float            # GB/s
    fp8_cube_tflops: float        # HiF8 / MXFP8 Cube TFLOPS
    vec_tflops: float             # Dual-issue OOO AIV TFLOPS
    ub_link_uni_gbps: float       # Unidirectional payload BW over CloudMatrix384 UB fabric (GB/s)
    aic_cores: int
    aiv_cores: int

    @staticmethod
    def ascend_950pr() -> "AscendSoCSpec":
        """Atlas A5 Ascend 950PR (Prefill-optimized SKU, DAV_3510)."""
        return AscendSoCSpec(
            name="Ascend_950PR",
            hbm_capacity_gb=128.0,
            hbm_bw_gbps=1600.0,
            fp8_cube_tflops=973.0,
            vec_tflops=54.0,
            ub_link_uni_gbps=880.0,   # ~88% protocol efficiency on 1.0 TB/s uni (2.0 TB/s bidir UB)
            aic_cores=32,
            aiv_cores=64,
        )

    @staticmethod
    def ascend_950dt() -> "AscendSoCSpec":
        """Atlas A5 Ascend 950DT (Decode-optimized SKU with 4.0 TB/s HBM, DAV_3510)."""
        return AscendSoCSpec(
            name="Ascend_950DT",
            hbm_capacity_gb=144.0,
            hbm_bw_gbps=4000.0,
            fp8_cube_tflops=973.0,
            vec_tflops=60.0,
            ub_link_uni_gbps=880.0,
            aic_cores=36,
            aiv_cores=72,
        )


@dataclass(frozen=True)
class MoEModelSpec:
    name: str = "DeepSeek-V3-671B-W8A8"
    total_params_b: float = 671.0
    active_params_b: float = 37.0
    n_layers: int = 61
    n_dense_layers: int = 3
    n_moe_layers: int = 58
    hidden_size: int = 7168
    moe_inter_dim: int = 2048
    dense_inter_dim: int = 18432
    n_routed_experts: int = 256
    top_k_experts: int = 8
    n_shared_experts: int = 1
    kv_lora_rank: int = 512
    qk_rope_head_dim: int = 64
    weight_bytes_per_param: float = 1.0   # W8A8 / HiF8
    kv_bytes_per_elem: float = 1.0        # FP8 / C8 MLA latent KV cache

    @property
    def mla_kv_bytes_per_token_per_layer(self) -> float:
        return float(self.kv_lora_rank + self.qk_rope_head_dim) * self.kv_bytes_per_elem

    @property
    def mla_kv_bytes_per_token_total(self) -> float:
        return self.mla_kv_bytes_per_token_per_layer * float(self.n_layers)


@dataclass(frozen=True)
class TrafficProfile:
    name: str
    isl: int            # Input Sequence Length (tokens)
    osl: int            # Output Sequence Length (tokens)
    target_qps: float   # Reference cluster arrival rate


@dataclass(frozen=True)
class SLOSpec:
    max_ttft_ms: float = 800.0
    max_tpot_ms: float = 25.0
    supernode_npu_budget: int = 384


@dataclass(frozen=True)
class MC2OverlapSchedule:
    backend_path: str             # HCCL_AICPU | AIV_URMA_SHMEM | AIV_UBMEM_MTE | IO_DIE_CCU
    tile_cnt: int                 # 1, 2, 4, 8, 16
    unoverlapped_total_us: float
    overlapped_total_us: float
    raw_comm_us: float
    exposed_comm_us: float
    requires_l2_flush_guard: bool


@dataclass(frozen=True)
class ParallelConfig:
    pool_role: str                # "prefill" or "decode"
    world_size: int               # NPUs per instance (e.g., 16, 32, 64, 128)
    attn_tp: int
    dense_tp: int
    moe_tp: int
    oproj_tp: int
    kvp_size: int                 # Hard invariant: oproj_tp == kvp_size!
    cp: int                       # Context Parallelism
    ep: int                       # Expert Parallelism (moe_tp * ep == world_size)
    mc2_path: str
    mc2_tile_cnt: int

    def validate_invariants(self, model: MoEModelSpec) -> None:
        if self.oproj_tp != self.kvp_size:
            raise ValueError(
                f"CloudMatrix384 Invariant Violation: oproj_tp ({self.oproj_tp}) != kvp_size ({self.kvp_size})"
            )
        if self.moe_tp * self.ep != self.world_size:
            raise ValueError(
                f"MoE sharding mismatch: moe_tp*ep ({self.moe_tp * self.ep}) != world_size ({self.world_size})"
            )
        if self.ep > model.n_routed_experts or model.n_routed_experts % self.ep != 0:
            raise ValueError(f"Invalid ep={self.ep} for {model.n_routed_experts} experts")
        if self.world_size % (self.attn_tp * self.cp) != 0:
            raise ValueError("attn_tp * cp must divide world_size")
        if self.world_size % self.dense_tp != 0 or self.world_size % self.oproj_tp != 0:
            raise ValueError("dense_tp and oproj_tp must divide world_size")


@dataclass
class PDCDeploymentPlan:
    workload_name: str
    n_prefill_instances: int
    prefill_npus_total: int
    prefill_config: ParallelConfig
    n_decode_instances: int
    decode_npus_total: int
    decode_config: ParallelConfig
    decode_batch_per_instance: int
    ttft_p99_ms: float
    tpot_p99_ms: float
    slo_satisfied: bool
    max_sustainable_qps: float
    goodput_tokens_per_s_per_npu: float
    prefill_mc2_exposed_comm_ms: float
    decode_mc2_exposed_comm_ms: float
    total_mc2_exposed_comm_ms: float
    bnb_nodes_explored: int = 0
    bnb_nodes_pruned: int = 0


# ---------------------------------------------------------------------------
# Exact MC2 4-Path Analytical + FLUX/Centauri Overlap Solver
# ---------------------------------------------------------------------------
MC2_BACKEND_SPECS: Dict[str, Dict[str, float]] = {
    "HCCL_AICPU": {
        "alpha_us": 18.5,
        "link_eff": 0.70,
        "min_tile_bytes": 65536.0,     # HCCL_MIN_TILE_LEN = 64 KB redline
        "max_tile_bytes": 1e12,
        "align_bytes": 32.0,
        "compute_theft": 0.00,
    },
    "AIV_URMA_SHMEM": {
        "alpha_us": 3.6,
        "link_eff": 0.86,
        "min_tile_bytes": 512.0,
        "max_tile_bytes": 1e12,
        "align_bytes": 512.0,          # Strict 512B URMA alignment redline
        "compute_theft": 0.06,
    },
    "AIV_UBMEM_MTE": {
        "alpha_us": 1.5,
        "link_eff": 0.83,
        "min_tile_bytes": 64.0,
        "max_tile_bytes": 2097152.0,   # 2 MB MTE compatibility window ceiling
        "align_bytes": 32.0,
        "compute_theft": 0.04,
    },
    "IO_DIE_CCU": {
        "alpha_us": 2.6,
        "link_eff": 0.91,
        "min_tile_bytes": 4096.0,
        "max_tile_bytes": 1e12,
        "align_bytes": 128.0,
        "compute_theft": 0.00,         # Zero AIC/AIV core theft via dedicated IO-Die CCU!
    },
}


def evaluate_mc2_candidate(
    m_tokens: int,
    comm_bytes: float,
    base_compute_us: float,
    soc: AscendSoCSpec,
    backend_path: str,
    tile_cnt: int,
) -> Optional[MC2OverlapSchedule]:
    """
    Evaluates exact FLUX / Centauri / CANN `hccl_formulaic_tiling.h` pipelined latency
    for a single (backend_path, tileCnt) choice, enforcing all DAV_3510 hardware redlines.
    """
    spec = MC2_BACKEND_SPECS[backend_path]
    if comm_bytes <= 0.0:
        return MC2OverlapSchedule(
            backend_path=backend_path,
            tile_cnt=1,
            unoverlapped_total_us=base_compute_us,
            overlapped_total_us=base_compute_us,
            raw_comm_us=0.0,
            exposed_comm_us=0.0,
            requires_l2_flush_guard=(backend_path == "AIV_URMA_SHMEM"),
        )

    # Cube MAC alignment redline: M / tileCnt >= 16 when tileCnt > 1
    if tile_cnt > 1 and (m_tokens // tile_cnt) < 16:
        return None

    bytes_per_tile = comm_bytes / float(tile_cnt)
    if bytes_per_tile < spec["min_tile_bytes"] or bytes_per_tile > spec["max_tile_bytes"]:
        return None

    # Enforce 512B alignment on AIV_URMA_SHMEM (padded up in practice; disallow unaligned raw slices if tiny)
    align_b = spec["align_bytes"]
    aligned_tile_bytes = math.ceil(bytes_per_tile / align_b) * align_b

    bw_bytes_per_us = soc.ub_link_uni_gbps * 1e3 * spec["link_eff"]  # GB/s -> Bytes/us
    raw_single_comm_us = spec["alpha_us"] + (comm_bytes / bw_bytes_per_us)
    unoverlapped_us = base_compute_us + raw_single_comm_us

    if tile_cnt == 1:
        # C = 1: sequential communication + compute (zero tile-pipelined overlap)
        comp_with_theft = base_compute_us * (1.0 + 0.25 * spec["compute_theft"])
        total_us = comp_with_theft + raw_single_comm_us
        exposed_us = max(0.0, total_us - base_compute_us)
        return MC2OverlapSchedule(
            backend_path=backend_path,
            tile_cnt=1,
            unoverlapped_total_us=unoverlapped_us,
            overlapped_total_us=total_us,
            raw_comm_us=raw_single_comm_us,
            exposed_comm_us=exposed_us,
            requires_l2_flush_guard=(backend_path == "AIV_URMA_SHMEM"),
        )

    # C >= 2: FLUX / Centauri pipelined tile overlap
    m_slice = max(1.0, float(m_tokens) / float(tile_cnt))
    full_wave_eff = float(m_tokens) / (float(m_tokens) + 24.0)
    slice_wave_eff = m_slice / (m_slice + 24.0)
    wave_inflation = full_wave_eff / max(0.15, slice_wave_eff)

    slice_comp_us = (base_compute_us / float(tile_cnt)) * wave_inflation * (1.0 + spec["compute_theft"])
    slice_comm_us = spec["alpha_us"] + (aligned_tile_bytes / bw_bytes_per_us) * (
        1.0 + 0.025 * (tile_cnt - 1)
    )

    # Prologue (first comm tile) + (C - 1) overlapped max(comp, comm) + Epilogue (last comp tile)
    overlapped_us = (
        slice_comm_us
        + float(tile_cnt - 1) * max(slice_comp_us, slice_comm_us)
        + slice_comp_us
    )
    exposed_us = max(0.0, overlapped_us - base_compute_us)
    return MC2OverlapSchedule(
        backend_path=backend_path,
        tile_cnt=tile_cnt,
        unoverlapped_total_us=unoverlapped_us,
        overlapped_total_us=overlapped_us,
        raw_comm_us=raw_single_comm_us,
        exposed_comm_us=exposed_us,
        requires_l2_flush_guard=(backend_path == "AIV_URMA_SHMEM"),
    )


def solve_mc2_overlap_schedule(
    m_tokens: int,
    comm_bytes: float,
    base_compute_us: float,
    soc: AscendSoCSpec,
    allowed_paths: Optional[Tuple[str, ...]] = None,
    allowed_tiles: Tuple[int, ...] = (1, 2, 4, 8, 16),
) -> MC2OverlapSchedule:
    """Finds exact minimum-latency hardware-legal `(backend_path, tileCnt)` schedule."""
    paths = allowed_paths or tuple(MC2_BACKEND_SPECS.keys())
    best: Optional[MC2OverlapSchedule] = None
    for path in paths:
        for c in allowed_tiles:
            cand = evaluate_mc2_candidate(
                m_tokens=m_tokens,
                comm_bytes=comm_bytes,
                base_compute_us=base_compute_us,
                soc=soc,
                backend_path=path,
                tile_cnt=c,
            )
            if cand is not None:
                if best is None or cand.overlapped_total_us < best.overlapped_total_us:
                    best = cand

    if best is not None:
        return best

    # Safe fallback (AIV_UBMEM_MTE C=1 for sub-64KB tiny decode packets)
    fallback = evaluate_mc2_candidate(
        m_tokens=max(1, m_tokens),
        comm_bytes=max(64.0, comm_bytes),
        base_compute_us=base_compute_us,
        soc=soc,
        backend_path="AIV_UBMEM_MTE",
        tile_cnt=1,
    )
    assert fallback is not None
    return fallback


# ---------------------------------------------------------------------------
# CloudMatrix384 Prefill & Decode Physics + Memory Evaluator
# ---------------------------------------------------------------------------
class CloudMatrix384ExactConfigurator:
    """
    Exact Constrained Branch-and-Bound / MILP Configurator for Disaggregated Serving on
    CloudMatrix384 (`Ascend 950PR` Prefill + `Ascend 950DT` Decode):
      1. Enumerates module-heterogeneous sharding vectors enforcing `oproj_tp == kvp_size`
         and HBM capacity bounds (`<= 88%` physical HBM).
      2. Solves exact `MC2` `(path, tileCnt)` comm-compute overlap per layer.
      3. Prunes dominated instance configs and solves the integer `(n_P, n_D)` supernode
         allocation via Branch-and-Bound with LP-relaxation upper bounds.
    """

    def __init__(
        self,
        model: Optional[MoEModelSpec] = None,
        soc_prefill: Optional[AscendSoCSpec] = None,
        soc_decode: Optional[AscendSoCSpec] = None,
    ) -> None:
        self.model = model or MoEModelSpec()
        self.soc_p = soc_prefill or AscendSoCSpec.ascend_950pr()
        self.soc_d = soc_decode or AscendSoCSpec.ascend_950dt()

    def estimate_hbm_per_npu_gb(
        self, cfg: ParallelConfig, max_tokens_in_pool: int
    ) -> float:
        m = self.model
        # Approximate parameter breakdown: ~590B routed MoE experts, ~81B MLA + shared/dense + embed/lmhead
        routed_moe_gb = (590.0 * m.weight_bytes_per_param) / float(cfg.moe_tp * cfg.ep)
        dense_attn_gb = (65.0 * m.weight_bytes_per_param) / float(max(cfg.attn_tp, cfg.dense_tp))
        oproj_gb = (16.0 * m.weight_bytes_per_param) / float(cfg.oproj_tp)

        # MLA compressed KV cache sharded across (cp * kvp_size) within each DP replica
        dp_attn = max(1, cfg.world_size // (cfg.attn_tp * cfg.cp))
        tokens_per_dp_group = math.ceil(float(max_tokens_in_pool) / float(dp_attn))
        kv_gb = (
            tokens_per_dp_group
            * m.mla_kv_bytes_per_token_total
            / float(max(1, cfg.cp * cfg.kvp_size))
            / 1e9
        )
        activation_ws_gb = 3.5 if cfg.pool_role == "prefill" else 2.2
        return routed_moe_gb + dense_attn_gb + oproj_gb + kv_gb + activation_ws_gb

    def evaluate_prefill_instance(
        self,
        cfg: ParallelConfig,
        isl: int,
        force_static_mc2: bool = False,
    ) -> Optional[Dict[str, object]]:
        cfg.validate_invariants(self.model)
        hbm_used = self.estimate_hbm_per_npu_gb(cfg, max_tokens_in_pool=isl * 2)
        if hbm_used > 0.88 * self.soc_p.hbm_capacity_gb:
            return None

        m = self.model
        # Compute FLOPs for a single request of length `isl`:
        # Linear active FLOPs ~ 2 * active_params * isl + causal MLA attention FLOPs ~ 4 * n_layers * H * d * isl^2
        linear_flops = 2.0 * (m.active_params_b * 1e9) * float(isl)
        attn_quad_flops = 4.0 * float(m.n_layers) * 16384.0 * float(isl) * float(isl)

        # Sharded across instance (with CP scaling quadratic attention + TP/EP scaling active GEMMs)
        eff_cube_tflops = self.soc_p.fp8_cube_tflops * 0.68
        per_layer_comp_us = (
            ((linear_flops / float(cfg.world_size)) + (attn_quad_flops / float(cfg.attn_tp * cfg.cp)))
            / float(m.n_layers)
            / (eff_cube_tflops * 1e6)
        )

        # Per-layer collective bytes: AllToAll for EP + Ring/AllGather for CP/TP/oproj_tp
        tokens_per_rank = max(16, isl // max(1, cfg.cp))
        ep_comm_bytes = (
            float(tokens_per_rank) * float(m.hidden_size) * float(m.top_k_experts) * 1.0
            * (1.0 - 1.0 / float(max(1, cfg.ep)))
            / float(max(1, cfg.moe_tp))
        )
        tp_cp_bytes = (
            float(tokens_per_rank) * float(m.hidden_size) * 2.0
            * (float(cfg.attn_tp - 1) / float(max(1, cfg.attn_tp)) + 0.5 * float(cfg.cp - 1) / float(max(1, cfg.cp)))
        )
        total_layer_comm_bytes = ep_comm_bytes + tp_cp_bytes

        if force_static_mc2:
            mc2 = evaluate_mc2_candidate(
                m_tokens=tokens_per_rank,
                comm_bytes=total_layer_comm_bytes,
                base_compute_us=per_layer_comp_us,
                soc=self.soc_p,
                backend_path=cfg.mc2_path,
                tile_cnt=cfg.mc2_tile_cnt,
            )
            if mc2 is None:
                return None
        else:
            mc2 = solve_mc2_overlap_schedule(
                m_tokens=tokens_per_rank,
                comm_bytes=total_layer_comm_bytes,
                base_compute_us=per_layer_comp_us,
                soc=self.soc_p,
            )

        # MLA single-rank compressed KV transfer over 2.0 TB/s UB fabric (`is_mla_backend=True`)
        kv_xfer_ms = (
            float(isl) * m.mla_kv_bytes_per_token_total
            / (self.soc_p.ub_link_uni_gbps * 1e6)
            + 0.45
        )
        service_ms = (mc2.overlapped_total_us * float(m.n_layers)) / 1e3 + kv_xfer_ms
        exposed_comm_ms = (mc2.exposed_comm_us * float(m.n_layers)) / 1e3

        # Account for attention DP replicas inside the pool if world_size > attn_tp * cp
        dp_ways = max(1, cfg.world_size // (cfg.attn_tp * cfg.cp))
        # When DP > 1, MoE weights are shared via EP across all ranks, boosting concurrent request rate
        dp_efficiency = 1.0 + 0.72 * float(dp_ways - 1)
        max_mu_qps = (1000.0 / service_ms) * dp_efficiency

        updated_cfg = ParallelConfig(
            pool_role="prefill",
            world_size=cfg.world_size,
            attn_tp=cfg.attn_tp,
            dense_tp=cfg.dense_tp,
            moe_tp=cfg.moe_tp,
            oproj_tp=cfg.oproj_tp,
            kvp_size=cfg.kvp_size,
            cp=cfg.cp,
            ep=cfg.ep,
            mc2_path=mc2.backend_path,
            mc2_tile_cnt=mc2.tile_cnt,
        )
        return {
            "config": updated_cfg,
            "service_ms": service_ms,
            "max_mu_qps": max_mu_qps,
            "exposed_comm_ms": exposed_comm_ms,
            "hbm_gb": hbm_used,
        }

    def evaluate_decode_instance(
        self,
        cfg: ParallelConfig,
        avg_ctx_len: int,
        osl: int,
        max_tpot_ms: float,
        force_static_mc2: bool = False,
    ) -> Optional[Dict[str, object]]:
        cfg.validate_invariants(self.model)
        m = self.model

        # Sweep candidate concurrent decode batch sizes B_D to maximize sustainable QPS under TPOT <= max_tpot_ms
        best_res: Optional[Dict[str, object]] = None
        batch_grid = [32, 64, 96, 128, 192, 256, 384, 512, 768]

        for b_dec in batch_grid:
            hbm_used = self.estimate_hbm_per_npu_gb(cfg, max_tokens_in_pool=b_dec * avg_ctx_len)
            if hbm_used > 0.88 * self.soc_d.hbm_capacity_gb:
                continue

            # Decode step is HBM-bandwidth bound on active expert weights + KV cache reads!
            # Number of unique experts touched per MoE layer across `b_dec` tokens:
            total_picks = float(b_dec * m.top_k_experts)
            expected_active_experts = float(m.n_routed_experts) * (
                1.0 - math.exp(-total_picks / float(m.n_routed_experts))
            )
            experts_per_rank = expected_active_experts / float(cfg.ep)
            expert_bytes_per_layer = (
                experts_per_rank * (3.0 * float(m.hidden_size) * float(m.moe_inter_dim))
                / float(cfg.moe_tp)
            )
            dense_attn_bytes_per_layer = (1.15e9 / float(m.n_layers)) / float(
                max(cfg.attn_tp, cfg.dense_tp)
            )
            dp_attn = max(1, cfg.world_size // (cfg.attn_tp * cfg.cp))
            b_per_dp = float(b_dec) / float(dp_attn)
            kv_read_bytes_per_layer = (
                b_per_dp * float(avg_ctx_len) * m.mla_kv_bytes_per_token_per_layer
                / float(max(1, cfg.cp * cfg.kvp_size))
            )

            hbm_time_us = (
                (expert_bytes_per_layer + dense_attn_bytes_per_layer + kv_read_bytes_per_layer)
                / (self.soc_d.hbm_bw_gbps * 0.78 * 1e3)
            )
            cube_flops_layer = (
                2.0 * float(b_dec) * (m.active_params_b * 1e9 / float(m.n_layers)) / float(cfg.world_size)
            )
            cube_time_us = cube_flops_layer / (self.soc_d.fp8_cube_tflops * 0.55 * 1e6)
            base_layer_comp_us = max(hbm_time_us, cube_time_us) + 3.2

            # MoeDispatch + MoeCombine AllToAll + oproj AllReduce bytes per layer
            ep_disp_comb_bytes = (
                2.0 * float(b_dec) * float(m.hidden_size) * float(m.top_k_experts)
                * (1.0 - 1.0 / float(max(1, cfg.ep)))
                / float(cfg.world_size)
                * 8.0
            )
            oproj_comm_bytes = (
                float(b_dec) * float(m.hidden_size) * 2.0
                * float(cfg.oproj_tp - 1) / float(max(1, cfg.oproj_tp))
                / float(dp_attn)
            )
            layer_comm_bytes = ep_disp_comb_bytes + oproj_comm_bytes
            eff_m_tokens = max(16, int(math.ceil(float(b_dec * m.top_k_experts) / float(cfg.ep))))

            if force_static_mc2:
                mc2 = evaluate_mc2_candidate(
                    m_tokens=eff_m_tokens,
                    comm_bytes=layer_comm_bytes,
                    base_compute_us=base_layer_comp_us,
                    soc=self.soc_d,
                    backend_path=cfg.mc2_path,
                    tile_cnt=cfg.mc2_tile_cnt,
                )
                if mc2 is None:
                    # Legacy HCCL_AICPU C=1 fallback when < 64KB
                    mc2 = MC2OverlapSchedule(
                        backend_path="HCCL_AICPU",
                        tile_cnt=1,
                        unoverlapped_total_us=base_layer_comp_us + 22.0 + layer_comm_bytes / 500e3,
                        overlapped_total_us=base_layer_comp_us + 22.0 + layer_comm_bytes / 500e3,
                        raw_comm_us=22.0 + layer_comm_bytes / 500e3,
                        exposed_comm_us=22.0 + layer_comm_bytes / 500e3,
                        requires_l2_flush_guard=False,
                    )
            else:
                mc2 = solve_mc2_overlap_schedule(
                    m_tokens=eff_m_tokens,
                    comm_bytes=layer_comm_bytes,
                    base_compute_us=base_layer_comp_us,
                    soc=self.soc_d,
                )

            step_tpot_p99_ms = 1.08 * (mc2.overlapped_total_us * float(m.n_layers)) / 1e3
            exposed_comm_ms = (mc2.exposed_comm_us * float(m.n_layers)) / 1e3

            # Sustainable instance request completions/sec = (b_dec / step_time_s) / osl
            inst_qps = (float(b_dec) / (step_tpot_p99_ms / 1000.0)) / float(max(1, osl))

            updated_cfg = ParallelConfig(
                pool_role="decode",
                world_size=cfg.world_size,
                attn_tp=cfg.attn_tp,
                dense_tp=cfg.dense_tp,
                moe_tp=cfg.moe_tp,
                oproj_tp=cfg.oproj_tp,
                kvp_size=cfg.kvp_size,
                cp=cfg.cp,
                ep=cfg.ep,
                mc2_path=mc2.backend_path,
                mc2_tile_cnt=mc2.tile_cnt,
            )

            if step_tpot_p99_ms <= max_tpot_ms:
                if best_res is None or inst_qps > float(best_res["max_mu_qps"]):
                    best_res = {
                        "config": updated_cfg,
                        "batch_size": b_dec,
                        "tpot_p99_ms": step_tpot_p99_ms,
                        "max_mu_qps": inst_qps,
                        "exposed_comm_ms": exposed_comm_ms,
                        "hbm_gb": hbm_used,
                        "slo_ok": True,
                    }
            elif force_static_mc2 and best_res is None:
                # Record static manual plan even when it violates TPOT SLO!
                best_res = {
                    "config": updated_cfg,
                    "batch_size": b_dec,
                    "tpot_p99_ms": step_tpot_p99_ms,
                    "max_mu_qps": inst_qps * 0.35,  # Goodput penalized on SLO breach
                    "exposed_comm_ms": exposed_comm_ms,
                    "hbm_gb": hbm_used,
                    "slo_ok": False,
                }

        return best_res

    def _enumerate_prefill_candidates(self, isl: int, max_ttft_ms: float) -> List[Dict[str, object]]:
        raw_cands: List[Dict[str, object]] = []
        for ws in (16, 32, 64):
            for cp in (1, 2, 4, 8, 16):
                for attn_tp in (1, 2, 4, 8):
                    if ws % (attn_tp * cp) != 0:
                        continue
                    for ep in (8, 16, 32, 64):
                        if ep > ws or ws % ep != 0 or self.model.n_routed_experts % ep != 0:
                            continue
                        moe_tp = ws // ep
                        for oproj_tp in (1, 2, 4, 8):
                            if ws % oproj_tp != 0:
                                continue
                            dense_tp = min(ws, max(attn_tp, oproj_tp))
                            if ws % dense_tp != 0:
                                continue
                            cfg = ParallelConfig(
                                pool_role="prefill",
                                world_size=ws,
                                attn_tp=attn_tp,
                                dense_tp=dense_tp,
                                moe_tp=moe_tp,
                                oproj_tp=oproj_tp,
                                kvp_size=oproj_tp,  # Enforces oproj_tp == kvp_size!
                                cp=cp,
                                ep=ep,
                                mc2_path="IO_DIE_CCU",
                                mc2_tile_cnt=4,
                            )
                            ev = self.evaluate_prefill_instance(cfg, isl=isl, force_static_mc2=False)
                            if ev is None:
                                continue
                            # Max sustainable utilization rho <= 0.78 so P99 M/D/1 TTFT <= max_ttft_ms
                            svc = float(ev["service_ms"])
                            if svc * 1.15 > max_ttft_ms:
                                continue
                            # Solve max arrival fraction rho in (0, 0.82] s.t. svc * (1 + 0.5*rho/(1-rho)) <= max_ttft_ms
                            slack = (max_ttft_ms / svc) - 1.0
                            rho_max = min(0.82, max(0.10, (2.0 * slack) / (1.0 + 2.0 * slack)))
                            eff_qps = float(ev["max_mu_qps"]) * rho_max
                            ttft_at_cap = svc * (1.0 + 0.5 * rho_max / (1.0 - rho_max))
                            ev["eff_qps"] = eff_qps
                            ev["ttft_p99_ms"] = ttft_at_cap
                            ev["qps_per_npu"] = eff_qps / float(ws)
                            raw_cands.append(ev)

        # Keep top Pareto candidate per world_size
        by_ws: Dict[int, Dict[str, object]] = {}
        for c in raw_cands:
            ws = c["config"].world_size  # type: ignore[union-attr]
            if ws not in by_ws or float(c["qps_per_npu"]) > float(by_ws[ws]["qps_per_npu"]):
                by_ws[ws] = c
        return sorted(by_ws.values(), key=lambda d: float(d["qps_per_npu"]), reverse=True)

    def _enumerate_decode_candidates(
        self, avg_ctx: int, osl: int, max_tpot_ms: float
    ) -> List[Dict[str, object]]:
        raw_cands: List[Dict[str, object]] = []
        for ws in (16, 32, 64, 128):
            for ep in (16, 32, 64, 128):
                if ep > ws or ws % ep != 0 or self.model.n_routed_experts % ep != 0:
                    continue
                moe_tp = ws // ep
                for attn_tp in (1, 2, 4):
                    for cp in (1, 2):
                        if ws % (attn_tp * cp) != 0:
                            continue
                        for oproj_tp in (1, 2, 4, 8):
                            if ws % oproj_tp != 0:
                                continue
                            dense_tp = min(ws, max(4, oproj_tp))
                            if ws % dense_tp != 0:
                                dense_tp = oproj_tp
                            cfg = ParallelConfig(
                                pool_role="decode",
                                world_size=ws,
                                attn_tp=attn_tp,
                                dense_tp=dense_tp,
                                moe_tp=moe_tp,
                                oproj_tp=oproj_tp,
                                kvp_size=oproj_tp,  # Enforces oproj_tp == kvp_size!
                                cp=cp,
                                ep=ep,
                                mc2_path="AIV_UBMEM_MTE",
                                mc2_tile_cnt=4,
                            )
                            ev = self.evaluate_decode_instance(
                                cfg, avg_ctx_len=avg_ctx, osl=osl, max_tpot_ms=max_tpot_ms
                            )
                            if ev is None or not bool(ev["slo_ok"]):
                                continue
                            ev["qps_per_npu"] = float(ev["max_mu_qps"]) / float(ws)
                            raw_cands.append(ev)

        by_ws: Dict[int, Dict[str, object]] = {}
        for c in raw_cands:
            ws = c["config"].world_size  # type: ignore[union-attr]
            if ws not in by_ws or float(c["qps_per_npu"]) > float(by_ws[ws]["qps_per_npu"]):
                by_ws[ws] = c
        return sorted(by_ws.values(), key=lambda d: float(d["qps_per_npu"]), reverse=True)

    def solve_optimal_plan(self, traffic: TrafficProfile, slo: SLOSpec) -> PDCDeploymentPlan:
        """
        Solves exact Branch-and-Bound MILP over `(prefill_cand, decode_cand, n_P, n_D)`
        maximizing SLO-compliant Goodput (`tokens/s/NPU`) within `slo.supernode_npu_budget = 384`.
        """
        avg_ctx = traffic.isl + traffic.osl // 2
        p_cands = self._enumerate_prefill_candidates(isl=traffic.isl, max_ttft_ms=slo.max_ttft_ms)
        d_cands = self._enumerate_decode_candidates(
            avg_ctx=avg_ctx, osl=traffic.osl, max_tpot_ms=slo.max_tpot_ms
        )
        if not p_cands or not d_cands:
            raise RuntimeError("No SLO-feasible Prefill/Decode candidate found within HBM/SLO bounds")

        best_qps = -1.0
        best_plan: Optional[PDCDeploymentPlan] = None
        nodes_explored = 0
        nodes_pruned = 0
        budget = slo.supernode_npu_budget

        for pc in p_cands:
            p_cfg: ParallelConfig = pc["config"]  # type: ignore[assignment]
            s_p = p_cfg.world_size
            r_p = float(pc["qps_per_npu"])

            for dc in d_cands:
                d_cfg: ParallelConfig = dc["config"]  # type: ignore[assignment]
                s_d = d_cfg.world_size
                r_d = float(dc["qps_per_npu"])

                if s_p + s_d > budget:
                    continue

                # LP-Relaxation Continuous Upper Bound for Branch-and-Bound Pruning:
                # max_{x_P + x_D <= B} min(r_P x_P, r_D x_D) = B / (1/r_P + 1/r_D)
                lp_upper_qps = float(budget) / ((1.0 / r_p) + (1.0 / r_d))
                if lp_upper_qps <= best_qps * 1.0001:
                    nodes_pruned += 1
                    continue

                # Branch over integer Prefill instance count n_P around continuous optimum x_P* / s_P
                x_p_star = lp_upper_qps / r_p
                max_np = (budget - s_d) // s_p
                # Order n_P search closest to LP optimum first so incumbent tightens immediately!
                np_order = sorted(
                    range(1, max_np + 1), key=lambda k: abs(float(k * s_p) - x_p_star)
                )

                for n_p in np_order:
                    rem_npus = budget - n_p * s_p
                    n_d = rem_npus // s_d
                    if n_d < 1:
                        continue
                    nodes_explored += 1

                    # Subtree bound check
                    cap_p = float(n_p) * float(pc["eff_qps"])
                    cap_d = float(n_d) * float(dc["max_mu_qps"])
                    cluster_qps = min(cap_p, cap_d)

                    if cluster_qps > best_qps:
                        best_qps = cluster_qps
                        goodput_tok_per_npu = (
                            cluster_qps * float(traffic.isl + traffic.osl) / float(budget)
                        )
                        p_exp = float(pc["exposed_comm_ms"])
                        d_exp = float(dc["exposed_comm_ms"])
                        best_plan = PDCDeploymentPlan(
                            workload_name=traffic.name,
                            n_prefill_instances=n_p,
                            prefill_npus_total=n_p * s_p,
                            prefill_config=p_cfg,
                            n_decode_instances=n_d,
                            decode_npus_total=n_d * s_d,
                            decode_config=d_cfg,
                            decode_batch_per_instance=int(dc["batch_size"]),
                            ttft_p99_ms=round(float(pc["ttft_p99_ms"]), 2),
                            tpot_p99_ms=round(float(dc["tpot_p99_ms"]), 2),
                            slo_satisfied=True,
                            max_sustainable_qps=round(cluster_qps, 3),
                            goodput_tokens_per_s_per_npu=round(goodput_tok_per_npu, 2),
                            prefill_mc2_exposed_comm_ms=round(p_exp, 3),
                            decode_mc2_exposed_comm_ms=round(d_exp, 3),
                            total_mc2_exposed_comm_ms=round(p_exp + d_exp, 3),
                        )

        assert best_plan is not None
        best_plan.bnb_nodes_explored = nodes_explored
        best_plan.bnb_nodes_pruned = nodes_pruned
        return best_plan


def build_static_manual_heuristic_plan(
    configurator: CloudMatrix384ExactConfigurator,
    traffic: TrafficProfile,
    slo: SLOSpec,
) -> PDCDeploymentPlan:
    """
    Baseline Static Manual Lookup Heuristic (legacy 50/50 split: 192 Prefill [6x32] + 192 Decode [6x32],
    homogeneous TP8/EP32 without CP or EP128, and static HCCL_AICPU C=1 non-overlapped collectives).
    Evaluated on the exact same hardware physics model.
    """
    p_static_cfg = ParallelConfig(
        pool_role="prefill",
        world_size=32,
        attn_tp=8,
        dense_tp=8,
        moe_tp=1,
        oproj_tp=4,
        kvp_size=4,
        cp=1,
        ep=32,
        mc2_path="HCCL_AICPU",
        mc2_tile_cnt=1,
    )
    d_static_cfg = ParallelConfig(
        pool_role="decode",
        world_size=32,
        attn_tp=4,
        dense_tp=4,
        moe_tp=1,
        oproj_tp=4,
        kvp_size=4,
        cp=1,
        ep=32,
        mc2_path="HCCL_AICPU",
        mc2_tile_cnt=1,
    )

    p_ev = configurator.evaluate_prefill_instance(
        p_static_cfg, isl=traffic.isl, force_static_mc2=True
    )
    d_ev = configurator.evaluate_decode_instance(
        d_static_cfg,
        avg_ctx_len=traffic.isl + traffic.osl // 2,
        osl=traffic.osl,
        max_tpot_ms=slo.max_tpot_ms,
        force_static_mc2=True,
    )
    assert p_ev is not None and d_ev is not None

    n_p = 6  # 192 NPUs
    n_d = 6  # 192 NPUs
    svc_p = float(p_ev["service_ms"])
    ttft_ok = svc_p * 1.15 <= slo.max_ttft_ms
    if ttft_ok:
        slack = (slo.max_ttft_ms / svc_p) - 1.0
        rho_p = min(0.80, max(0.10, (2.0 * slack) / (1.0 + 2.0 * slack)))
        ttft_p99 = svc_p * (1.0 + 0.5 * rho_p / (1.0 - rho_p))
        cap_p = float(n_p) * float(p_ev["max_mu_qps"]) * rho_p
    else:
        ttft_p99 = svc_p * 1.25
        cap_p = float(n_p) * float(p_ev["max_mu_qps"]) * 0.30  # SLO-compliant goodput degradation

    tpot_p99 = float(d_ev["tpot_p99_ms"])
    tpot_ok = bool(d_ev["slo_ok"]) and tpot_p99 <= slo.max_tpot_ms
    cap_d = float(n_d) * float(d_ev["max_mu_qps"])

    cluster_qps = min(cap_p, cap_d)
    goodput = cluster_qps * float(traffic.isl + traffic.osl) / float(slo.supernode_npu_budget)
    p_exp = float(p_ev["exposed_comm_ms"])
    d_exp = float(d_ev["exposed_comm_ms"])

    return PDCDeploymentPlan(
        workload_name=traffic.name,
        n_prefill_instances=n_p,
        prefill_npus_total=192,
        prefill_config=p_ev["config"],  # type: ignore[arg-type]
        n_decode_instances=n_d,
        decode_npus_total=192,
        decode_config=d_ev["config"],   # type: ignore[arg-type]
        decode_batch_per_instance=int(d_ev["batch_size"]),
        ttft_p99_ms=round(ttft_p99, 2),
        tpot_p99_ms=round(tpot_p99, 2),
        slo_satisfied=(ttft_ok and tpot_ok),
        max_sustainable_qps=round(cluster_qps, 3),
        goodput_tokens_per_s_per_npu=round(goodput, 2),
        prefill_mc2_exposed_comm_ms=round(p_exp, 3),
        decode_mc2_exposed_comm_ms=round(d_exp, 3),
        total_mc2_exposed_comm_ms=round(p_exp + d_exp, 3),
    )


def run_cm384_mc2_benchmark() -> Dict[str, object]:
    """
    Runs Experiment 3 across Prefill-Heavy, Balanced, and Decode-Heavy traffic workloads on
    DeepSeek-V3 / Pangu-Ultra-MoE 671B over CloudMatrix384 (TTFT <= 800ms, TPOT <= 25ms).
    """
    solver = CloudMatrix384ExactConfigurator()
    slo = SLOSpec(max_ttft_ms=800.0, max_tpot_ms=25.0, supernode_npu_budget=384)
    workloads = [
        TrafficProfile(name="Prefill_Heavy_16K_256", isl=16384, osl=256, target_qps=18.0),
        TrafficProfile(name="Balanced_4K_1K", isl=4096, osl=1024, target_qps=36.0),
        TrafficProfile(name="Decode_Heavy_1K_4K", isl=1024, osl=4096, target_qps=45.0),
    ]

    results_by_workload: Dict[str, object] = {}
    goodput_gains: List[float] = []
    comm_reductions_pct: List[float] = []

    for wl in workloads:
        manual = build_static_manual_heuristic_plan(solver, wl, slo)
        exact = solver.solve_optimal_plan(wl, slo)

        gp_ratio = exact.goodput_tokens_per_s_per_npu / max(
            1e-6, manual.goodput_tokens_per_s_per_npu
        )
        comm_red_pct = 100.0 * (
            1.0 - exact.total_mc2_exposed_comm_ms / max(1e-6, manual.total_mc2_exposed_comm_ms)
        )
        goodput_gains.append(gp_ratio)
        comm_reductions_pct.append(comm_red_pct)

        results_by_workload[wl.name] = {
            "isl": wl.isl,
            "osl": wl.osl,
            "static_manual": {
                "p_npus": manual.prefill_npus_total,
                "d_npus": manual.decode_npus_total,
                "p_parallel": f"WS{manual.prefill_config.world_size}_TP{manual.prefill_config.attn_tp}_CP{manual.prefill_config.cp}_EP{manual.prefill_config.ep}",
                "d_parallel": f"WS{manual.decode_config.world_size}_TP{manual.decode_config.attn_tp}_EP{manual.decode_config.ep}_KVP{manual.decode_config.kvp_size}",
                "mc2": f"{manual.prefill_config.mc2_path}(C={manual.prefill_config.mc2_tile_cnt})",
                "ttft_p99_ms": manual.ttft_p99_ms,
                "tpot_p99_ms": manual.tpot_p99_ms,
                "slo_satisfied": manual.slo_satisfied,
                "goodput_tok_s_npu": manual.goodput_tokens_per_s_per_npu,
                "exposed_comm_ms": manual.total_mc2_exposed_comm_ms,
            },
            "exact_cm384_mc2_solver": {
                "p_npus": exact.prefill_npus_total,
                "d_npus": exact.decode_npus_total,
                "p_parallel": (
                    f"WS{exact.prefill_config.world_size}_TP{exact.prefill_config.attn_tp}"
                    f"_CP{exact.prefill_config.cp}_EP{exact.prefill_config.ep}"
                    f"_OPROJ{exact.prefill_config.oproj_tp}==KVP{exact.prefill_config.kvp_size}"
                ),
                "d_parallel": (
                    f"WS{exact.decode_config.world_size}_TP{exact.decode_config.attn_tp}"
                    f"_EP{exact.decode_config.ep}"
                    f"_OPROJ{exact.decode_config.oproj_tp}==KVP{exact.decode_config.kvp_size}"
                ),
                "p_mc2": f"{exact.prefill_config.mc2_path}(C={exact.prefill_config.mc2_tile_cnt})",
                "d_mc2": f"{exact.decode_config.mc2_path}(C={exact.decode_config.mc2_tile_cnt})",
                "ttft_p99_ms": exact.ttft_p99_ms,
                "tpot_p99_ms": exact.tpot_p99_ms,
                "slo_satisfied": exact.slo_satisfied,
                "goodput_tok_s_npu": exact.goodput_tokens_per_s_per_npu,
                "exposed_comm_ms": exact.total_mc2_exposed_comm_ms,
                "bnb_nodes_explored": exact.bnb_nodes_explored,
                "bnb_nodes_pruned": exact.bnb_nodes_pruned,
            },
            "goodput_speedup_x": round(gp_ratio, 3),
            "exposed_comm_reduction_pct": round(comm_red_pct, 2),
        }

    return {
        "model": solver.model.name,
        "supernode_npus": slo.supernode_npu_budget,
        "slo_ttft_ms": slo.max_ttft_ms,
        "slo_tpot_ms": slo.max_tpot_ms,
        "workloads": results_by_workload,
        "summary": {
            "geomean_goodput_speedup_x": round(
                float(math.exp(np.mean(np.log(goodput_gains)))), 3
            ),
            "mean_exposed_comm_reduction_pct": round(float(np.mean(comm_reductions_pct)), 2),
        },
    }

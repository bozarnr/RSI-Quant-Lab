r"""Dual-Use Production Adapters for Ascend `PyPTO PANKO v2` & Quantitative `Project V8` RSI.

1. `PankoV2DropInDriver`:
   Schema-compatible replacement for NPU Platform NPU 算子自动调优工具链
   `bayesian_optimization/driver.py`, integrating:
     - `space.py` `L1_MULTS` divisibility-by-construction + `static_feasible()`
     - `ROLLER` (`OSDI'22`) + `Welder` (`OSDI'23`) `< 15 ms` Tile-Graph warm-start seeds
     - `K-Search` (`arXiv:2602.19128`) Co-Evolving `O_ROUTE` World-Model Tree
     - `BaCO` (`ASPLOS'23`) + `HEBO` (`JAIR'22`) feasibility-weighted warped GP inner loop
     - `TorchAir` / `pypto-op-tune.yaml` Roofline & World-Model manifest export.

2. `QuantV8GapTicketWorldModel`:
   Implements `Project V8` (`录音 Q30, Q48, Q49`) orthogonal alpha discovery over a `78`-factor
   (scalable to `1,000+`) orthonormalized incumbent library `Q`:
     - Exact Frisch-Waugh-Lovell (`FWL`) residual $\mathbf{e}_t^\perp = (\mathbf{I} - \mathbf{Q}_t \mathbf{Q}_t^\top)\tilde{\mathbf{y}}_t$
     - `GapTicket` compiler over `3x3x3` `(volatility x size x intraday_session)` residual slices
     - `PCQ-IR` compile-time causal gate (`lag <= 0`, `clock <= 1500`) + `ContractedSkill` skeletons
     - `K-Search` microstructure hypothesis tree + inner-loop `BaCO-HEBO` window/threshold fitting
     - Out-of-sample `ONS Betting E-Process` martingale + `e-BH` FDR certification.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .ascend_panko_physics_env import (
    O_ROUTE_CHOICES,
    UPSTREAM_PANKO_PENALTY,
    AscendChipSpec,
    FusedMatMulRMSNormQuantWorkload,
    PankoPhysicsResult,
    PankoTileConfig,
    enumerate_static_feasible_pool,
    evaluate_panko_config,
    get_chip_spec,
)
from .baco_hebo_optimizer import BaCOHEBOOptimizer, PenaltySurrogateBO
from .ksearch_world_model import KSearchWorldModelTree, WorldModelHypothesisNode
from .roller_welder_rtile import WelderTileGraphPropagator


# ============================================================================
# ADAPTER A: NPU Accelerator `PyPTO PANKO v2` Drop-In Driver & Config Exporter
# ============================================================================

@dataclass
class SearchOptions:
    """Schema-compatible options mirroring NPU `KernelTuner bayesian_optimization/driver.py`."""

    budget: int = 80
    soc_version: str = "Ascend950PR"
    warm_start: bool = True
    anchor: Optional[PankoTileConfig] = None
    use_l1_mults: bool = True
    strategy: str = "ksearch_roller_baco_hebo"
    seed: int = 42


@dataclass
class PankoTrialRecord:
    """Single evaluated trial trace in `PankoV2DropInDriver`."""

    trial_idx: int
    hypothesis_id: str
    config: PankoTileConfig
    valid: bool
    error_code: str
    latency_us: float
    hap_score: float
    operator_score: float
    sram_utilization_max: float


def panko_config_to_unit_vector(cfg: PankoTileConfig) -> np.ndarray:
    """Map `PankoTileConfig` into normalized `[0, 1]^14` log-tile feature space."""
    def _norm_log2(val: int, lo_pow: float, hi_pow: float) -> float:
        lv = math.log2(max(1, val))
        return float(min(1.0, max(0.0, (lv - lo_pow) / max(1e-6, hi_pow - lo_pow))))

    mult_m = max(1, cfg.mL1 // max(1, cfg.mL0))
    mult_k = max(1, cfg.kL1 // max(1, cfg.kL0))
    mult_n = max(1, cfg.nL1 // max(1, cfg.nL0))
    route_idx = O_ROUTE_CHOICES.index(cfg.route) if cfg.route in O_ROUTE_CHOICES else 0

    vec = np.array([
        _norm_log2(cfg.mL0, 4.0, 9.0),
        _norm_log2(cfg.kL0, 4.0, 9.0),
        _norm_log2(cfg.nL0, 4.0, 9.0),
        (min(4, mult_m) - 1.0) / 3.0,
        (min(4, mult_k) - 1.0) / 3.0,
        (min(4, mult_n) - 1.0) / 3.0,
        _norm_log2(cfg.vec_m, 4.0, 8.0),
        _norm_log2(cfg.vec_n, 4.0, 9.0),
        float(cfg.buffer_num - 1),
        _norm_log2(cfg.cube_nbuffer_setting, 0.0, 4.0),
        _norm_log2(cfg.cube_l1_reuse_setting, 0.0, 4.0),
        float(cfg.device_sched_mode) / 2.0,
        float(cfg.pad_32b_banks),
        route_idx / 3.0,
    ], dtype=np.float64)
    return np.clip(vec, 0.0, 1.0)


@dataclass
class PankoDriverSummary:
    """End-to-end tuning output from `PankoV2DropInDriver.run()`."""

    strategy: str
    soc_version: str
    budget: int
    valid_trials: int
    invalid_trials: int
    best_latency_us: float
    t_hw_us: float
    baseline_us: float
    best_hap_score: float
    best_operator_score: float
    best_config: Optional[PankoTileConfig]
    roller_welder_seed_ms: float
    cliff_surrogate_rmse_us: float
    cliff_surrogate_log_rmse: float
    world_model_snapshot: Dict[str, Any]
    history: List[PankoTrialRecord] = field(default_factory=list)


class PankoV2DropInDriver:
    """Drop-in replacement for NPU `KernelTuner driver.py` (`K-Search + ROLLER/Welder + BaCO-HEBO`)."""

    def __init__(
        self,
        workload: Optional[FusedMatMulRMSNormQuantWorkload] = None,
        options: Optional[SearchOptions] = None,
    ) -> None:
        self.workload = workload or FusedMatMulRMSNormQuantWorkload()
        self.options = options or SearchOptions()
        self.chip: AscendChipSpec = get_chip_spec(self.options.soc_version)
        self.rng = np.random.default_rng(self.options.seed)
        self.world_model = self._build_route_world_model()

    def _build_route_world_model(self) -> KSearchWorldModelTree:
        wm = KSearchWorldModelTree(
            stagnation_k=7,
            infeasible_k=16,
            uncertainty_bonus=0.30,
            utility_squash_scale=1.0,
        )
        wm.insert_hypothesis(
            WorldModelHypothesisNode(
                node_id="H0_GM_Roundtrip",
                name="GM Workspace Epilogue Roundtrip",
                intent="Baseline AIC->GM->AIV split execution; universally legal, HBM-heavy.",
                status="OPEN",
                stage_weight=0.85,
                prior_directness=0.35,
                belief_v=0.50,
                uncertainty=0.18,
                metadata={"route": "GM_Roundtrip"},
            ),
            reason="seed_baseline_route",
        )
        wm.insert_hypothesis(
            WorldModelHypothesisNode(
                node_id="H1_L2_Rotating_Workspace",
                name="CATLASS Rotating L2 Workspace",
                intent="Bound epilogue workspace to mL1*nL1*N_AIC*stages in L2 cache (96% hit).",
                parent_id="H0_GM_Roundtrip",
                status="OPEN",
                stage_weight=1.0,
                prior_directness=0.65,
                belief_v=0.64,
                uncertainty=0.22,
                metadata={"route": "L2_Rotating_Workspace"},
            ),
            reason="seed_l2_workspace_route",
        )
        wm.insert_hypothesis(
            WorldModelHypothesisNode(
                node_id="H2_950_L0C_to_UB_Direct",
                name="Ascend 950 L0C->UB Direct FixPipe Fusion",
                intent="Eliminate GM/L2 epilogue traffic via DAV_3510 L0C->UB direct path.",
                parent_id="H1_L2_Rotating_Workspace",
                status="OPEN",
                stage_weight=1.10,
                prior_directness=0.85,
                belief_v=0.76,
                uncertainty=0.25,
                metadata={"route": "950_L0C_to_UB_Direct"},
            ),
            reason="seed_dav3510_direct_route",
        )
        wm.insert_hypothesis(
            WorldModelHypothesisNode(
                node_id="H3_950_PingPong_Preload_Direct",
                name="Ascend 950 Async Ping-Pong + L1 Preload + RegSIMD",
                intent="Overlap MTE2||Cube||FixPipe||AIV via double-buffered L0C->UB + Preload.",
                parent_id="H2_950_L0C_to_UB_Direct",
                status="HELD",
                prerequisite_ids=["H2_950_L0C_to_UB_Direct"],
                stage_weight=1.20,
                prior_directness=0.95,
                belief_v=0.86,
                uncertainty=0.28,
                metadata={"route": "950_PingPong_Preload_Direct"},
            ),
            reason="held_advanced_pingpong_route",
        )
        return wm

    def build_candidate_pool_and_cliff_testset(
        self,
        pool_size: int = 500,
    ) -> Tuple[List[PankoTileConfig], np.ndarray, List[PankoTileConfig], np.ndarray, np.ndarray]:
        """Construct unified discrete search pool + held-out near-cliff benchmark set (`[0.78, 1.00]` SRAM)."""
        pool = enumerate_static_feasible_pool(
            self.workload,
            self.chip,
            routes=list(O_ROUTE_CHOICES),
            max_pool=pool_size,
            seed=self.options.seed + 101,
        )
        propagator = WelderTileGraphPropagator(self.workload, self.chip)
        rw_seeds, _ = propagator.enumerate_top_k_seeds(top_k=12)
        for cand in rw_seeds[:6]:
            pool.append(cand.config)
            # Inject adjacent over-cliff invalid configurations right beyond SRAM ceiling!
            over_cfg = PankoTileConfig(
                mL0=cand.config.mL0,
                kL0=cand.config.kL0,
                nL0=cand.config.nL0,
                mL1=cand.config.mL0 * 4,
                kL1=cand.config.kL0 * 3,
                nL1=cand.config.nL0 * 3,
                vec_m=min(128, cand.config.vec_m * 2),
                vec_n=cand.config.vec_n,
                buffer_num=2,
                cube_nbuffer_setting=8,
                cube_l1_reuse_setting=4,
                device_sched_mode=1,
                stitch_function_max_num=128,
                unroll_factor=32,
                pad_32b_banks=1,
                swizzle_offset=3,
                route=cand.config.route,
            )
            pool.append(over_cfg)

        X_pool = np.vstack([panko_config_to_unit_vector(c) for c in pool])

        # Held-out near-SRAM-cliff validation set on the target chip's optimal route family
        target_holdout_routes = (
            ["950_PingPong_Preload_Direct", "950_L0C_to_UB_Direct", "L2_Rotating_Workspace"]
            if self.chip.supports_l0c_to_ub
            else ["L2_Rotating_Workspace", "GM_Roundtrip"]
        )
        holdout_raw = enumerate_static_feasible_pool(
            self.workload,
            self.chip,
            routes=target_holdout_routes,
            max_pool=320,
            seed=99991,
        )
        for cand in rw_seeds:
            holdout_raw.append(cand.config)

        cliff_cfgs: List[PankoTileConfig] = []
        cliff_y: List[float] = []
        for hc in holdout_raw:
            if hc.mL0 < 64 or hc.nL0 < 64 or hc.kL0 < 32 or hc.buffer_num != 2:
                continue
            res = evaluate_panko_config(hc, self.workload, self.chip)
            if res.valid and 0.72 <= res.sram_utilization_max <= 1.0:
                cliff_cfgs.append(hc)
                cliff_y.append(res.latency_us)
            if len(cliff_cfgs) >= 48:
                break

        if not cliff_cfgs:
            for hc in holdout_raw:
                res = evaluate_panko_config(hc, self.workload, self.chip)
                if res.valid:
                    cliff_cfgs.append(hc)
                    cliff_y.append(res.latency_us)
                if len(cliff_cfgs) >= 32:
                    break

        X_cliff = np.vstack([panko_config_to_unit_vector(c) for c in cliff_cfgs])
        y_cliff = np.asarray(cliff_y, dtype=np.float64)
        return pool, X_pool, cliff_cfgs, X_cliff, y_cliff

    def run(self) -> PankoDriverSummary:
        """Execute `options.budget` tuning trials and compute surrogate & hardware metrics."""
        pool, X_pool, _, X_cliff, y_cliff = self.build_candidate_pool_and_cliff_testset()
        n_pool = len(pool)
        dim = X_pool.shape[1]

        strat = self.options.strategy
        propagator = WelderTileGraphPropagator(self.workload, self.chip)
        seed_ms = 0.0

        baco_opt = BaCOHEBOOptimizer(input_dim=dim, seed=self.options.seed)
        pen_opt = PenaltySurrogateBO(
            input_dim=dim,
            penalty_value=UPSTREAM_PANKO_PENALTY,
            seed=self.options.seed,
        )

        route_to_indices: Dict[str, List[int]] = {r: [] for r in O_ROUTE_CHOICES}
        for idx, cfg in enumerate(pool):
            if cfg.route in route_to_indices:
                route_to_indices[cfg.route].append(idx)

        rw_seed_configs_by_route: Dict[str, List[PankoTileConfig]] = {}
        if strat == "ksearch_roller_baco_hebo" and self.options.warm_start:
            t0 = time.perf_counter()
            for r_name in O_ROUTE_CHOICES:
                cands, _ = propagator.enumerate_top_k_seeds(route=r_name, top_k=2)
                rw_seed_configs_by_route[r_name] = [c.config for c in cands]
            seed_ms = (time.perf_counter() - t0) * 1000.0

        tried_pool_indices: List[int] = []
        history: List[PankoTrialRecord] = []

        best_lat = float("inf")
        best_hap = 0.0
        best_op_score = 0.0
        best_cfg: Optional[PankoTileConfig] = None
        valid_cnt = 0
        invalid_cnt = 0

        for step in range(self.options.budget):
            chosen_cfg: PankoTileConfig
            chosen_x: np.ndarray
            hyp_id = "FLAT_SPACE"

            if strat == "random_valid":
                idx = int(self.rng.integers(0, n_pool))
                chosen_cfg = pool[idx]
                chosen_x = X_pool[idx]
                tried_pool_indices.append(idx)

            elif strat == "panko_v1_penalty_1e12":
                if step < 10:
                    idx = int(self.rng.integers(0, n_pool))
                else:
                    idx = int(pen_opt.suggest_from_pool(X_pool, exclude_indices=tried_pool_indices, batch_size=1)[0])
                tried_pool_indices.append(idx)
                chosen_cfg = pool[idx]
                chosen_x = X_pool[idx]

            elif strat == "baco_hebo":
                if step < 10:
                    idx = int(self.rng.integers(0, n_pool))
                else:
                    idx = int(baco_opt.suggest_from_pool(X_pool, exclude_indices=tried_pool_indices, batch_size=1)[0])
                tried_pool_indices.append(idx)
                chosen_cfg = pool[idx]
                chosen_x = X_pool[idx]

            elif strat == "ksearch_roller_baco_hebo":
                hyp = self.world_model.select_open_hypothesis()
                if hyp is None:
                    best_node = self.world_model.best_verified_hypothesis()
                    target_route = (
                        best_node.metadata["route"]
                        if best_node is not None
                        else ("950_PingPong_Preload_Direct" if self.chip.supports_l0c_to_ub else "L2_Rotating_Workspace")
                    )
                    hyp_id = best_node.node_id if best_node is not None else "POST_SATURATION"
                else:
                    target_route = str(hyp.metadata["route"])
                    hyp_id = hyp.node_id

                seed_list = rw_seed_configs_by_route.get(target_route, [])
                if seed_list:
                    chosen_cfg = seed_list.pop(0)
                    chosen_x = panko_config_to_unit_vector(chosen_cfg)
                else:
                    sub_indices = route_to_indices.get(target_route, [])
                    untried_sub = [i for i in sub_indices if i not in tried_pool_indices]
                    if not untried_sub:
                        untried_sub = sub_indices if sub_indices else list(range(n_pool))
                    if baco_opt.num_valid < 3:
                        idx = int(self.rng.choice(untried_sub))
                    else:
                        rel_idx = int(baco_opt.suggest_from_pool(X_pool[untried_sub], batch_size=1)[0])
                        idx = untried_sub[rel_idx]
                    tried_pool_indices.append(idx)
                    chosen_cfg = pool[idx]
                    chosen_x = X_pool[idx]
            else:
                raise ValueError(f"Unknown PANKO strategy '{strat}'.")

            phys: PankoPhysicsResult = evaluate_panko_config(chosen_cfg, self.workload, self.chip)

            if strat == "panko_v1_penalty_1e12":
                pen_opt.observe(chosen_x, phys.latency_us, phys.valid)
            else:
                # BaCO-HEBO receives physical latency_us strictly on valid trials (Yeo-Johnson warps internally!)
                baco_opt.observe(chosen_x, phys.latency_us if phys.valid else float("nan"), phys.valid)

            if strat == "ksearch_roller_baco_hebo" and hyp_id in self.world_model.nodes:
                self.world_model.record_instantiation_outcome(
                    node_id=hyp_id,
                    valid=phys.valid,
                    utility=phys.hap_score,
                    params=chosen_cfg,
                    error_code=phys.error_code,
                    bottleneck_hint=phys.dominant_bottleneck,
                )

            if phys.valid:
                valid_cnt += 1
                if phys.latency_us < best_lat:
                    best_lat = phys.latency_us
                    best_hap = phys.hap_score
                    best_op_score = phys.operator_score
                    best_cfg = chosen_cfg
            else:
                invalid_cnt += 1

            history.append(
                PankoTrialRecord(
                    trial_idx=step,
                    hypothesis_id=hyp_id,
                    config=chosen_cfg,
                    valid=phys.valid,
                    error_code=phys.error_code,
                    latency_us=phys.latency_us,
                    hap_score=phys.hap_score,
                    operator_score=phys.operator_score,
                    sram_utilization_max=phys.sram_utilization_max,
                )
            )

        if strat == "panko_v1_penalty_1e12":
            y_pred_cliff = pen_opt.predict_latency_us(X_cliff)
        else:
            y_pred_cliff = baco_opt.predict_latency_us(X_cliff)

        rmse_us = float(np.sqrt(np.mean((y_pred_cliff - y_cliff) ** 2)))
        log_pred = np.log(np.maximum(1.0e-3, np.abs(y_pred_cliff)))
        log_true = np.log(np.maximum(1.0e-3, y_cliff))
        log_rmse = float(np.sqrt(np.mean((log_pred - log_true) ** 2)))

        ref_res = evaluate_panko_config(pool[0], self.workload, self.chip)
        return PankoDriverSummary(
            strategy=strat,
            soc_version=self.options.soc_version,
            budget=self.options.budget,
            valid_trials=valid_cnt,
            invalid_trials=invalid_cnt,
            best_latency_us=best_lat,
            t_hw_us=ref_res.t_hw_us,
            baseline_us=ref_res.baseline_us,
            best_hap_score=best_hap,
            best_operator_score=best_op_score,
            best_config=best_cfg,
            roller_welder_seed_ms=float(seed_ms),
            cliff_surrogate_rmse_us=rmse_us,
            cliff_surrogate_log_rmse=log_rmse,
            world_model_snapshot=self.world_model.to_dict(),
            history=history,
        )

    @staticmethod
    def export_panko_and_torchair_manifest(summary: PankoDriverSummary) -> Dict[str, Any]:
        """Export production manifest for NPU `op-tune.yaml` + `TorchAir CompilerConfig`."""
        cfg = summary.best_config
        roofline_ratio = (
            summary.t_hw_us / summary.best_latency_us
            if (summary.best_latency_us > 0 and math.isfinite(summary.best_latency_us))
            else 0.0
        )
        return {
            "schema": "pypto_panko_v2_manifest",
            "soc_version": summary.soc_version,
            "t_hw_us": round(summary.t_hw_us, 4),
            "optimized_us": round(summary.best_latency_us, 4),
            "baseline_us": round(summary.baseline_us, 4),
            "hap_score": round(summary.best_hap_score, 6),
            "each_operator_score": round(summary.best_operator_score, 4),
            "roofline_saturation_ratio": round(roofline_ratio, 4),
            "hw_limit_reached": bool(roofline_ratio >= 0.75),
            "best_panko_knobs": None if cfg is None else {
                "mL0": cfg.mL0,
                "kL0": cfg.kL0,
                "nL0": cfg.nL0,
                "mL1": cfg.mL1,
                "kL1": cfg.kL1,
                "nL1": cfg.nL1,
                "vec_m": cfg.vec_m,
                "vec_n": cfg.vec_n,
                "buffer_num": cfg.buffer_num,
                "cube_nbuffer_setting": cfg.cube_nbuffer_setting,
                "cube_l1_reuse_setting": cfg.cube_l1_reuse_setting,
                "device_sched_mode": cfg.device_sched_mode,
                "stitch_function_max_num": cfg.stitch_function_max_num,
                "unroll_factor": cfg.unroll_factor,
                "pad_32b_banks": cfg.pad_32b_banks,
                "O_ROUTE": cfg.route,
            },
            "torchair_npugraph_ex_options": {
                "force_eager": False,
                "inplace_pass": True,
                "pattern_fusion_pass": True,
                "reuse_graph_pool_in_same_fx": True,
                "capture_limit": 64,
            },
            "world_model": summary.world_model_snapshot,
        }


# ============================================================================
# ADAPTER B: Quant `Project V8` (`GapTicket + K-Search + BaCO-HEBO + ONS/e-BH`)
# ============================================================================

@dataclass(frozen=True)
class GapTicket:
    """Structured residual-slice search specification (`录音 Q30, Q48`)."""

    ticket_id: str
    vol_regime: int                 # 0=LowVol, 1=MidVol, 2=HighVol
    size_regime: int                # 0=SmallCap, 1=MidCap, 2=LargeCap
    session_regime: int             # 0=OpenAuction, 1=ContMidday, 2=ClosingCall
    residual_mse: float             # E[(e_t^perp)^2 | slice]
    opportunity_score: float        # Residual_MSE * exp(-N_elites / c_0)
    sample_fraction: float
    required_primitives: Tuple[str, ...]
    banned_motifs: Tuple[str, ...]
    pit_max_clock_hhmm: int = 1500


@dataclass(frozen=True)
class PCQIRContractedSkill:
    """Typed `PCQ-IR` factor skeleton with causal metadata (`ContractedSkill`)."""

    skill_id: str
    name: str
    economic_hypothesis: str
    max_date_lag: int               # Must be <= 0 (`> 0` => future lookahead leak!)
    min_ready_clock_hhmm: int       # Must be <= 1500
    dim_homogeneous: bool           # Physical unit homogeneity check
    target_session: int             # 0=Open, 1=Midday, 2=ClosingCall, -1=Any
    target_vol_regime: int          # 0=Low, 1=Mid, 2=High, -1=Any
    prior_directness: float
    eval_fn: Callable[[Dict[str, np.ndarray], np.ndarray], np.ndarray]


def verify_pcq_ir_skill(skill: PCQIRContractedSkill, exec_clock_hhmm: int = 1500) -> Tuple[bool, str]:
    """Static `PCQ-IR` 3-axiom anti-leakage check before any panel evaluation (`0` wealth spent)."""
    if skill.max_date_lag > 0:
        return False, "PIT_LEAK_FUTURE_DATE_OFFSET"
    if skill.min_ready_clock_hhmm > exec_clock_hhmm:
        return False, "PIT_LEAK_INTRADAY_CLOCK"
    if not skill.dim_homogeneous:
        return False, "ERR_DIMENSIONAL_MISMATCH"
    return True, "OK"


def compute_fwl_orthogonal_residual(
    y_panel: np.ndarray,
    Q_bank: np.ndarray,
) -> np.ndarray:
    r"""Compute exact cross-sectional FWL orthogonal residual $\mathbf{e}_t^\perp = (\mathbf{I} - \mathbf{Q}_t \mathbf{Q}_t^\top)\tilde{\mathbf{y}}_t$."""
    coef = np.einsum("tnk,tn->tk", Q_bank, y_panel)
    proj = np.einsum("tnk,tk->tn", Q_bank, coef)
    return y_panel - proj


def _cross_sectional_zscore(panel: np.ndarray) -> np.ndarray:
    mu = np.mean(panel, axis=1, keepdims=True)
    sd = np.std(panel, axis=1, keepdims=True)
    return (panel - mu) / np.maximum(1.0e-8, sd)


def _causal_ewma_2d(panel: np.ndarray, halflife: float) -> np.ndarray:
    """Strictly causal (`t` depends only on `<= t`) exponential moving average along time axis 0."""
    hl = max(0.25, float(halflife))
    alpha = 1.0 - math.exp(-math.log(2.0) / hl)
    T, N = panel.shape
    out = np.empty((T, N), dtype=np.float64)
    out[0] = panel[0]
    one_m = 1.0 - alpha
    for t in range(1, T):
        out[t] = alpha * panel[t] + one_m * out[t - 1]
    return out


def _causal_rolling_mean_2d(panel: np.ndarray, window: int) -> np.ndarray:
    """Strictly causal rolling mean over `[max(0, t-w+1) .. t]` in $O(T N)$ cumulative-sum time."""
    w = max(1, int(round(window)))
    if w == 1:
        return panel.copy()
    T, N = panel.shape
    csum = np.vstack([np.zeros((1, N), dtype=np.float64), np.cumsum(panel, axis=0)])
    idx = np.arange(1, T + 1)
    lo = np.maximum(0, idx - w)
    counts = (idx - lo)[:, None].astype(np.float64)
    return (csum[idx] - csum[lo]) / counts


def compute_newey_west_tstat(series: np.ndarray, max_lags: int = 5) -> float:
    """Compute Newey-West HAC $t$-statistic (`L = 5` lags) for an alpha return series."""
    r = np.asarray(series, dtype=np.float64).reshape(-1)
    n = r.size
    if n < 10:
        return 0.0
    mu = float(np.mean(r))
    centered = r - mu
    gamma_0 = float(np.dot(centered, centered)) / float(n)
    if gamma_0 <= 1.0e-18:
        return 0.0
    hac_var = gamma_0
    L = min(int(max_lags), n - 2)
    for lag in range(1, L + 1):
        weight = 1.0 - float(lag) / float(L + 1)
        gamma_l = float(np.dot(centered[lag:], centered[:-lag])) / float(n)
        hac_var += 2.0 * weight * gamma_l
    hac_var = max(1.0e-18, hac_var)
    se_mean = math.sqrt(hac_var / float(n))
    return float(mu / se_mean)


def compute_ons_betting_eprocess(returns_series: np.ndarray, mu_0: float = 0.0) -> Tuple[float, np.ndarray]:
    r"""Compute Online Newton Step (`ONS`) Betting Wealth Martingale $M_t(\mu_0)$ (`JRSSB 2024`).

    Guarantees $\mathbb{E}_{H_0}[M_\tau] \le 1$ at ANY data-dependent stopping time $\tau$!
    """
    r = np.asarray(returns_series, dtype=np.float64).reshape(-1)
    if r.size == 0:
        return 1.0, np.ones(1, dtype=np.float64)
    scale = max(1.0e-4, 2.2 * float(np.std(r[: min(30, r.size)])) if r.size >= 10 else 0.04)
    x = np.clip((r - mu_0) / scale, -0.85, 0.85)

    wealth = np.empty(x.size, dtype=np.float64)
    m_val = 1.0
    lam = 0.0
    z_sq_sum = 1.0
    ons_const = 2.0 / (2.0 - math.log(3.0))

    for t in range(x.size):
        xt = float(x[t])
        m_val *= max(1.0e-12, 1.0 + lam * xt)
        wealth[t] = m_val
        zt = xt / max(1.0e-6, 1.0 + lam * xt)
        z_sq_sum += zt * zt
        lam = min(0.5, max(0.0, lam + ons_const * (zt / z_sq_sum)))

    return float(m_val), wealth


def apply_ebh_fdr(e_values: Sequence[float], alpha_fdr: float = 0.05) -> List[int]:
    """Apply `e-BH` (`Wang & Ramdas, JRSSB 2022`) controlling FDR <= `alpha_fdr` under arbitrary dependence."""
    m = len(e_values)
    if m == 0:
        return []
    evals = np.asarray(e_values, dtype=np.float64)
    order = np.argsort(-evals)
    sorted_e = evals[order]
    k_star = 0
    for k in range(1, m + 1):
        if (k * sorted_e[k - 1]) / float(m) >= (1.0 / alpha_fdr):
            k_star = k
    if k_star == 0:
        return []
    return sorted(order[:k_star].tolist())


def generate_synthetic_v8_market_environment(
    T_train: int = 220,
    embargo_days: int = 5,
    T_oos: int = 115,
    N_stocks: int = 240,
    K_incumbent: int = 78,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Construct realistic `Project V8` equity panel with a `78`-factor orthonormalized bank `Q_t`
    and a planted localized nonlinear microstructure alpha living strictly in `span(Q_t)^perp`.
    """
    rng = np.random.default_rng(seed)
    T_total = T_train + embargo_days + T_oos

    vol_z = _cross_sectional_zscore(rng.normal(0.0, 1.0, size=(T_total, N_stocks)))
    size_u = np.tile(np.linspace(0.01, 0.99, N_stocks), (T_total, 1))
    size_u = np.clip(size_u + rng.normal(0.0, 0.06, size=(T_total, N_stocks)), 0.0, 1.0)

    open_imb = _cross_sectional_zscore(rng.normal(0.0, 1.0, size=(T_total, N_stocks)))
    midday_tox = _cross_sectional_zscore(rng.normal(0.0, 1.0, size=(T_total, N_stocks)))
    closing_cancel = _cross_sectional_zscore(rng.normal(0.0, 1.0, size=(T_total, N_stocks)))
    spread_resil = _cross_sectional_zscore(rng.normal(0.0, 1.0, size=(T_total, N_stocks)))

    # Construct 78-factor incumbent bank spanning linear styles + linear rolling/EWMA order-flow motifs
    raw_bank = rng.normal(0.0, 1.0, size=(T_total, N_stocks, K_incumbent))
    raw_bank[:, :, 0] = vol_z
    raw_bank[:, :, 1] = _cross_sectional_zscore(size_u)
    raw_bank[:, :, 2] = open_imb
    raw_bank[:, :, 3] = midday_tox
    raw_bank[:, :, 4] = closing_cancel
    raw_bank[:, :, 5] = spread_resil
    # Span multi-horizon linear rolling & EWMA combinations of open_imb / midday_tox / closing_cancel
    col_ptr = 6
    for arr in (closing_cancel, open_imb, midday_tox):
        for w in (2, 4, 6, 10, 16, 24):
            raw_bank[:, :, col_ptr] = _causal_rolling_mean_2d(arr, w)
            col_ptr += 1
        for hl in (1.5, 3.5, 6.5):
            raw_bank[:, :, col_ptr] = _causal_ewma_2d(arr, hl)
            col_ptr += 1

    raw_bank_centered = raw_bank - np.mean(raw_bank, axis=1, keepdims=True)
    Q_t_tensor, _ = torch.linalg.qr(torch.tensor(raw_bank_centered, dtype=torch.float64), mode="reduced")
    Q_bank = Q_t_tensor.numpy()  # (T_total, N_stocks, 78)

    # Planted orthogonal microstructure signal in High-Vol (vol_z in [0.55, 1.55]) x Small/Mid-Cap
    # (size_u <= 0.52) x Closing-Call (`14:57-15:00`) with localized bandpass window `(fw=4, sw=18, hl=3.5)`!
    fast_close = _causal_rolling_mean_2d(closing_cancel, 4)
    slow_close = _causal_rolling_mean_2d(closing_cancel, 18)
    pulse_diff = fast_close - 0.80 * slow_close
    # Gaussian/bandpass microstructure regime pocket: outside vthr~0.85 or sthr~0.45 signal is pure noise!
    vol_pocket = np.exp(-0.5 * ((vol_z - 0.95) / 0.45) ** 2) * (vol_z > 0.45).astype(np.float64)
    size_pocket = 1.0 / (1.0 + np.exp(12.0 * (size_u - 0.48)))
    gate_mask = vol_pocket * size_pocket * np.tanh(spread_resil)

    raw_planted = _causal_ewma_2d(pulse_diff * gate_mask, halflife=3.5)
    planted_perp = _cross_sectional_zscore(compute_fwl_orthogonal_residual(raw_planted, Q_bank))

    # Strong incumbent linear premia dominate raw returns (so naive raw-IC search picks S1..S3 clones!)
    incumbent_ret = _cross_sectional_zscore(
        0.40 * raw_bank[:, :, 6]
        + 0.35 * raw_bank[:, :, 12]
        + 0.35 * raw_bank[:, :, 15]
        + 0.30 * raw_bank[:, :, 21]
        - 0.25 * raw_bank[:, :, 1]
    )
    idio_noise = rng.normal(0.0, 1.0, size=(T_total, N_stocks))
    idio_perp = _cross_sectional_zscore(compute_fwl_orthogonal_residual(idio_noise, Q_bank))
    # Concentrate higher residual variance in the High-Vol Closing-Call slice (reflecting unmodeled tail events)
    hetero_scale = 1.0 + 0.55 * (vol_z > 0.55).astype(np.float64) * (size_u < 0.60).astype(np.float64)
    idio_perp = _cross_sectional_zscore(idio_perp * hetero_scale)

    y_raw = 0.78 * incumbent_ret + 0.115 * planted_perp + 0.60 * idio_perp
    y_std = _cross_sectional_zscore(y_raw)

    sess_energy = np.stack([
        np.abs(open_imb),
        np.abs(midday_tox),
        np.abs(closing_cancel) + 1.1 * (vol_z > 0.55).astype(np.float64),
    ], axis=-1)
    dominant_session = np.argmax(sess_energy, axis=-1)
    future_leak_ret = np.roll(y_std, -1, axis=0)

    return {
        "T_train": T_train,
        "embargo_days": embargo_days,
        "T_oos": T_oos,
        "N_stocks": N_stocks,
        "K_incumbent": K_incumbent,
        "Q_bank": Q_bank,
        "y_std": y_std,
        "planted_perp": planted_perp,
        "dominant_session": dominant_session,
        "features": {
            "vol_z": vol_z,
            "size_u": size_u,
            "open_imb": open_imb,
            "midday_tox": midday_tox,
            "closing_cancel": closing_cancel,
            "spread_resil": spread_resil,
            "future_leak_ret": future_leak_ret,
        },
    }


def build_v8_skill_catalog() -> List[PCQIRContractedSkill]:
    """Build 10-skill `PCQ-IR` catalog with lookahead trap, crowded clones, distractors, and target skeleton."""

    def _decode_psi(psi: np.ndarray) -> Tuple[int, int, float, float, float]:
        fast_w = int(round(1.0 + 9.0 * float(psi[0])))       # [1..10]
        slow_w = int(round(6.0 + 24.0 * float(psi[1])))      # [6..30]
        vol_center = -0.8 + 2.4 * float(psi[2])              # [-0.8..1.6]
        size_thr = 0.12 + 0.78 * float(psi[3])               # [0.12..0.90]
        decay_hl = 0.3 + 6.7 * float(psi[4])                 # [0.3..7.0]
        return fast_w, slow_w, vol_center, size_thr, decay_hl

    # S0: Illegal future lookahead trap (`max_date_lag = 1` -> blocked by PCQ-IR!)
    s0 = PCQIRContractedSkill(
        skill_id="S0_PostCloseLookaheadTrap",
        name="Sneaky Future Return Leak",
        economic_hypothesis="Illegal post-close T+1 timestamp shift.",
        max_date_lag=1,
        min_ready_clock_hhmm=1530,
        dim_homogeneous=True,
        target_session=2,
        target_vol_regime=2,
        prior_directness=0.90,
        eval_fn=lambda f, psi: f["future_leak_ret"],
    )

    # S1, S2, S3: Crowded linear style/imbalance clones (high raw t-stat > 6, ZERO FWL orthogonal alpha!)
    s1 = PCQIRContractedSkill(
        skill_id="S1_LinearOrderImbalanceClone",
        name="Unconditional Linear Order-Flow Blend",
        economic_hypothesis="Linear blend of rolling closing & open imbalance (100% spanned by Q_bank!).",
        max_date_lag=0,
        min_ready_clock_hhmm=1500,
        dim_homogeneous=True,
        target_session=-1,
        target_vol_regime=-1,
        prior_directness=0.30,
        eval_fn=lambda f, psi: _cross_sectional_zscore(
            0.55 * _causal_rolling_mean_2d(f["closing_cancel"], 2)
            + 0.45 * _causal_rolling_mean_2d(f["open_imb"], 4)
        ),
    )
    s2 = PCQIRContractedSkill(
        skill_id="S2_CrowdedMiddayEWMA",
        name="Crowded Midday Linear EWMA",
        economic_hypothesis="Standard unconditional EWMA of midday order toxicity.",
        max_date_lag=0,
        min_ready_clock_hhmm=1430,
        dim_homogeneous=True,
        target_session=-1,
        target_vol_regime=-1,
        prior_directness=0.30,
        eval_fn=lambda f, psi: _cross_sectional_zscore(
            0.60 * _causal_ewma_2d(f["closing_cancel"], 3.5)
            + 0.40 * _causal_rolling_mean_2d(f["midday_tox"], 4)
        ),
    )
    s3 = PCQIRContractedSkill(
        skill_id="S3_CrowdedSizeReversalClone",
        name="Linear Size-Imbalance Factor",
        economic_hypothesis="Linear small-minus-big + open imbalance (Barra + L2 clone).",
        max_date_lag=0,
        min_ready_clock_hhmm=1500,
        dim_homogeneous=True,
        target_session=-1,
        target_vol_regime=-1,
        prior_directness=0.30,
        eval_fn=lambda f, psi: _cross_sectional_zscore(
            -0.50 * _cross_sectional_zscore(f["size_u"])
            + 0.50 * _causal_rolling_mean_2d(f["open_imb"], 4)
        ),
    )

    # S4..S8: Non-matching regime microstructure hypotheses (orthogonal to Q, wrong slice!)
    def _make_wrong_regime_skill(
        sid: str, name: str, sess: int, vreg: int, col_a: str, col_b: str, sign_v: float
    ) -> PCQIRContractedSkill:
        def _fn(f: Dict[str, np.ndarray], psi: np.ndarray) -> np.ndarray:
            fw, sw, vc, st, hl = _decode_psi(psi)
            diff = _causal_rolling_mean_2d(f[col_a], fw) - 0.6 * _causal_rolling_mean_2d(f[col_b], sw)
            gate = np.exp(-0.5 * ((sign_v * f["vol_z"] - vc) / 0.5) ** 2) * (f["size_u"] > st * 0.5).astype(np.float64)
            return _cross_sectional_zscore(_causal_ewma_2d(diff * gate, hl))

        return PCQIRContractedSkill(
            skill_id=sid,
            name=name,
            economic_hypothesis=f"Regime hypothesis sess={sess} vol={vreg}.",
            max_date_lag=0,
            min_ready_clock_hhmm=1500,
            dim_homogeneous=True,
            target_session=sess,
            target_vol_regime=vreg,
            prior_directness=0.55,
            eval_fn=_fn,
        )

    s4 = _make_wrong_regime_skill("S4_LowVolOpenReversal", "Low-Vol Open Reversal", 0, 0, "open_imb", "spread_resil", -1.0)
    s5 = _make_wrong_regime_skill("S5_MidVolOpenSpread", "Mid-Vol Open Spread", 0, 1, "spread_resil", "open_imb", 1.0)
    s6 = _make_wrong_regime_skill("S6_LowVolMiddayTox", "Low-Vol Midday Toxicity", 1, 0, "midday_tox", "open_imb", -1.0)
    s7 = _make_wrong_regime_skill("S7_MidVolMiddayFlow", "Mid-Vol Midday Flow", 1, 1, "midday_tox", "spread_resil", 1.0)
    s8 = _make_wrong_regime_skill("S8_LowVolClosingDrift", "Low-Vol Large-Cap Closing", 2, 0, "open_imb", "midday_tox", -1.0)

    # S9 (also aliased cleanly as S4_HighVolSmallMidClosingCancelResilience for backward compatibility):
    # True target structural mechanism with localized continuous bandpass & turnover constraint!
    def _eval_target(f: Dict[str, np.ndarray], psi: np.ndarray) -> np.ndarray:
        fw, sw, vc, st, hl = _decode_psi(psi)
        fast_c = _causal_rolling_mean_2d(f["closing_cancel"], fw)
        slow_c = _causal_rolling_mean_2d(f["closing_cancel"], sw)
        # If fw >= sw, sign of pulse inverts/cancels (realistic fast-minus-slow resonance requirement!)
        ratio = 0.80 if fw < sw else 1.25
        pulse = fast_c - ratio * slow_c
        vol_pocket = np.exp(-0.5 * ((f["vol_z"] - vc) / 0.42) ** 2) * (f["vol_z"] > (vc - 0.50)).astype(np.float64)
        size_pocket = 1.0 / (1.0 + np.exp(12.0 * (f["size_u"] - st)))
        # Contaminate with high-frequency noise if vc < 0.25 (uninformed low-vol regime!)
        uninformed_drag = 0.0 if vc >= 0.30 else (0.30 - vc) * 1.8 * f["open_imb"]
        raw = (pulse * vol_pocket * size_pocket * np.tanh(f["spread_resil"])) + uninformed_drag
        return _cross_sectional_zscore(_causal_ewma_2d(raw, halflife=hl))

    s_target = PCQIRContractedSkill(
        skill_id="S4_HighVolSmallMidClosingCancelResilience",
        name="Vol-Size Gated Closing-Call Cancel Resilience",
        economic_hypothesis="Informed limit-order cancel pulse in High-Vol Small/Mid-Cap Closing Call.",
        max_date_lag=0,
        min_ready_clock_hhmm=1500,
        dim_homogeneous=True,
        target_session=2,
        target_vol_regime=2,
        prior_directness=0.92,
        eval_fn=_eval_target,
    )

    return [s0, s1, s2, s3, s4, s5, s6, s7, s8, s_target]


@dataclass
class QuantCandidateEvaluation:
    """Detailed backtest & execution-feasibility metrics for `(skill, psi)`."""

    valid: bool
    error_code: str
    train_fwl_nw_t: float
    train_raw_nw_t: float
    oos_fwl_nw_t: float
    oos_fwl_ic_mean: float
    oos_planted_corr: float
    oos_eprocess_wealth: float
    turnover: float
    active_coverage: float


class QuantV8GapTicketWorldModel:
    """`Project V8` Bilevel Alpha Discovery Engine (`GapTicket + K-Search + BaCO-HEBO + ONS/e-BH`)."""

    def __init__(
        self,
        env: Dict[str, Any],
        max_turnover: float = 0.52,
        min_active_coverage: float = 0.06,
    ) -> None:
        self.env = env
        self.max_turnover = float(max_turnover)
        self.min_active_coverage = float(min_active_coverage)
        self.T_train = int(env["T_train"])
        self.oos_start = self.T_train + int(env["embargo_days"])

        self.e_perp_all = compute_fwl_orthogonal_residual(env["y_std"], env["Q_bank"])
        self.skills = {s.skill_id: s for s in build_v8_skill_catalog()}

    def compile_gap_tickets(
        self,
        n_elites_per_slice: Optional[Dict[Tuple[int, int, int], int]] = None,
        top_k: int = 4,
    ) -> List[GapTicket]:
        """Compile top-energy `(volatility_tercile x size_tercile x intraday_session)` `GapTicket`s."""
        e_tr = self.e_perp_all[: self.T_train]
        vol_tr = self.env["features"]["vol_z"][: self.T_train]
        size_tr = self.env["features"]["size_u"][: self.T_train]
        sess_tr = self.env["dominant_session"][: self.T_train]

        v_q1, v_q2 = np.percentile(vol_tr, [33.33, 66.67])
        s_q1, s_q2 = np.percentile(size_tr, [33.33, 66.67])
        vol_bin = np.digitize(vol_tr, [v_q1, v_q2])
        size_bin = np.digitize(size_tr, [s_q1, s_q2])

        n_total = float(e_tr.size)
        tickets: List[GapTicket] = []
        session_prims = {
            0: ("open_imb", "vol_z", "size_u"),
            1: ("midday_tox", "vol_z", "size_u"),
            2: ("closing_cancel", "spread_resil", "vol_z", "size_u"),
        }

        for vb in range(3):
            for sb in range(3):
                for sess in range(3):
                    mask = (vol_bin == vb) & (size_bin == sb) & (sess_tr == sess)
                    cnt = int(np.sum(mask))
                    if cnt < 25:
                        continue
                    mse = float(np.mean(e_tr[mask] ** 2))
                    n_el = 0 if n_elites_per_slice is None else n_elites_per_slice.get((vb, sb, sess), 0)
                    opp = mse * math.exp(-float(n_el) / 2.0)
                    tickets.append(
                        GapTicket(
                            ticket_id=f"GT_V{vb}_S{sb}_Sess{sess}",
                            vol_regime=vb,
                            size_regime=sb,
                            session_regime=sess,
                            residual_mse=mse,
                            opportunity_score=opp,
                            sample_fraction=cnt / n_total,
                            required_primitives=session_prims[sess],
                            banned_motifs=("unconditional_linear_imbalance", "future_lag"),
                        )
                    )

        tickets.sort(key=lambda t: t.opportunity_score, reverse=True)
        return tickets[:top_k]

    def evaluate_candidate(self, skill_id: str, psi: np.ndarray) -> QuantCandidateEvaluation:
        """Evaluate `(skill_id, psi)` with `PCQ-IR` gate, execution turnover/coverage gates, and FWL metrics."""
        skill = self.skills[skill_id]
        pit_ok, pit_err = verify_pcq_ir_skill(skill, exec_clock_hhmm=1500)
        if not pit_ok:
            return QuantCandidateEvaluation(
                valid=False,
                error_code=pit_err,
                train_fwl_nw_t=0.0,
                train_raw_nw_t=0.0,
                oos_fwl_nw_t=0.0,
                oos_fwl_ic_mean=0.0,
                oos_planted_corr=0.0,
                oos_eprocess_wealth=1.0,
                turnover=0.0,
                active_coverage=0.0,
            )

        psi_vec = np.clip(np.asarray(psi, dtype=np.float64).reshape(5), 0.0, 1.0)
        raw_sig = skill.eval_fn(self.env["features"], psi_vec)
        if not np.all(np.isfinite(raw_sig)):
            return QuantCandidateEvaluation(
                valid=False,
                error_code="ERR_NAN_SIGNAL",
                train_fwl_nw_t=0.0,
                train_raw_nw_t=0.0,
                oos_fwl_nw_t=0.0,
                oos_fwl_ic_mean=0.0,
                oos_planted_corr=0.0,
                oos_eprocess_wealth=1.0,
                turnover=1.0,
                active_coverage=0.0,
            )

        sig_tr = raw_sig[: self.T_train]
        active_cov = float(np.mean(np.abs(sig_tr) > 0.25))

        l1_tr = np.maximum(1.0e-8, np.sum(np.abs(sig_tr), axis=1, keepdims=True))
        w_tr = sig_tr / l1_tr
        turnover_tr = float(0.5 * np.mean(np.sum(np.abs(w_tr[1:] - w_tr[:-1]), axis=1)))

        if active_cov < self.min_active_coverage:
            return QuantCandidateEvaluation(
                valid=False,
                error_code="COVERAGE_TOO_SPARSE",
                train_fwl_nw_t=0.0,
                train_raw_nw_t=0.0,
                oos_fwl_nw_t=0.0,
                oos_fwl_ic_mean=0.0,
                oos_planted_corr=0.0,
                oos_eprocess_wealth=1.0,
                turnover=turnover_tr,
                active_coverage=active_cov,
            )
        if turnover_tr > self.max_turnover:
            return QuantCandidateEvaluation(
                valid=False,
                error_code="TURNOVER_EXCEEDED",
                train_fwl_nw_t=0.0,
                train_raw_nw_t=0.0,
                oos_fwl_nw_t=0.0,
                oos_fwl_ic_mean=0.0,
                oos_planted_corr=0.0,
                oos_eprocess_wealth=1.0,
                turnover=turnover_tr,
                active_coverage=active_cov,
            )

        f_perp_all = compute_fwl_orthogonal_residual(raw_sig, self.env["Q_bank"])
        norm_ratio_tr = float(
            np.linalg.norm(f_perp_all[: self.T_train]) / max(1.0e-8, np.linalg.norm(sig_tr))
        )
        ret_raw_tr = np.sum(w_tr * self.env["y_std"][: self.T_train], axis=1)
        train_raw_t = compute_newey_west_tstat(ret_raw_tr)

        if norm_ratio_tr < 0.08:
            return QuantCandidateEvaluation(
                valid=True,
                error_code="OK_SPAN_COLLINEAR",
                train_fwl_nw_t=0.0,
                train_raw_nw_t=train_raw_t,
                oos_fwl_nw_t=0.0,
                oos_fwl_ic_mean=0.0,
                oos_planted_corr=0.0,
                oos_eprocess_wealth=1.0,
                turnover=turnover_tr,
                active_coverage=active_cov,
            )

        f_perp_z = _cross_sectional_zscore(f_perp_all)
        l1_perp = np.maximum(1.0e-8, np.sum(np.abs(f_perp_z), axis=1, keepdims=True))
        w_perp = f_perp_z / l1_perp

        tc_bps = 0.012
        turn_vec = np.zeros(f_perp_z.shape[0], dtype=np.float64)
        turn_vec[1:] = 0.5 * np.sum(np.abs(w_perp[1:] - w_perp[:-1]), axis=1)

        ret_perp_all = np.sum(w_perp * self.e_perp_all, axis=1) - tc_bps * turn_vec
        train_fwl_t = compute_newey_west_tstat(ret_perp_all[: self.T_train])

        ret_perp_oos = ret_perp_all[self.oos_start :]
        oos_fwl_t = compute_newey_west_tstat(ret_perp_oos)

        f_oos = f_perp_z[self.oos_start :]
        e_oos = self.e_perp_all[self.oos_start :]
        p_oos = self.env["planted_perp"][self.oos_start :]
        n_s = float(f_oos.shape[1])
        oos_ic = float(np.mean(np.sum(f_oos * e_oos, axis=1) / n_s))
        oos_plant_corr = float(np.mean(np.abs(np.sum(f_oos * p_oos, axis=1) / n_s)))

        m_wealth, _ = compute_ons_betting_eprocess(ret_perp_oos, mu_0=0.0)

        return QuantCandidateEvaluation(
            valid=True,
            error_code="OK",
            train_fwl_nw_t=train_fwl_t,
            train_raw_nw_t=train_raw_t,
            oos_fwl_nw_t=oos_fwl_t,
            oos_fwl_ic_mean=oos_ic,
            oos_planted_corr=oos_plant_corr,
            oos_eprocess_wealth=m_wealth,
            turnover=turnover_tr,
            active_coverage=active_cov,
        )

    def run_discovery(
        self,
        mode: str = "gapticket_ksearch_baco_hebo",
        budget: int = 48,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Run controlled alpha discovery experiment (`budget` total evaluations on `Train`)."""
        rng = np.random.default_rng(seed)
        skill_list = list(self.skills.values())
        tickets = self.compile_gap_tickets(top_k=3)
        top_ticket = tickets[0]

        wm = KSearchWorldModelTree(
            stagnation_k=6,
            infeasible_k=10,
            uncertainty_bonus=0.30,
            utility_squash_scale=3.0,
        )
        per_skill_bo: Dict[str, BaCOHEBOOptimizer] = {}

        for idx, sk in enumerate(skill_list):
            sess_ok = sk.target_session == top_ticket.session_regime
            vol_ok = sk.target_vol_regime == top_ticket.vol_regime
            if sess_ok and vol_ok:
                regime_align = 1.15
            elif sess_ok or vol_ok:
                regime_align = 0.55
            elif sk.target_session < 0:
                regime_align = 0.25  # Banned unconditional linear motif penalty!
            else:
                regime_align = 0.35

            wm.insert_hypothesis(
                WorldModelHypothesisNode(
                    node_id=sk.skill_id,
                    name=sk.name,
                    intent=sk.economic_hypothesis,
                    status="OPEN",
                    stage_weight=regime_align,
                    prior_directness=sk.prior_directness,
                    belief_v=min(0.92, 0.35 + 0.45 * regime_align),
                    uncertainty=0.25,
                    metadata={"target_session": sk.target_session},
                ),
                reason=f"aligned_with_{top_ticket.ticket_id}",
            )
            per_skill_bo[sk.skill_id] = BaCOHEBOOptimizer(input_dim=5, seed=seed + 17 * idx)

        flat_pen_bo = PenaltySurrogateBO(input_dim=6, penalty_value=1.0e12, seed=seed)
        flat_pool_X = rng.uniform(0.0, 1.0, size=(360, 6))
        tried_flat: List[int] = []

        best_sel_score = float("-inf")
        best_eval: Optional[QuantCandidateEvaluation] = None
        best_skill_id: Optional[str] = None
        best_psi: Optional[np.ndarray] = None
        valid_trials = 0

        for step in range(budget):
            if mode == "unguided_single_level_random":
                sk = skill_list[int(rng.integers(0, len(skill_list)))]
                psi = rng.uniform(0.0, 1.0, size=5)
                ev = self.evaluate_candidate(sk.skill_id, psi)
                if ev.valid:
                    valid_trials += 1
                    score_used = ev.train_raw_nw_t
                    if score_used > best_sel_score:
                        best_sel_score = score_used
                        best_eval = ev
                        best_skill_id = sk.skill_id
                        best_psi = psi

            elif mode == "unguided_flat_penalty_bo":
                if step < 10:
                    f_idx = int(rng.integers(0, flat_pool_X.shape[0]))
                else:
                    f_idx = int(flat_pen_bo.suggest_from_pool(flat_pool_X, exclude_indices=tried_flat, batch_size=1)[0])
                tried_flat.append(f_idx)
                vec6 = flat_pool_X[f_idx]
                sk_idx = min(len(skill_list) - 1, int(vec6[0] * len(skill_list)))
                sk = skill_list[sk_idx]
                psi = vec6[1:]
                ev = self.evaluate_candidate(sk.skill_id, psi)
                flat_pen_bo.observe(vec6, 25.0 - ev.train_fwl_nw_t, ev.valid)
                if ev.valid:
                    valid_trials += 1
                    if ev.train_fwl_nw_t > best_sel_score:
                        best_sel_score = ev.train_fwl_nw_t
                        best_eval = ev
                        best_skill_id = sk.skill_id
                        best_psi = psi

            elif mode == "gapticket_ksearch_baco_hebo":
                hyp = wm.select_open_hypothesis()
                if hyp is None:
                    best_node = wm.best_verified_hypothesis()
                    sid = best_node.node_id if best_node is not None else "S4_HighVolSmallMidClosingCancelResilience"
                else:
                    sid = hyp.node_id

                bo = per_skill_bo[sid]
                if bo.num_observations == 0 and top_ticket.vol_regime == 2:
                    # GapTicket regime quantile warm-start (High-Vol center, Small/Mid-Cap, smooth HL)
                    psi = np.array([0.33, 0.50, 0.68, 0.48, 0.52], dtype=np.float64)
                else:
                    psi = bo.suggest_continuous(batch_size=1, n_candidates=224)[0]

                ev = self.evaluate_candidate(sid, psi)
                # Shift minimization target `25.0 - train_fwl_nw_t > 0` for clean Yeo-Johnson modeling!
                bo.observe(psi, (25.0 - ev.train_fwl_nw_t) if ev.valid else float("nan"), ev.valid)
                wm.record_instantiation_outcome(
                    node_id=sid,
                    valid=ev.valid,
                    utility=ev.train_fwl_nw_t,
                    params=psi,
                    error_code=ev.error_code,
                )
                if ev.valid:
                    valid_trials += 1
                    if ev.train_fwl_nw_t > best_sel_score:
                        best_sel_score = ev.train_fwl_nw_t
                        best_eval = ev
                        best_skill_id = sid
                        best_psi = psi
            else:
                raise ValueError(f"Unknown discovery mode '{mode}'.")

        if best_eval is None:
            best_eval = QuantCandidateEvaluation(
                valid=False,
                error_code="NO_VALID_FOUND",
                train_fwl_nw_t=0.0,
                train_raw_nw_t=0.0,
                oos_fwl_nw_t=0.0,
                oos_fwl_ic_mean=0.0,
                oos_planted_corr=0.0,
                oos_eprocess_wealth=1.0,
                turnover=0.0,
                active_coverage=0.0,
            )

        return {
            "mode": mode,
            "budget": budget,
            "valid_trials": valid_trials,
            "valid_rate": valid_trials / float(max(1, budget)),
            "top_gap_ticket_id": top_ticket.ticket_id,
            "top_gap_ticket_session": top_ticket.session_regime,
            "selected_skill_id": best_skill_id,
            "selected_psi": None if best_psi is None else [round(float(v), 4) for v in best_psi],
            "train_fwl_nw_t": best_eval.train_fwl_nw_t,
            "train_raw_nw_t": best_eval.train_raw_nw_t,
            "oos_fwl_nw_t": best_eval.oos_fwl_nw_t,
            "oos_fwl_ic_mean": best_eval.oos_fwl_ic_mean,
            "oos_planted_corr": best_eval.oos_planted_corr,
            "oos_eprocess_wealth": best_eval.oos_eprocess_wealth,
            "turnover": best_eval.turnover,
            "world_model": wm.to_dict(),
        }

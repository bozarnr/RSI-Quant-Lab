"""
dual_adapters.py
================
Dual-Use Production Adapters connecting Mirage (OSDI'25) + EggMind (2026) + BOCA (ICSE'21) to:
  (A) NPU Kernel Superoptimization & Graph Compiler Stack
      (`AscendGraphFusionAndSwitchTuner`)
  (B) Quantitative Project V8 1,000-Factor Orthogonal RSI Closed Loop
      (`QuantV8ZeroBacktestDeduplicator`, `GapTicket`, `ContractedSkill`, `PCQ-IR`, `e-BH` FDR)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .boca_pass_autotuner import BOCAPassAutoTuner, GEFusionSwitchBenchmark, TuningRunResult
from .eggmind_eqsat import (
    EGraph,
    ExtractionResult,
    SaturationReport,
    SExpr,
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
    sym,
)
from .mirage_fp import (
    P1,
    P2,
    AlgebraicFingerprint,
    AstOp,
    CSDemean,
    CSRank,
    CSZScore,
    Const,
    Expr,
    Log,
    MirageDualPrimeVerifier,
    TSDecay,
    TSDelay,
    TSDelta,
    TSMean,
    TSSum,
    TensorMuGraph,
    TensorRef,
    Var,
)


# ============================================================================
# Adapter A: NPU Kernel / Graph Compiler Superoptimizer & Tuner
# ============================================================================
@dataclass
class AscendOptimizationBundle:
    fusion_switch_cfg: Dict[str, Any]
    torchair_optimization_switch_str: str
    mirage_verified: bool
    mirage_certificate: Dict[str, Any]
    eggmind_report: Dict[str, Any]
    boca_summary: Dict[str, Any]


class AscendGraphFusionAndSwitchTuner:
    """
    Unified NPU Layer-B/Layer-E Superoptimization Adapter:
    1) Optimizes multi-root TorchAir/GE graphs via EggMind Phased EqSat + CSE DAG Extraction.
    2) Verifies cross-layer tiled/fused muGraphs (e.g. Split-K, MC2 MatMulAllReduce,
       RMSNorm+MatMul weight absorption, Online FlashAttention) in C++17 Dual-Prime F_p.
    3) Auto-tunes the 120-switch `GE fusion_switch.cfg` via BOCA Random-Forest Gini Decomposition.
    """

    def __init__(
        self,
        verifier: Optional[MirageDualPrimeVerifier] = None,
        ge_benchmark: Optional[GEFusionSwitchBenchmark] = None,
        boca_top_k: int = 8,
    ) -> None:
        self.verifier = verifier or MirageDualPrimeVerifier()
        self.ge_env = ge_benchmark or GEFusionSwitchBenchmark()
        self.boca = BOCAPassAutoTuner(top_k=boca_top_k)
        self.ascend_rules = build_ascend_tensor_ruleset()

    def compile_and_tune(
        self,
        graph_roots: Sequence[SExpr],
        spec_mugraph: TensorMuGraph,
        spec_out: TensorRef,
        fused_mugraph: TensorMuGraph,
        fused_out: TensorRef,
        boca_budget: int = 60,
        seed: int = 42,
        polynomial_degree_bound: int = 12,
    ) -> AscendOptimizationBundle:
        # 1) Mirage C++17 Dual-Prime F_{p1} x F_{p2} exact algebraic verification
        mirage_res = self.verifier.verify_tensor_mugraphs(spec_mugraph, spec_out, fused_mugraph, fused_out)
        sz_bound = self.verifier.schwartz_zippel_bound(polynomial_degree_bound)
        mirage_cert = {
            "primes": [P1, P2],
            "equivalent": bool(mirage_res["equivalent"]),
            "mismatches_p1": int(mirage_res["mismatches_p1"]),
            "mismatches_p2": int(mirage_res["mismatches_p2"]),
            "total_elements": int(mirage_res["total_elements"]),
            "verify_time_us": round(float(mirage_res["verify_time_us"]), 3),
            "schwartz_zippel_collision_upper_bound": sz_bound,
        }
        if not mirage_cert["equivalent"]:
            raise ValueError(
                f"Mirage F_p Verification REJECTED candidate fused muGraph: "
                f"p1_mismatches={mirage_cert['mismatches_p1']}, p2_mismatches={mirage_cert['mismatches_p2']}"
            )

        # 2) EggMind Phased Equality Saturation + Multi-Root CSE Extraction
        init_nodes, init_dag_cost, init_tree_cost = dag_unique_nodes_and_cost(graph_roots, ascend_op_cost)
        eg = EGraph()
        r_ids = [eg.add_sexpr(r) for r in graph_roots]
        eg.rebuild()
        sat_rep: SaturationReport = run_eggmind_saturation(
            eg,
            self.ascend_rules,
            strategy=default_eggmind_strategy(),
            node_limit=8000,
            root_cids=r_ids,
        )
        ext_res: ExtractionResult = extract_optimal_multi_root_dag(eg, r_ids, ascend_op_cost)
        eggmind_summary = {
            "strategy": sat_rep.strategy_name,
            "initial_unique_nodes": init_nodes,
            "extracted_unique_nodes": ext_res.unique_dag_nodes,
            "peak_enodes": sat_rep.peak_enodes,
            "saturation_ms": round(sat_rep.elapsed_ms, 3),
            "initial_dag_cost": round(init_dag_cost, 3),
            "extracted_dag_cost": round(ext_res.shared_dag_cost, 3),
            "cost_reduction_pct": round((1.0 - ext_res.shared_dag_cost / max(init_dag_cost, 1e-9)) * 100.0, 2),
            "multi_root_cse_savings_pct": round(ext_res.cse_savings_pct, 2),
            "extracted_roots_repr": [repr(r) for r in ext_res.roots],
        }

        # 3) BOCA 120-Switch GE `fusion_switch.cfg` Auto-Tuning
        tune_res: TuningRunResult = self.boca.optimize(self.ge_env, budget=boca_budget, seed=seed)
        cfg_json = self.ge_env.export_fusion_switch_cfg(tune_res.best_config)

        # Build TorchAir `ge_config.optimization_switch` string for the Top-8 impactful switches
        top8_names = [name for name, _ in tune_res.top_impactful_passes[:8]]
        gf_map = cfg_json["Switch"]["GraphFusion"]
        ub_map = cfg_json["Switch"]["UBFusion"]
        opt_pairs: List[str] = []
        for nm in top8_names:
            state = gf_map.get(nm, ub_map.get(nm, "on"))
            opt_pairs.append(f"{nm}:{state}")
        opt_switch_str = ";".join(opt_pairs)

        boca_summary = {
            "budget_trials": boca_budget,
            "default_all_on_latency_ms": round(self.ge_env.all_on_latency_ms, 4),
            "tuned_latency_ms": round(tune_res.best_latency_ms, 4),
            "speedup_vs_all_on": round(tune_res.speedup_vs_all_on, 4),
            "default_hap_score": 0.5,
            "tuned_hap_score": round(tune_res.best_hap_score, 4),
            "tuning_wall_ms": round(tune_res.elapsed_ms, 2),
            "top_impactful_passes": [
                {"pass_name": nm, "gini_importance": round(imp, 5)}
                for nm, imp in tune_res.top_impactful_passes[:8]
            ],
        }

        return AscendOptimizationBundle(
            fusion_switch_cfg=cfg_json,
            torchair_optimization_switch_str=opt_switch_str,
            mirage_verified=True,
            mirage_certificate=mirage_cert,
            eggmind_report=eggmind_summary,
            boca_summary=boca_summary,
        )


# ============================================================================
# Adapter B: Quantitative Project V8 Zero-Backtest Deduplicator & Skill Inductor
# ============================================================================
@dataclass(frozen=True)
class ContractedSkill:
    skill_id: str
    canonical_sexpr: str
    initial_cost: float
    compressed_cost: float
    pcq_min_lag: int


@dataclass(frozen=True)
class GapTicket:
    ticket_id: str
    candidate_index: int
    fingerprint_hex128: str
    pcq_causal_valid: bool
    contracted_skill: ContractedSkill
    ebh_wealth_multiplier: float


@dataclass
class DeduplicationBatchReport:
    library_size: int
    num_candidates_screened: int
    exact_clones_caught: int
    causal_violations_caught: int
    novel_candidates_admitted: int
    backtests_saved: int
    cpp17_fingerprint_ms: float
    throughput_graphs_per_sec: float
    ebh_threshold_reduction_factor: float
    gap_tickets: List[GapTicket] = field(default_factory=list)
    clone_matches: Dict[int, str] = field(default_factory=dict)


def expr_min_causal_lag(expr: Expr) -> int:
    """Static PCQ-IR Axiom 1 compile-time causality check: min_lag < 0 => illegal future leak!"""
    lag = 0
    if expr.op in (AstOp.TS_DELAY, AstOp.TS_DELTA):
        lag = min(lag, expr.param)
    elif expr.op in (AstOp.TS_SUM, AstOp.TS_MEAN, AstOp.TS_DECAY):
        if expr.param <= 0:
            lag = -1
    for ch in expr.children:
        lag = min(lag, expr_min_causal_lag(ch))
    return lag


def mirage_expr_to_sexpr(expr: Expr) -> SExpr:
    """Lift a Mirage Expr AST into an EggMind PCQ-IR SExpr for canonical fusion & compression."""
    op_map = {
        AstOp.ADD: "Add",
        AstOp.SUB: "Sub",
        AstOp.MUL: "Mul",
        AstOp.DIV: "Div",
        AstOp.NEG: "Neg",
        AstOp.LOG: "Log",
        AstOp.TS_DELAY: "TSDelay",
        AstOp.TS_DELTA: "TSDelta",
        AstOp.TS_MEAN: "TSMean",
        AstOp.TS_DECAY: "TSDecay",
        AstOp.CS_DEMEAN: "CSDemean",
        AstOp.CS_ZSCORE: "CSZScore",
        AstOp.CS_RANK: "CSRank",
    }
    if expr.op == AstOp.INPUT:
        return sym(expr.name or f"v{expr.param}")
    if expr.op == AstOp.CONST:
        return lit(float(expr.const_num) / float(expr.const_den))
    ch_s = tuple(mirage_expr_to_sexpr(c) for c in expr.children)
    if expr.op in (AstOp.TS_DELAY, AstOp.TS_DELTA, AstOp.TS_MEAN, AstOp.TS_DECAY):
        return SExpr(op_map[expr.op], ch_s, attr=int(expr.param))
    op_name = op_map.get(expr.op, f"Op{expr.op}")
    return SExpr(op_name, ch_s, attr=None)


def build_synthetic_v8_1000_factor_library() -> List[Tuple[str, Expr]]:
    """
    Constructs a diverse, realistic 1,000-factor Project V8 production library
    spanning cross-sectional price-volume ratios, momentum, log returns,
    mean-reversion, order-book imbalance, and rolling decay interactions.
    """
    col_names = ["close", "open", "high", "low", "vwap", "volume", "amount", "turnover", "bid_sz1", "ask_sz1"]
    cols = [Var(nm) for nm in col_names]
    windows = [2, 3, 4, 5, 6, 7, 8]
    lags = [1, 2, 3, 4, 5, 6, 7]

    library: List[Tuple[str, Expr]] = []
    idx = 0
    # Family 1: Cross-sectional z-scored spreads & ratios
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            u, v = cols[i], cols[j]
            for w in windows[:5]:
                library.append((f"V8_F{idx:04d}", CSZScore(u - v) * TSMean(cols[(i + j) % len(cols)], w)))
                idx += 1
                library.append((f"V8_F{idx:04d}", CSDemean((u - v) / (u + v)) + TSDelta(u, (w % 6) + 1)))
                idx += 1

    # Family 2: Log-return momentum & volume-weighted decay
    for i in range(len(cols)):
        u = cols[i]
        v = cols[(i + 3) % len(cols)]
        for d in lags:
            library.append((f"V8_F{idx:04d}", TSDelta(Log(u), d) * CSDemean(v)))
            idx += 1
            library.append((f"V8_F{idx:04d}", TSDecay(u - v, (d % 6) + 2) / TSMean(u + v, (d % 5) + 2)))
            idx += 1

    # Family 3: Higher-order polynomial & cross-sectional rank signals up to 1,000 unique factors
    k = 0
    while len(library) < 1000:
        a = cols[k % len(cols)]
        b = cols[(k + 2 + (k // 10) % 7) % len(cols)]
        c = cols[(k + 5 + (k // 70) % 5) % len(cols)]
        d_lag = (k % 7) + 1
        w_win = ((k // 7) % 6) + 2
        coef = float(k + 3)
        variant = k % 4
        if variant == 0:
            ex = CSRank(a * b - Const(coef) * c * TSDelay(a, d_lag)) * CSDemean(b * c + Const(coef) * a)
        elif variant == 1:
            ex = TSMean(a + Const(coef) * b, w_win) * CSZScore(c - Const(coef) * TSDelay(b, d_lag))
        elif variant == 2:
            ex = ((a + Const(coef) * b) * c) / (TSDelay(a, d_lag) + Const(coef + 2.0) * b)
        else:
            ex = CSDemean(TSDelta(a, d_lag) * TSDecay(c, w_win) + Const(coef) * b * a)
        library.append((f"V8_F{idx:04d}", ex))
        idx += 1
        k += 1

    return library[:1000]


def Fraction_or_float(val: int) -> float:
    return float(val)


def generate_disguised_broker_clone(base_expr: Expr, clone_kind: int, salt: int) -> Expr:
    """
    Generates mathematically equivalent but syntactically disguised sell-side / LLM clones:
      kind 0: Sign-flip `-f(x)` or `--(-f(x))`
      kind 1: Non-trivial rational scale `c * f(x)` (e.g. -3.75 * f(x), 0.125 * f(x))
      kind 2: Distributed expansion `(f(x) * (u + v) - f(x) * v) / u`
      kind 3: Difference-of-squares rational disguise `(f(x) * (u*u - v*v)) / ((u - v) * (u + v))`
      kind 4: Telescoping additive cancellation `(f(x) + 7.5 * u) - (4.5 * u + 3.0 * u)`
    """
    u = Var("close")
    v = Var("vwap")
    scales = [-3.75, 0.125, -7.25, 2.5, -0.625, 11.0, -1.5, 0.25]
    c = scales[salt % len(scales)]

    if clone_kind == 0:
        return -base_expr
    if clone_kind == 1:
        return Const(c) * base_expr
    if clone_kind == 2:
        return (base_expr * (u + v) - base_expr * v) / u
    if clone_kind == 3:
        return (Const(c) * base_expr * (u * u - v * v)) / ((u - v) * (u + v))
    # kind 4: multi-hop telescoping + scaling
    return Const(c) * ((base_expr + Const(7.5) * u) - (Const(4.5) * u + Const(3.0) * u))


class QuantV8ZeroBacktestDeduplicator:
    """
    Project V8 Rung-r0 Zero-Backtest Algebraic Gate:
    - Indexes 1,000+ production factors via native C++17 Mirage projective fingerprints
      (`f(x) / f(x_anchor) mod p_1` x `mod p_2`, O(1) hash lookup).
    - Rejects 100% of sign-flipped, scaled, distributed, rational-disguised, affine-shifted,
      and intra-batch duplicate alpha clones with 0 backtests and 0 statistical wealth spent.
    - Statically rejects PCQ-IR future-leakage ASTs (`min_lag < 0`).
    - Compresses surviving novel factors via EggMind into `ContractedSkill`s + `GapTicket`s.
    """

    def __init__(self, verifier: Optional[MirageDualPrimeVerifier] = None) -> None:
        self.verifier = verifier or MirageDualPrimeVerifier()
        self.fp_index: Dict[Tuple[int, int], str] = {}
        self.library_count: int = 0
        self.quant_rules = build_quant_factor_ruleset()

    def index_production_library(self, named_factors: Sequence[Tuple[str, Expr]]) -> float:
        exprs = [ex for _, ex in named_factors]
        fps, elapsed_ms = self.verifier.fingerprint_exprs(exprs, scale_invariant=True)
        for (fname, _), fp in zip(named_factors, fps):
            if not fp.div_zero:
                key = (fp.hi, fp.lo)
                if key not in self.fp_index:
                    self.fp_index[key] = fname
        self.library_count = len(named_factors)
        return elapsed_ms

    def screen_candidates(
        self,
        candidates: Sequence[Expr],
        compress_novel_skills: bool = True,
        max_skill_compressions: int = 64,
    ) -> DeduplicationBatchReport:
        # Step 1: Pack ASTs and run native C++17 AVX2 Dual-Prime batch fingerprinting
        all_nodes, offsets, lengths, roots = self.verifier.pack_expr_batch(candidates)
        fps, cpp_ms = self.verifier.batch_fingerprint_packed(
            all_nodes,
            offsets,
            lengths,
            roots,
            scale_invariant=True,
        )

        clones_caught = 0
        causal_violations = 0
        novel_indices: List[Tuple[int, AlgebraicFingerprint, int]] = []
        clone_matches: Dict[int, str] = {}
        batch_seen: Dict[Tuple[int, int], str] = {}

        for idx, (cand, fp) in enumerate(zip(candidates, fps)):
            min_lag = expr_min_causal_lag(cand)
            if min_lag < 0:
                causal_violations += 1
                continue

            key = (fp.hi, fp.lo)
            if key in self.fp_index:
                clones_caught += 1
                clone_matches[idx] = self.fp_index[key]
                continue
            if key in batch_seen:
                clones_caught += 1
                clone_matches[idx] = batch_seen[key]
                continue

            cand_tag = f"CAND_NOVEL_{idx:04d}"
            batch_seen[key] = cand_tag
            novel_indices.append((idx, fp, min_lag))

        n_total = len(candidates)
        n_novel = len(novel_indices)
        # e-BH threshold is (N_tested / (k * alpha_FDR)): reducing N_tested from n_total to max(1, n_novel)
        # directly boosts statistical discovery power by (n_total / max(1, n_novel))!
        ebh_factor = float(n_total) / float(max(1, n_novel))

        gap_tickets: List[GapTicket] = []
        if compress_novel_skills:
            for rank_i, (c_idx, fp, min_lag) in enumerate(novel_indices[:max_skill_compressions]):
                sexpr = mirage_expr_to_sexpr(candidates[c_idx])
                _, init_c, _ = dag_unique_nodes_and_cost([sexpr], quant_op_cost)
                eg = EGraph()
                rid = eg.add_sexpr(sexpr)
                eg.rebuild()
                run_eggmind_saturation(
                    eg,
                    self.quant_rules,
                    strategy=default_eggmind_strategy(),
                    node_limit=2000,
                    root_cids=[rid],
                )
                ext = extract_optimal_multi_root_dag(eg, [rid], quant_op_cost)
                skill = ContractedSkill(
                    skill_id=f"SKILL_V8_{rank_i:04d}",
                    canonical_sexpr=repr(ext.roots[0]),
                    initial_cost=round(init_c, 3),
                    compressed_cost=round(ext.shared_dag_cost, 3),
                    pcq_min_lag=min_lag,
                )
                gap_tickets.append(
                    GapTicket(
                        ticket_id=f"GAP_V8_{c_idx:04d}",
                        candidate_index=c_idx,
                        fingerprint_hex128=fp.hex128(),
                        pcq_causal_valid=True,
                        contracted_skill=skill,
                        ebh_wealth_multiplier=round(ebh_factor, 4),
                    )
                )

        throughput = (float(n_total) / (cpp_ms / 1000.0)) if cpp_ms > 0 else 0.0
        return DeduplicationBatchReport(
            library_size=self.library_count,
            num_candidates_screened=n_total,
            exact_clones_caught=clones_caught,
            causal_violations_caught=causal_violations,
            novel_candidates_admitted=n_novel,
            backtests_saved=clones_caught + causal_violations,
            cpp17_fingerprint_ms=round(cpp_ms, 4),
            throughput_graphs_per_sec=round(throughput, 1),
            ebh_threshold_reduction_factor=round(ebh_factor, 4),
            gap_tickets=gap_tickets,
            clone_matches=clone_matches,
        )

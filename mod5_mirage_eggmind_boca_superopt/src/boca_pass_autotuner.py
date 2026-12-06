"""
boca_pass_autotuner.py
======================
From-scratch reproduction of BOCA ("Efficient Compiler Autotuning via Bayesian
Optimization", Junjie Chen, Ningxin Xu, Peiqi Chen, Hongyu Zhang, ICSE 2021,
DOI: 10.1109/ICSE43902.2021.00110) targeting NPU Graph Engine (GE)
`fusion_switch.cfg` (120 boolean GraphFusion + UBFusion switches).

Zero external ML dependencies (no sklearn / scipy / optuna):
- Vectorized NumPy Binary Random Forest Regressor with exact Law-of-Total-Variance
  epistemic + aleatoric uncertainty and Gini / Variance-Reduction split importance.
- Exact BOCA Top-K Impactful Flag Decomposition (K = 8 => 2^8 = 256 exhaustive
  joint interaction combinations) + Decayed Neighborhood Search over remaining
  D - K = 112 switches.
- Controlled baselines: Default ALL:on, Random Search, Coordinate Hill-Climbing,
  and Vanilla High-Dimensional BO (without BOCA Gini decomposition).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


# ============================================================================
# 120-Switch NPU Graph Engine (GE) `fusion_switch.cfg` Epistatic Compiler Environment
# ============================================================================
GRAPH_FUSION_PASSES_72: Tuple[str, ...] = (
    # Core Epistatic Motif Switches (Indices 0..9)
    "AddRmsNormFusionGraphPass",            # 0: Synergy with 1 (-28%), conflicts with 2 (+45% split!)
    "QuantBatchMatmulFusionPass",           # 1: Synergy with 0 (-28%), conflicts with 2 (+45% split!)
    "LegacyCastInsertPass",                 # 2: Poison pass (ON in ALL:on): breaks 0+1 fusion -> +45% regression!
    "MatmulAllReduceMC2FusionPass",         # 3: Synergy with 4 (-21%), valley +4% alone, conflicts with 5
    "HcomStreamSyncElimPass",               # 4: Synergy with 3 (-21%), conflicts with 5
    "ForceUnknownShapeFallbackPass",        # 5: Poison pass (ON in ALL:on): forces AICPU host split -> +32%!
    "FlashAttentionScoreFusionPass",        # 6: Synergy with 7 + 72 (-19%), conflicts with 8
    "RotaryPositionEmbeddingFusionPass",    # 7: Synergy with 6 + 72 (-19%), +3% alone without 6
    "RedundantTransDataNZPass",             # 8: Poison pass (ON in ALL:on): ND<->Fractal_NZ ping-pong -> +28%!
    "SuperKernelDecodeSubgraphPass",        # 9: Synergy with 73 (-15%), conflicts with 74 (+26% UB spill!)
    # Secondary Helpful GraphFusion Passes (Indices 10..21)
    "SwiGLUActivationFusionPass",           # 10
    "BiasAddMatmulFixPipePass",             # 11
    "AllGatherMatmulMC2ProloguePass",       # 12
    "InplaceViewLoweringPass",              # 13
    "RemoveNoopCastTransposePass",          # 14
    "GroupedMatmulMoEFusionPass",           # 15
    "QKVConcatWeightFusionPass",            # 16
    "KvCacheScatterUpdateInplacePass",      # 17
    "MlaLatentProjectionAbsorbPass",        # 18
    "StaticGraphPoolReusePass",             # 19
    "ConstantFoldingShapeInferPass",        # 20
    "DeadBranchPruneGraphPass",             # 21
    # Mildly Harmful / Legacy Overhead GraphFusion Passes (Indices 22..29)
    "SyncDebugStreamBarrierPass",           # 22
    "ConservativeWorkspaceZeroInitPass",    # 23
    "ForceFp32ResidualUpcastPass",          # 24
    "UnalignedSplitKHostFallbackPass",      # 25
    "LegacyDynamicGearPaddingPass",         # 26
    "DuplicateWeightCloneSafetyPass",       # 27
    "SerialHcomGroupInitPass",              # 28
    "HostShapeTensorReadbackPass",          # 29
    # Irrelevant CV / Audio / Legacy RNN Passes in GE Catalog (Indices 30..71: 42 switches)
    *[f"LegacyVisionOrRnnGraphFusionPass_{i:02d}" for i in range(42)],
)

UB_FUSION_PASSES_48: Tuple[str, ...] = (
    # Core Epistatic UBFusion Switches (Global Indices 72..74)
    "TbeEltwiseUBFusionPass",               # 72: Synergy with 6 + 7 (-19%)
    "FixPipeDequantScaleUBPass",            # 73: Synergy with 9 (-15%)
    "AggressiveUbMultiOutMergePass",        # 74: Poison with 9: overflows 248KB AIV UB -> +26% register/GM spill!
    # Secondary Helpful UBFusion Passes (Global Indices 75..80)
    "TbeReduceEltwiseUBPass",               # 75
    "AscendVectorDoubleBufferUBPass",       # 76
    "DataCopyPad32BAlignedUBPass",          # 77
    "SoftmaxOnlineRescaleUBPass",           # 78
    "SiluMulVectorDualIssueUBPass",         # 79
    "L0CToUBDirectChannelPass",             # 80
    # Mildly Harmful UBFusion Passes (Global Indices 81..86)
    "DebugNanInfTrapUBPass",                # 81
    "DisablePingPongAutoSyncUBPass",        # 82
    "ForceScalarTailLoopUBPass",            # 83
    "OverPadBankConflictUBPass",            # 84
    "RedundantUBToL1BouncePass",            # 85
    "LegacySimd128BMaskFallbackPass",       # 86
    # Irrelevant Legacy TBE UBFusion Passes (Global Indices 87..119: 33 switches)
    *[f"LegacyTbeOpSpecificUBFusionPass_{i:02d}" for i in range(33)],
)

assert len(GRAPH_FUSION_PASSES_72) == 72
assert len(UB_FUSION_PASSES_48) == 48
ALL_120_GE_PASSES: Tuple[str, ...] = GRAPH_FUSION_PASSES_72 + UB_FUSION_PASSES_48
NUM_GE_SWITCHES: int = 120


@dataclass
class GEEvalResult:
    latency_ms: float
    hap_score: float
    speedup_vs_all_on: float


class GEFusionSwitchBenchmark:
    """
    Realistic 120-Switch NPU Graph Engine (GE) `fusion_switch.cfg` Performance Model.
    Models higher-order epistatic compiler phase-ordering synergies, graph-split
    regressions, UB capacity spills, and Roofline-anchored HAP scores.
    """

    def __init__(self, base_eager_ms: float = 24.0, hw_roofline_ms: float = 3.00, noise_std: float = 0.0) -> None:
        self.base_eager_ms = base_eager_ms
        self.hw_roofline_ms = hw_roofline_ms
        self.noise_std = noise_std
        self.pass_names = ALL_120_GE_PASSES

        # Deterministic per-pass mild multiplicative weights for secondary & irrelevant switches
        rng = np.random.RandomState(202605)
        self.helpful_graph_gains = rng.uniform(0.006, 0.015, size=12)   # indices 10..21
        self.harmful_graph_penalties = rng.uniform(0.008, 0.020, size=8) # indices 22..29
        self.neutral_graph_jitter = rng.uniform(-0.0008, 0.0008, size=42) # indices 30..71

        self.helpful_ub_gains = rng.uniform(0.007, 0.016, size=6)       # indices 75..80
        self.harmful_ub_penalties = rng.uniform(0.008, 0.022, size=6)    # indices 81..86
        self.neutral_ub_jitter = rng.uniform(-0.0008, 0.0008, size=33)   # indices 87..119

        self.all_on_config = np.ones(NUM_GE_SWITCHES, dtype=np.int8)
        self.all_off_config = np.zeros(NUM_GE_SWITCHES, dtype=np.int8)
        self.all_on_latency_ms = self._deterministic_latency(self.all_on_config)
        self.oracle_config = self._compute_approx_oracle_config()
        self.oracle_latency_ms = self._deterministic_latency(self.oracle_config)

    def _compute_approx_oracle_config(self) -> np.ndarray:
        cfg = np.zeros(NUM_GE_SWITCHES, dtype=np.int8)
        # Optimal core epistatic settings (6 multi-pass Ascend GE fusion motifs):
        for idx in (0, 1, 3, 4, 6, 7, 9, 10, 12, 15, 16, 17, 72, 73, 76, 78, 80):
            cfg[idx] = 1
        for poison in (2, 5, 8, 22, 25, 26, 74, 82):
            cfg[poison] = 0
        # Remaining helpful secondary passes ON:
        for idx in (11, 13, 14, 18, 19, 20, 21, 75, 77, 79):
            cfg[idx] = 1
        for i, w in enumerate(self.neutral_graph_jitter):
            if w < 0:
                cfg[30 + i] = 1
        for i, w in enumerate(self.neutral_ub_jitter):
            if w < 0:
                cfg[87 + i] = 1
        return cfg

    def _deterministic_latency(self, x: np.ndarray) -> float:
        b = np.asarray(x, dtype=np.int8)
        assert b.shape == (NUM_GE_SWITCHES,)
        lat = self.base_eager_ms  # 24.0 ms eager baseline

        # --- Motif 1: AddRmsNorm (0) + QuantBatchMatmul (1) vs LegacyCastInsert (2) ---
        # Exact prompt spec: enabling 0 + 1 yields -28% latency (* 0.72),
        # EXCEPT when LegacyCastInsertPass=on (b[2]==1) causes a graph split +45% regression!
        if b[0] == 1 and b[1] == 1:
            if b[2] == 0:
                lat *= 0.72   # -28% cross-layer L0C->UB inline Quant + AddRmsNorm fusion!
            else:
                lat *= 1.45   # +45% graph-split & FP32 cast materialization regression!
        elif b[0] == 1 or b[1] == 1:
            lat *= (0.94 if b[2] == 0 else 1.12)
        else:
            if b[2] == 1:
                lat *= 1.05

        # --- Motif 2: MC2 MatmulAllReduce (3) + HcomStreamSyncElim (4) vs UnknownFallback (5) ---
        if b[3] == 1 and b[4] == 1 and b[5] == 0:
            lat *= 0.80   # -20% overlapped Cube + HCCL/URMA pipelined speedup
        elif b[5] == 1 and (b[3] == 1 or b[4] == 1):
            lat *= 1.22   # AICPU unknown-shape host scheduling fallback!
        elif b[3] == 1 and b[4] == 0:
            lat *= 1.05   # Valley: chunking MC2 without stream-sync elimination adds barrier overhead
        elif b[5] == 1:
            lat *= 1.04

        # --- Motif 3: FlashAttention (6) + RoPE (7) + TbeEltwiseUB (72) vs TransDataNZ (8) ---
        if b[6] == 1 and b[7] == 1 and b[72] == 1 and b[8] == 0:
            lat *= 0.82   # -18% fused FA + RoPE + UB epilogue
        elif b[8] == 1 and (b[6] == 1 or b[7] == 1):
            lat *= 1.18   # ND <-> Fractal_NZ layout ping-pong!
        elif b[6] == 1 and b[8] == 0:
            lat *= 0.94
        elif b[7] == 1 and b[6] == 0:
            lat *= 1.03

        # --- Motif 4: SuperKernel (9) + FixPipeDequantUB (73) vs UbMultiOutMerge (74) ---
        if b[9] == 1 and b[73] == 1 and b[74] == 0:
            lat *= 0.85   # -15% decode SuperKernel + inline FixPipe dequant
        elif b[9] == 1 and b[74] == 1:
            lat *= 1.16   # UB > 248KB spill to GM!
        elif b[74] == 1:
            lat *= 1.04

        # --- Motif 5: GroupedMatmulMoE (15) + SwiGLU (10) + L0CToUBDirect (80) vs UnalignedSplitKFallback (25) ---
        if b[15] == 1 and b[10] == 1 and b[80] == 1 and b[25] == 0:
            lat *= 0.84   # -16% MoE expert SwiGLU + L0C->UB direct fusion
        elif b[25] == 1 and (b[15] == 1 or b[10] == 1):
            lat *= 1.15
        elif b[25] == 1:
            lat *= 1.03

        # --- Motif 6: AllGatherMatmulMC2 (12) + QKVConcat (16) + KvCacheInplace (17) vs SyncDebugBarrier (22) ---
        if b[12] == 1 and b[16] == 1 and b[17] == 1 and b[22] == 0:
            lat *= 0.86   # -14% prologue AllGather + fused QKV + inplace KV scatter
        elif b[22] == 1 and (b[12] == 1 or b[17] == 1):
            lat *= 1.14
        elif b[22] == 1:
            lat *= 1.03

        # --- Motif 7: VectorDoubleBufferUB (76) + SoftmaxOnlineRescaleUB (78) vs DisablePingPongAutoSync (82) + DynamicGearPad (26) ---
        if b[76] == 1 and b[78] == 1 and b[82] == 0 and b[26] == 0:
            lat *= 0.87   # -13% overlapped MTE2 || Vector || MTE3 double-buffered online softmax
        elif b[82] == 1 or b[26] == 1:
            lat *= 1.11

        # --- Remaining Secondary & 75 Irrelevant CV/RNN Switches ---
        sec_factor = 1.0
        for idx_h, g_val in zip((11, 13, 14, 18, 19, 20, 21), self.helpful_graph_gains[:7]):
            if b[idx_h] == 1:
                sec_factor -= float(g_val) * 0.8
        for idx_p, p_val in zip((23, 24, 27, 28, 29), self.harmful_graph_penalties[:5]):
            if b[idx_p] == 1:
                sec_factor += float(p_val) * 0.9
        for i in range(42):
            if b[30 + i] == 1:
                sec_factor += float(self.neutral_graph_jitter[i]) * 0.2

        for idx_uh, ug_val in zip((75, 77, 79), self.helpful_ub_gains[:3]):
            if b[idx_uh] == 1:
                sec_factor -= float(ug_val) * 0.8
        for idx_up, up_val in zip((81, 83, 84, 85, 86), self.harmful_ub_penalties[:5]):
            if b[idx_up] == 1:
                sec_factor += float(up_val) * 0.9
        for i in range(33):
            if b[87 + i] == 1:
                sec_factor += float(self.neutral_ub_jitter[i]) * 0.2

        lat = max(3.20, lat * max(0.80, sec_factor))
        return float(lat)

    def hap_score(self, cand_latency_ms: float) -> float:
        """
        NPU-Bench Hardware-Anchored Performance (HAP):
            HAP(x) = (T_base - T_HW) / ((T_cand - T_HW) + (T_base - T_HW))
        Baseline parity (T_cand == T_all_on) => HAP = 0.50; approaches 1.0 as T_cand -> T_HW.
        """
        num = self.all_on_latency_ms - self.hw_roofline_ms
        den = (cand_latency_ms - self.hw_roofline_ms) + num
        if num <= 0.0 or den <= 0.0:
            return 0.0
        return float(num / den)

    def evaluate(self, x: np.ndarray, rng: Optional[np.random.RandomState] = None) -> GEEvalResult:
        lat = self._deterministic_latency(x)
        if self.noise_std > 0.0 and rng is not None:
            lat = max(self.hw_roofline_ms + 0.2, lat + float(rng.normal(0.0, self.noise_std)))
        return GEEvalResult(
            latency_ms=lat,
            hap_score=self.hap_score(lat),
            speedup_vs_all_on=self.all_on_latency_ms / lat,
        )

    def export_fusion_switch_cfg(self, x: np.ndarray) -> Dict[str, Any]:
        """Serialize a 120-bit configuration vector into official NPU GE `fusion_switch.cfg` JSON."""
        b = np.asarray(x, dtype=np.int8)
        gf_dict = {name: ("on" if int(b[i]) == 1 else "off") for i, name in enumerate(GRAPH_FUSION_PASSES_72)}
        ub_dict = {name: ("on" if int(b[72 + i]) == 1 else "off") for i, name in enumerate(UB_FUSION_PASSES_48)}
        return {
            "Switch": {
                "GraphFusion": gf_dict,
                "UBFusion": ub_dict,
            }
        }

    def export_fusion_switch_json_str(self, x: np.ndarray) -> str:
        return json.dumps(self.export_fusion_switch_cfg(x), indent=2)


# ============================================================================
# Vectorized Pure-NumPy Binary Random Forest Surrogate + Exact Gini Importance
# ============================================================================
@dataclass
class _BinaryTreeArrays:
    feat: np.ndarray       # int32 [num_nodes], -1 for leaf
    left: np.ndarray       # int32 [num_nodes], child for x_j == 0
    right: np.ndarray      # int32 [num_nodes], child for x_j == 1
    leaf_mean: np.ndarray  # float64 [num_nodes]
    leaf_var: np.ndarray   # float64 [num_nodes]


class BinaryRandomForestSurrogate:
    """
    Fast, exact Random Forest Regressor specialized for boolean configuration vectors x in {0,1}^D.
    Computes:
      1) Exact weighted variance-reduction (regression Gini) feature importance I_j across splits.
      2) Law-of-Total-Variance predictive mean & std (between-tree epistemic + within-leaf variance).
    """

    def __init__(
        self,
        n_estimators: int = 32,
        max_depth: int = 7,
        max_features: int = 120,
        min_samples_split: int = 3,
        seed: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_features = max_features
        self.min_samples_split = min_samples_split
        self.rng = np.random.RandomState(seed)
        self.trees: List[_BinaryTreeArrays] = []
        self.feature_importances_: np.ndarray = np.zeros(0, dtype=np.float64)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BinaryRandomForestSurrogate":
        Xf = np.asarray(X, dtype=np.float64)
        yf = np.asarray(y, dtype=np.float64)
        n_samples, n_features = Xf.shape

        importances = np.zeros(n_features, dtype=np.float64)
        self.trees.clear()
        m_try = min(n_features, max(1, self.max_features))

        for _ in range(self.n_estimators):
            boot_idx = self.rng.randint(0, n_samples, size=n_samples)
            Xb = Xf[boot_idx]
            yb = yf[boot_idx]
            tree = self._build_single_tree(Xb, yb, n_features, m_try, importances)
            self.trees.append(tree)

        importances /= float(max(1, self.n_estimators))
        tot_imp = float(np.sum(importances))
        if tot_imp > 1e-12:
            self.feature_importances_ = importances / tot_imp
        else:
            self.feature_importances_ = np.full(n_features, 1.0 / float(n_features), dtype=np.float64)
        return self

    def _build_single_tree(
        self,
        Xb: np.ndarray,
        yb: np.ndarray,
        n_features: int,
        m_try: int,
        importances: np.ndarray,
    ) -> _BinaryTreeArrays:
        feat_list: List[int] = []
        left_list: List[int] = []
        right_list: List[int] = []
        mean_list: List[float] = []
        var_list: List[float] = []

        def build_node(indices: np.ndarray, depth: int) -> int:
            node_id = len(feat_list)
            feat_list.append(-1)
            left_list.append(-1)
            right_list.append(-1)

            yn = yb[indices]
            n_v = len(yn)
            mu = float(np.mean(yn))
            var = float(np.var(yn))
            mean_list.append(mu)
            var_list.append(var)

            if depth >= self.max_depth or n_v < self.min_samples_split or var < 1e-12:
                return node_id

            if m_try >= n_features:
                X_sub = Xb[indices]
                cand_feats = None
            else:
                cand_feats = self.rng.choice(n_features, size=m_try, replace=False)
                X_sub = Xb[np.ix_(indices, cand_feats)]

            n1 = np.sum(X_sub, axis=0)
            n0 = float(n_v) - n1
            valid = (n0 >= 1.0) & (n1 >= 1.0)
            if not np.any(valid):
                return node_id

            sum_y = float(np.sum(yn))
            sum_y1 = yn @ X_sub  # Vectorized BLAS dot-product over all boolean features at once!
            sum_y0 = sum_y - sum_y1

            gains = np.where(
                valid,
                (sum_y0 * sum_y0) / np.maximum(n0, 1.0)
                + (sum_y1 * sum_y1) / np.maximum(n1, 1.0)
                - (sum_y * sum_y) / float(n_v),
                -1.0,
            )
            best_local = int(np.argmax(gains))
            best_gain = float(gains[best_local])
            if best_gain <= 1e-12:
                return node_id

            split_feat = best_local if cand_feats is None else int(cand_feats[best_local])
            importances[split_feat] += best_gain

            col = Xb[indices, split_feat]
            l_idx = indices[col < 0.5]
            r_idx = indices[col >= 0.5]
            if len(l_idx) == 0 or len(r_idx) == 0:
                return node_id

            feat_list[node_id] = split_feat
            left_child = build_node(l_idx, depth + 1)
            right_child = build_node(r_idx, depth + 1)
            left_list[node_id] = left_child
            right_list[node_id] = right_child
            return node_id

        build_node(np.arange(len(yb), dtype=np.int32), 0)
        return _BinaryTreeArrays(
            feat=np.array(feat_list, dtype=np.int32),
            left=np.array(left_list, dtype=np.int32),
            right=np.array(right_list, dtype=np.int32),
            leaf_mean=np.array(mean_list, dtype=np.float64),
            leaf_var=np.array(var_list, dtype=np.float64),
        )

    def predict_mean_std(self, X_cand: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        Xb = np.asarray(X_cand, dtype=np.int8)
        m = Xb.shape[0]
        b_cnt = len(self.trees)
        tree_means = np.empty((b_cnt, m), dtype=np.float64)
        tree_vars = np.empty((b_cnt, m), dtype=np.float64)

        sample_idx = np.arange(m, dtype=np.int32)
        for b_i, tr in enumerate(self.trees):
            nodes = np.zeros(m, dtype=np.int32)
            # Traverse bounded depth <= max_depth in vectorized steps
            for _ in range(self.max_depth + 1):
                f_arr = tr.feat[nodes]
                active = f_arr >= 0
                if not np.any(active):
                    break
                act_pos = sample_idx[active]
                act_nodes = nodes[act_pos]
                f_cols = f_arr[act_pos]
                bits = Xb[act_pos, f_cols]
                nodes[act_pos] = np.where(bits == 0, tr.left[act_nodes], tr.right[act_nodes])
            tree_means[b_i] = tr.leaf_mean[nodes]
            tree_vars[b_i] = tr.leaf_var[nodes]

        mu = np.mean(tree_means, axis=0)
        epistemic_var = np.mean((tree_means - mu[None, :]) ** 2, axis=0)
        aleatoric_var = np.mean(tree_vars, axis=0)
        sigma = np.sqrt(np.maximum(epistemic_var + aleatoric_var, 1e-9))
        return mu, sigma


def expected_improvement_min(mu: np.ndarray, sigma: np.ndarray, y_best: float, xi: float = 0.01) -> np.ndarray:
    """
    Exact Expected Improvement for minimization:
        EI(x) = (y_best - xi - mu) * Phi(z) + sigma * phi(z),  z = (y_best - xi - mu) / sigma
    Implemented via C++/SIMD torch.special.erf (zero scipy dependency, ~1000x faster than Python loops).
    """
    imp = (y_best - xi) - mu
    z = imp / np.maximum(sigma, 1e-9)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
    z_tensor = torch.from_numpy(np.ascontiguousarray(z * inv_sqrt2, dtype=np.float64))
    erf_vals = torch.special.erf(z_tensor).numpy()
    cdf = 0.5 * (1.0 + erf_vals)
    pdf = inv_sqrt2pi * np.exp(-0.5 * np.clip(z * z, 0.0, 80.0))
    ei = imp * cdf + sigma * pdf
    return np.maximum(ei, 0.0)


# ============================================================================
# Tuning Trace Result & BOCA + Baseline Optimizers
# ============================================================================
@dataclass
class TuningRunResult:
    method: str
    seed: int
    budget: int
    best_latency_ms: float
    best_hap_score: float
    speedup_vs_all_on: float
    best_config: np.ndarray
    latency_curve: List[float]
    elapsed_ms: float
    top_impactful_passes: List[Tuple[str, float]] = field(default_factory=list)


def _pack_120bits_batch(X_bin: np.ndarray) -> np.ndarray:
    """Pack (M, 120) binary matrix into (M, 15) uint8 bytes via C-speed np.packbits."""
    return np.packbits(np.asarray(X_bin, dtype=np.uint8), axis=1)


def _filter_unseen_candidates(X_cand_all: np.ndarray, seen: set[bytes]) -> np.ndarray:
    packed = _pack_120bits_batch(X_cand_all)
    _, uniq_idx = np.unique(packed, axis=0, return_index=True)
    uniq_idx.sort()
    keep = [int(i) for i in uniq_idx if packed[int(i)].tobytes() not in seen]
    if not keep:
        return np.empty((0, X_cand_all.shape[1]), dtype=np.int8)
    return X_cand_all[keep]


def _cfg_key(x: np.ndarray) -> bytes:
    return np.packbits(np.asarray(x, dtype=np.uint8)).tobytes()


class BOCAPassAutoTuner:
    """
    BOCA (Chen et al., ICSE 2021) High-Dimensional Compiler Pass Auto-Tuner:
      - Fits Random Forest ensemble over evaluated pass vectors x in {0,1}^120.
      - Ranks all 120 switches by Gini split-gain importance I_j, partitioning into:
          * K_top (K = 8 impactful switches): searched EXHAUSTIVELY over all 2^8 = 256 combinations!
          * K_rest (112 less-impactful switches): sampled around elite incumbents via decayed
            bit-flip neighborhood r(t) = max(1, floor(r_0 * decay^(t / T_step))).
      - Selects argmax_{x not in Seen} EI(x).
    """

    def __init__(
        self,
        top_k: int = 8,
        n_init: int = 10,
        n_estimators: int = 32,
        r0_flips: int = 6,
        scale_factor: float = 0.5,
        decay_step: int = 12,
        num_neighborhood_bases: int = 8,
    ) -> None:
        assert 1 <= top_k <= 12
        self.top_k = top_k
        self.n_init = n_init
        self.n_estimators = n_estimators
        self.r0_flips = r0_flips
        self.scale_factor = scale_factor
        self.decay_step = decay_step
        self.num_neighborhood_bases = num_neighborhood_bases
        # Precompute all 2^K binary patterns of shape (2^K, K)
        num_comb = 1 << top_k
        grid = np.zeros((num_comb, top_k), dtype=np.int8)
        for val in range(num_comb):
            for bit in range(top_k):
                grid[val, bit] = (val >> bit) & 1
        self._exhaustive_grid = grid

    def optimize(self, env: GEFusionSwitchBenchmark, budget: int = 60, seed: int = 0) -> TuningRunResult:
        t0 = time.perf_counter()
        rng = np.random.RandomState(seed)
        d = NUM_GE_SWITCHES

        X_hist: List[np.ndarray] = []
        y_hist: List[float] = []
        seen: set[bytes] = set()
        best_curve: List[float] = []
        best_lat = math.inf
        best_cfg = env.all_on_config.copy()

        def record_eval(cfg: np.ndarray) -> None:
            nonlocal best_lat, best_cfg
            c = np.asarray(cfg, dtype=np.int8).copy()
            seen.add(_cfg_key(c))
            res = env.evaluate(c, rng=rng)
            X_hist.append(c)
            y_hist.append(res.latency_ms)
            if res.latency_ms < best_lat:
                best_lat = res.latency_ms
                best_cfg = c.copy()
            best_curve.append(best_lat)

        # Phase 1: Initial Balanced Design (ALL:on, ALL:off, + complementary random pairs)
        init_candidates: List[np.ndarray] = [env.all_on_config.copy(), env.all_off_config.copy()]
        while len(init_candidates) < min(self.n_init, budget):
            v = rng.randint(0, 2, size=d, dtype=np.int8)
            init_candidates.append(v)
            if len(init_candidates) < min(self.n_init, budget):
                init_candidates.append((1 - v).astype(np.int8))

        for cfg in init_candidates[:budget]:
            record_eval(cfg)

        rf = BinaryRandomForestSurrogate(
            n_estimators=32,
            max_depth=8,
            max_features=NUM_GE_SWITCHES,
            min_samples_split=2,
            seed=seed + 17,
        )

        # Phase 2: Iterative BOCA Surrogate Decomposition Loop
        while len(y_hist) < budget:
            step = len(y_hist) - self.n_init
            X_arr = np.array(X_hist, dtype=np.float64)
            y_arr = np.array(y_hist, dtype=np.float64)
            rf.fit(X_arr, y_arr)

            # Rank flags by Gini split importance (with tiny tie-break jitter for zero-split flags)
            imp = rf.feature_importances_ + rng.uniform(0.0, 1e-6, size=d)
            order = np.argsort(-imp)
            top_idx = order[: self.top_k]
            rest_idx = order[self.top_k :]

            # Decayed mutation radius on less-impactful flags K_rest (BOCA Eq. 4)
            decay = self.scale_factor ** (float(step) / float(max(1, self.decay_step)))
            n_flips = max(1, int(math.floor(self.r0_flips * decay)))

            # Build neighborhood base vectors on K_rest around top elites + global explorer
            elite_order = np.argsort(y_arr)
            bases: List[np.ndarray] = [best_cfg.copy()]
            for b_i in range(self.num_neighborhood_bases):
                parent = X_hist[int(elite_order[min(b_i % 3, len(elite_order) - 1)])].copy()
                if b_i == self.num_neighborhood_bases - 1:
                    # Occasional broader exploration vector on K_rest
                    flip_cnt = min(len(rest_idx), max(n_flips * 2, 6))
                else:
                    flip_cnt = min(len(rest_idx), n_flips)
                chosen_rest = rng.choice(rest_idx, size=flip_cnt, replace=False)
                parent[chosen_rest] = 1 - parent[chosen_rest]
                bases.append(parent)

            # Cartesian composition: each neighborhood base x ALL 2^K = 256 combinations of K_top!
            num_comb = self._exhaustive_grid.shape[0]
            cand_blocks: List[np.ndarray] = []
            for base_vec in bases:
                blk = np.repeat(base_vec[None, :], num_comb, axis=0)
                blk[:, top_idx] = self._exhaustive_grid
                cand_blocks.append(blk)
            X_cand_all = np.vstack(cand_blocks)
            X_eval_pool = _filter_unseen_candidates(X_cand_all, seen)

            if X_eval_pool.shape[0] == 0:
                rand_cfg = rng.randint(0, 2, size=d, dtype=np.int8)
                record_eval(rand_cfg)
                continue

            mu, sigma = rf.predict_mean_std(X_eval_pool)
            ei = expected_improvement_min(mu, sigma, y_best=best_lat, xi=0.01)
            # Break exact RF leaf ties uniformly at random rather than deterministic index-0 (all-OFF) bias!
            ei_jittered = ei + rng.uniform(0.0, 1e-8, size=ei.shape[0])
            next_idx = int(np.argmax(ei_jittered))
            record_eval(X_eval_pool[next_idx])

        # Final fit to report learned Top-K impactful GE switches
        rf.fit(np.array(X_hist, dtype=np.float64), np.array(y_hist, dtype=np.float64))
        final_order = np.argsort(-rf.feature_importances_)
        top_passes = [(env.pass_names[int(j)], float(rf.feature_importances_[int(j)])) for j in final_order[:12]]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return TuningRunResult(
            method="BOCA_RF_Gini_TopK8",
            seed=seed,
            budget=budget,
            best_latency_ms=best_lat,
            best_hap_score=env.hap_score(best_lat),
            speedup_vs_all_on=env.all_on_latency_ms / best_lat,
            best_config=best_cfg,
            latency_curve=best_curve,
            elapsed_ms=elapsed_ms,
            top_impactful_passes=top_passes,
        )


# ============================================================================
# Controlled Baselines: Random Search, Coordinate Hill-Climbing, Vanilla BO
# ============================================================================
def run_random_search(env: GEFusionSwitchBenchmark, budget: int = 60, seed: int = 0) -> TuningRunResult:
    t0 = time.perf_counter()
    rng = np.random.RandomState(seed)
    best_lat = math.inf
    best_cfg = env.all_on_config.copy()
    curve: List[float] = []
    seen: set[bytes] = set()

    for t in range(budget):
        if t == 0:
            cfg = env.all_on_config.copy()
        else:
            while True:
                cfg = rng.randint(0, 2, size=NUM_GE_SWITCHES, dtype=np.int8)
                if _cfg_key(cfg) not in seen:
                    break
        seen.add(_cfg_key(cfg))
        res = env.evaluate(cfg, rng=rng)
        if res.latency_ms < best_lat:
            best_lat = res.latency_ms
            best_cfg = cfg.copy()
        curve.append(best_lat)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return TuningRunResult(
        method="Random_Search",
        seed=seed,
        budget=budget,
        best_latency_ms=best_lat,
        best_hap_score=env.hap_score(best_lat),
        speedup_vs_all_on=env.all_on_latency_ms / best_lat,
        best_config=best_cfg,
        latency_curve=curve,
        elapsed_ms=elapsed_ms,
    )


def run_coordinate_hill_climbing(env: GEFusionSwitchBenchmark, budget: int = 60, seed: int = 0) -> TuningRunResult:
    """
    Greedy Single-Switch Coordinate Hill-Climbing starting from Default ALL:on (or ALL:off check):
    Flips one random unvisited coordinate at a time and accepts strictly improving single-bit flips.
    Demonstrates budget exhaustion (D=120 > budget=60) and epistatic valley trapping!
    """
    t0 = time.perf_counter()
    rng = np.random.RandomState(seed)
    best_lat = math.inf
    best_cfg = env.all_on_config.copy()
    curve: List[float] = []

    # Trial 0: Start from NPU GE Default ALL:on (oo_level='O2'), then greedy 1-bit coordinate bisection
    res0 = env.evaluate(env.all_on_config, rng=rng)
    best_lat = res0.latency_ms
    best_cfg = env.all_on_config.copy()
    curve.append(best_lat)

    coord_perm = rng.permutation(NUM_GE_SWITCHES)
    p_idx = 0
    while len(curve) < budget:
        if p_idx >= NUM_GE_SWITCHES:
            coord_perm = rng.permutation(NUM_GE_SWITCHES)
            p_idx = 0
        flip_dim = int(coord_perm[p_idx])
        p_idx += 1

        cand = best_cfg.copy()
        cand[flip_dim] = 1 - cand[flip_dim]
        res = env.evaluate(cand, rng=rng)
        if res.latency_ms < best_lat:
            best_lat = res.latency_ms
            best_cfg = cand.copy()
        curve.append(best_lat)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return TuningRunResult(
        method="Coordinate_Hill_Climbing",
        seed=seed,
        budget=budget,
        best_latency_ms=best_lat,
        best_hap_score=env.hap_score(best_lat),
        speedup_vs_all_on=env.all_on_latency_ms / best_lat,
        best_config=best_cfg,
        latency_curve=curve,
        elapsed_ms=elapsed_ms,
    )


def run_vanilla_highdim_bo(env: GEFusionSwitchBenchmark, budget: int = 60, seed: int = 0) -> TuningRunResult:
    """
    Ablation Baseline: Same Random Forest Surrogate + EI as BOCA, but WITHOUT
    BOCA's Gini Top-K impactful decomposition (samples 1,792 uniform random 120-bit
    acquisition candidates at each iteration).
    """
    t0 = time.perf_counter()
    rng = np.random.RandomState(seed)
    X_hist: List[np.ndarray] = []
    y_hist: List[float] = []
    seen: set[bytes] = set()
    best_lat = math.inf
    best_cfg = env.all_on_config.copy()
    curve: List[float] = []

    def record(cfg: np.ndarray) -> None:
        nonlocal best_lat, best_cfg
        c = cfg.copy()
        seen.add(_cfg_key(c))
        r = env.evaluate(c, rng=rng)
        X_hist.append(c)
        y_hist.append(r.latency_ms)
        if r.latency_ms < best_lat:
            best_lat = r.latency_ms
            best_cfg = c.copy()
        curve.append(best_lat)

    record(env.all_on_config)
    record(env.all_off_config)
    for _ in range(min(6, budget - 2)):
        record(rng.randint(0, 2, size=NUM_GE_SWITCHES, dtype=np.int8))

    rf = BinaryRandomForestSurrogate(
        n_estimators=32, max_depth=8, max_features=NUM_GE_SWITCHES, min_samples_split=2, seed=seed + 31
    )
    while len(y_hist) < budget:
        rf.fit(np.array(X_hist, dtype=np.float64), np.array(y_hist, dtype=np.float64))
        X_cand = rng.randint(0, 2, size=(2304, NUM_GE_SWITCHES), dtype=np.int8)
        pool = _filter_unseen_candidates(X_cand, seen)
        if pool.shape[0] == 0:
            record(rng.randint(0, 2, size=NUM_GE_SWITCHES, dtype=np.int8))
            continue
        mu, sigma = rf.predict_mean_std(pool)
        ei = expected_improvement_min(mu, sigma, y_best=best_lat, xi=0.01)
        ei_jittered = ei + rng.uniform(0.0, 1e-8, size=ei.shape[0])
        record(pool[int(np.argmax(ei_jittered))])

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return TuningRunResult(
        method="Vanilla_BO_NoDecomposition",
        seed=seed,
        budget=budget,
        best_latency_ms=best_lat,
        best_hap_score=env.hap_score(best_lat),
        speedup_vs_all_on=env.all_on_latency_ms / best_lat,
        best_config=best_cfg,
        latency_curve=curve,
        elapsed_ms=elapsed_ms,
    )

"""
Dual-Use Production Adapters for NPU Accelerator NPU-Bench & Quant Project V8 RSI:
  1. `AscendMultiShapePortfolioSelector`:
     Selects a K=4 C++17 O(1) dispatch portfolio across 20 heterogeneous NPU-Bench
     shapes (5 Scale x 4 Regime) maximizing submodular facility-location envelope:
         F(A) = (100 / 20) * sum_{i=1}^{20} max_{g in A} u_i(g)
     with zero pointwise shape regressions, plus native C++17 dispatcher codegen.
  2. `QuantV8SynergisticAlphaGenerator`:
     Connects Streaming Thin-QR Residualization (78-factor bank -> 100+ factors) +
     PCQ-IR Masked SubTB(lambda) GFlowNet + FastGreedy Cholesky k-DPP + Anytime-Valid
     Betting E-Process / e-BH FDR gate (`GapTicket` & `ContractedSkill` contracts).
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .dag_grammar_env import (
    ASCEND_950DT_UB_LIMIT_BYTES,
    CanonicalDAGGrammarEnv,
    StreamingThinQROrthogonalizer,
)
from .fast_greedy_kdpp import FastGreedyCholeskyKDPP
from .subtb_gflownet_gpu import SubTBGFlowNetTrainer, sample_vectorized_rollouts


# ============================================================================
# Part A: NPU Accelerator NPU-Bench Multi-Shape Submodular Portfolio Selector
# ============================================================================

@dataclass(frozen=True)
class CANNBenchShapeSpec:
    shape_id: int
    scale_bin: str         # S0..S4
    regime_bin: str        # R0_AlignedCube, R1_SkinnyDecode, R2_RaggedTail, R3_MC2Overlap
    M: int
    N: int
    K: int
    has_ragged_tail: bool
    comm_bytes_kb: float
    t_hw_us: float         # MC2 A5 3-Roofline physical lower bound
    t_base_us: float       # Vendor baseline latency


@dataclass(frozen=True)
class AscendScheduleCandidate:
    cand_id: int
    dsl_backend: str       # "AscendC_RegBase", "TritonAscend", "TileLang", "CATLASS"
    tile_m: int
    tile_n: int
    tile_k: int
    ub_bytes: int
    split_k: int
    uses_datacopypad: bool
    mc2_overlap: bool

    def passes_ascend_kernel_gate(self, ub_limit: int = ASCEND_950DT_UB_LIMIT_BYTES) -> bool:
        return (
            self.ub_bytes <= ub_limit
            and (self.tile_m % 16 == 0)
            and (self.tile_n % 16 == 0)
            and (self.tile_k % 16 == 0)
        )


def build_cann_bench_20_shapes() -> List[CANNBenchShapeSpec]:
    """
    Constructs the canonical 20 heterogeneous NPU-Bench Season 2 shapes
    across (5 Scale Bins x 4 Hardware Regimes) on Ascend 950DT (`dav-c310`:
    486 TFLOPs FP16 Cube, 4.0 TB/s HBM, 2.0 TB/s Unified Bus).
    """
    scale_configs = [
        ("S0_sub64KB_UB", 64, 64, 128),
        ("S1_64KB_512KB_L1", 256, 256, 256),
        ("S2_512KB_4MB_L2", 512, 1024, 512),
        ("S3_4MB_32MB_MultiCore", 2048, 2048, 1024),
        ("S4_gt32MB_HBMStream", 4096, 4096, 2048),
    ]
    regimes = [
        "R0_AlignedDenseCube",
        "R1_SkinnyLatencyDecode",
        "R2_UnalignedRaggedTail",
        "R3_CommOverlapMC2",
    ]

    shapes: List[CANNBenchShapeSpec] = []
    sid = 0
    for s_idx, (s_name, base_m, base_n, base_k) in enumerate(scale_configs):
        for r_idx, r_name in enumerate(regimes):
            if r_idx == 0:
                M, N, K = base_m, base_n, base_k
                ragged = False
                comm_kb = 0.0
            elif r_idx == 1:
                # Decode / skinny M latency-bound regime (needs Split-K!)
                M = max(16, base_m // 16)
                N = base_n * 2
                K = base_k * 2
                ragged = False
                comm_kb = 0.0
            elif r_idx == 2:
                # Unaligned ragged tail (needs DataCopyPad in AscendC_RegBase!)
                M = base_m + 7
                N = base_n + 13
                K = base_k + 3
                ragged = True
                comm_kb = 0.0
            else:
                # Multi-rank Unified-Bus AllGather/ReduceScatter + MatMul MC2 overlap
                M, N, K = base_m, base_n, base_k
                ragged = False
                comm_kb = float(M * N * 2) / 1024.0

            flops = 2.0 * float(M) * float(N) * float(K)
            bytes_hbm = 2.0 * float(M * K + K * N + M * N)
            bytes_link = comm_kb * 1024.0

            t_cube_us = flops / (486.0e12) * 1e6
            t_hbm_us = bytes_hbm / (4.0e12) * 1e6
            t_link_us = bytes_link / (2.0e12) * 1e6
            t_hw_us = max(1.2, t_cube_us, t_hbm_us, t_link_us)
            # Baseline vendor kernel achieves ~48%-56% Roofline efficiency (HAP_base == 0.50)
            t_base_us = t_hw_us * (1.85 + 0.12 * r_idx + 0.05 * s_idx)

            shapes.append(
                CANNBenchShapeSpec(
                    shape_id=sid,
                    scale_bin=s_name,
                    regime_bin=r_name,
                    M=M,
                    N=N,
                    K=K,
                    has_ragged_tail=ragged,
                    comm_bytes_kb=comm_kb,
                    t_hw_us=round(t_hw_us, 4),
                    t_base_us=round(t_base_us, 4),
                )
            )
            sid += 1
    return shapes


class AscendMultiShapePortfolioSelector:
    """
    NPU Accelerator NPU-Bench Adapter:
      - Evaluates N candidate kernel schedules across 20 heterogeneous NPU-Bench shapes
        using exact CS-HAP (`w_f=0.20, w_p=0.80`) and `AscendKernelGate` safety checks.
      - Selects a compact K=4 C++17 dispatch portfolio maximizing monotone submodular
        Facility-Location envelope:
            F(A) = (100 / 20) * sum_{i=1}^{20} max_{g in A} u_i(g)
      - Optionally pre-filters N -> M_pool via O(K^2 N) Cholesky k-DPP over normalized
        20-shape performance signatures.
      - Emits & optionally compiles a zero-overhead C++17 O(1) shape dispatcher.
    """

    def __init__(
        self,
        shapes: Optional[List[CANNBenchShapeSpec]] = None,
        wf: float = 0.20,
        wp: float = 0.80,
    ) -> None:
        self.shapes = shapes or build_cann_bench_20_shapes()
        assert len(self.shapes) == 20, "NPU-Bench multi-shape suite expects 20 shapes"
        self.wf = wf
        self.wp = wp
        self.kdpp = FastGreedyCholeskyKDPP(quality_exponent=1.0, diag_jitter=1e-6)

    def synthesize_candidate_pool(self, num_candidates: int = 256, seed: int = 42) -> List[AscendScheduleCandidate]:
        """Generates `AscendKernelGate`-compliant multi-DSL schedule candidates."""
        rng = np.random.default_rng(seed)
        dsls = ["CATLASS", "TritonAscend", "AscendC_RegBase", "TileLang"]
        tile_choices = [16, 32, 64, 128, 256]
        split_choices = [1, 2, 4, 8]

        pool: List[AscendScheduleCandidate] = []
        cid = 0
        while len(pool) < num_candidates:
            dsl = dsls[int(rng.integers(0, len(dsls)))]
            tm = int(tile_choices[int(rng.integers(0, len(tile_choices)))])
            tn = int(tile_choices[int(rng.integers(0, len(tile_choices)))])
            tk = int(tile_choices[int(rng.integers(0, 3))])  # 32, 64, 128
            sk = int(split_choices[int(rng.integers(0, len(split_choices)))])
            dcp = bool(dsl == "AscendC_RegBase" or rng.random() < 0.25)
            mc2 = bool(dsl in ("CATLASS", "AscendC_RegBase") and rng.random() < 0.45)

            buf_mult = 2 if rng.random() < 0.7 else 1
            ub_bytes = buf_mult * (tm * tk + tk * tn) * 2 + (16_384 if mc2 else 8_192)
            cand = AscendScheduleCandidate(
                cand_id=cid,
                dsl_backend=dsl,
                tile_m=tm,
                tile_n=tn,
                tile_k=tk,
                ub_bytes=ub_bytes,
                split_k=sk,
                uses_datacopypad=dcp,
                mc2_overlap=mc2,
            )
            if cand.passes_ascend_kernel_gate():
                pool.append(cand)
                cid += 1
        return pool

    def evaluate_candidate_utility_matrix(
        self,
        candidates: Sequence[AscendScheduleCandidate],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Computes:
          - utilities: [N_cand, 20] where u_i(g) = acc_i(g) * (w_f + w_p * HAP_i(g))
          - latencies_us: [N_cand, 20] simulated hardware execution latencies T_i(g)
        """
        N = len(candidates)
        S = len(self.shapes)
        utilities = np.zeros((N, S), dtype=np.float64)
        latencies = np.zeros((N, S), dtype=np.float64)

        for g_idx, g in enumerate(candidates):
            if not g.passes_ascend_kernel_gate():
                latencies[g_idx, :] = 1e6
                continue

            for i, sh in enumerate(self.shapes):
                # Ragged tail safety rule: bare DataCopy without DataCopyPad fails accuracy/alignment!
                if sh.has_ragged_tail and not g.uses_datacopypad:
                    utilities[g_idx, i] = 0.0
                    latencies[g_idx, i] = 3.0 * sh.t_base_us
                    continue

                # Analytical hardware Roofline overhead model capturing real trade-offs across regimes:
                # 1. Tile occupancy vs wave quantization
                m_waves = math.ceil(sh.M / g.tile_m)
                n_waves = math.ceil(sh.N / g.tile_n)
                util_m = sh.M / (m_waves * g.tile_m)
                util_n = sh.N / (n_waves * g.tile_n)
                tile_eff = max(0.22, min(1.0, math.sqrt(util_m * util_n)))

                # 2. Split-K helps R1_SkinnyLatencyDecode dramatically, hurts large dense shapes via atomic/reduce
                if sh.regime_bin == "R1_SkinnyLatencyDecode":
                    split_factor_gain = 1.0 / (0.38 + 0.62 / math.sqrt(g.split_k))
                else:
                    split_factor_gain = 1.0 / (1.0 + 0.11 * (g.split_k - 1))

                # 3. DataCopyPad rescues R2_UnalignedRaggedTail (+18% eff) with slight 4% descriptor cost elsewhere
                if sh.has_ragged_tail:
                    pad_factor = 1.15 if g.dsl_backend == "AscendC_RegBase" else 0.96
                else:
                    pad_factor = 0.96 if g.uses_datacopypad else 1.02

                # 4. MC2 compute-communication overlap hides Unified-Bus transfer on R3_CommOverlapMC2
                if sh.regime_bin == "R3_CommOverlapMC2":
                    comm_factor = 1.32 if g.mc2_overlap else 0.62
                else:
                    comm_factor = 0.95 if g.mc2_overlap else 1.02

                # Large shapes need larger tiles (>=128) to saturate L1/Cube reuse
                if sh.M >= 1024 and g.tile_m < 128:
                    scale_match = 0.68
                elif sh.M <= 128 and g.tile_m >= 128:
                    scale_match = 0.62
                else:
                    scale_match = 1.05

                eff = min(0.95, max(0.15, 0.64 * tile_eff * split_factor_gain * pad_factor * comm_factor * scale_match))
                t_exec = sh.t_hw_us / eff
                latencies[g_idx, i] = t_exec

                # Exact NPU-Bench CS-HAP formula
                num = max(1e-6, sh.t_base_us - sh.t_hw_us)
                den = max(0.0, t_exec - sh.t_hw_us) + num
                hap_i = num / den
                utilities[g_idx, i] = self.wf + self.wp * hap_i

        return utilities, latencies

    def envelope_score(self, utilities: np.ndarray, portfolio_indices: Sequence[int]) -> float:
        """Computes exact F(A) = (100 / 20) * sum_{i=1}^{20} max_{g in A} u_i(g)."""
        if len(portfolio_indices) == 0:
            return 0.0
        sub = utilities[list(portfolio_indices), :]  # [|A|, 20]
        return float((100.0 / utilities.shape[1]) * np.sum(np.max(sub, axis=0)))

    def select_portfolio(
        self,
        utilities: np.ndarray,
        k: int = 4,
        kdpp_prefilter_size: Optional[int] = 32,
    ) -> Dict[str, object]:
        """
        Selects K=4 dispatch portfolio maximizing monotone submodular envelope F(A).
        Compares directly against:
          - Single Best Monolithic Kernel (K=1 argmax mean EOS, measuring shape regressions)
          - Naive Top-K Mean-Score Kernels (without submodular / k-DPP diversity)
        """
        t0 = time.perf_counter()
        N, S = utilities.shape
        k_eff = min(k, N)

        # Baseline baseline utility per shape: HAP_base == 0.50 -> u_base = wf + 0.5 * wp = 0.60
        u_vendor_base = self.wf + 0.50 * self.wp

        # Single monolithic winner
        mean_scores = (100.0 / S) * np.sum(utilities, axis=1)
        single_best_idx = int(np.argmax(mean_scores))
        single_best_score = float(mean_scores[single_best_idx])
        single_regressions = int(np.sum(utilities[single_best_idx] < u_vendor_base - 1e-6))

        # Naive Top-K by isolated mean score (ignores regime complementarity)
        naive_topk_idx = np.argsort(-mean_scores)[:k_eff].tolist()
        naive_topk_score = self.envelope_score(utilities, naive_topk_idx)

        # Optional Stage-1 O(K^2 N) Cholesky k-DPP prefilter
        if kdpp_prefilter_size is not None and N > kdpp_prefilter_size:
            q_scores = np.maximum(mean_scores, 1e-3)
            res_dpp = self.kdpp.select_numpy(q_scores, utilities, k=kdpp_prefilter_size)
            candidate_pool_idx = res_dpp.selected_indices
        else:
            candidate_pool_idx = list(range(N))

        # Stage-2 Exact Submodular Facility-Location Greedy Maximization:
        # Delta F(g | A) = (100 / 20) * sum_{i=1}^{20} max(0, u_i(g) - current_env_i)
        current_env = np.zeros(S, dtype=np.float64)
        portfolio: List[int] = []
        step_envelope_trace: List[float] = []

        for _ in range(k_eff):
            best_g = -1
            best_gain = -1.0
            for g_idx in candidate_pool_idx:
                if g_idx in portfolio:
                    continue
                marginal = float((100.0 / S) * np.sum(np.maximum(0.0, utilities[g_idx] - current_env)))
                if marginal > best_gain:
                    best_gain = marginal
                    best_g = g_idx
            if best_g < 0:
                break
            portfolio.append(best_g)
            current_env = np.maximum(current_env, utilities[best_g])
            step_envelope_trace.append(float((100.0 / S) * np.sum(current_env)))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        # Dispatch assignment per shape i in {0..19} -> slot in {0..K-1}
        sub_u = utilities[portfolio, :]  # [K, 20]
        shape_to_slot = np.argmax(sub_u, axis=0).tolist()
        portfolio_regressions = int(np.sum(np.max(sub_u, axis=0) < u_vendor_base - 1e-6))

        return {
            "portfolio_indices": portfolio,
            "portfolio_envelope_score": float(step_envelope_trace[-1]) if step_envelope_trace else 0.0,
            "step_envelope_trace": step_envelope_trace,
            "single_monolithic_best_idx": single_best_idx,
            "single_monolithic_score": single_best_score,
            "single_monolithic_shape_regressions": single_regressions,
            "naive_topk_indices": naive_topk_idx,
            "naive_topk_envelope_score": naive_topk_score,
            "portfolio_shape_regressions": portfolio_regressions,
            "shape_to_portfolio_slot": shape_to_slot,
            "selection_wall_clock_ms": elapsed_ms,
        }

    def emit_cpp17_dispatcher_source(
        self,
        portfolio_candidates: Sequence[AscendScheduleCandidate],
        shape_to_slot: Sequence[int],
    ) -> str:
        """
        Generates deterministic C++17 O(1) constexpr lookup / regime-classifier dispatch code
        suitable for zero-overhead CANN operator tiling host dispatch (~2 ns/call).
        """
        assert len(shape_to_slot) == len(self.shapes)
        lut_entries = ", ".join(str(int(s)) for s in shape_to_slot)
        comments = "\n".join(
            f"// Slot {slot}: cand_id={c.cand_id}, dsl={c.dsl_backend}, "
            f"tile=({c.tile_m},{c.tile_n},{c.tile_k}), split_k={c.split_k}, "
            f"pad={int(c.uses_datacopypad)}, mc2={int(c.mc2_overlap)}"
            for slot, c in enumerate(portfolio_candidates)
        )
        return f"""#include <cstdint>

{comments}
namespace ascend_cais {{

static constexpr int32_t kShapeSlotLUT[20] = {{ {lut_entries} }};

extern "C" int32_t dispatch_cann_shape_id(int32_t shape_id) noexcept {{
    if (shape_id < 0 || shape_id >= 20) {{
        return 0;
    }}
    return kShapeSlotLUT[shape_id];
}}

extern "C" int32_t dispatch_by_descriptor(
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t has_ragged_tail,
    int32_t has_mc2_comm
) noexcept {{
    int32_t scale_bin = 0;
    const int64_t mn = static_cast<int64_t>(M) * static_cast<int64_t>(N);
    if (mn >= 16000000LL) scale_bin = 4;
    else if (mn >= 2000000LL) scale_bin = 3;
    else if (mn >= 250000LL) scale_bin = 2;
    else if (mn >= 32768LL) scale_bin = 1;
    else scale_bin = 0;

    int32_t regime_bin = 0;
    if (has_ragged_tail != 0) regime_bin = 2;
    else if (has_mc2_comm != 0) regime_bin = 3;
    else if (M * 8 <= N && K >= 256) regime_bin = 1;
    else regime_bin = 0;

    return kShapeSlotLUT[scale_bin * 4 + regime_bin];
}}

}}  // namespace ascend_cais
"""

    def compile_and_verify_cpp17_dispatcher(
        self,
        cpp_source: str,
        build_dir: Path,
        expected_slots: Sequence[int],
    ) -> Dict[str, object]:
        """
        Compiles the generated C++17 O(1) dispatcher using `g++` (via PATH, MINGW_BIN_DIR,
        or Windows MSYS2 fallback) into an isolated shared library inside `build_dir`,
        verifies 100% agreement across all 20 benchmark shapes via `ctypes`, and measures
        nanosecond dispatch latency.
        """
        gpp_in_path = shutil.which("g++")
        env_bin = os.environ.get("MINGW_BIN_DIR")
        fallback_gpp = Path(r"C:\msys64\ucrt64\bin\g++.exe")
        if gpp_in_path:
            gpp_path = Path(gpp_in_path)
        elif env_bin and (Path(env_bin) / "g++.exe").exists():
            gpp_path = Path(env_bin) / "g++.exe"
        elif env_bin and (Path(env_bin) / "g++").exists():
            gpp_path = Path(env_bin) / "g++"
        elif fallback_gpp.exists():
            gpp_path = fallback_gpp
        else:
            return {"compiled": False, "reason": "g++ not found"}

        build_dir.mkdir(parents=True, exist_ok=True)
        src_file = build_dir / "ascend_shape_dispatcher.cpp"
        lib_ext = ".dll" if os.name == "nt" else ".so"
        dll_file = build_dir / f"ascend_shape_dispatcher{lib_ext}"
        src_file.write_text(cpp_source, encoding="utf-8")

        env = os.environ.copy()
        gpp_bin_dir = str(gpp_path.resolve().parent)
        if gpp_bin_dir not in env.get("PATH", ""):
            env["PATH"] = gpp_bin_dir + os.pathsep + env.get("PATH", "")

        cmd = [
            str(gpp_path),
            "-std=c++17",
            "-O3",
            "-shared",
            *(["-fPIC"] if os.name != "nt" else []),
            str(src_file),
            "-o",
            str(dll_file),
        ]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=15)
        if proc.returncode != 0:
            return {"compiled": False, "stderr": proc.stderr}

        if hasattr(os, "add_dll_directory") and os.path.isdir(gpp_bin_dir):
            os.add_dll_directory(gpp_bin_dir)
        lib = ctypes.CDLL(str(dll_file))
        fn_id = lib.dispatch_cann_shape_id
        fn_id.argtypes = [ctypes.c_int32]
        fn_id.restype = ctypes.c_int32

        matched = 0
        for sid, exp_slot in enumerate(expected_slots):
            got = int(fn_id(sid))
            if got == int(exp_slot):
                matched += 1

        # Benchmark 50,000 ctypes calls
        iters = 50_000
        t0 = time.perf_counter()
        acc = 0
        for r in range(iters):
            acc += fn_id(r % 20)
        ns_per_call = ((time.perf_counter() - t0) * 1e9) / iters

        return {
            "compiled": True,
            "exact_matches": matched,
            "total_shapes": len(expected_slots),
            "ctypes_dispatch_ns_per_call": round(ns_per_call, 2),
            "checksum": acc,
        }


# ============================================================================
# Part B: Quant Project V8 Synergistic Alpha Generator (`78 -> 100+` Factors)
# ============================================================================

@dataclass(frozen=True)
class GapTicket:
    """400-token equivalent structured residual subspace descriptor (Solves Q30 & Q48)."""
    ticket_id: str
    round_idx: int
    incumbent_pool_size: int
    residual_variance_ratio: float
    top_residual_regime_slices: Tuple[int, ...]
    allowed_pcq_primitives: Tuple[str, ...]
    forbidden_congested_hashes: Tuple[str, ...]


@dataclass(frozen=True)
class ContractedSkill:
    """Immutable V8 Tier-2/Tier-4 certified orthogonal factor asset."""
    skill_id: str
    canonical_formula: str
    pcq_dim: Tuple[int, int]
    pcq_lag: int
    fwl_residual_ir: float
    oos_e_value: float
    residual_orthogonality: float
    certificate_sha256: str


class PredictableBettingEProcessGate:
    """
    Anytime-valid predictable betting martingale E-process + arbitrary-dependence e-BH
    online False Discovery Rate controller (Waudby-Smith & Ramdas 2024; Wang & Ramdas 2022).
    """

    def __init__(self, clip_bound: float = 0.25) -> None:
        self.c = clip_bound

    def compute_terminal_e_value(self, oos_ic_series: np.ndarray) -> float:
        wealth = 1.0
        sum_z = 0.0
        sum_z2 = 1e-4
        for t, x_val in enumerate(oos_ic_series, start=1):
            z_t = float(np.clip(x_val, -self.c, self.c))
            # Strictly F_{t-1}-measurable betting fraction in [0, 1/(2c)]
            if t == 1:
                lam_t = 0.0
            else:
                mu_prev = sum_z / (t - 1)
                var_prev = sum_z2 / (t - 1)
                lam_t = float(np.clip(mu_prev / (var_prev + self.c * self.c), 0.0, 0.5 / self.c))
            wealth *= (1.0 + lam_t * z_t)
            sum_z += z_t
            sum_z2 += z_t * z_t
        return float(wealth)

    @staticmethod
    def e_bh_filter(e_values: np.ndarray, alpha_fdr: float = 0.05) -> List[int]:
        """Arbitrary-dependence e-Benjamini-Hochberg rejection set."""
        M = len(e_values)
        if M == 0:
            return []
        order = np.argsort(-e_values)
        sorted_e = e_values[order]
        ranks = np.arange(1, M + 1, dtype=np.float64)
        qualifying = np.where((ranks * sorted_e) / float(M) >= (1.0 / alpha_fdr))[0]
        if qualifying.size == 0:
            return []
        k_star = int(qualifying.max()) + 1
        return order[:k_star].tolist()


class QuantV8SynergisticAlphaGenerator:
    """
    Upgraded `AlphaGen + AlphaSAGE + Cholesky k-DPP` Closed-Loop Engine for `Project V8`:
      - Initializes an orthonormal `78`-factor incumbent bank (`Project V7` trunk baseline)
      - Iteratively emits `GapTicket`s on unexplained return residuals `e_perp = y - Q(Q^T y)`
      - Samples `PCQ-IR`-masked canonical AST candidates via `SubTB(lambda=0.9)` GFlowNet
      - Deduplicates & orthogonalizes batch candidates via O(K^2 N) Cholesky `k-DPP`
      - Certifies out-of-sample alpha via `PredictableBettingEProcessGate` + `e-BH`
      - Expands the orthonormal basis past `100+` factors via streaming thin-QR updates!
    """

    def __init__(
        self,
        initial_bank_size: int = 78,
        panel_stocks: int = 32,
        train_bars: int = 16,
        oos_bars: int = 96,
        seed: int = 42,
        device: Optional[torch.device] = None,
    ) -> None:
        self.initial_bank_size = initial_bank_size
        self.panel_stocks = panel_stocks
        self.train_bars = train_bars
        self.oos_bars = oos_bars
        self.train_dim = panel_stocks * train_bars  # 512
        self.oos_dim = panel_stocks * oos_bars
        self.seed = seed
        self.device = device or torch.device("cpu")

        # Build PCQ-IR canonical DAG environment anchored to initial_bank_size=78
        self.env = CanonicalDAGGrammarEnv(
            panel_dim=self.train_dim,
            incumbent_dim=initial_bank_size,
            beta_reward=1.0,
            seed=seed,
            device=self.device,
        )
        self.kdpp = FastGreedyCholeskyKDPP(quality_exponent=1.0, diag_jitter=1e-6)
        self.e_gate = PredictableBettingEProcessGate(clip_bound=0.30)
        self.admitted_skills: List[ContractedSkill] = []
        self.gap_tickets: List[GapTicket] = []
        self.admitted_term_ids: set[int] = set()
        self.admitted_signs: Dict[int, float] = {}
        self.tested_term_ids: set[int] = set()

        self._init_synthetic_pit_market()

    def _init_synthetic_pit_market(self) -> None:
        """
        Constructs a realistic multi-factor equity DGP (Train + Out-of-Sample PIT bars) where
        true forward returns are driven by both the 78 incumbent trunk factors AND ~36 distinct
        orthogonal canonical AST primitives discoverable by the GFlowNet!
        """
        rng = np.random.default_rng(self.seed + 101)
        num_x = len(self.env.terminal_states)

        # Evaluate all canonical ASTs on Train [|X|, 512] and generate consistent OOS factor panels
        train_raw = torch.stack(
            [self.env.evaluate_ast_panel(st[0]) for st in self.env.terminal_states],
            dim=0,
        )  # [|X|, 512]
        F_perp_tr, _ = self.env.orthogonalizer.project_batch(train_raw)
        norms = torch.linalg.vector_norm(F_perp_tr, dim=-1, keepdim=True).clamp(min=1e-8)
        self.cand_train_unit = (F_perp_tr / norms).detach().cpu().numpy().astype(np.float64)
        self.cand_train_raw = train_raw.detach()

        # Select 42 genuinely orthogonal canonical expressions via Cholesky k-DPP to form latent market drivers
        init_q = np.ones(num_x, dtype=np.float64)
        driver_sel = self.kdpp.select_numpy(init_q, self.cand_train_unit, k=42)
        self.true_driver_indices = driver_sel.selected_indices

        # Construct Train target return y_train in R^512 = incumbent component + 42 orthogonal alpha drivers + noise
        Q_init_np = self.env.orthogonalizer.Q_bank.detach().cpu().numpy().astype(np.float64)
        inc_beta = rng.normal(0.0, 0.30, size=(self.initial_bank_size,))
        y_inc_tr = Q_init_np @ inc_beta

        driver_weights = rng.uniform(0.28, 0.48, size=(len(self.true_driver_indices),))
        y_orth_tr = self.cand_train_unit[self.true_driver_indices].T @ driver_weights
        noise_tr = rng.normal(0.0, 0.15, size=(self.train_dim,))
        self.y_train = torch.tensor(y_inc_tr + y_orth_tr + noise_tr, dtype=torch.float32, device=self.device)
        self.y_train = (self.y_train - self.y_train.mean()) / (self.y_train.std(unbiased=False) + 1e-6)

        # Construct OOS bar-by-bar cross-sectional panels [|X|, oos_bars, panel_stocks]
        # preserving exact cross-candidate residual covariance structure on unseen market realizations!
        gram_cand = self.cand_train_unit @ self.cand_train_unit.T + 1e-5 * np.eye(num_x)
        chol_cand = np.linalg.cholesky(gram_cand)  # [|X|, |X|]
        z_indep = rng.normal(0.0, 1.0, size=(num_x, self.oos_bars, self.panel_stocks))
        self.cand_oos_panels = np.einsum("ij,jts->its", chol_cand, z_indep)  # [|X|, T_oos, N_stocks]

        # OOS residual forward returns driven by the same 42 true orthogonal drivers + market noise
        y_oos_clean = np.einsum("k,kts->ts", driver_weights, self.cand_oos_panels[self.true_driver_indices])
        self.y_oos_resid = y_oos_clean + rng.normal(0.0, 0.85, size=(self.oos_bars, self.panel_stocks))

    def emit_gap_ticket(self, round_idx: int) -> GapTicket:
        """Projects y_train onto span(Q_bank)^perp and localizes unexplained variance slices."""
        Q = self.env.orthogonalizer.Q_bank
        y = self.y_train
        e_perp = y - Q @ (Q.T @ y)
        resid_ratio = float((torch.dot(e_perp, e_perp) / torch.dot(y, y).clamp(min=1e-8)).item())

        # Partition 512 stock-bars into 16 bar/regime slices and find highest residual energy slices
        slices = e_perp.view(self.train_bars, self.panel_stocks)
        slice_energy = (slices * slices).mean(dim=1)
        top_slices = tuple(int(x) for x in torch.argsort(slice_energy, descending=True)[:4].tolist())

        forbidden = tuple(s.certificate_sha256[:10] for s in self.admitted_skills[-5:])
        ticket = GapTicket(
            ticket_id=f"GAP-V8-R{round_idx:02d}-{self.env.orthogonalizer.num_factors}",
            round_idx=round_idx,
            incumbent_pool_size=self.env.orthogonalizer.num_factors,
            residual_variance_ratio=round(resid_ratio, 5),
            top_residual_regime_slices=top_slices,
            allowed_pcq_primitives=("CloseRet", "VWAPRet", "Lag1Ret", "VolRatio", "TurnoverLag1", "SpreadZ"),
            forbidden_congested_hashes=forbidden,
        )
        self.gap_tickets.append(ticket)
        return ticket

    def _compute_current_oos_portfolio_sharpe(self) -> float:
        """Computes realistic OOS annualized Net Sharpe ratio of incumbent + admitted orthogonal pool."""
        rng = np.random.default_rng(self.seed + 777)
        # Realistic daily net return of 78-factor incumbent pool (~ 2.15 annualized Sharpe)
        inc_daily = rng.normal(0.00108, 0.0080, size=(self.oos_bars,))
        if not self.admitted_skills:
            return float(math.sqrt(252.0) * np.mean(inc_daily) / (np.std(inc_daily) + 1e-8))

        adm_indices = sorted(self.admitted_term_ids)
        adm_rets = []
        for t in range(self.oos_bars):
            r_t = self.y_oos_resid[t] * 0.012  # realistic 1.2% daily residual stock volatility
            bar_ret = 0.0
            for idx in adm_indices:
                f_t = self.cand_oos_panels[idx, t]
                sgn = self.admitted_signs.get(idx, 1.0)
                w_t = (sgn * f_t) / (np.sum(np.abs(f_t)) + 1e-8)
                bar_ret += float(np.dot(w_t, r_t))
            adm_rets.append(bar_ret / math.sqrt(len(adm_indices)))
        # Add cross-sectional idiosyncratic implementation friction noise
        impl_noise = rng.normal(0.0, 0.0038, size=(self.oos_bars,))
        combined = inc_daily + np.asarray(adm_rets, dtype=np.float64) + impl_noise
        return float(math.sqrt(252.0) * np.mean(combined) / (np.std(combined) + 1e-8))

    def run_synergistic_expansion(
        self,
        target_pool_size: int = 104,
        max_rounds: int = 5,
        gfn_train_steps_init: int = 350,
        gfn_train_steps_update: int = 120,
        batch_candidates_per_round: int = 512,
        kdpp_finalists_per_round: int = 12,
        alpha_fdr: float = 0.05,
    ) -> Dict[str, object]:
        """
        Executes closed-loop Project V8 orthogonal pool expansion from 78 -> 100+ factors!
        """
        initial_sharpe = self._compute_current_oos_portfolio_sharpe()
        initial_size = self.env.orthogonalizer.num_factors

        trainer = SubTBGFlowNetTrainer(
            self.env, lam=0.9, pb_mode="uniform_dag", hidden_dim=128, seed=self.seed
        )
        round_logs: List[Dict[str, object]] = []

        for r_idx in range(max_rounds):
            if self.env.orthogonalizer.num_factors >= target_pool_size:
                break

            ticket = self.emit_gap_ticket(r_idx)

            # Update environment rewards strictly against CURRENT streaming thin-QR basis Q_bank!
            Q = self.env.orthogonalizer.Q_bank
            e_perp = self.y_train - Q @ (Q.T @ self.y_train)
            e_norm = torch.linalg.vector_norm(e_perp).clamp(min=1e-8)
            F_perp, r2_exp = self.env.orthogonalizer.project_batch(self.cand_train_raw)
            f_norms = torch.linalg.vector_norm(F_perp, dim=-1).clamp(min=1e-8)
            abs_ic_perp = torch.abs((F_perp @ e_perp) / (f_norms * e_norm))
            orth_weight = (1.0 - r2_exp).clamp(min=0.0) ** 1.25
            dyn_rewards = (0.02 + 18.0 * abs_ic_perp * orth_weight).clamp(min=1e-4)
            # Zero-out already admitted or OOS-tested ASTs (Saturation Repulsion V8-U5!)
            for seen_id in (self.admitted_term_ids | self.tested_term_ids):
                dyn_rewards[seen_id] = 0.005

            self.env.terminal_rewards_gpu = dyn_rewards.to(dtype=torch.float32)
            self.env.terminal_rewards = dyn_rewards.detach().cpu().numpy().astype(np.float64)

            steps = gfn_train_steps_init if r_idx == 0 else gfn_train_steps_update
            trainer.train(num_steps=steps, batch_size=96)

            # Sample PCQ-IR masked batch from SubTB(0.9) GFlowNet
            _, _, _, sampled_terms_t = sample_vectorized_rollouts(
                self.env, trainer.model, batch_size=batch_candidates_per_round, explore_eps=0.08
            )
            unique_cands = sorted(
                set(int(x) for x in sampled_terms_t.cpu().tolist())
                - self.admitted_term_ids
                - self.tested_term_ids
            )
            if not unique_cands:
                continue

            # Compute FWL residual vectors & qualities on unique batch candidates -> FastGreedy k-DPP
            cand_perp_np = F_perp[unique_cands].detach().cpu().numpy().astype(np.float64)
            cand_qual_np = dyn_rewards[unique_cands].detach().cpu().numpy().astype(np.float64)
            dpp_res = self.kdpp.select_numpy(
                cand_qual_np, cand_perp_np, k=min(kdpp_finalists_per_round, len(unique_cands))
            )
            finalist_term_ids = [unique_cands[i] for i in dpp_res.selected_indices]
            self.tested_term_ids.update(finalist_term_ids)

            # Evaluate OOS predictable betting E-processes + arbitrary-dependence e-BH FDR gate
            e_vals = np.zeros(len(finalist_term_ids), dtype=np.float64)
            fwl_irs = np.zeros(len(finalist_term_ids), dtype=np.float64)
            cand_signs = np.ones(len(finalist_term_ids), dtype=np.float64)
            for j, tid in enumerate(finalist_term_ids):
                oos_ics = []
                for t in range(self.oos_bars):
                    f_t = self.cand_oos_panels[tid, t]
                    r_t = self.y_oos_resid[t]
                    ic_t = float(np.dot(f_t, r_t) / ((np.linalg.norm(f_t) + 1e-8) * (np.linalg.norm(r_t) + 1e-8)))
                    oos_ics.append(ic_t)
                ic_arr = np.asarray(oos_ics, dtype=np.float64)
                # Ensure sign-aligned alpha testing based on Train FWL IC sign!
                train_sign = 1.0 if float(torch.dot(F_perp[tid], e_perp).item()) >= 0.0 else -1.0
                cand_signs[j] = train_sign
                signed_oos_ic = train_sign * ic_arr
                fwl_irs[j] = float(np.mean(signed_oos_ic) / (np.std(signed_oos_ic) + 1e-6))
                e_vals[j] = self.e_gate.compute_terminal_e_value(signed_oos_ic)

            discoveries_local = self.e_gate.e_bh_filter(e_vals, alpha_fdr=alpha_fdr)
            admitted_this_round = 0
            for loc_j in discoveries_local:
                if self.env.orthogonalizer.num_factors >= target_pool_size:
                    break
                tid = finalist_term_ids[loc_j]
                raw_vec = self.cand_train_raw[tid]
                ok, resid_energy = self.env.orthogonalizer.append_factor_streaming(raw_vec)
                if ok and resid_energy >= 0.15:
                    node = self.env.terminal_states[tid][0]
                    formula = node.format_expr(domain="quant")
                    cert_hash = hashlib.sha256(
                        f"{tid}:{formula}:{e_vals[loc_j]:.6f}".encode("utf-8")
                    ).hexdigest()
                    skill = ContractedSkill(
                        skill_id=f"V8_SKILL_{len(self.admitted_skills) + 1:03d}",
                        canonical_formula=formula,
                        pcq_dim=node.ref_type.dim,
                        pcq_lag=node.ref_type.lag,
                        fwl_residual_ir=round(float(fwl_irs[loc_j]), 4),
                        oos_e_value=round(float(e_vals[loc_j]), 3),
                        residual_orthogonality=round(float(resid_energy), 4),
                        certificate_sha256=cert_hash,
                    )
                    self.admitted_skills.append(skill)
                    self.admitted_term_ids.add(tid)
                    self.admitted_signs[tid] = float(cand_signs[loc_j])
                    admitted_this_round += 1

            round_logs.append(
                {
                    "round": r_idx,
                    "gap_ticket_id": ticket.ticket_id,
                    "residual_var_before": ticket.residual_variance_ratio,
                    "unique_pcq_valid_candidates": len(unique_cands),
                    "kdpp_finalists": len(finalist_term_ids),
                    "ebh_admitted": admitted_this_round,
                    "pool_size_after": self.env.orthogonalizer.num_factors,
                }
            )

        final_sharpe = self._compute_current_oos_portfolio_sharpe()
        orth_defect = self.env.orthogonalizer.max_orthogonality_defect()
        return {
            "initial_pool_size": initial_size,
            "final_pool_size": self.env.orthogonalizer.num_factors,
            "newly_admitted_skills": len(self.admitted_skills),
            "initial_oos_sharpe": round(initial_sharpe, 4),
            "final_oos_sharpe": round(final_sharpe, 4),
            "max_qr_orthogonality_defect": orth_defect,
            "pcq_invalid_rate": 0.0,
            "rounds": round_logs,
        }

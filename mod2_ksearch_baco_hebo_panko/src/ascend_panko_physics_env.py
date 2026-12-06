r"""Ascend DAV_2201 (910B2) & DAV_3510 (Ascend 950PR/DT) Physics-Grounded Tile & Fusion Evaluator.

Mirrors the NPU stack `KernelSkills/ops/pypto-op-perf-panko-manual/scripts/bayesian_optimization/space.py`
and `npu-bench` Hardware-Anchored Performance (HAP) specification.

Key Hardware & Compiler Realities Modeled:
1. Exact discrete lattices (`VEC_CHOICES`, `VEC_TRAILING_CHOICES`, `CUBE_CHOICES`,
   `L1_MULTS`, `GLOBAL_DOMAINS`, `PASS_DOMAINS`, `UNROLL_LADDER`).
2. `DAV_2201` (`Ascend 910B2`: 192KB UB, 128KB L0C, GM/L2 workspace epilogue) vs
   `DAV_3510` (`Ascend 950PR/950DT`: 248KB usable UB out of 256KB physical, 256KB L0C,
   512KB L1, 64KB L0A/L0B, direct `L0C -> UB` path, 256KB `SSBuffer`, dual-issue
   out-of-order register SIMD `exq0 + exq1`, native `HiF8` $16 \times 32 \times 16$ Cube).
3. Static divisibility & coarse capacity (`static_feasible`) vs coupled compiler/hardware
   hidden constraints (`ALLOC_FAILED` on multi-buffered UB/L1/L0C, register-spill UB inflation,
   and hardware pipe `event_id <= 8` exhaustion).
4. Exact `NPU-Bench` Roofline lower bound $T_{\mathrm{HW}}$ and `HAP` / `EachOperatorScore`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


# ============================================================================
# Verbatim Extracted Knobs from NPU PyPTO KernelTuner `space.py`
# ============================================================================

VEC_CHOICES: List[int] = [
    1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256,
    384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384,
]
VEC_TRAILING_CHOICES: List[int] = [c for c in VEC_CHOICES if c % 16 == 0]
CUBE_CHOICES: List[int] = [16, 32, 48, 64, 96, 128, 192, 256, 384, 512]
L1_MULTS: List[int] = [1, 2, 3, 4]

GLOBAL_DOMAINS: Dict[str, List[int]] = {
    "device_sched_mode": [0, 1, 2],
    "stitch_function_max_num": [16, 32, 64, 128, 256],
}

PASS_DOMAINS: Dict[str, List[int]] = {
    "cube_nbuffer_setting": [1, 2, 4, 8, 16],
    "cube_l1_reuse_setting": [1, 2, 4, 8, 16],
}

UNROLL_LADDER: List[int] = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]

# Ascend 950 / TileLang / CATLASS physical dataflow route choices (`O_ROUTE`)
O_ROUTE_CHOICES: List[str] = [
    "GM_Roundtrip",
    "L2_Rotating_Workspace",
    "950_L0C_to_UB_Direct",
    "950_PingPong_Preload_Direct",
]

UPSTREAM_PANKO_PENALTY: float = 1.0e12


# ============================================================================
# Hardware SoC Envelope (`PlatformAscendC` INI Profiles)
# ============================================================================

@dataclass(frozen=True)
class AscendChipSpec:
    """Hardware microarchitectural envelope for Ascend DaVinci SoCs."""

    soc_name: str
    arch_code: str                  # "DAV_2201" or "DAV_3510"
    aic_cores: int                  # Cube cores (1:2 ratio with AIV)
    aiv_cores: int                  # Vector cores (strictly 2 * aic_cores)
    l1_bytes: int                   # 512 KB per AIC
    l0a_bytes: int                  # 64 KB per AIC
    l0b_bytes: int                  # 64 KB per AIC
    l0c_bytes: int                  # 128 KB (910B2) vs 256 KB (950PR/DT)
    ub_bytes: int                   # 192 KB (910B2) vs 248 KB usable (950PR/DT)
    bt_bytes: int                   # BiasTable: 1 KB (910B2) vs 4 KB (950PR/DT)
    ssbuffer_bytes: int             # 0 (910B2) vs 256 KB (950PR/DT)
    l2_bytes: int                   # L2 cache bytes
    supports_l0c_to_ub: bool        # Direct Cube L0C -> Vector UB FixPipe path
    supports_ub_l1_direct: bool     # Direct UB <-> L1 path on DAV_3510
    dual_issue_vec: bool            # Dual-issue OOO SIMD-Regbase (exq0 + exq1)
    supports_native_hif8: bool      # Native HiF8 / MXFP8 16x32x16 Cube MAC
    peak_cube_tflops_bf16: float
    peak_cube_tflops_hif8: float
    peak_vec_tflops_fp32: float
    hbm_bw_gbps: float
    l2_bw_gbps: float
    l0c_to_ub_bw_gbps: float
    ub_banks: int = 32
    bank_width_bytes: int = 32
    max_pipe_event_ids: int = 8
    vec_reg_budget_bytes: int = 16384


ASCEND_CHIP_PROFILES: Dict[str, AscendChipSpec] = {
    "Ascend910B2": AscendChipSpec(
        soc_name="Ascend910B2",
        arch_code="DAV_2201",
        aic_cores=24,
        aiv_cores=48,
        l1_bytes=512 * 1024,
        l0a_bytes=64 * 1024,
        l0b_bytes=64 * 1024,
        l0c_bytes=128 * 1024,
        ub_bytes=192 * 1024,
        bt_bytes=1 * 1024,
        ssbuffer_bytes=0,
        l2_bytes=192 * 1024 * 1024,
        supports_l0c_to_ub=False,
        supports_ub_l1_direct=False,
        dual_issue_vec=False,
        supports_native_hif8=False,
        peak_cube_tflops_bf16=376.0,
        peak_cube_tflops_hif8=376.0,
        peak_vec_tflops_fp32=24.0,
        hbm_bw_gbps=1600.0,
        l2_bw_gbps=5200.0,
        l0c_to_ub_bw_gbps=0.0,
        vec_reg_budget_bytes=8192,
    ),
    "Ascend950PR": AscendChipSpec(
        soc_name="Ascend950PR",
        arch_code="DAV_3510",
        aic_cores=32,
        aiv_cores=64,
        l1_bytes=512 * 1024,
        l0a_bytes=64 * 1024,
        l0b_bytes=64 * 1024,
        l0c_bytes=256 * 1024,
        ub_bytes=248 * 1024,   # 256 KB physical - 8 KB reserved system header
        bt_bytes=4 * 1024,
        ssbuffer_bytes=256 * 1024,
        l2_bytes=256 * 1024 * 1024,
        supports_l0c_to_ub=True,
        supports_ub_l1_direct=True,
        dual_issue_vec=True,
        supports_native_hif8=True,
        peak_cube_tflops_bf16=432.0,
        peak_cube_tflops_hif8=864.0,
        peak_vec_tflops_fp32=54.0,
        hbm_bw_gbps=1600.0,
        l2_bw_gbps=7200.0,
        l0c_to_ub_bw_gbps=18400.0,
        vec_reg_budget_bytes=16384,
    ),
    "Ascend950DT": AscendChipSpec(
        soc_name="Ascend950DT",
        arch_code="DAV_3510",
        aic_cores=36,
        aiv_cores=72,
        l1_bytes=512 * 1024,
        l0a_bytes=64 * 1024,
        l0b_bytes=64 * 1024,
        l0c_bytes=256 * 1024,
        ub_bytes=248 * 1024,
        bt_bytes=4 * 1024,
        ssbuffer_bytes=256 * 1024,
        l2_bytes=256 * 1024 * 1024,
        supports_l0c_to_ub=True,
        supports_ub_l1_direct=True,
        dual_issue_vec=True,
        supports_native_hif8=True,
        peak_cube_tflops_bf16=486.0,
        peak_cube_tflops_hif8=973.0,
        peak_vec_tflops_fp32=60.0,
        hbm_bw_gbps=4000.0,
        l2_bw_gbps=9000.0,
        l0c_to_ub_bw_gbps=20600.0,
        vec_reg_budget_bytes=16384,
    ),
}


def get_chip_spec(soc_name: str = "Ascend950PR") -> AscendChipSpec:
    """Return verified hardware specification for the requested Ascend SoC."""
    if soc_name not in ASCEND_CHIP_PROFILES:
        raise ValueError(f"Unknown Ascend SoC '{soc_name}'. Valid: {list(ASCEND_CHIP_PROFILES)}")
    return ASCEND_CHIP_PROFILES[soc_name]


# ============================================================================
# Fused Operator Workload & Tile Configuration Schema
# ============================================================================

@dataclass(frozen=True)
class FusedMatMulRMSNormQuantWorkload:
    """Fused `MatMul(A[M,K], B[K,N]) -> Scale/RMSNorm(N) -> Cast/HiF8Quant[M,N]` workload."""

    M: int = 4096
    N: int = 4096
    K: int = 4096
    in_dtype: str = "bf16"      # "bf16" (2B) or "hif8" (1B)
    acc_dtype: str = "fp32"     # "fp32" (4B)
    out_dtype: str = "hif8"     # "hif8" (1B) or "bf16" (2B)
    baseline_latency_us: Optional[float] = None

    @property
    def in_bytes(self) -> int:
        return 1 if self.in_dtype in ("hif8", "fp8", "int8") else 2

    @property
    def acc_bytes(self) -> int:
        return 4

    @property
    def out_bytes(self) -> int:
        return 1 if self.out_dtype in ("hif8", "fp8", "int8") else 2

    @property
    def cube_k0(self) -> int:
        """Cube MAC K0 execution quantum: 16 for BF16/FP16, 32 for HiF8/FP8/INT8."""
        return 32 if self.in_bytes == 1 else 16

    @property
    def cube_flops(self) -> float:
        return 2.0 * float(self.M) * float(self.N) * float(self.K)

    @property
    def vec_flops(self) -> float:
        # Square + mean-sum + rsqrt + gamma*scale + absmax/HiF8 quant cast (~9 ops/elem)
        return 9.0 * float(self.M) * float(self.N)

    @property
    def unique_hbm_bytes(self) -> float:
        bytes_a = float(self.M * self.K * self.in_bytes)
        bytes_b = float(self.K * self.N * self.in_bytes)
        bytes_gamma = float(self.N * 2)
        bytes_out = float(self.M * self.N * self.out_bytes)
        bytes_scale_out = float(self.M * 4)
        return bytes_a + bytes_b + bytes_gamma + bytes_out + bytes_scale_out


@dataclass
class PankoTileConfig:
    """Complete Layer-A + PyPTO Stage-7 PANKO configuration tuple."""

    mL0: int = 128
    kL0: int = 64
    nL0: int = 128
    mL1: int = 128
    kL1: int = 128
    nL1: int = 128
    vec_m: int = 64
    vec_n: int = 128
    buffer_num: int = 2                 # {1, 2} double-buffering on L0/UB queues
    cube_nbuffer_setting: int = 2       # PASS_DOMAINS: {1, 2, 4, 8, 16}
    cube_l1_reuse_setting: int = 2      # PASS_DOMAINS: {1, 2, 4, 8, 16}
    device_sched_mode: int = 1          # GLOBAL_DOMAINS: {0, 1, 2} (1=OOO/async)
    stitch_function_max_num: int = 64   # GLOBAL_DOMAINS: {16, 32, 64, 128, 256}
    unroll_factor: int = 4              # UNROLL_LADDER subset {1, 2, 4, 8, 16, 32}
    pad_32b_banks: int = 1              # {0, 1}: pad UB leading dim by 32B to break bank conflict
    swizzle_offset: int = 3             # {0, 1, 2, 3, 4}: L2 serpentine block swizzle
    route: str = "GM_Roundtrip"         # O_ROUTE_CHOICES

    @classmethod
    def from_l1_mults(
        cls,
        mL0: int,
        kL0: int,
        nL0: int,
        mult_m: int,
        mult_k: int,
        mult_n: int,
        vec_m: int = 64,
        vec_n: int = 128,
        buffer_num: int = 2,
        cube_nbuffer_setting: int = 2,
        cube_l1_reuse_setting: int = 2,
        device_sched_mode: int = 1,
        stitch_function_max_num: int = 64,
        unroll_factor: int = 4,
        pad_32b_banks: int = 1,
        swizzle_offset: int = 3,
        route: str = "GM_Roundtrip",
    ) -> "PankoTileConfig":
        """Construct config via `space.py` `L1_MULTS` reparameterization: `L1 = L0 * mult`."""
        return cls(
            mL0=int(mL0),
            kL0=int(kL0),
            nL0=int(nL0),
            mL1=int(mL0 * mult_m),
            kL1=int(kL0 * mult_k),
            nL1=int(nL0 * mult_n),
            vec_m=int(vec_m),
            vec_n=int(vec_n),
            buffer_num=int(buffer_num),
            cube_nbuffer_setting=int(cube_nbuffer_setting),
            cube_l1_reuse_setting=int(cube_l1_reuse_setting),
            device_sched_mode=int(device_sched_mode),
            stitch_function_max_num=int(stitch_function_max_num),
            unroll_factor=int(unroll_factor),
            pad_32b_banks=int(pad_32b_banks),
            swizzle_offset=int(swizzle_offset),
            route=str(route),
        )


@dataclass
class PankoPhysicsResult:
    """Detailed outcome of compiling and profiling a `PankoTileConfig` on Ascend."""

    valid: bool
    static_ok: bool
    error_code: str                 # "OK" or compiler/runtime error signature
    latency_us: float               # Valid kernel latency (us) or UPSTREAM_PANKO_PENALTY if invalid
    true_cliff_latency_us: float    # Clean NaN if invalid, valid latency if valid
    t_hw_us: float                  # Theoretical 3-Roofline lower bound (us)
    baseline_us: float              # Reference eager/unfused baseline latency (us)
    hap_score: float                # NPU-Bench HAP in [0, 1) (0.0 if invalid)
    operator_score: float           # NPU-Bench EachOperatorScore in [0, 100]
    sram_utilization_max: float     # max(UB_ratio, L1_ratio, L0C_ratio, L0AB_ratio)
    ub_bytes_used: int
    l1_bytes_used: int
    l0c_bytes_used: int
    l0ab_max_bytes_used: int
    event_ids_used: int
    bank_conflict_way: int
    dominant_bottleneck: str        # "HBM", "Cube", "Vector", "PipelineSync", or error_code
    breakdown_us: Dict[str, float] = field(default_factory=dict)


# ============================================================================
# NPU-Bench Ground-Truth Roofline & HAP Scoring Formulas
# ============================================================================

def compute_theoretical_t_hw_us(
    workload: FusedMatMulRMSNormQuantWorkload,
    chip: AscendChipSpec,
) -> float:
    """Compute NPU-Bench theoretical Roofline lower bound $T_{\\mathrm{HW}}$ in microseconds."""
    peak_cube = (
        chip.peak_cube_tflops_hif8
        if (workload.in_bytes == 1 and chip.supports_native_hif8)
        else chip.peak_cube_tflops_bf16
    )
    # 1 TFLOP/s = 1e12 FLOP/s = 1e6 FLOP/us
    t_cube_us = workload.cube_flops / (peak_cube * 1.0e6)
    t_vec_us = workload.vec_flops / (chip.peak_vec_tflops_fp32 * 1.0e6)
    # 1 GB/s = 1e9 B/s = 1e3 B/us
    t_hbm_us = workload.unique_hbm_bytes / (chip.hbm_bw_gbps * 1.0e3)
    return max(1.0, t_cube_us, t_vec_us, t_hbm_us)


def compute_hap_score(
    t_cand_us: float,
    t_baseline_us: float,
    t_hw_us: float,
) -> Optional[float]:
    """Compute exact NPU-Bench Hardware-Anchored Performance (HAP).

    Formula:
        HAP = (T_baseline - T_HW) / ((T_cand - T_HW) + (T_baseline - T_HW))
    """
    if (
        not math.isfinite(t_cand_us)
        or t_cand_us <= 0.0
        or t_hw_us <= 0.0
        or t_baseline_us <= t_hw_us
        or t_cand_us < t_hw_us * 0.999999
    ):
        return None
    num = t_baseline_us - t_hw_us
    den = (t_cand_us - t_hw_us) + num
    if den <= 0.0:
        return None
    return float(num / den)


def compute_each_operator_score(
    compile_pass: bool,
    acc_pass_flags: List[bool],
    hap_scores: List[Optional[float]],
    w_c: float = 0.2,
    w_f: float = 0.3,
    w_p: float = 0.5,
) -> float:
    """Compute NPU-Bench `EachOperatorScore(x)` in [0, 100]."""
    if not compile_pass or len(acc_pass_flags) == 0:
        return 0.0
    total = 0.0
    n_cases = len(acc_pass_flags)
    for acc_ok, hap in zip(acc_pass_flags, hap_scores):
        if acc_ok and hap is not None:
            total += w_f + w_p * float(hap)
    return 100.0 * (w_c * 1.0 + total / float(n_cases))


# ============================================================================
# Static Feasibility Gate (`space.py` `static_feasible`)
# ============================================================================

def check_cube_divisibility(mL0: int, kL0: int, nL0: int, mL1: int, kL1: int, nL1: int) -> bool:
    """Check strict L0 <= L1 and L1 % L0 == 0 across all three Cube axes (M, K, N)."""
    if mL0 <= 0 or kL0 <= 0 or nL0 <= 0:
        return False
    if mL1 < mL0 or kL1 < kL0 or nL1 < nL0:
        return False
    return (mL1 % mL0 == 0) and (kL1 % kL0 == 0) and (nL1 % nL0 == 0)


def static_feasible(
    cfg: PankoTileConfig,
    workload: FusedMatMulRMSNormQuantWorkload,
    chip: AscendChipSpec,
) -> Tuple[bool, str]:
    """Fast static pre-compilation check mirroring `space.py:static_feasible()`.

    Checks:
      1. Cube MAC alignment `(16, K0, 16)` and Vector contiguous 16-element alignment.
      2. Cube `0 < L0 <= L1` and `L1 % L0 == 0` divisibility on M, K, N.
      3. Single-buffer minimal SRAM lower-bound sanity check (`1 * Tile <= Capacity`).
         Note: Multi-buffer (`buffer_num`, `cube_nbuffer_setting`), bank-padding,
         BiSheng register-spill UB scratch, and pipe `event_id <= 8` interactions are
         checked by the full compiler/physics evaluator (representing hidden constraints!).
    """
    k0 = workload.cube_k0
    if cfg.mL0 % 16 != 0 or cfg.nL0 % 16 != 0 or cfg.kL0 % k0 != 0:
        return False, "ERR_CONFIG_ALIGNMENT_CUBE"
    if cfg.vec_n <= 0 or cfg.vec_n % 16 != 0 or cfg.vec_m <= 0:
        return False, "ERR_CONFIG_ALIGNMENT_VEC"
    if not check_cube_divisibility(cfg.mL0, cfg.kL0, cfg.nL0, cfg.mL1, cfg.kL1, cfg.nL1):
        return False, "ERR_CONFIG_TILE_DIVISIBILITY"

    # Coarse 1-buffer lower-bound check (necessary for static_feasible, not sufficient for full compile)
    b_in = workload.in_bytes
    min_l0a = cfg.mL0 * cfg.kL0 * b_in
    min_l0b = cfg.kL0 * cfg.nL0 * b_in
    min_l0c = cfg.mL0 * cfg.nL0 * workload.acc_bytes
    min_l1 = (cfg.mL1 * cfg.kL1 + cfg.kL1 * cfg.nL1) * b_in
    min_ub = cfg.vec_m * cfg.vec_n * (workload.acc_bytes + workload.out_bytes)

    if min_l0a > chip.l0a_bytes or min_l0b > chip.l0b_bytes:
        return False, "ERR_STATIC_L0AB_OVERFLOW"
    if min_l0c > chip.l0c_bytes:
        return False, "ERR_STATIC_L0C_OVERFLOW"
    if min_l1 > chip.l1_bytes:
        return False, "ERR_STATIC_L1_OVERFLOW"
    if min_ub > chip.ub_bytes:
        return False, "ERR_STATIC_UB_OVERFLOW"

    return True, "OK"


def quantify_space_reparameterization(
    workload: Optional[FusedMatMulRMSNormQuantWorkload] = None,
    chip: Optional[AscendChipSpec] = None,
    n_mc_samples: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """Experiment 1: Quantify exact & empirical static compile failure rates.

    Compares:
      (A) Independent sampling `(mL0, mL1), (kL0, kL1), (nL0, nL1) ~ Uniform(CUBE_CHOICES^2)`
      (B) `L1_MULTS` reparameterization `mL1 = mL0 * mult` (`mult in [1, 2, 3, 4]`)
      (C) `L1_MULTS` + `static_feasible()` domain filter
    """
    workload = workload or FusedMatMulRMSNormQuantWorkload()
    chip = chip or get_chip_spec("Ascend950PR")
    rng = np.random.default_rng(seed)

    # 1. Exact analytical combinatorics on 1D & 3D CUBE_CHOICES divisibility
    n_c = len(CUBE_CHOICES)
    valid_1d = sum(
        1 for a in CUBE_CHOICES for b in CUBE_CHOICES if (a <= b and b % a == 0)
    )
    p_valid_1d = valid_1d / float(n_c * n_c)
    # Account for K0 alignment on K axis
    k0 = workload.cube_k0
    valid_k_1d = sum(
        1 for a in CUBE_CHOICES for b in CUBE_CHOICES
        if (a % k0 == 0 and a <= b and b % a == 0)
    )
    p_valid_k_1d = valid_k_1d / float(n_c * n_c)
    exact_3d_div_valid_rate = (p_valid_1d ** 2) * p_valid_k_1d
    exact_3d_div_fail_rate = 1.0 - exact_3d_div_valid_rate

    # Also compute BF16 K0=16 exact 3D divisibility failure rate (1 - 0.41^3 = 93.1079%)
    exact_bf16_3d_div_fail_rate = 1.0 - (p_valid_1d ** 3)

    # 2. Monte Carlo over full PANKO space: Independent vs L1_MULTS vs L1_MULTS + static_feasible
    indep_div_failures = 0
    indep_total_static_failures = 0
    l1_mults_div_failures = 0
    l1_mults_capacity_failures = 0
    gated_static_failures = 0

    k_aligned_choices = [c for c in CUBE_CHOICES if c % k0 == 0]

    for _ in range(n_mc_samples):
        # (A) Independent raw CUBE_CHOICES sampling
        m0, m1 = rng.choice(CUBE_CHOICES, size=2)
        k0_s, k1_s = rng.choice(CUBE_CHOICES, size=2)
        n0, n1 = rng.choice(CUBE_CHOICES, size=2)
        vm = int(rng.choice([16, 32, 64, 128]))
        vn = int(rng.choice([c for c in VEC_TRAILING_CHOICES if c <= 1024]))
        cfg_raw = PankoTileConfig(mL0=int(m0), kL0=int(k0_s), nL0=int(n0),
                                  mL1=int(m1), kL1=int(k1_s), nL1=int(n1),
                                  vec_m=vm, vec_n=vn)
        if not check_cube_divisibility(cfg_raw.mL0, cfg_raw.kL0, cfg_raw.nL0,
                                       cfg_raw.mL1, cfg_raw.kL1, cfg_raw.nL1):
            indep_div_failures += 1
        ok_raw, _ = static_feasible(cfg_raw, workload, chip)
        if not ok_raw:
            indep_total_static_failures += 1

        # (B) L1_MULTS reparameterization (with K0-aligned kL0)
        m0_b = int(rng.choice(CUBE_CHOICES))
        k0_b = int(rng.choice(k_aligned_choices))
        n0_b = int(rng.choice(CUBE_CHOICES))
        mm, mk, mn = rng.choice(L1_MULTS, size=3)
        cfg_mult = PankoTileConfig.from_l1_mults(
            m0_b, k0_b, n0_b, int(mm), int(mk), int(mn), vec_m=vm, vec_n=vn
        )
        if not check_cube_divisibility(cfg_mult.mL0, cfg_mult.kL0, cfg_mult.nL0,
                                       cfg_mult.mL1, cfg_mult.kL1, cfg_mult.nL1):
            l1_mults_div_failures += 1
        ok_mult, _ = static_feasible(cfg_mult, workload, chip)
        if not ok_mult:
            l1_mults_capacity_failures += 1

    # (C) Pre-filtered valid pool via L1_MULTS + static_feasible
    feasible_pool = enumerate_static_feasible_pool(workload, chip, max_pool=512, seed=seed)
    for cfg_g in feasible_pool:
        ok_g, _ = static_feasible(cfg_g, workload, chip)
        if not ok_g:
            gated_static_failures += 1

    return {
        "exact_1d_divisibility_valid_rate": float(p_valid_1d),
        "exact_bf16_3d_divisibility_fail_rate": float(exact_bf16_3d_div_fail_rate),
        "exact_workload_3d_divisibility_fail_rate": float(exact_3d_div_fail_rate),
        "mc_independent_divisibility_fail_rate": indep_div_failures / float(n_mc_samples),
        "mc_independent_total_static_fail_rate": indep_total_static_failures / float(n_mc_samples),
        "mc_l1_mults_divisibility_fail_rate": l1_mults_div_failures / float(n_mc_samples),
        "mc_l1_mults_coarse_capacity_fail_rate": l1_mults_capacity_failures / float(n_mc_samples),
        "gated_l1_mults_static_fail_rate": gated_static_failures / float(max(1, len(feasible_pool))),
        "n_mc_samples": int(n_mc_samples),
        "gated_pool_size": int(len(feasible_pool)),
    }


def enumerate_static_feasible_pool(
    workload: FusedMatMulRMSNormQuantWorkload,
    chip: AscendChipSpec,
    routes: Optional[List[str]] = None,
    max_pool: int = 1024,
    seed: int = 42,
) -> List[PankoTileConfig]:
    """Generate diverse configurations satisfying `L1_MULTS` + `static_feasible()`."""
    rng = np.random.default_rng(seed)
    routes = routes or list(O_ROUTE_CHOICES)
    k0 = workload.cube_k0
    m_choices = [c for c in CUBE_CHOICES if c <= 256]
    k_choices = [c for c in CUBE_CHOICES if c % k0 == 0 and c <= 256]
    n_choices = [c for c in CUBE_CHOICES if c <= 256]
    vm_choices = [16, 32, 64, 128]
    vn_choices = [32, 64, 128, 192, 256, 384, 512]

    pool: List[PankoTileConfig] = []
    attempts = 0
    while len(pool) < max_pool and attempts < max_pool * 25:
        attempts += 1
        m0 = int(rng.choice(m_choices))
        k0_v = int(rng.choice(k_choices))
        n0 = int(rng.choice(n_choices))
        mm = int(rng.choice(L1_MULTS))
        mk = int(rng.choice(L1_MULTS))
        mn = int(rng.choice(L1_MULTS))
        vm = int(rng.choice(vm_choices))
        vn = int(rng.choice(vn_choices))
        buf = int(rng.choice([1, 2]))
        nbuf = int(rng.choice([1, 2, 4, 8]))
        l1_reuse = int(rng.choice([1, 2, 4, 8]))
        sched = int(rng.choice(GLOBAL_DOMAINS["device_sched_mode"]))
        stitch = int(rng.choice(GLOBAL_DOMAINS["stitch_function_max_num"]))
        unroll = int(rng.choice([1, 2, 4, 8, 16, 32]))
        pad_b = int(rng.choice([0, 1]))
        swiz = int(rng.choice([0, 1, 2, 3, 4]))
        rt = str(rng.choice(routes))

        cfg = PankoTileConfig.from_l1_mults(
            m0, k0_v, n0, mm, mk, mn,
            vec_m=vm, vec_n=vn,
            buffer_num=buf,
            cube_nbuffer_setting=nbuf,
            cube_l1_reuse_setting=l1_reuse,
            device_sched_mode=sched,
            stitch_function_max_num=stitch,
            unroll_factor=unroll,
            pad_32b_banks=pad_b,
            swizzle_offset=swiz,
            route=rt,
        )
        ok, _ = static_feasible(cfg, workload, chip)
        if ok:
            pool.append(cfg)
    return pool


# ============================================================================
# Full Physics-Grounded Compiler + DaVinci Execution Evaluator
# ============================================================================

def compute_ub_bank_conflict_way(
    contiguous_bytes: int,
    pad_32b_banks: int,
    chip: AscendChipSpec,
) -> int:
    """Compute effective UB bank conflict multiplicity across 32 banks (32B bank width)."""
    stride_bytes = contiguous_bytes + (chip.bank_width_bytes if pad_32b_banks > 0 else 0)
    words = max(1, stride_bytes // chip.bank_width_bytes)
    return math.gcd(words, chip.ub_banks)


def evaluate_panko_config(
    cfg: PankoTileConfig,
    workload: Optional[FusedMatMulRMSNormQuantWorkload] = None,
    chip: Optional[AscendChipSpec] = None,
    penalty_value: float = UPSTREAM_PANKO_PENALTY,
) -> PankoPhysicsResult:
    """Evaluate a `PankoTileConfig` through static checks, hidden compiler/SRAM gates, and cycle model."""
    workload = workload or FusedMatMulRMSNormQuantWorkload()
    chip = chip or get_chip_spec("Ascend950PR")

    t_hw_us = compute_theoretical_t_hw_us(workload, chip)
    # Reference baseline: eager PyTorch unfused MatMul + RMSNorm + Quant (~3.15x T_HW)
    baseline_us = (
        float(workload.baseline_latency_us)
        if workload.baseline_latency_us is not None
        else float(3.15 * t_hw_us)
    )

    # 1. Static divisibility & coarse alignment check
    st_ok, st_err = static_feasible(cfg, workload, chip)
    if not st_ok:
        return PankoPhysicsResult(
            valid=False,
            static_ok=False,
            error_code=st_err,
            latency_us=float(penalty_value),
            true_cliff_latency_us=float("nan"),
            t_hw_us=t_hw_us,
            baseline_us=baseline_us,
            hap_score=0.0,
            operator_score=0.0,
            sram_utilization_max=1.5,
            ub_bytes_used=0,
            l1_bytes_used=0,
            l0c_bytes_used=0,
            l0ab_max_bytes_used=0,
            event_ids_used=0,
            bank_conflict_way=1,
            dominant_bottleneck=st_err,
        )

    # 2. Architectural Route Support Gate
    is_direct_950 = cfg.route in ("950_L0C_to_UB_Direct", "950_PingPong_Preload_Direct")
    is_preload_pingpong = cfg.route == "950_PingPong_Preload_Direct"
    if is_direct_950 and not chip.supports_l0c_to_ub:
        return PankoPhysicsResult(
            valid=False,
            static_ok=True,
            error_code="ERR_ARCH_UNSUPPORTED_L0C_TO_UB",
            latency_us=float(penalty_value),
            true_cliff_latency_us=float("nan"),
            t_hw_us=t_hw_us,
            baseline_us=baseline_us,
            hap_score=0.0,
            operator_score=0.0,
            sram_utilization_max=1.0,
            ub_bytes_used=0,
            l1_bytes_used=0,
            l0c_bytes_used=0,
            l0ab_max_bytes_used=0,
            event_ids_used=0,
            bank_conflict_way=1,
            dominant_bottleneck="ERR_ARCH_UNSUPPORTED_L0C_TO_UB",
        )

    # 3. Coupled Multi-Buffer & Compiler Scratchpad Footprints (Hidden Constraints!)
    b_in = workload.in_bytes
    b_acc = workload.acc_bytes
    b_out = workload.out_bytes

    l0_depth = int(cfg.buffer_num)
    l0a_bytes = l0_depth * cfg.mL0 * cfg.kL0 * b_in
    l0b_bytes = l0_depth * cfg.kL0 * cfg.nL0 * b_in
    l0ab_max = max(l0a_bytes, l0b_bytes)

    # L0C requires double-buffering when PingPong_Preload overlaps Cube epilogue FixPipe with next MMA
    l0c_depth = 2 if (is_preload_pingpong and cfg.buffer_num == 2) else 1
    l0c_bytes = l0c_depth * cfg.mL0 * cfg.nL0 * b_acc

    # L1 multi-stage residency: effective staging scales with buffer_num & cube_nbuffer_setting
    eff_l1_stages = 1 + (1 if cfg.buffer_num == 2 else 0) + (1 if cfg.cube_nbuffer_setting >= 4 else 0)
    if cfg.cube_nbuffer_setting >= 8:
        eff_l1_stages += 1
    pad_l1_elems = (32 // b_in) if cfg.pad_32b_banks > 0 else 0
    stitch_meta_bytes = cfg.stitch_function_max_num * 64
    l1_bytes = (
        eff_l1_stages
        * (cfg.mL1 * (cfg.kL1 + pad_l1_elems) + cfg.kL1 * (cfg.nL1 + pad_l1_elems))
        * b_in
        + stitch_meta_bytes
    )

    # Per-AIV UB footprint (strictly <= 248 KB on 950PR/DT, <= 192 KB on 910B2!)
    # On direct L0C->UB routes, AIV sub-block must also accommodate incoming 1:2 split of mL0 x vec_n
    eff_vec_m = max(cfg.vec_m, (cfg.mL0 // 2) if is_direct_950 else cfg.vec_m)
    pad_ub_elems = (chip.bank_width_bytes // b_acc) if cfg.pad_32b_banks > 0 else 0
    vec_stride_elems = cfg.vec_n + pad_ub_elems

    ub_in_queue = cfg.buffer_num * eff_vec_m * vec_stride_elems * b_acc
    ub_out_queue = cfg.buffer_num * eff_vec_m * vec_stride_elems * b_out
    # RMSNorm Welford / two-pass row stats + gamma broadcast buffer
    ub_rmsnorm_scratch = eff_vec_m * 128 + vec_stride_elems * 4 + 4096
    # BiSheng compiler loop-unroll register pressure spill into UB
    reg_live_bytes = cfg.unroll_factor * cfg.vec_n * 4
    reg_spill_bytes = max(0, reg_live_bytes - chip.vec_reg_budget_bytes) * 2
    ub_bytes = ub_in_queue + ub_out_queue + ub_rmsnorm_scratch + reg_spill_bytes

    # Hardware Pipe Event-ID Constraint (<= 8 per pipe pair on Ascend DaVinci)
    nbuf_events = int(round(math.log2(max(1, cfg.cube_nbuffer_setting)))) + 1
    event_ids_used = (
        cfg.buffer_num
        + nbuf_events
        + (2 if is_preload_pingpong else (1 if is_direct_950 else 0))
        + (1 if cfg.stitch_function_max_num >= 128 else 0)
    )

    sram_util_max = max(
        ub_bytes / float(chip.ub_bytes),
        l1_bytes / float(chip.l1_bytes),
        l0c_bytes / float(chip.l0c_bytes),
        l0a_bytes / float(chip.l0a_bytes),
        l0b_bytes / float(chip.l0b_bytes),
    )

    bank_conflict_way = compute_ub_bank_conflict_way(
        cfg.vec_n * b_acc, cfg.pad_32b_banks, chip
    )

    # Check hidden hardware/compiler refusal conditions (`ALLOC_FAILED` / `ERR_EVENT_ID`)
    error_code = "OK"
    if l0a_bytes > chip.l0a_bytes or l0b_bytes > chip.l0b_bytes:
        error_code = "ALLOC_FAILED_L0AB"
    elif l0c_bytes > chip.l0c_bytes:
        error_code = "ALLOC_FAILED_L0C"
    elif l1_bytes > chip.l1_bytes:
        error_code = "ALLOC_FAILED_L1"
    elif ub_bytes > chip.ub_bytes:
        error_code = "ALLOC_FAILED_UB"
    elif event_ids_used > chip.max_pipe_event_ids:
        error_code = "ERR_EVENT_ID_EXHAUSTED"
    elif is_direct_950 and (cfg.nL0 % cfg.vec_n != 0 and cfg.vec_n % cfg.nL0 != 0):
        # Direct L0C -> UB FixPipe requires compatible N-subtile layout
        error_code = "ERR_FIXPIPE_LAYOUT_MISMATCH"

    if error_code != "OK":
        return PankoPhysicsResult(
            valid=False,
            static_ok=True,
            error_code=error_code,
            latency_us=float(penalty_value),
            true_cliff_latency_us=float("nan"),
            t_hw_us=t_hw_us,
            baseline_us=baseline_us,
            hap_score=0.0,
            operator_score=0.0,
            sram_utilization_max=float(sram_util_max),
            ub_bytes_used=int(ub_bytes),
            l1_bytes_used=int(l1_bytes),
            l0c_bytes_used=int(l0c_bytes),
            l0ab_max_bytes_used=int(l0ab_max),
            event_ids_used=int(event_ids_used),
            bank_conflict_way=int(bank_conflict_way),
            dominant_bottleneck=error_code,
        )

    # ========================================================================
    # 4. Physics-Grounded Execution Cycle & Memory-Hierarchy Timing Model
    # ========================================================================
    M, N, K = workload.M, workload.N, workload.K

    # 4a. Cube Execution Time (accounting for wave quantization & L0 startup efficiency)
    tiles_m = math.ceil(M / cfg.mL1)
    tiles_n = math.ceil(N / cfg.nL1)
    total_l1_tiles = tiles_m * tiles_n
    waves = math.ceil(total_l1_tiles / chip.aic_cores)
    wave_efficiency = total_l1_tiles / float(waves * chip.aic_cores)

    # Small L0 tiles suffer MMAD instruction issue & accumulator drain overhead
    l0_mac_vol = float(cfg.mL0 * cfg.nL0 * cfg.kL0)
    l0_issue_eff = l0_mac_vol / (l0_mac_vol + 16.0 * 16.0 * 64.0 * 2.2)
    peak_cube = (
        chip.peak_cube_tflops_hif8
        if (b_in == 1 and chip.supports_native_hif8)
        else chip.peak_cube_tflops_bf16
    )
    eff_cube_tflops = peak_cube * wave_efficiency * l0_issue_eff
    t_cube_us = workload.cube_flops / (max(1e-3, eff_cube_tflops) * 1.0e6)

    # 4b. HBM & L2 Memory Traffic Time (governed strongly by `O_ROUTE` + L1/L2 reuse!)
    # Base A & B matrix loads with L1 reuse and L2 serpentine swizzle cache hits
    swizzle_l2_hit = 0.22 + 0.08 * min(cfg.swizzle_offset, 3) + 0.05 * min(cfg.cube_l1_reuse_setting, 4)
    swizzle_l2_hit = min(0.62, swizzle_l2_hit)

    reloads_a = max(1.0, float(tiles_n) / float(max(1, cfg.cube_l1_reuse_setting)))
    reloads_b = max(1.0, float(tiles_m) / float(max(1, cfg.cube_l1_reuse_setting)))
    raw_ab_bytes = float(M * K * b_in) * (1.0 + (reloads_a - 1.0) * (1.0 - swizzle_l2_hit)) + \
                   float(K * N * b_in) * (1.0 + (reloads_b - 1.0) * (1.0 - swizzle_l2_hit))
    l2_ab_bytes = float(M * K * b_in) * (reloads_a - 1.0) * swizzle_l2_hit + \
                  float(K * N * b_in) * (reloads_b - 1.0) * swizzle_l2_hit

    # Epilogue intermediate `[M, N]` FP32 routing cost across the 4 `O_ROUTE` strategies!
    epilogue_fp32_bytes = float(M * N * b_acc)
    hbm_epilogue_bytes = 0.0
    l2_epilogue_bytes = 0.0
    onchip_direct_bytes = 0.0

    if cfg.route == "GM_Roundtrip":
        # Full FP32 C written to HBM by AIC and read back from HBM by AIV (2 * 4 * M * N bytes!)
        hbm_epilogue_bytes = 2.0 * epilogue_fp32_bytes
    elif cfg.route == "L2_Rotating_Workspace":
        # CATLASS-style rotating L2 workspace of size mL1 * nL1 * N_AIC * stages * 4B
        ws_stages = max(2, min(4, cfg.cube_nbuffer_setting))
        ws_bytes = cfg.mL1 * cfg.nL1 * chip.aic_cores * ws_stages * b_acc
        l2_hit_ws = 0.96 if ws_bytes <= (chip.l2_bytes // 2) else 0.55
        hbm_epilogue_bytes = 2.0 * epilogue_fp32_bytes * (1.0 - l2_hit_ws)
        l2_epilogue_bytes = 2.0 * epilogue_fp32_bytes * l2_hit_ws
    elif is_direct_950:
        # Ascend 950 DAV_3510 `L0C -> UB` direct path: ZERO HBM or L2 epilogue workspace traffic!
        onchip_direct_bytes = epilogue_fp32_bytes

    # HBM burst efficiency depends on contiguous tile bytes vs 512B burst quantum
    contig_in_bytes = cfg.nL1 * b_in
    burst_eff = contig_in_bytes / (contig_in_bytes + 128.0)

    total_hbm_bytes = raw_ab_bytes + hbm_epilogue_bytes + float(M * N * b_out) + float(N * 2 + M * 4)
    t_hbm_us = total_hbm_bytes / (chip.hbm_bw_gbps * burst_eff * 1.0e3)
    t_l2_us = (l2_ab_bytes + l2_epilogue_bytes) / (chip.l2_bw_gbps * 1.0e3)
    t_direct_us = (
        onchip_direct_bytes / (chip.l0c_to_ub_bw_gbps * 1.0e3)
        if is_direct_950 and chip.l0c_to_ub_bw_gbps > 0
        else 0.0
    )
    t_mem_us = t_hbm_us + 0.35 * t_l2_us + t_direct_us

    # 4c. Vector Epilogue Time (RMSNorm + HiF8 Quantization)
    # 128B SIMD lane utilization + bank-conflict slowdown + unroll / dual-issue speedup
    simd_lane_elems = 128 // b_acc  # 32 FP32 elements
    vec_lane_eff = min(1.0, cfg.vec_n / float(max(simd_lane_elems, 64)))
    # RMSNorm cross-row reduction overhead if vec_n < N requires Welford partial-tile merge
    n_chunks = math.ceil(N / cfg.vec_n)
    welford_merge_factor = 1.0 + 0.045 * math.log2(max(1, n_chunks))
    # UB bank conflict penalty (up to 32-way if unpadded power-of-two stride!)
    bank_penalty = 1.0 + 0.14 * float(bank_conflict_way - 1)
    # Unroll factor reduces loop branch overhead up to sweet spot ~4..8
    unroll_gain = 1.0 / (0.68 + 0.32 / math.sqrt(max(1, min(cfg.unroll_factor, 16))))
    if cfg.unroll_factor >= 32:
        unroll_gain *= 0.90  # iCache pressure penalty
    # Dual-issue OOO register SIMD bonus on Ascend 950 when device_sched_mode >= 1
    ooo_factor = 1.18 if (chip.dual_issue_vec and cfg.device_sched_mode >= 1) else 0.92

    eff_vec_tflops = (
        chip.peak_vec_tflops_fp32 * vec_lane_eff * unroll_gain * ooo_factor / bank_penalty
    )
    t_vec_us = (workload.vec_flops * welford_merge_factor) / (max(1e-3, eff_vec_tflops) * 1.0e6)

    # 4d. Pipeline Overlap & Synchronization Schedule (`BUFFER_NUM` & `O_ROUTE`)
    k_iters = math.ceil(K / cfg.kL1)
    base_sync_us = 1.8 + 0.03 * float(waves) + (0.9 if cfg.device_sched_mode == 0 else 0.25)

    if cfg.route == "GM_Roundtrip":
        # Two separate kernel phases or barrier-separated GM writeback + AIV launch
        if cfg.buffer_num == 2:
            cube_mem_stage = max(t_cube_us, 0.65 * t_mem_us) + 0.35 * min(t_cube_us, 0.65 * t_mem_us)
            vec_mem_stage = max(t_vec_us, 0.35 * t_mem_us) + 0.30 * min(t_vec_us, 0.35 * t_mem_us)
            t_total_us = cube_mem_stage + vec_mem_stage + base_sync_us + 3.5
        else:
            t_total_us = t_cube_us + t_mem_us + t_vec_us + base_sync_us + 5.0
    elif cfg.route == "L2_Rotating_Workspace":
        if cfg.buffer_num == 2 and cfg.device_sched_mode >= 1:
            dominant = max(t_cube_us, t_mem_us, t_vec_us)
            sub_sum = (t_cube_us + t_mem_us + t_vec_us) - dominant
            t_total_us = dominant + 0.28 * sub_sum + base_sync_us + 1.4
        else:
            t_total_us = 0.85 * (t_cube_us + t_mem_us + t_vec_us) + base_sync_us + 2.5
    elif cfg.route == "950_L0C_to_UB_Direct":
        if cfg.buffer_num == 2 and cfg.device_sched_mode >= 1:
            dominant = max(t_cube_us, t_mem_us, t_vec_us)
            sub_sum = (t_cube_us + t_mem_us + t_vec_us) - dominant
            t_total_us = dominant + 0.16 * sub_sum + base_sync_us + 0.65
        else:
            dominant = max(t_cube_us, t_mem_us)
            t_total_us = dominant + 0.45 * min(t_cube_us, t_mem_us) + 0.60 * t_vec_us + base_sync_us + 1.2
    else:  # "950_PingPong_Preload_Direct"
        # Full FA-3 / CATLASS async Ping-Pong + L1 Preload overlap across MTE2 || Cube || FixPipe || AIV
        prolog_epilog_fraction = 1.0 / float(max(2, waves * max(1, k_iters // 2)))
        dominant = max(t_cube_us, t_mem_us, t_vec_us)
        sub_sum = (t_cube_us + t_mem_us + t_vec_us) - dominant
        overlap_leak = 0.065 if (cfg.buffer_num == 2 and cfg.device_sched_mode >= 1) else 0.32
        t_total_us = (
            dominant * (1.0 + prolog_epilog_fraction)
            + overlap_leak * sub_sum
            + 0.55 * base_sync_us
        )

    # Guarantee strict physical causality: T_cand >= T_HW * 1.02
    t_total_us = max(t_hw_us * 1.02, float(t_total_us))

    hap = compute_hap_score(t_total_us, baseline_us, t_hw_us)
    hap_val = float(hap) if hap is not None else 0.0
    op_score = compute_each_operator_score(True, [True], [hap_val])

    bottlenecks = {"Cube": t_cube_us, "HBM": t_mem_us, "Vector": t_vec_us}
    dom_pipe = max(bottlenecks, key=bottlenecks.get)

    return PankoPhysicsResult(
        valid=True,
        static_ok=True,
        error_code="OK",
        latency_us=float(t_total_us),
        true_cliff_latency_us=float(t_total_us),
        t_hw_us=float(t_hw_us),
        baseline_us=float(baseline_us),
        hap_score=hap_val,
        operator_score=float(op_score),
        sram_utilization_max=float(sram_util_max),
        ub_bytes_used=int(ub_bytes),
        l1_bytes_used=int(l1_bytes),
        l0c_bytes_used=int(l0c_bytes),
        l0ab_max_bytes_used=int(l0ab_max),
        event_ids_used=int(event_ids_used),
        bank_conflict_way=int(bank_conflict_way),
        dominant_bottleneck=dom_pipe,
        breakdown_us={
            "cube_us": float(t_cube_us),
            "mem_us": float(t_mem_us),
            "hbm_us": float(t_hbm_us),
            "vec_us": float(t_vec_us),
            "sync_us": float(base_sync_us),
        },
    )

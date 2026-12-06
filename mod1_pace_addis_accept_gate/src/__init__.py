"""
mod1_pace_addis_accept_gate:
  - PACE (arXiv:2606.08106) Paired Betting-Martingale Self-Evolution Gate
  - ADDIS (Tian & Ramdas, NeurIPS 2019) Zero-Waste Infinite-Horizon Online FDR
  - e-LOND (Xu & Ramdas, 2024) & e-BH (Wang & Ramdas, JRSSB 2022)
  - Dual-Use Adapters for NPU-Bench/KernelTuner & Quant Project V8
"""

from .addis_online_fdr import (
    AddisOnlineFDR,
    BonferroniOnlineFDR,
    EBHResult,
    ELondOnlineFDR,
    GammaSchedule,
    LordPlusPlusOnlineFDR,
    OnlineFDRBatchSummary,
    OnlineFDRStepResult,
    e_to_p_deterministic,
    e_to_p_randomized,
    ebh_discoveries,
    riemann_zeta_euler_maclaurin,
)
from .dual_adapters import (
    AscendDVFSThermalSimulator,
    AscendInterleavedBenchGate,
    AscendKernelCommitReport,
    ContractedSkillSpec,
    GapTicketSpec,
    OnsLiveDecayBreaker,
    QuantCandidateRecord,
    QuantV8InfiniteDiscoveryGate,
    compute_cann_bench_hap,
)
from .pace_martingale_gate import (
    EmpiricalBernsteinCS,
    GreedyAcceptGate,
    OnsBettingProcess,
    PaceConfig,
    PaceDecision,
    PaceMartingaleGate,
    PaceStepState,
    PeekingTTestGate,
    clip_paired_array,
    clip_paired_difference,
    student_t_pvalue_one_sided,
)

__all__ = [
    "AddisOnlineFDR",
    "AscendDVFSThermalSimulator",
    "AscendInterleavedBenchGate",
    "AscendKernelCommitReport",
    "BonferroniOnlineFDR",
    "ContractedSkillSpec",
    "EBHResult",
    "ELondOnlineFDR",
    "EmpiricalBernsteinCS",
    "GammaSchedule",
    "GapTicketSpec",
    "GreedyAcceptGate",
    "LordPlusPlusOnlineFDR",
    "OnlineFDRBatchSummary",
    "OnlineFDRStepResult",
    "OnsBettingProcess",
    "OnsLiveDecayBreaker",
    "PaceConfig",
    "PaceDecision",
    "PaceMartingaleGate",
    "PaceStepState",
    "PeekingTTestGate",
    "QuantCandidateRecord",
    "QuantV8InfiniteDiscoveryGate",
    "clip_paired_array",
    "clip_paired_difference",
    "compute_cann_bench_hap",
    "e_to_p_deterministic",
    "e_to_p_randomized",
    "ebh_discoveries",
    "riemann_zeta_euler_maclaurin",
    "student_t_pvalue_one_sided",
]

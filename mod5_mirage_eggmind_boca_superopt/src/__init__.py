"""
mod5_mirage_eggmind_boca_superopt
=================================
Frontier Reproduction Package:
1. Mirage (Wu et al., OSDI 2025, arXiv:2405.05751): Native GCC 16.1 C++17 AVX2 Dual-Prime F_p Verifier
2. EggMind (Yin et al., arXiv:2604.17364, 2026): Phased Strategy-Synthesized Equality Saturation & Multi-Root DAG Extraction
3. BOCA (Chen et al., ICSE 2021): Random-Forest Gini Decomposition 120-Switch GE fusion_switch.cfg Auto-Tuner
4. Dual-Use Adapters: AscendGraphFusionAndSwitchTuner & QuantV8ZeroBacktestDeduplicator
"""

__all__ = [
    "mirage_fp",
    "eggmind_eqsat",
    "boca_pass_autotuner",
    "dual_adapters",
]

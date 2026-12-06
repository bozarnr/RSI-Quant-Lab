"""
Module 4: AB-MCTS + QoMax-SDA Extreme-Value Tree Search + SAGE ATU/UGC Memory + ASCENDEVOLVE Knowledge Router.

Reproduces and unifies:
  1. AB-MCTS (Inoue et al., Sakana AI, arXiv:2503.04412)
  2. QoMax-SDA (Baudry, Russac & Kaufmann, AISTATS 2022, arXiv:2203.10883)
  3. ShinkaEvolve Novelty Filter & UCB1 Operator Bandit (Lange et al., arXiv:2509.19349)
  4. SAGE Adoption-Traced Utility (ATU) & Utility-Gated Consolidation (UGC) (Fan et al., arXiv:2609.35568)
  5. ASCENDEVOLVE On-Demand External Knowledge-Slice Router (Chen et al., arXiv:2610.27588)
  6. Dual-Use Adapters: TritonAscendAutoEvolveV2 & QuantV8SkillEvolutionHub
"""

from .qomax_ab_mcts import (
    CandidateArtifact,
    EvaluationOutcome,
    NoveltyRejectionFilter,
    UCB1MutationBandit,
    QoMaxEstimator,
    QoMaxSDABandit,
    MCTSNode,
    HierarchicalMixedEffectsPosterior,
    MeanUCTPlanner,
    ProgressiveWideningUCTPlanner,
    ABMCTSQoMaxPlanner,
    HeavyTailedDiscoveryBenchmarkEnv,
)
from .sage_atu_and_ascendevolve import (
    MemoryItem,
    AdoptionVerifier,
    BetaSurvivalLedger,
    NaiveExperienceMemory,
    SAGEAdoptionMemory,
    KnowledgeSlice,
    AscendEvolveKnowledgeRouter,
    build_default_external_knowledge_corpus,
)
from .dual_adapters import (
    TritonKernelSpec,
    TritonAutoEvolveV1Baseline,
    TritonAscendAutoEvolveV2,
    SkillSelfTestReport,
    ContractedSkill,
    QuantV8SkillEvolutionHub,
)

__all__ = [
    "CandidateArtifact",
    "EvaluationOutcome",
    "NoveltyRejectionFilter",
    "UCB1MutationBandit",
    "QoMaxEstimator",
    "QoMaxSDABandit",
    "MCTSNode",
    "HierarchicalMixedEffectsPosterior",
    "MeanUCTPlanner",
    "ProgressiveWideningUCTPlanner",
    "ABMCTSQoMaxPlanner",
    "HeavyTailedDiscoveryBenchmarkEnv",
    "MemoryItem",
    "AdoptionVerifier",
    "BetaSurvivalLedger",
    "NaiveExperienceMemory",
    "SAGEAdoptionMemory",
    "KnowledgeSlice",
    "AscendEvolveKnowledgeRouter",
    "build_default_external_knowledge_corpus",
    "TritonKernelSpec",
    "TritonAutoEvolveV1Baseline",
    "TritonAscendAutoEvolveV2",
    "SkillSelfTestReport",
    "ContractedSkill",
    "QuantV8SkillEvolutionHub",
]

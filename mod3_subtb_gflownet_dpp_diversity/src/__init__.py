"""
Module 3: Grammar-Masked SubTB(lambda) Generative Flow Network,
Streaming Thin-QR Residual Pool, and O(K^2 N) Cholesky k-DPP Selector.
"""

from .dag_grammar_env import (
    ActionSpec,
    CanonicalASTNode,
    CanonicalDAGGrammarEnv,
    RefinementType,
    StreamingThinQROrthogonalizer,
)
from .subtb_gflownet_gpu import (
    DAGPolicyFlowNet,
    PrioritizedMAPElitesReplayBuffer,
    SubTBGFlowNetTrainer,
    EntropyDecayedPPOTrainer,
    PathBlindMaxEntTrainer,
    subtb_lambda_loss_vectorized,
)
from .fast_greedy_kdpp import (
    FastGreedyCholeskyKDPP,
    KDPPSelectionResult,
    top_k_quality_selector,
    compute_subset_diversity_metrics,
)
from .dual_adapters import (
    AscendMultiShapePortfolioSelector,
    CANNBenchShapeSpec,
    GapTicket,
    ContractedSkill,
    QuantV8SynergisticAlphaGenerator,
)

__all__ = [
    "ActionSpec",
    "CanonicalASTNode",
    "CanonicalDAGGrammarEnv",
    "RefinementType",
    "StreamingThinQROrthogonalizer",
    "DAGPolicyFlowNet",
    "PrioritizedMAPElitesReplayBuffer",
    "SubTBGFlowNetTrainer",
    "EntropyDecayedPPOTrainer",
    "PathBlindMaxEntTrainer",
    "subtb_lambda_loss_vectorized",
    "FastGreedyCholeskyKDPP",
    "KDPPSelectionResult",
    "top_k_quality_selector",
    "compute_subset_diversity_metrics",
    "AscendMultiShapePortfolioSelector",
    "CANNBenchShapeSpec",
    "GapTicket",
    "ContractedSkill",
    "QuantV8SynergisticAlphaGenerator",
]

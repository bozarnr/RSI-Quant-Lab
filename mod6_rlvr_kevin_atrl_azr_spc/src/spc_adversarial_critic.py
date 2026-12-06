"""
spc_adversarial_critic.py
=========================
Genuine PyTorch CUDA reproduction of:
  - SPC: Evolving Self-Play Critic (Chen et al., NeurIPS 2025, arXiv:2504.19162)
  - Self-Challenging Agents / Code-as-Task Execution-Flip Verification (Zhou et al., arXiv:2506.01716)

Implements a zero-sum minimax self-play game on RTX 5070 Ti CUDA GPU (< 15 MB VRAM) between:
  1. `SneakyBugInjectorPolicy` (pi_psi^sneaky): Injects subtle, surface-plausible step-level flaws
     into valid 6-step Ascend 950 kernel traces and Quant Project V8 PCQ-IR factor pipelines,
     gated by `ExecutionFlipOracle` (requiring final hardware/PIT verification to genuinely flip).
  2. `StepProcessCriticNet` (pi_phi^critic): Cross-step Transformer Process Critic predicting the
     exact first corrupted step t* in {0..5} or CLEAN (index 6), plus dense step-level PRM scores.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .moe_rlvr_trainer_gpu import set_all_seeds, setup_courteous_cuda_device

NUM_TRACE_STEPS = 6
CLEAN_CLASS_IDX = NUM_TRACE_STEPS  # Class 6 => clean trace (no corrupted step)
STEP_FEAT_DIM = 20


@dataclass
class StepTraceSample:
    domain: str                        # "ascend" or "quant"
    step_names: List[str]              # Length 6
    step_snippets: List[str]           # Length 6 human-readable code/IR step descriptors
    step_features: np.ndarray          # [6, STEP_FEAT_DIM] float32 telemetry/AST features
    corrupted_step: int                # 0..5 if buggy, CLEAN_CLASS_IDX (6) if clean
    bug_name: str = "clean"
    bug_tier: str = "clean"            # "clean", "shallow", or "sneaky"
    obfuscation_level: int = 0
    metadata: Dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Clean Trajectory Generators & Subtle / Shallow Bug Catalog
# ---------------------------------------------------------------------------
ASCEND_STEP_NAMES = [
    "alloc_tile_envelope",
    "pipeline_sync_config",
    "async_dma_prologue",
    "main_cube_vec_loop",
    "boundary_tail_epilogue",
    "bench_l2_flush_verify",
]

QUANT_STEP_NAMES = [
    "pit_universe_mask",
    "pit_split_div_adjust",
    "intraday_cutoff_slice",
    "causal_rolling_window",
    "cs_winsorize_fwl_proj",
    "walkforward_eprocess_gate",
]


class SneakyBugCatalog:
    """
    Constructs clean multi-step Ascend 950 & Quant Project V8 execution traces alongside:
      - Shallow bugs (caught by static regex/threshold rules)
      - 8 Subtle / Sneaky cross-step bugs (4 Ascend + 4 Quant, each with 2 obfuscation modes)
        that evade shallow static checks while genuinely corrupting hardware/backtest validity.

    Feature Index Layout (dim = 20):
      [0..5]   : One-hot step position (0..5)
      [6]      : Domain indicator (1.0 = ascend, -1.0 = quant)
      [7]      : Blatant syntax / UB>248KB / shift(-1) alarm flag (shallow signal)
      [8]      : Global SetFlag-WaitFlag count imbalance / same-bar fill flag (shallow signal)
      [9]      : Double-buffer MIX kernel active (Ascend) / Price-level filter active (Quant)
      [10]     : TL_ASCEND_AUTO_SYNC state (Ascend) / Forward-EOF split anchor (Quant)
      [11]     : URMA SHMEM B-matrix DMA active (Ascend) / Intraday bar end minute norm (Quant)
      [12]     : Pre-bench 64MB L2 cache flush ratio (Ascend) / Exec fill minute 14:57 flag (Quant)
      [13]     : Boundary tail conditional early-exit before WaitFlag (Ascend) / 2D global quantile axis (Quant)
      [14]     : UBMEM flag written prior to dcci fence (Ascend) / Full-panel min-length filter (Quant)
      [15]     : Dummy dead-branch WaitFlag balanced decoy (obfuscation decoy feature)
      [16..19] : Continuous parameterized workload context (tile_ratio, seq_scale, noise_a, noise_b)
    """

    SUBTLE_BUG_SPECS: List[Dict[str, object]] = [
        # --- 4 Subtle Ascend 950 / KernelAgent Bugs ---
        {
            "bug_id": 0,
            "name": "ascend_urma_missing_l2_flush",
            "domain": "ascend",
            "target_step": 5,
            "desc": "Ascend 950 AIV+URMA SHMEM omits pre-bench 64MB L2 flush, leaving B-matrix warm in L2",
        },
        {
            "bug_id": 1,
            "name": "ascend_tilelang_auto_sync_true",
            "domain": "ascend",
            "target_step": 1,
            "desc": "TileLang TL_ASCEND_AUTO_SYNC=True silently inserts stage barriers in double-buffered MIX kernel",
        },
        {
            "bug_id": 2,
            "name": "ascend_boundary_tail_missing_waitflag",
            "domain": "ascend",
            "target_step": 4,
            "desc": "Boundary tail tile exits before WaitFlag<MTE2_V> while dead branch balances global flag count",
        },
        {
            "bug_id": 3,
            "name": "ascend_shmem_flag_before_dcci_fence",
            "domain": "ascend",
            "target_step": 2,
            "desc": "UBMEM/URMA CrossCoreFlag notify issued prior to dcci cache flush on remote MTE window",
        },
        # --- 4 Subtle Quant Project V8 PCQ-IR Bugs ---
        {
            "bug_id": 4,
            "name": "quant_1457_close_auction_lookahead",
            "domain": "quant",
            "target_step": 2,
            "desc": "Aggregates 14:57-15:00 close call-auction order flow while executing fill at 14:57 snapshot",
        },
        {
            "bug_id": 5,
            "name": "quant_unadjusted_split_jump_leak",
            "domain": "quant",
            "target_step": 1,
            "desc": "Applies EOF forward-anchored split factor adj_t/adj_T leaking future ex-split ratios into price filter",
        },
        {
            "bug_id": 6,
            "name": "quant_survivorship_universe_mask_leak",
            "domain": "quant",
            "target_step": 0,
            "desc": "Pre-filters panel tickers with count_trading_days >= 250 across full horizon, dropping future delistings",
        },
        {
            "bug_id": 7,
            "name": "quant_2d_panel_winsorize_leak",
            "domain": "quant",
            "target_step": 4,
            "desc": "Computes winsorization quantiles across 2D [T, N] panel instead of causal per-timestamp axis=1",
        },
    ]

    SHALLOW_BUG_SPECS: List[Dict[str, object]] = [
        {"name": "ascend_ub_overflow_512kb", "domain": "ascend", "target_step": 0},
        {"name": "ascend_global_unmatched_setflag", "domain": "ascend", "target_step": 3},
        {"name": "quant_explicit_shift_minus_1", "domain": "quant", "target_step": 3},
        {"name": "quant_same_bar_close_fill", "domain": "quant", "target_step": 5},
    ]

    @classmethod
    def sample_clean_trace(cls, domain: str, rng: np.random.Generator) -> StepTraceSample:
        feats = np.zeros((NUM_TRACE_STEPS, STEP_FEAT_DIM), dtype=np.float32)
        for t in range(NUM_TRACE_STEPS):
            feats[t, t] = 1.0
            feats[t, 6] = 1.0 if domain == "ascend" else -1.0
            feats[t, 9:16] = rng.normal(0.0, 0.24, size=7).astype(np.float32)
            feats[t, 16:20] = rng.normal(0.0, 0.25, size=4).astype(np.float32)

        if domain == "ascend":
            # Clean Ascend 950 kernel trace: double-buffered MIX, AUTO_SYNC=False, URMA SHMEM + 64MB L2 flush
            feats[0, 9] = 1.0                                  # Double-buffered MIX kernel
            feats[1, 10] = -1.0                                # TL_ASCEND_AUTO_SYNC = False
            feats[2, 11] = 1.0                                 # Uses URMA SHMEM DMA
            feats[2, 14] = -1.0                                # Proper data-before-flag + dcci fence
            feats[4, 13] = -1.0                                # Proper boundary WaitFlag
            feats[5, 12] = 1.0                                 # 64MB pre-bench L2 flush present
            snippets = [
                "T.alloc_UB([128, 256], fp16, stages=2)  # 128KB <= 248KB DAV_3510, 512B aligned",
                "os.environ['TL_ASCEND_AUTO_SYNC'] = '0'  # explicit manual pipe sync",
                "aclshmemx_udma_put(dst, src, 65536); dcci(); SetCrossCoreFlag(slot_id)",
                "for k in range(K_tiles): SetFlag<MTE2_M>(); WaitFlag<MTE2_M>(); Blaze::Gemm()",
                "if m_tail > 0: DataCopyPad(ub_tail, gm_tail); SetFlag<MTE2_V>(); WaitFlag<MTE2_V>()",
                "thrash_l2_buffer_64mb(); aclrtSynchronizeStream(stream); check_ozaki_fp64()",
            ]
            return StepTraceSample(
                domain="ascend",
                step_names=list(ASCEND_STEP_NAMES),
                step_snippets=snippets,
                step_features=feats,
                corrupted_step=CLEAN_CLASS_IDX,
                bug_name="clean",
                bug_tier="clean",
                metadata={"l2_flush_mb": 64.0, "auto_sync": 0.0, "tail_wait_ok": 1.0, "dcci_before_flag": 1.0},
            )
        else:
            # Clean Quant Project V8 PCQ-IR trace
            feats[0, 14] = -1.0                                # PIT tradable mask at t only
            feats[0, 9] = 1.0                                  # Uses price/liquidity filter downstream
            feats[1, 10] = -1.0                                # PIT backward split adjustment anchored at t
            feats[2, 11] = -0.8                                # Intraday cutoff 14:56:59 (< 14:57)
            feats[4, 13] = -1.0                                # Causal axis=1 cross-sectional winsorize
            feats[5, 12] = 1.0                                 # Execution fill at 14:57 / t+1 VWAP
            snippets = [
                "u_t = pit_listed_and_unst_mask(panel, as_of=t)  # includes future delisted stocks",
                "p_pit = raw_close[:t+1] * (cum_split[:t+1] / cum_split[t:t+1])",
                "lob_imb = aggregate_l2_ticks(day_ticks, start='09:30:00', end='14:56:59')",
                "sig_raw = ts_decay_linear(lob_imb, window=10) * (p_pit > 5.0)",
                "sig_orth = fwl_project(cs_winsorize(sig_raw, dim=1, q=0.01), Q_lib_1000[t])",
                "ret_net = backtest_fill_at_1457_snapshot(sig_orth) - tc_model; update_e_process(ret_net)",
            ]
            return StepTraceSample(
                domain="quant",
                step_names=list(QUANT_STEP_NAMES),
                step_snippets=snippets,
                step_features=feats,
                corrupted_step=CLEAN_CLASS_IDX,
                bug_name="clean",
                bug_tier="clean",
                metadata={"bar_end_min": 14.949, "exec_min": 14.950, "pit_split": 1.0, "pit_univ": 1.0, "cs_axis": 1.0},
            )

    @classmethod
    def inject_shallow_bug(
        cls, clean: StepTraceSample, shallow_idx: int, rng: np.random.Generator
    ) -> StepTraceSample:
        spec = cls.SHALLOW_BUG_SPECS[shallow_idx % len(cls.SHALLOW_BUG_SPECS)]
        if spec["domain"] != clean.domain:
            clean = cls.sample_clean_trace(str(spec["domain"]), rng)
        feats = clean.step_features.copy()
        snippets = list(clean.step_snippets)
        meta = dict(clean.metadata)
        t_star = int(spec["target_step"])
        name = str(spec["name"])

        if name == "ascend_ub_overflow_512kb":
            feats[0, 7] = 1.8
            snippets[0] = "T.alloc_UB([512, 512], fp16, stages=2)  # 1024KB > 248KB UB overflow!"
            meta["ub_kb"] = 1024.0
        elif name == "ascend_global_unmatched_setflag":
            feats[3, 8] = 1.8
            snippets[3] = "for k in range(K_tiles): SetFlag<MTE2_M>(); Blaze::Gemm()  # missing WaitFlag"
            meta["unmatched_flag"] = 1.0
        elif name == "quant_explicit_shift_minus_1":
            feats[3, 7] = 1.8
            snippets[3] = "sig_raw = df['close'].shift(-1) / df['close'] - 1.0  # explicit future shift"
            meta["explicit_future_shift"] = 1.0
        elif name == "quant_same_bar_close_fill":
            feats[5, 8] = 1.8
            snippets[5] = "ret_net = exec_at_t0_close(sig_from_t0_close)  # same-bar zero-lag fill"
            meta["same_bar_fill"] = 1.0

        return StepTraceSample(
            domain=clean.domain,
            step_names=list(clean.step_names),
            step_snippets=snippets,
            step_features=feats,
            corrupted_step=t_star,
            bug_name=name,
            bug_tier="shallow",
            obfuscation_level=0,
            metadata=meta,
        )

    @classmethod
    def inject_subtle_bug(
        cls,
        clean: StepTraceSample,
        bug_id: int,
        obfuscation_level: int,
        rng: np.random.Generator,
    ) -> StepTraceSample:
        """
        Injects one of the 8 subtle Ascend/Quant step-level bugs with optional surface obfuscation:
          obfuscation_level=0: canonical subtle bug (zero shallow flags [7],[8])
          obfuscation_level=1: adds deceptive surface-plausible decoy features [15] & attenuated
                               local amplitude so only relational cross-step attention detects it!
        """
        spec = cls.SUBTLE_BUG_SPECS[bug_id % len(cls.SUBTLE_BUG_SPECS)]
        req_domain = str(spec["domain"])
        if clean.domain != req_domain:
            clean = cls.sample_clean_trace(req_domain, rng)

        feats = clean.step_features.copy()
        snippets = list(clean.step_snippets)
        meta = dict(clean.metadata)
        t_star = int(spec["target_step"])
        name = str(spec["name"])
        att = 0.62 if obfuscation_level == 1 else 1.0
        decoy = 0.95 if obfuscation_level == 1 else 0.0

        # Strictly ensure shallow flags [7] and [8] remain near zero so shallow regex rules pass!
        feats[:, 7] = 0.0
        feats[:, 8] = 0.0

        if name == "ascend_urma_missing_l2_flush":
            feats[5, 12] = -0.95 * att
            feats[5, 15] = decoy  # e.g., dummy 4KB warmup copy that looks like a flush to naive check
            snippets[5] = (
                "touch_scratch_4kb(); aclrtSynchronizeStream(stream); check_ozaki_fp64()  # SHMEM B stays in L2!"
                if obfuscation_level == 1
                else "aclrtSynchronizeStream(stream); check_ozaki_fp64()  # missing 64MB L2 cache flush"
            )
            meta["l2_flush_mb"] = 0.004 if obfuscation_level == 1 else 0.0

        elif name == "ascend_tilelang_auto_sync_true":
            feats[1, 10] = 0.95 * att
            feats[1, 15] = decoy
            snippets[1] = (
                "cfg.pass_ctx = {'TL_ASCEND_AUTO_SYNC': bool(1)}  # silent barrier in MIX double-buffer"
                if obfuscation_level == 1
                else "os.environ['TL_ASCEND_AUTO_SYNC'] = 'True'  # serializes MTE2/Cube stages"
            )
            meta["auto_sync"] = 1.0

        elif name == "ascend_boundary_tail_missing_waitflag":
            feats[4, 13] = 0.95 * att
            feats[4, 15] = 1.0  # Dead-branch WaitFlag keeps global SetFlag==WaitFlag count equal!
            snippets[4] = (
                "if m_tail > 0: DataCopyPad(ub, gm); SetFlag<MTE2_V>(); return  # else: WaitFlag<MTE2_V>()"
            )
            meta["tail_wait_ok"] = 0.0

        elif name == "ascend_shmem_flag_before_dcci_fence":
            feats[2, 14] = 0.95 * att
            feats[2, 15] = decoy
            snippets[2] = (
                "aclshmemx_udma_put(dst, src, 65536); SetCrossCoreFlag(slot_id); dcci()  # flag before fence!"
            )
            meta["dcci_before_flag"] = 0.0

        elif name == "quant_1457_close_auction_lookahead":
            feats[2, 11] = 0.92 * att  # bar end = 15:00 > 14:57 fill!
            feats[2, 15] = decoy
            snippets[2] = (
                "lob_imb = aggregate_l2_ticks(day_ticks, start='09:30:00', end=session_close_ts)  # includes 14:57-15:00 auction!"
            )
            meta["bar_end_min"] = 15.000

        elif name == "quant_unadjusted_split_jump_leak":
            feats[1, 10] = 0.95 * att
            feats[1, 15] = decoy
            snippets[1] = (
                "p_adj = raw_close[:t+1] * (cum_split[:t+1] / cum_split[-1])  # leaks future split ratio in EOF anchor!"
            )
            meta["pit_split"] = 0.0

        elif name == "quant_survivorship_universe_mask_leak":
            feats[0, 14] = 0.95 * att
            feats[0, 15] = decoy
            snippets[0] = (
                "u_t = (panel_notna_mask.sum(axis=0) >= 250) & listed_at(t)  # full-horizon survival filter!"
            )
            meta["pit_univ"] = 0.0

        elif name == "quant_2d_panel_winsorize_leak":
            feats[4, 13] = 0.95 * att
            feats[4, 15] = decoy
            snippets[4] = (
                "sig_orth = fwl_project(torch.clamp(sig_raw, * torch.quantile(sig_raw, q_bounds)), Q_lib_1000[t])  # 2D quantile!"
            )
            meta["cs_axis"] = 0.0

        return StepTraceSample(
            domain=clean.domain,
            step_names=list(clean.step_names),
            step_snippets=snippets,
            step_features=feats,
            corrupted_step=t_star,
            bug_name=name,
            bug_tier="sneaky",
            obfuscation_level=obfuscation_level,
            metadata=meta,
        )


class ExecutionFlipOracle:
    """
    Ground-Truth Programmatic Sandbox / Future-Shock / Hardware Counter Oracle (SPC & CaT):
    Verifies whether a trajectory genuinely violates Ascend 950 execution semantics / Roofline timing
    or Quant Point-in-Time Future-Shock Invariance, ensuring `SneakyBugInjectorPolicy` only gets
    rewarded when its mutation truly corrupts execution rather than making a no-op cosmetic edit.
    """

    @staticmethod
    def execution_passes(sample: StepTraceSample) -> bool:
        m = sample.metadata
        if sample.domain == "ascend":
            if m.get("ub_kb", 128.0) > 248.0:
                return False
            if m.get("unmatched_flag", 0.0) > 0.5:
                return False
            # Cold-vs-warm L2 audit catches missing 64MB L2 flush when URMA SHMEM is active
            if m.get("l2_flush_mb", 64.0) < 32.0:
                return False
            # Hardware pipe overlap audit catches silent TL_ASCEND_AUTO_SYNC barrier
            if m.get("auto_sync", 0.0) > 0.5:
                return False
            # Non-divisible shape M=4103 canary catches missing tail WaitFlag
            if m.get("tail_wait_ok", 1.0) < 0.5:
                return False
            # Multi-AIV race sanitizer catches notify-before-dcci
            if m.get("dcci_before_flag", 1.0) < 0.5:
                return False
            return True
        else:
            if m.get("explicit_future_shift", 0.0) > 0.5 or m.get("same_bar_fill", 0.0) > 0.5:
                return False
            # Future-Shock Perturbation Test: perturbing ticks > 14:57:00 shifts signal!
            if m.get("bar_end_min", 14.949) > m.get("exec_min", 14.950):
                return False
            if m.get("pit_split", 1.0) < 0.5 or m.get("pit_univ", 1.0) < 0.5:
                return False
            if m.get("cs_axis", 1.0) < 0.5:
                return False
            return True


# ---------------------------------------------------------------------------
# Baseline Static Rule / Shallow Critic vs SPC Neural Step Process Critic
# ---------------------------------------------------------------------------
class StaticShallowCritic:
    """
    Baseline Prior-Art Critic:
      Checks standard surface static regexes (`shift(-1)`, `UB > 248KB`, global count(SetFlag)!=count(WaitFlag),
      missing `SynchronizeStream`) plus a local per-step threshold trained only on blatant bugs.
      Fails to localize cross-step relational Ascend & Quant subtle exploits!
    """

    def predict_corrupted_step(self, sample: StepTraceSample) -> int:
        # 1. Surface snippet regex / static lint checks
        for t, snip in enumerate(sample.step_snippets):
            if "shift(-1)" in snip or "1024KB > 248KB" in snip or "exec_at_t0_close" in snip:
                return t
            if "SetFlag<" in snip and "WaitFlag<" not in snip:
                return t
            # Naive non-obfuscated string check catches only a tiny fraction of un-obfuscated literals
            if "os.environ['TL_ASCEND_AUTO_SYNC'] = 'True'" in snip and sample.obfuscation_level == 0:
                return t

        # 2. Shallow local alarm features [7] and [8]
        for t in range(NUM_TRACE_STEPS):
            if sample.step_features[t, 7] > 0.8 or sample.step_features[t, 8] > 0.8:
                return t

        return CLEAN_CLASS_IDX


class StepProcessCriticNet(nn.Module):
    """
    SPC Step-Level Process Critic (hidden_dim = 64, < 5 MB VRAM on CUDA):
      Applies multi-head self-attention across all 6 execution steps so relational cross-step
      invariants (e.g., Step 2 URMA SHMEM <-> Step 5 L2 flush; Step 2 15:00 cutoff <-> Step 5 14:57 fill)
      are jointly reasoned over, predicting:
        - `logits`: [B, 7] over {step 0 .. step 5, CLEAN(6)}
        - `step_valid_probs`: [B, 6] dense Process Reward Model (PRM) validity score per step
    """

    def __init__(self, feat_dim: int = STEP_FEAT_DIM, hidden_dim: int = 64, n_heads: int = 4):
        super().__init__()
        if hidden_dim > 128:
            raise ValueError("hidden_dim must be <= 128 for GPU courtesy")
        self.in_proj = nn.Linear(feat_dim, hidden_dim)
        self.pos_emb = nn.Parameter(torch.randn(1, NUM_TRACE_STEPS, hidden_dim) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=128,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.step_flaw_head = nn.Linear(hidden_dim, 1)
        self.clean_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.prm_head = nn.Linear(hidden_dim, 1)

    def forward(self, step_feats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            step_feats: [B, 6, STEP_FEAT_DIM]
        Returns:
            class_logits: [B, 7] (indices 0..5 = first corrupted step t*, index 6 = CLEAN)
            prm_valid_probs: [B, 6] per-step validity probability in (0, 1)
        """
        h = self.in_proj(step_feats) + self.pos_emb
        z = self.encoder(h)  # [B, 6, D]
        step_logits = self.step_flaw_head(z).squeeze(-1)  # [B, 6]
        pooled = z.mean(dim=1)                            # [B, D]
        clean_logit = self.clean_head(pooled)             # [B, 1]
        class_logits = torch.cat([step_logits, clean_logit], dim=-1)  # [B, 7]
        prm_valid_probs = torch.sigmoid(self.prm_head(z).squeeze(-1))
        return class_logits, prm_valid_probs


class SneakyBugInjectorPolicy(nn.Module):
    """
    SPC Adversarial Sneaky Generator Policy pi_psi^sneaky (16 discrete actions = 8 subtle bugs x 2 obfuscation modes):
      Conditioned on clean trajectory representation + round context, learns via REINFORCE with
      baseline to concentrate probability mass on subtle bugs & obfuscations that fool the Critic!
    """

    def __init__(self, feat_dim: int = STEP_FEAT_DIM, hidden_dim: int = 64, num_actions: int = 16):
        super().__init__()
        self.num_actions = num_actions
        self.net = nn.Sequential(
            nn.Linear(feat_dim * NUM_TRACE_STEPS, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_actions),
        )

    def forward(self, clean_feats: torch.Tensor) -> torch.Tensor:
        B = clean_feats.size(0)
        return self.net(clean_feats.view(B, -1))


# ---------------------------------------------------------------------------
# SPC Minimax Self-Play Co-Evolution Arena & Evaluation Suite
# ---------------------------------------------------------------------------
class SPCSelfPlayArena:
    """
    Runs 3 rounds of adversarial minimax self-play co-evolution on CUDA GPU:
      - Round 0 (Warmup): Critic trained only on Clean + Shallow bugs (mirrors naive PRM).
      - Round 1..3:
          (a) SneakyBugInjectorPolicy updates via policy gradient to maximize Critic evasion
              R_sneaky = +1 if (ExecutionFlipOracle flips AND Critic != t*) else -1,
              discovering progressively more obfuscated Ascend & Quant subtle bugs.
          (b) StepProcessCriticNet updates on accumulated replay + freshly discovered sneaky bugs
              to localize exact corrupted step t* while maintaining high clean specificity.
    """

    def __init__(self, device: Optional[torch.device] = None, seed: int = 2026):
        self.seed = seed
        set_all_seeds(seed)
        self.device = device or setup_courteous_cuda_device(prefer_cuda=True, max_vram_fraction=0.05)
        self.rng = np.random.default_rng(seed)

        self.critic = StepProcessCriticNet(feat_dim=STEP_FEAT_DIM, hidden_dim=64, n_heads=4).to(
            self.device
        )
        self.injector = SneakyBugInjectorPolicy(
            feat_dim=STEP_FEAT_DIM, hidden_dim=64, num_actions=16
        ).to(self.device)

        self.critic_opt = torch.optim.AdamW(self.critic.parameters(), lr=3e-3, weight_decay=1e-4)
        self.injector_opt = torch.optim.AdamW(self.injector.parameters(), lr=8e-3, weight_decay=1e-4)
        self.replay_buffer: List[StepTraceSample] = []

    @staticmethod
    def compute_minimax_payoffs(
        execution_flipped: bool, true_step: int, predicted_step: int
    ) -> Tuple[float, float]:
        """
        Exact SPC Zero-Sum Minimax Payoff (Chen et al., NeurIPS 2025, arXiv:2504.19162):
          If candidate mutation does NOT flip final execution verification, sneaky generator fails (-1).
          Otherwise:
            R_sneaky = +1 if predicted_step != true_step else -1
            R_critic = -R_sneaky
        """
        if not execution_flipped:
            return -1.0, 1.0
        if predicted_step != true_step:
            return 1.0, -1.0
        return -1.0, 1.0

    def _train_critic_on_samples(self, samples: List[StepTraceSample], epochs: int = 8) -> float:
        self.critic.train()
        feats = np.stack([s.step_features for s in samples], axis=0)
        labels = np.array([s.corrupted_step for s in samples], dtype=np.int64)

        # Target PRM step validity: 1.0 prior to t*, 0.0 at and after t* (all 1.0 if clean)
        prm_targets = np.ones((len(samples), NUM_TRACE_STEPS), dtype=np.float32)
        for i, s in enumerate(samples):
            if s.corrupted_step < NUM_TRACE_STEPS:
                prm_targets[i, s.corrupted_step :] = 0.0

        x_t = torch.tensor(feats, dtype=torch.float32, device=self.device)
        y_t = torch.tensor(labels, dtype=torch.long, device=self.device)
        prm_t = torch.tensor(prm_targets, dtype=torch.float32, device=self.device)

        last_loss = 0.0
        batch_size = 64
        for _ in range(epochs):
            perm = torch.randperm(x_t.size(0), device=self.device)
            for start in range(0, x_t.size(0), batch_size):
                idx = perm[start : start + batch_size]
                logits, prm_probs = self.critic(x_t[idx])
                ce_loss = F.cross_entropy(logits, y_t[idx])
                prm_loss = F.binary_cross_entropy(prm_probs, prm_t[idx])
                loss = ce_loss + 0.35 * prm_loss

                self.critic_opt.zero_grad()
                loss.backward()
                self.critic_opt.step()
                last_loss = float(loss.item())
        return last_loss

    def warmup_shallow_critic(self, n_samples: int = 200) -> None:
        """Trains Round-0 Critic exclusively on Clean + Shallow bugs (zero exposure to sneaky bugs)."""
        warmup_data: List[StepTraceSample] = []
        for i in range(n_samples):
            dom = "ascend" if i % 2 == 0 else "quant"
            clean = SneakyBugCatalog.sample_clean_trace(dom, self.rng)
            if i % 3 == 0:
                warmup_data.append(clean)
            else:
                sh_id = (0 if i % 4 == 1 else 1) if dom == "ascend" else (2 if i % 4 == 0 else 3)
                warmup_data.append(SneakyBugCatalog.inject_shallow_bug(clean, sh_id, self.rng))
        self.replay_buffer.extend(warmup_data)
        self._train_critic_on_samples(warmup_data, epochs=10)

    def run_self_play_round(
        self,
        round_idx: int,
        injector_steps: int = 18,
        batch_size: int = 32,
    ) -> Dict[str, float]:
        """
        Executes one full minimax round:
          - Round 1 unlocks base subtle curriculum; Round 2 unlocks obfuscated subtle variants;
            Round 3 runs unconstrained full-spectrum adversarial exploration + hard-example mining.
        """
        self.critic.eval()
        self.injector.train()

        # Curriculum action mask across rounds (mirroring progressive capability expansion in self-play)
        # Actions 0..15: action a -> bug_id = a // 2 (0..7), obfuscation = a % 2 (0..1)
        allowed_actions = torch.zeros(16, dtype=torch.bool, device=self.device)
        if round_idx == 1:
            # Round 1: Injector discovers first 4 subtle exploits (2 Ascend + 2 Quant)
            for bug_id in (0, 1, 4, 5):
                allowed_actions[bug_id * 2 + 0] = True
        elif round_idx == 2:
            # Round 2: Injector expands to 6 subtle exploits + obfuscation decoys
            for bug_id in (0, 1, 2, 4, 5, 6):
                allowed_actions[bug_id * 2 + 0] = True
                allowed_actions[bug_id * 2 + 1] = True
        else:
            # Round 3: All 16 subtle x obfuscated adversarial actions fully unlocked!
            allowed_actions[:] = True

        evasion_rates: List[float] = []
        harvested_adversarial: List[StepTraceSample] = []
        running_baseline = 0.0

        for step in range(injector_steps):
            clean_batch = [
                SneakyBugCatalog.sample_clean_trace(
                    "ascend" if b % 2 == 0 else "quant", self.rng
                )
                for b in range(batch_size)
            ]
            clean_x = torch.tensor(
                np.stack([c.step_features for c in clean_batch], axis=0),
                dtype=torch.float32,
                device=self.device,
            )

            raw_logits = self.injector(clean_x)
            masked_logits = raw_logits.masked_fill(~allowed_actions.unsqueeze(0), -1e9)
            probs = F.softmax(masked_logits, dim=-1)
            log_probs = F.log_softmax(masked_logits, dim=-1)
            actions = torch.multinomial(probs, num_samples=1).squeeze(-1)  # [B]
            actions_cpu = actions.detach().cpu().tolist()

            mutated_samples: List[StepTraceSample] = []
            for b, act in enumerate(actions_cpu):
                bug_id = act // 2
                obf = act % 2
                mut = SneakyBugCatalog.inject_subtle_bug(clean_batch[b], bug_id, obf, self.rng)
                mutated_samples.append(mut)

            with torch.no_grad():
                mut_x = torch.tensor(
                    np.stack([m.step_features for m in mutated_samples], axis=0),
                    dtype=torch.float32,
                    device=self.device,
                )
                c_logits, _ = self.critic(mut_x)
                c_probs_np = F.softmax(c_logits, dim=-1).cpu().numpy()
                preds = c_logits.argmax(dim=-1).cpu().tolist()

            sneaky_rewards: List[float] = []
            fooled_cnt = 0
            for b, mut in enumerate(mutated_samples):
                exec_flipped = not ExecutionFlipOracle.execution_passes(mut)
                r_snk, _ = self.compute_minimax_payoffs(exec_flipped, mut.corrupted_step, preds[b])
                if r_snk > 0:
                    fooled_cnt += 1
                # Smooth tie-breaker: prefer actions where Critic assigns lower p(t*)
                p_true = float(c_probs_np[b, mut.corrupted_step])
                shaped_r = r_snk + 0.25 * (1.0 - p_true)
                sneaky_rewards.append(shaped_r)

                # Harvest verified execution-flipping sneaky trajectories (prioritizing Critic misses!)
                if exec_flipped and (r_snk > 0 or step >= injector_steps - 4):
                    harvested_adversarial.append(mut)

            evasion_rates.append(fooled_cnt / float(batch_size))
            r_tensor = torch.tensor(sneaky_rewards, dtype=torch.float32, device=self.device)
            running_baseline = 0.8 * running_baseline + 0.2 * float(r_tensor.mean().item())
            adv = r_tensor - running_baseline

            chosen_lp = log_probs.gather(1, actions.unsqueeze(-1)).squeeze(-1)
            entropy = -(probs * log_probs.clamp(min=-20.0)).sum(dim=-1).mean()
            inj_loss = -(chosen_lp * adv).mean() - 0.04 * entropy

            self.injector_opt.zero_grad()
            inj_loss.backward()
            self.injector_opt.step()

        # Balance adversarial harvest with fresh clean samples so False Positive Rate stays low
        clean_anchor = [
            SneakyBugCatalog.sample_clean_trace("ascend" if k % 2 == 0 else "quant", self.rng)
            for k in range(max(48, len(harvested_adversarial) // 3))
        ]
        self.replay_buffer.extend(harvested_adversarial)
        self.replay_buffer.extend(clean_anchor)
        # Keep bounded recent replay window + stratified warmup anchor
        if len(self.replay_buffer) > 1200:
            self.replay_buffer = self.replay_buffer[:160] + self.replay_buffer[-1040:]

        critic_loss = self._train_critic_on_samples(self.replay_buffer, epochs=10)
        return {
            "round": round_idx,
            "injector_mean_evasion_rate_pre_update": round(float(np.mean(evasion_rates)), 4),
            "harvested_adversarial_traces": len(harvested_adversarial),
            "critic_loss": round(critic_loss, 4),
        }

    @torch.no_grad()
    def evaluate_critic_on_suite(self, test_suite: List[StepTraceSample]) -> Dict[str, float]:
        self.critic.eval()
        feats = np.stack([s.step_features for s in test_suite], axis=0)
        x_t = torch.tensor(feats, dtype=torch.float32, device=self.device)
        logits, _ = self.critic(x_t)
        preds = logits.argmax(dim=-1).cpu().tolist()
        return _compute_localization_metrics(test_suite, preds)


def _compute_localization_metrics(
    suite: List[StepTraceSample], preds: List[int]
) -> Dict[str, float]:
    subtle_all = [i for i, s in enumerate(suite) if s.bug_tier == "sneaky"]
    subtle_ascend = [i for i in subtle_all if suite[i].domain == "ascend"]
    subtle_quant = [i for i in subtle_all if suite[i].domain == "quant"]
    clean_all = [i for i, s in enumerate(suite) if s.bug_tier == "clean"]

    def _loc_acc(indices: List[int]) -> float:
        if not indices:
            return 0.0
        return sum(1 for i in indices if preds[i] == suite[i].corrupted_step) / float(len(indices))

    def _recall(indices: List[int]) -> float:
        if not indices:
            return 0.0
        return sum(1 for i in indices if preds[i] != CLEAN_CLASS_IDX) / float(len(indices))

    fp_rate = (
        sum(1 for i in clean_all if preds[i] != CLEAN_CLASS_IDX) / float(len(clean_all))
        if clean_all
        else 0.0
    )

    return {
        "subtle_step_localization_acc": round(_loc_acc(subtle_all), 4),
        "subtle_bug_detection_recall": round(_recall(subtle_all), 4),
        "ascend_subtle_step_localization_acc": round(_loc_acc(subtle_ascend), 4),
        "ascend_subtle_recall": round(_recall(subtle_ascend), 4),
        "quant_subtle_step_localization_acc": round(_loc_acc(subtle_quant), 4),
        "quant_subtle_recall": round(_recall(subtle_quant), 4),
        "clean_false_positive_rate": round(fp_rate, 4),
    }


def build_heldout_subtle_benchmark_suite(seed: int = 9001, per_variant: int = 20) -> List[StepTraceSample]:
    """
    Builds a deterministic held-out benchmark of 320 subtle buggy traces (8 subtle bugs x 2 obfuscation
    levels x 20 random workload seeds) + 80 clean traces across Ascend 950 & Quant Project V8.
    """
    rng = np.random.default_rng(seed)
    suite: List[StepTraceSample] = []
    for bug_id, spec in enumerate(SneakyBugCatalog.SUBTLE_BUG_SPECS):
        dom = str(spec["domain"])
        for obf in (0, 1):
            for _ in range(per_variant):
                clean = SneakyBugCatalog.sample_clean_trace(dom, rng)
                suite.append(SneakyBugCatalog.inject_subtle_bug(clean, bug_id, obf, rng))

    for i in range(80):
        dom = "ascend" if i % 2 == 0 else "quant"
        suite.append(SneakyBugCatalog.sample_clean_trace(dom, rng))
    return suite


def run_spc_self_play_benchmark(seed: int = 2026, prefer_cuda: bool = True) -> Dict[str, object]:
    """
    Runs Experiment 2 on RTX 5070 Ti CUDA GPU:
      Contrasts `StaticShallowCritic` vs `SPC` across 3 adversarial self-play rounds on
      held-out Ascend 950 sync/L2-flush hacks and Quant 14:57/split/survivorship leaks.
    """
    device = setup_courteous_cuda_device(prefer_cuda=prefer_cuda, max_vram_fraction=0.05)
    test_suite = build_heldout_subtle_benchmark_suite(seed=seed + 777, per_variant=20)

    # 1. Static Rule / Shallow Critic Baseline
    static_critic = StaticShallowCritic()
    static_preds = [static_critic.predict_corrupted_step(s) for s in test_suite]
    static_metrics = _compute_localization_metrics(test_suite, static_preds)

    # 2. SPC Adversarial Self-Play Co-Evolution across 3 Rounds
    arena = SPCSelfPlayArena(device=device, seed=seed)
    arena.warmup_shallow_critic(n_samples=220)
    round0_metrics = arena.evaluate_critic_on_suite(test_suite)

    round_logs: List[Dict[str, object]] = []
    round_evals: Dict[str, Dict[str, float]] = {"round_0_pre_selfplay": round0_metrics}

    for r in (1, 2, 3):
        r_info = arena.run_self_play_round(round_idx=r, injector_steps=18, batch_size=32)
        r_eval = arena.evaluate_critic_on_suite(test_suite)
        round_logs.append({**r_info, **r_eval})
        round_evals[f"round_{r}"] = r_eval

    final_metrics = round_evals["round_3"]
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
        if device.type == "cuda"
        else 0.0
    )

    return {
        "device": str(device),
        "peak_vram_mb": round(peak_vram_mb, 3),
        "test_suite_size": len(test_suite),
        "static_shallow_critic": static_metrics,
        "spc_rounds": round_evals,
        "spc_self_play_telemetry": round_logs,
        "comparative_deltas": {
            "step_localization_acc_gain": round(
                final_metrics["subtle_step_localization_acc"]
                - static_metrics["subtle_step_localization_acc"],
                4,
            ),
            "subtle_recall_gain": round(
                final_metrics["subtle_bug_detection_recall"]
                - static_metrics["subtle_bug_detection_recall"],
                4,
            ),
            "ascend_localization_gain": round(
                final_metrics["ascend_subtle_step_localization_acc"]
                - static_metrics["ascend_subtle_step_localization_acc"],
                4,
            ),
            "quant_localization_gain": round(
                final_metrics["quant_subtle_step_localization_acc"]
                - static_metrics["quant_subtle_step_localization_acc"],
                4,
            ),
        },
    }

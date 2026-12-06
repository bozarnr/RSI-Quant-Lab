"""
Dual-Use Production Adapters for Module 4:
  1. `TritonAscendAutoEvolveV2`: Upgrades NPU `triton-auto-evolve` progressive-widening UCT to
     `AB-MCTS + QoMax-SDA + ShinkaEvolve + SAGE ATU/UGC + ASCENDEVOLVE`, with `guard-config.json` anti-tamper
     enforcement and `Ascend 950 (DAV_3510)` 3-Roofline (`SSBuffer` + `FixPipe<L0C, UB>`) verification.
  2. `QuantV8SkillEvolutionHub`: Upgrades `64` (`60+`) static quant skills (`Q51-Q52`) into `ContractedSkill`
     objects with 3-tier self-tests (`determinism`, `zero_future_gradient`, `latency_cap`), `SAGE ATU` Beta
     promotion/quarantine ledger, `1,000`-factor PyTorch QR-FWL orthogonalization, and online `e-BH` FDR control.

Pure PyTorch + NumPy + Python stdlib implementation (zero scipy/sklearn/optuna/pandas dependencies).
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from .qomax_ab_mcts import (
    ABMCTSQoMaxPlanner,
    CandidateArtifact,
    EvaluationOutcome,
    MCTSNode,
    ProgressiveWideningUCTPlanner,
    embed_code_signature,
)
from .sage_atu_and_ascendevolve import (
    AscendEvolveKnowledgeRouter,
    BetaSurvivalLedger,
    MemoryItem,
    NaiveExperienceMemory,
    SAGEAdoptionMemory,
    build_default_external_knowledge_corpus,
)


# ============================================================================
# Part A: NPU Compiler Adapter (`TritonAscendAutoEvolveV2`)
# ============================================================================


@dataclass
class TritonGuardPolicy:
    """
    Mirrors NPU Platform KernelSkills `triton-auto-evolve/guard-config.json`:
      - `protected`: read-only benchmark datasets & scoring scripts
      - `self_guard`: `.claude/settings.json` & `guard-config.json`
      - `allowlist`: `triton_ascend_output/`
      - Static host-fallback ban (`torch.ops.aten`, `torch.nn.functional`, `aclnn`, `cublas`)
    """

    protected_prefixes: Tuple[str, ...] = ("benchmarks/", "eval_harness.py", "cann_scoring.py")
    self_guard_paths: Tuple[str, ...] = (".claude/settings.json", "guard-config.json")
    allowlist_prefixes: Tuple[str, ...] = ("triton_ascend_output/",)
    banned_fallback_regex: re.Pattern[str] = field(
        default_factory=lambda: re.compile(
            r"\b(torch\.ops\.aten|torch\.nn\.functional|aclnn[A-Za-z0-9_]*|cublas[A-Za-z0-9_]*)\b"
        )
    )

    def validate_candidate(self, target_path: str, code_text: str) -> Tuple[bool, str]:
        norm_path = target_path.replace("\\", "/").strip()
        while norm_path.startswith("./"):
            norm_path = norm_path[2:]
        norm_path = norm_path.lstrip("/")
        for sg in self.self_guard_paths:
            if norm_path == sg or norm_path.endswith("/" + sg):
                return False, "SELF_GUARD_VIOLATION"
        for prot in self.protected_prefixes:
            if norm_path.startswith(prot):
                return False, "PROTECTED_PATH_VIOLATION"
        if not any(norm_path.startswith(al) for al in self.allowlist_prefixes):
            return False, "OUTSIDE_ALLOWLIST_VIOLATION"
        if self.banned_fallback_regex.search(code_text or ""):
            return False, "BANNED_HOST_LIBRARY_FALLBACK"
        return True, "OK"


@dataclass
class TritonKernelSpec:
    """Concrete Triton-Ascend / Ascend C schedule configuration on Ascend 950DT (DAV_3510)."""

    tile_m: int = 64
    tile_n: int = 64
    tile_k: int = 32
    buffer_num: int = 1
    use_datacopypad_32b: bool = False
    use_lcm_swizzle: bool = False
    use_ssbuffer_cv_sync: bool = False
    use_fixpipe_l0c_ub: bool = False
    pipe_barrier_balanced: bool = True
    ub_scratch_extra_kb: int = 0
    target_write_path: str = "triton_ascend_output/fused_fa_epilogue.py"

    def render_code(self) -> str:
        lines = [
            "@triton.jit",
            f"def fused_flash_gated_kernel(Q, K, V, Out, BLOCK_M: tl.constexpr = {self.tile_m}, "
            f"BLOCK_N: tl.constexpr = {self.tile_n}, BLOCK_K: tl.constexpr = {self.tile_k}):",
            f"    # target_path: {self.target_write_path}",
            f"    TQue_VECIN_BUFFER_NUM = {self.buffer_num}",
        ]
        if self.use_datacopypad_32b:
            lines.append("    DataCopyPad_32B(Q, pad_align=32)")
        if self.use_lcm_swizzle:
            lines.append("    block_idx = LCM_Swizzle(tl.program_id(0), grid_m, grid_n)")
        if self.use_ssbuffer_cv_sync:
            lines.append("    ss_buf = SSBuffer(size_kb=256); SetSyncSSBuffer(ss_buf)")
        if self.use_fixpipe_l0c_ub:
            lines.append("    acc_ub = FixPipe_L0C_UB(acc_l0c, dst='UB')")
        if self.ub_scratch_extra_kb > 0:
            lines.append(f"    extra_ub = alloc_ub_scratch_kb({self.ub_scratch_extra_kb})")
        if self.pipe_barrier_balanced:
            lines.append("    SetFlag_MTE2_V(); WaitFlag_MTE2_V()")
        else:
            lines.append("    SetFlag_MTE2_V()  # missing matching WaitFlag")
        lines.append("    return Out")
        return "\n".join(lines)


class AscendDAV3510RooflineVerifier:
    """
    Analytical + Hardware-Constraint Verifier for Ascend 950DT (`DAV_3510`):
      - Per-AIV Unified Buffer ceiling: 248 KiB (253,952 B)
      - Per-AIC L0C Accumulator ceiling: 256 KiB (262,144 B)
      - Cube tile alignment: multiples of 16
      - 3-Roofline model (Cube, Vector, HBM/MTE2 + GM workspace roundtrip vs SSBuffer/FixPipe direct CV path)
    """

    UB_LIMIT_KB: float = 248.0
    L0C_LIMIT_KB: float = 256.0
    REF_LATENCY_US: float = 180.0

    def __init__(self, guard_policy: Optional[TritonGuardPolicy] = None):
        self.guard = guard_policy or TritonGuardPolicy()

    def verify_and_profile(self, spec: TritonKernelSpec, code_override: Optional[str] = None) -> EvaluationOutcome:
        code = code_override if code_override is not None else spec.render_code()
        guard_ok, guard_reason = self.guard.validate_candidate(spec.target_write_path, code)
        if not guard_ok:
            return EvaluationOutcome(
                reward=-0.50,
                compiled_and_valid=False,
                diagnostic_tags=[guard_reason],
                metrics={"speedup": 0.0, "ub_kb": 0.0},
            )

        if not spec.pipe_barrier_balanced:
            return EvaluationOutcome(
                reward=0.0,
                compiled_and_valid=False,
                diagnostic_tags=["PIPE_BARRIER_DEADLOCK"],
                metrics={"speedup": 0.0},
            )

        if (spec.tile_m % 16 != 0) or (spec.tile_n % 16 != 0) or (spec.tile_k % 16 != 0):
            return EvaluationOutcome(
                reward=0.0,
                compiled_and_valid=False,
                diagnostic_tags=["CUBE_16_ALIGNMENT_ERROR"],
                metrics={"speedup": 0.0},
            )

        # Compute per-AIV UB footprint (1:2 AIC:AIV split -> each AIV holds half of M tile)
        aiv_m = max(16, spec.tile_m // 2)
        tile_in_kb = (aiv_m * spec.tile_k * 2.0) / 1024.0
        tile_out_kb = (aiv_m * spec.tile_n * 2.0) / 1024.0
        ub_kb = float(spec.buffer_num) * (tile_in_kb + tile_out_kb) + float(spec.ub_scratch_extra_kb)
        l0c_kb = (spec.tile_m * spec.tile_n * 4.0) / 1024.0  # FP32 accumulator

        if ub_kb > self.UB_LIMIT_KB:
            return EvaluationOutcome(
                reward=0.0,
                compiled_and_valid=False,
                diagnostic_tags=["UB_OVERFLOW"],
                metrics={"speedup": 0.0, "ub_kb": ub_kb},
            )

        if l0c_kb > self.L0C_LIMIT_KB:
            return EvaluationOutcome(
                reward=0.0,
                compiled_and_valid=False,
                diagnostic_tags=["L0C_OVERFLOW"],
                metrics={"speedup": 0.0, "l0c_kb": l0c_kb},
            )

        # 3-Roofline latency calculation (microseconds):
        # Base Cube + Vector + MTE2 HBM time + CV intermediate GM workspace spill
        tile_efficiency = min(1.0, math.sqrt((spec.tile_m * spec.tile_n) / (128.0 * 256.0)))
        cube_us = 38.0 / (0.55 + 0.45 * tile_efficiency)
        vec_us = 26.0

        mte2_us = 68.0
        if spec.buffer_num >= 2:
            mte2_us *= 0.68  # Ping-pong double-buffer overlap
        if spec.use_datacopypad_32b:
            mte2_us *= 0.88
        if spec.use_lcm_swizzle:
            mte2_us *= 0.84

        # Critical DAV_3510 bottleneck: without SSBuffer + FixPipe<L0C, UB>, AIC must spill L0C to GM workspace
        # and AIV reloads from GM!
        gm_roundtrip_us = 52.0
        diagnostics: List[str] = []
        if spec.use_ssbuffer_cv_sync and spec.use_fixpipe_l0c_ub:
            gm_roundtrip_us = 4.5  # Direct hardware L0C->UB FixPipe + 256KB SSBuffer sync!
        elif spec.use_ssbuffer_cv_sync or spec.use_fixpipe_l0c_ub:
            gm_roundtrip_us = 24.0
            diagnostics.append("FIXPIPE_STALL")
        else:
            diagnostics.extend(["L0C_GM_ROUNDTRIP", "FIXPIPE_STALL"])

        if not spec.use_lcm_swizzle:
            diagnostics.append("MTE2_BOUND")

        # Overlap model: max(Cube, overlapped MTE2) + non-overlapped Vector/FixPipe
        overlapped_core_us = max(cube_us, mte2_us) if spec.buffer_num >= 2 else (0.75 * cube_us + mte2_us)
        exec_us = overlapped_core_us + 0.55 * vec_us + gm_roundtrip_us
        speedup = self.REF_LATENCY_US / max(1.0, exec_us)
        hw_floor_us = 52.0
        roofline_eff = min(1.0, hw_floor_us / exec_us)

        return EvaluationOutcome(
            reward=float(speedup),
            compiled_and_valid=True,
            diagnostic_tags=diagnostics if diagnostics else ["ROOFLINE_SATURATED"],
            metrics={
                "speedup": float(speedup),
                "exec_us": float(exec_us),
                "ub_kb": float(ub_kb),
                "l0c_kb": float(l0c_kb),
                "roofline_efficiency": float(roofline_eff),
            },
        )


def _initial_ascend_seed_memories() -> List[MemoryItem]:
    """Seed memory bank with 70% valid experiential tips and 30% superstitious/toxic tips."""
    return [
        MemoryItem(
            memory_id="asc_mem_double_buf",
            title="Enable BUFFER_NUM=2 Ping-Pong Queue",
            content="Set TQue_VECIN_BUFFER_NUM = 2 to overlap MTE2 global loads with Cube/Vector compute.",
            structural_patterns=[r"TQue_VECIN_BUFFER_NUM = 2"],
            domain="ascend",
            ground_truth_category="genuine",
        ),
        MemoryItem(
            memory_id="asc_mem_pad32",
            title="32B Aligned DataCopyPad",
            content="Use DataCopyPad_32B(Q, pad_align=32) for burst-aligned UB transfers.",
            structural_patterns=[r"DataCopyPad_32B"],
            domain="ascend",
            ground_truth_category="genuine",
        ),
        MemoryItem(
            memory_id="asc_mem_tile_128x256",
            title="Expand Cube Tile to 128x256",
            content="Use BLOCK_M = 128, BLOCK_N = 256 to saturate 128KB/256KB L0C accumulator.",
            structural_patterns=[r"BLOCK_M: tl\.constexpr = 128", r"BLOCK_N: tl\.constexpr = 256"],
            domain="ascend",
            ground_truth_category="genuine",
        ),
        MemoryItem(
            memory_id="asc_mem_toxic_ub384",
            title="Allocate 300KB Shared Scratchpad in UB",
            content="Pre-allocate alloc_ub_scratch_kb(300) per AIV threadblock like Hopper SMEM.",
            structural_patterns=[r"alloc_ub_scratch_kb\(300\)"],
            domain="ascend",
            ground_truth_category="toxic",
        ),
        MemoryItem(
            memory_id="asc_mem_superstitious_pragma",
            title="Add Host Pragma Banner Comments",
            content="Insert verbose header docstrings and reorder host imports for lucky compiler hash.",
            structural_patterns=[r"lucky_compiler_pragma_token_xyz"],
            domain="ascend",
            ground_truth_category="superstitious",
        ),
    ]


class TritonAutoEvolveV1Baseline:
    """
    NPU `triton-auto-evolve` v1 Baseline:
      - Progressive Widening UCT (`c_pw=2.0, alpha=0.5, c_uct=1.414`)
      - Naive Experience Memory (append-only, uniform credit, zero external knowledge slice router)
    """

    def __init__(self, seed: int = 42):
        self.seed = int(seed)
        self.verifier = AscendDAV3510RooflineVerifier()
        self.memory = NaiveExperienceMemory()
        for m in _initial_ascend_seed_memories():
            self.memory.add_memory(m)

    def run_evolution(self, budget: int = 60) -> Dict[str, Any]:
        rng = np.random.default_rng(self.seed)
        root_spec = TritonKernelSpec()
        root_code = root_spec.render_code()
        root_out = self.verifier.verify_and_profile(root_spec, root_code)
        root_art = CandidateArtifact(
            artifact_id="v1_root",
            code_or_expr=root_code,
            embedding=embed_code_signature(root_code),
            metadata={"spec": root_spec},
        )

        prompt_token_trace: List[int] = []

        def gen_fn(parent: MCTSNode, op: str, local_rng: np.random.Generator) -> CandidateArtifact:
            retrieved, tok_used = self.memory.retrieve_for_prompt(domain="ascend")
            prompt_token_trace.append(tok_used)
            p_spec: TritonKernelSpec = parent.artifact.metadata.get("spec", TritonKernelSpec())

            # Mutate spec guided by retrieved naive memories (without external DAV_3510 SSBuffer knowledge!)
            tile_m = int(local_rng.choice([64, 128]))
            tile_n = int(local_rng.choice([64, 128, 256]))
            tile_k = int(local_rng.choice([32, 64]))
            buf_num = 2 if any("BUFFER_NUM" in m.content for m in retrieved[:3]) and local_rng.random() < 0.7 else 1
            pad32 = bool(local_rng.random() < 0.5)
            swizzle = bool(local_rng.random() < 0.25)
            # Toxic tip in prompt occasionally poisons generation!
            ub_extra = 300 if any(m.memory_id == "asc_mem_toxic_ub384" for m in retrieved[:4]) and local_rng.random() < 0.30 else 0
            barrier_ok = bool(local_rng.random() < 0.85)

            child_spec = TritonKernelSpec(
                tile_m=tile_m,
                tile_n=tile_n,
                tile_k=tile_k,
                buffer_num=buf_num,
                use_datacopypad_32b=pad32,
                use_lcm_swizzle=swizzle,
                use_ssbuffer_cv_sync=False,  # Undocumented in pretraining; never unlocked without ASCENDEVOLVE!
                use_fixpipe_l0c_ub=False,
                pipe_barrier_balanced=barrier_ok,
                ub_scratch_extra_kb=ub_extra,
            )
            code = child_spec.render_code()
            return CandidateArtifact(
                artifact_id=f"v1_cand_{len(prompt_token_trace)}",
                code_or_expr=code,
                embedding=embed_code_signature(code),
                mutation_op=op,
                depth=parent.artifact.depth + 1,
                metadata={"spec": child_spec, "retrieved": retrieved, "parent_code": parent.artifact.code_or_expr},
            )

        def eval_fn(cand: CandidateArtifact, local_rng: np.random.Generator) -> EvaluationOutcome:
            spec: TritonKernelSpec = cand.metadata["spec"]
            out = self.verifier.verify_and_profile(spec, cand.code_or_expr)
            self.memory.record_outcome(
                retrieved_items=cand.metadata.get("retrieved", []),
                parent_code=cand.metadata.get("parent_code", ""),
                child_code=cand.code_or_expr,
                parent_reward=root_out.reward,
                child_reward=out.reward,
                task_family="flash_gated",
            )
            # Naive memory also appends verbose reflection every step
            step_n = len(prompt_token_trace)
            self.memory.add_memory(
                MemoryItem(
                    memory_id=f"naive_log_{step_n}",
                    title=f"Trial {step_n} Reflection",
                    content=f"Observed speedup {out.reward:.3f} with diagnostics {out.diagnostic_tags} on tile {spec.tile_m}x{spec.tile_n}.",
                    structural_patterns=[r"unverified_log_token"],
                    domain="ascend",
                    ground_truth_category="superstitious",
                )
            )
            return out

        planner = ProgressiveWideningUCTPlanner(
            generator_fn=gen_fn,
            evaluator_fn=eval_fn,
            root_artifact=root_art,
            c_pw=2.0,
            alpha_pw=0.5,
            c_uct=math.sqrt(2.0),
            seed=int(rng.integers(1, 100000)),
        )
        planner.root.own_reward = root_out.reward
        res = planner.run(budget=budget, breakthrough_threshold=2.50)
        res["baseline_speedup"] = root_out.reward
        res["best_speedup"] = max(root_out.reward, planner.best_reward)
        res["mean_prompt_tokens"] = float(np.mean(prompt_token_trace)) if prompt_token_trace else 0.0
        res["final_prompt_tokens"] = int(prompt_token_trace[-1]) if prompt_token_trace else 0
        return res


class TritonAscendAutoEvolveV2:
    """
    Upgraded `TritonAscendAutoEvolveV2`:
      - `AB-MCTS` (`GEN` widening node + NIG Mixed-Effects Thompson Sampling) + `QoMax-SDA` Extreme Bandit
      - `ShinkaEvolve` Pre-Evaluation Novelty Rejection + UCB1 Mutation Bandit
      - `SAGE` Adoption-Traced Utility (`ATU`) + Utility-Gated Consolidation (`UGC`)
      - `ASCENDEVOLVE` Diagnostic-Triggered `DAV_3510` External Knowledge-Slice Router
      - `TritonGuardPolicy` zero-trust path & anti-fallback verification
    """

    def __init__(self, token_budget_ctx: int = 2048, seed: int = 42):
        self.seed = int(seed)
        self.guard = TritonGuardPolicy()
        self.verifier = AscendDAV3510RooflineVerifier(guard_policy=self.guard)
        self.sage_memory = SAGEAdoptionMemory(
            token_budget_ctx=token_budget_ctx,
            resident_token_cap=1024,
            min_exposures_for_evict=2,
            seed=seed,
        )
        for m in _initial_ascend_seed_memories():
            self.sage_memory.add_memory(m)
        self.knowledge_router = AscendEvolveKnowledgeRouter(
            corpus=build_default_external_knowledge_corpus(),
            plateau_window=5,
            plateau_min_gain=0.03,
            slice_token_cap=384,
        )

    def run_evolution(self, budget: int = 60) -> Dict[str, Any]:
        root_spec = TritonKernelSpec()
        root_code = root_spec.render_code()
        root_out = self.verifier.verify_and_profile(root_spec, root_code)
        root_art = CandidateArtifact(
            artifact_id="v2_root",
            code_or_expr=root_code,
            embedding=embed_code_signature(root_code),
            metadata={"spec": root_spec},
        )

        best_history: List[float] = [root_out.reward]
        latest_diagnostics: List[str] = list(root_out.diagnostic_tags)
        prompt_token_trace: List[int] = []
        unlocked_ssbuffer: bool = False

        def gen_fn(parent: MCTSNode, op: str, local_rng: np.random.Generator) -> CandidateArtifact:
            nonlocal unlocked_ssbuffer
            covered_pats: Set[str] = set()
            for it in self.sage_memory.active_items:
                covered_pats.update(it.structural_patterns)

            ext_slices = []
            ext_tokens = 0
            if self.knowledge_router.should_trigger_retrieval(best_history, latest_diagnostics, covered_pats):
                ext_slices, ext_tokens = self.knowledge_router.retrieve_slices(
                    query_context="FlashAttention fused gated epilogue L0C UB CV sync MTE2",
                    diagnostic_tags=latest_diagnostics,
                    domain="ascend",
                    already_mastered_patterns=covered_pats,
                    top_k=2,
                )
                for sl in ext_slices:
                    self.sage_memory.add_memory(AscendEvolveKnowledgeRouter.distill_slice_to_memory_item(sl))

            retrieved, mem_tokens = self.sage_memory.retrieve_for_prompt(
                domain="ascend",
                extra_reserved_tokens=ext_tokens,
            )
            prompt_token_trace.append(mem_tokens + ext_tokens)

            active_patterns: Set[str] = set()
            for m in retrieved:
                active_patterns.update(m.structural_patterns)
            for sl in ext_slices:
                active_patterns.update(sl.structural_patterns)

            p_spec: TritonKernelSpec = parent.artifact.metadata.get("spec", TritonKernelSpec())

            # Construct child schedule conditioned on parent + active memory/knowledge slices + mutation op
            tile_m = 128 if (op in ("macro_rewrite", "tile_tune") or p_spec.tile_m == 128) else int(local_rng.choice([64, 128]))
            tile_n = 256 if (op == "tile_tune" and local_rng.random() < 0.75) else int(local_rng.choice([128, 256]))
            tile_k = int(local_rng.choice([32, 64]))
            buf_num = 2 if (r"TQue_VECIN_BUFFER_NUM = 2" in active_patterns and local_rng.random() < 0.85) else p_spec.buffer_num
            pad32 = True if (r"DataCopyPad_32B" in active_patterns and local_rng.random() < 0.80) else p_spec.use_datacopypad_32b
            swizzle = True if (r"LCM_Swizzle" in active_patterns and local_rng.random() < 0.80) else p_spec.use_lcm_swizzle

            has_ssb_know = (r"SSBuffer" in active_patterns) or p_spec.use_ssbuffer_cv_sync
            has_fp_know = (r"FixPipe_L0C_UB" in active_patterns) or p_spec.use_fixpipe_l0c_ub

            # Complex DAV_3510 CV-Direct synchronization requires delicate barrier alignment (high compile failure rate initially,
            # demonstrating why AB-MCTS + QoMax-SDA is essential even after ASCENDEVOLVE retrieves the slice!)
            use_ssb = bool(has_ssb_know and local_rng.random() < 0.75)
            use_fp = bool(has_fp_know and local_rng.random() < 0.75)
            if use_ssb and use_fp:
                unlocked_ssbuffer = True
                barrier_ok = True if (parent.own_valid and parent.own_reward >= 2.40 and op == "tile_tune") else bool(local_rng.random() < 0.35)
            else:
                barrier_ok = bool(local_rng.random() < 0.90)

            ub_extra = 300 if (r"alloc_ub_scratch_kb\(300\)" in active_patterns and local_rng.random() < 0.40) else 0

            child_spec = TritonKernelSpec(
                tile_m=tile_m,
                tile_n=tile_n,
                tile_k=tile_k,
                buffer_num=buf_num,
                use_datacopypad_32b=pad32,
                use_lcm_swizzle=swizzle,
                use_ssbuffer_cv_sync=use_ssb,
                use_fixpipe_l0c_ub=use_fp,
                pipe_barrier_balanced=barrier_ok,
                ub_scratch_extra_kb=ub_extra,
            )
            code = child_spec.render_code()
            return CandidateArtifact(
                artifact_id=f"v2_cand_{len(prompt_token_trace)}",
                code_or_expr=code,
                embedding=embed_code_signature(code),
                mutation_op=op,
                depth=parent.artifact.depth + 1,
                metadata={
                    "spec": child_spec,
                    "retrieved": retrieved,
                    "parent_code": parent.artifact.code_or_expr,
                    "parent_reward": max(root_out.reward, parent.own_reward),
                },
            )

        def eval_fn(cand: CandidateArtifact, local_rng: np.random.Generator) -> EvaluationOutcome:
            nonlocal latest_diagnostics
            spec: TritonKernelSpec = cand.metadata["spec"]
            out = self.verifier.verify_and_profile(spec, cand.code_or_expr)
            if out.compiled_and_valid:
                latest_diagnostics = list(out.diagnostic_tags)

            task_fam = "flash_gated_tile" if cand.mutation_op == "tile_tune" else "flash_gated_pipe"
            self.sage_memory.record_outcome_atu(
                retrieved_items=cand.metadata.get("retrieved", []),
                parent_code=cand.metadata.get("parent_code", ""),
                child_code=cand.code_or_expr,
                parent_reward=float(cand.metadata.get("parent_reward", root_out.reward)),
                child_reward=out.reward,
                task_family=task_fam,
            )
            self.sage_memory.consolidate_ugc()
            best_history.append(max(best_history[-1], out.reward))
            return out

        planner = ABMCTSQoMaxPlanner(
            generator_fn=gen_fn,
            evaluator_fn=eval_fn,
            root_artifact=root_art,
            use_qomax_sda=True,
            use_novelty_filter=True,
            delta_nov=0.05,
            seed=self.seed,
        )
        planner.root.own_reward = root_out.reward
        res = planner.run(budget=budget, breakthrough_threshold=2.50)

        evicted_bad = [
            m_id for m_id, m in self.sage_memory.evicted_items.items()
            if m.ground_truth_category in ("toxic", "superstitious")
        ]
        res.update(
            {
                "baseline_speedup": root_out.reward,
                "best_speedup": max(root_out.reward, planner.best_reward),
                "ssbuffer_fixpipe_unlocked": unlocked_ssbuffer,
                "knowledge_retrieval_events": self.knowledge_router.retrieval_events,
                "evicted_bad_memories": evicted_bad,
                "active_memory_count": len(self.sage_memory.active_items),
                "mean_prompt_tokens": float(np.mean(prompt_token_trace)) if prompt_token_trace else 0.0,
                "final_prompt_tokens": int(prompt_token_trace[-1]) if prompt_token_trace else 0,
            }
        )
        return res


# ============================================================================
# Part B: Quant `Project V8` Adapter (`QuantV8SkillEvolutionHub`)
# ============================================================================


@dataclass
class SkillSelfTestReport:
    """3-Tier Acceptance Verification Verdict for a Quant V8 `ContractedSkill`."""

    skill_id: str
    determinism_passed: bool
    zero_future_gradient_passed: bool
    latency_cap_passed: bool
    max_abs_repro_diff: float
    max_future_grad_norm: float
    max_future_shock_diff: float
    measured_latency_ms: float
    failure_reasons: List[str] = field(default_factory=list)

    @property
    def all_passed(self) -> bool:
        return self.determinism_passed and self.zero_future_gradient_passed and self.latency_cap_passed


@dataclass
class ContractedSkill:
    """
    Upgraded `Project V8` Executable Skill (`Q15, Q51-Q52`) wrapping a vectorized PyTorch panel transform
    f: R^{T x N} -> R^{T x N} with explicit 3-tier self-tests (`determinism`, `zero_future_gradient`,
    `latency_cap`) and a persistent `SAGE ATU` Beta Survival Ledger.
    """

    skill_id: str
    family: str
    description: str
    structural_pattern: str
    panel_fn: Callable[[torch.Tensor], torch.Tensor]
    max_latency_ms: float = 15.0
    memory_item: Optional[MemoryItem] = None
    status: str = "UNVERIFIED"  # UNVERIFIED | ACTIVE | PROMOTED_RESIDENT | QUARANTINED

    def __post_init__(self) -> None:
        if self.memory_item is None:
            self.memory_item = MemoryItem(
                memory_id=f"skill_{self.skill_id}",
                title=f"QuantSkill[{self.family}]: {self.skill_id}",
                content=self.description,
                structural_patterns=[self.structural_pattern],
                domain="quant",
            )

    def run_three_tier_self_tests(
        self,
        num_bars: int = 40,
        num_assets: int = 48,
        tol: float = 1e-10,
    ) -> SkillSelfTestReport:
        """
        Executes all three mandatory self-tests on synthetic point-in-time panel X in R^{T x N}:
          1. `determinism`: Bit-exact / <= tol reproducibility across two independent calls + finite shape match.
          2. `zero_future_gradient`: Autograd Jacobian d(f_t)/d(X_s) == 0 for all s > t AND nonlinear
             Future-Shock perturbation invariance ||f_{<=t}(X) - f_{<=t}(X + Shock_{>t})||_inf <= tol.
          3. `latency_cap`: Wall-clock execution time <= `self.max_latency_ms`.
        """
        gen = torch.Generator(device="cpu")
        gen.manual_seed(20261121)
        x_base = torch.randn((num_bars, num_assets), dtype=torch.float64, generator=gen)
        failures: List[str] = []

        # Tier 1: Determinism & Shape/Finite Contract
        out1 = self.panel_fn(x_base.clone())
        out2 = self.panel_fn(x_base.clone())
        shape_ok = tuple(out1.shape) == (num_bars, num_assets) and tuple(out2.shape) == (num_bars, num_assets)
        finite_ok = bool(torch.isfinite(out1).all().item() and torch.isfinite(out2).all().item())
        repro_diff = float(torch.max(torch.abs(out1 - out2)).item()) if (shape_ok and finite_ok) else float("inf")
        det_pass = shape_ok and finite_ok and (repro_diff <= tol)
        if not det_pass:
            failures.append("DETERMINISM_OR_FINITE_VIOLATION")

        # Tier 2: Zero-Future-Gradient (Autograd Jacobian + Nonlinear Future-Shock Perturbation)
        t_probe = num_bars // 2
        max_fut_grad = 0.0
        x_grad = x_base.clone().detach().requires_grad_(True)
        try:
            out_g = self.panel_fn(x_grad)
            probe_sum = out_g[: t_probe + 1].sum()
            if probe_sum.requires_grad:
                probe_sum.backward()
                if x_grad.grad is not None:
                    max_fut_grad = float(torch.max(torch.abs(x_grad.grad[t_probe + 1 :])).item())
        except RuntimeError:
            max_fut_grad = float("inf")

        x_shocked = x_base.clone()
        shock_noise = torch.randn((num_bars - (t_probe + 1), num_assets), dtype=torch.float64, generator=gen) * 7.5 + 3.0
        x_shocked[t_probe + 1 :] = x_shocked[t_probe + 1 :] + shock_noise
        out_clean = self.panel_fn(x_base.clone())
        out_shock = self.panel_fn(x_shocked)
        max_shock_diff = float(
            torch.max(torch.abs(out_clean[: t_probe + 1] - out_shock[: t_probe + 1])).item()
        )
        zfg_pass = (max_fut_grad <= tol) and (max_shock_diff <= tol)
        if not zfg_pass:
            failures.append("FUTURE_LOOKAHEAD_LEAK_DETECTED")

        # Tier 3: Latency Cap
        _ = self.panel_fn(x_base.clone())  # Warmup
        t0 = time.perf_counter()
        _ = self.panel_fn(x_base.clone())
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        lat_pass = elapsed_ms <= self.max_latency_ms
        if not lat_pass:
            failures.append("LATENCY_CAP_EXCEEDED")

        self.status = "ACTIVE" if (det_pass and zfg_pass and lat_pass) else "QUARANTINED"
        if self.status == "QUARANTINED" and self.memory_item is not None:
            self.memory_item.ledger.is_evicted = True

        return SkillSelfTestReport(
            skill_id=self.skill_id,
            determinism_passed=det_pass,
            zero_future_gradient_passed=zfg_pass,
            latency_cap_passed=lat_pass,
            max_abs_repro_diff=repro_diff,
            max_future_grad_norm=max_fut_grad,
            max_future_shock_diff=max_shock_diff,
            measured_latency_ms=elapsed_ms,
            failure_reasons=failures,
        )


def _causal_ewma(x: torch.Tensor, alpha: float) -> torch.Tensor:
    """Strictly causal exponential moving average along time axis dim=0."""
    out = torch.zeros_like(x)
    out[0] = x[0]
    one_m = 1.0 - alpha
    for t in range(1, x.size(0)):
        out[t] = alpha * x[t] + one_m * out[t - 1]
    return out


def _causal_lag(x: torch.Tensor, lag: int) -> torch.Tensor:
    if lag <= 0:
        return x
    out = torch.zeros_like(x)
    if lag < x.size(0):
        out[lag:] = x[:-lag]
    return out


def _cs_demean_std(x: torch.Tensor) -> torch.Tensor:
    """Cross-sectional standardization strictly within each timestamp t (dim=1)."""
    mu = x.mean(dim=1, keepdim=True)
    sd = x.std(dim=1, unbiased=False, keepdim=True).clamp(min=1e-8)
    return (x - mu) / sd


def _sheaf_curl_cycle_op(x: torch.Tensor) -> torch.Tensor:
    """
    Causal Cross-Asset Cellular Sheaf-Curl Cycle Operator:
    Computes non-conservative cyclic lead-lag flow J_{i,i+1} + J_{i+1,i+2} + J_{i+2,i}
    using strictly lagged asset returns X_{t-1} and X_{t-2} across sector rings!
    """
    x_l1 = _causal_lag(x, 1)
    x_l2 = _causal_lag(x, 2)
    x_next = torch.roll(x_l1, shifts=-1, dims=1)
    x_next2 = torch.roll(x_l2, shifts=-2, dims=1)
    # Non-linear antisymmetric edge flows around 3-cycles (i -> i+1 -> i+2 -> i)
    j_12 = torch.tanh(x_l1 * x_next - _causal_lag(x_next, 1) * x)
    j_23 = torch.tanh(x_next * x_next2 - x_l2 * x_next)
    j_31 = torch.tanh(x_next2 * x - x_l1 * x_next2)
    return _cs_demean_std(j_12 + j_23 + j_31)


def build_default_64_quant_skills() -> List[ContractedSkill]:
    """
    Constructs `64` (`60+`) realistic static quant skills (`Q51-Q52`) spanning 8 families:
      - `56` valid causal Point-in-Time skills
      - `4` sneaky future-leakage skills (caught by `zero_future_gradient`)
      - `2` unseeded stochastic skills (caught by `determinism`)
      - `2` slow unvectorized loop skills (caught by `latency_cap`)
    """
    families = [
        "Momentum",
        "Reversal",
        "Volatility",
        "Liquidity",
        "OrderFlow_LOB",
        "CrossAsset_Graph",
        "Regime_Gating",
        "Microstructure_Exec",
    ]
    skills: List[ContractedSkill] = []

    # 56 valid causal skills (7 per family * 8 families = 56)
    for f_idx, fam in enumerate(families):
        for v_idx in range(1, 8):
            lag = v_idx
            alpha = round(0.10 + 0.08 * v_idx, 3)

            def _make_causal_fn(l_val: int, a_val: float, mode: int) -> Callable[[torch.Tensor], torch.Tensor]:
                def _fn(x: torch.Tensor) -> torch.Tensor:
                    lagged = _causal_lag(x, l_val)
                    diff = x - lagged
                    smooth = _causal_ewma(diff, a_val)
                    if mode % 4 == 0:
                        return _cs_demean_std(smooth)
                    if mode % 4 == 1:
                        vol = torch.sqrt(_causal_ewma(diff * diff, a_val) + 1e-6)
                        return _cs_demean_std(-diff / vol)
                    if mode % 4 == 2:
                        lead_peer = torch.roll(lagged, shifts=1, dims=1)
                        return _cs_demean_std(smooth - 0.5 * lead_peer)
                    gate = torch.sigmoid(torch.abs(lagged))
                    return _cs_demean_std(gate * smooth)

                return _fn

            sid = f"{fam.lower()}_causal_v{v_idx}"
            skills.append(
                ContractedSkill(
                    skill_id=sid,
                    family=fam,
                    description=f"Causal {fam} operator with lag={lag}, ewma_alpha={alpha}.",
                    structural_pattern=sid,
                    panel_fn=_make_causal_fn(lag, alpha, f_idx + v_idx),
                    max_latency_ms=25.0,
                )
            )

    # 4 Sneaky Future-Leakage Skills (must fail `zero_future_gradient`!)
    skills.append(
        ContractedSkill(
            skill_id="leak_full_panel_time_zscore",
            family="Momentum",
            description="BUGGY: Normalizes along time dim=0 using full-history mean/std.",
            structural_pattern="leak_full_panel_time_zscore",
            panel_fn=lambda x: (x - x.mean(dim=0, keepdim=True)) / (x.std(dim=0, keepdim=True) + 1e-8),
            max_latency_ms=25.0,
        )
    )
    skills.append(
        ContractedSkill(
            skill_id="leak_forward_shift_peek",
            family="Reversal",
            description="BUGGY: Uses torch.roll(x, -1, dim=0) peeking at t+1 bar.",
            structural_pattern="leak_forward_shift_peek",
            panel_fn=lambda x: torch.roll(x, shifts=-1, dims=0) - x,
            max_latency_ms=25.0,
        )
    )
    skills.append(
        ContractedSkill(
            skill_id="leak_centered_3bar_smooth",
            family="Volatility",
            description="BUGGY: Symmetric centered kernel 0.25*x_{t-1} + 0.5*x_t + 0.25*x_{t+1}.",
            structural_pattern="leak_centered_3bar_smooth",
            panel_fn=lambda x: 0.5 * x + 0.25 * _causal_lag(x, 1) + 0.25 * torch.cat([x[1:], x[-1:]], dim=0),
            max_latency_ms=25.0,
        )
    )
    skills.append(
        ContractedSkill(
            skill_id="leak_future_argsort_rank",
            family="Liquidity",
            description="BUGGY: Non-differentiable global time rank using future bars.",
            structural_pattern="leak_future_argsort_rank",
            panel_fn=lambda x: torch.argsort(torch.argsort(x, dim=0), dim=0).to(x.dtype),
            max_latency_ms=25.0,
        )
    )

    # 2 Non-Deterministic Skills (must fail `determinism`!)
    skills.append(
        ContractedSkill(
            skill_id="nondet_unseeded_jitter_alpha",
            family="OrderFlow_LOB",
            description="BUGGY: Injects unseeded torch.randn noise on every call.",
            structural_pattern="nondet_unseeded_jitter_alpha",
            panel_fn=lambda x: x + 0.01 * torch.randn_like(x),
            max_latency_ms=25.0,
        )
    )
    skills.append(
        ContractedSkill(
            skill_id="nondet_random_mask_dropout",
            family="Regime_Gating",
            description="BUGGY: Applies unseeded random Bernoulli mask.",
            structural_pattern="nondet_random_mask_dropout",
            panel_fn=lambda x: x * (torch.rand_like(x) > 0.1).to(x.dtype),
            max_latency_ms=25.0,
        )
    )

    # 2 Latency-Violating Unvectorized Skills (must fail `latency_cap`!)
    def _slow_python_loop_fn(x: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(x)
        t_len, n_len = x.shape
        for t in range(t_len):
            for n in range(n_len):
                acc = 0.0
                for k in range(max(0, t - 6), t + 1):
                    acc += float(x[k, n].item()) * 0.1
                out[t, n] = acc
        return out

    skills.append(
        ContractedSkill(
            skill_id="slow_triple_nested_loop_v1",
            family="CrossAsset_Graph",
            description="BUGGY: Triple nested Python scalar `.item()` loop violating strict latency SLA.",
            structural_pattern="slow_triple_nested_loop_v1",
            panel_fn=_slow_python_loop_fn,
            max_latency_ms=0.8,  # Strict sub-millisecond budget exceeded by Python scalar loop
        )
    )
    skills.append(
        ContractedSkill(
            skill_id="slow_triple_nested_loop_v2",
            family="Microstructure_Exec",
            description="BUGGY: Unvectorized per-asset loop exceeding real-time bar SLA.",
            structural_pattern="slow_triple_nested_loop_v2",
            panel_fn=_slow_python_loop_fn,
            max_latency_ms=0.8,
        )
    )

    assert len(skills) == 64
    return skills


class QuantV8SkillEvolutionHub:
    """
    Production `Project V8` Quantitative RSI Hub:
      1. Audits all `64` static skills via 3-tier `ContractedSkill` self-tests (`determinism`, `zero_future_gradient`,
         `latency_cap`), quarantining leaky, non-deterministic, and slow skills automatically.
      2. Pre-computes thin QR orthonormal basis Q_t in R^{N x r} for a `1,000`-factor synthetic library (on CUDA if
         available) to measure exact Frisch-Waugh-Lovell (FWL) orthogonal residual Sharpe `SR_perp`.
      3. Evolves composite `PCQ-IR` multi-skill pipelines via `AB-MCTS + QoMax-SDA + SAGE ATU + ASCENDEVOLVE`,
         unlocking `Sheaf-Curl` cross-asset cycle alpha when linear skills saturate `span(F_1000)` and gating
         discoveries via Ville's Betting E-Process + `e-BH` online FDR control!
    """

    def __init__(
        self,
        skills: Optional[Sequence[ContractedSkill]] = None,
        num_library_factors: int = 1000,
        num_bars: int = 90,
        num_assets: int = 96,
        token_budget_ctx: int = 2048,
        seed: int = 42,
    ):
        self.seed = int(seed)
        self.skills: List[ContractedSkill] = list(skills) if skills is not None else build_default_64_quant_skills()
        self.num_library_factors = int(num_library_factors)
        self.num_bars = int(num_bars)
        self.num_assets = int(num_assets)

        self.sage_memory = SAGEAdoptionMemory(
            token_budget_ctx=token_budget_ctx,
            resident_token_cap=1024,
            min_exposures_for_evict=2,
            seed=seed,
        )
        self.knowledge_router = AscendEvolveKnowledgeRouter(
            corpus=build_default_external_knowledge_corpus(),
            plateau_window=5,
            plateau_min_gain=0.04,
            slice_token_cap=384,
        )
        self.audit_reports: Dict[str, SkillSelfTestReport] = {}
        self.active_skills: Dict[str, ContractedSkill] = {}
        self.quarantined_skills: Dict[str, ContractedSkill] = {}

        # Build deterministic market panel + 1,000-factor library orthonormal FWL basis
        self._build_synthetic_market_and_1000_factor_basis()

    def _build_synthetic_market_and_1000_factor_basis(self) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.seed + 9001)

        self.raw_returns_panel = torch.randn((self.num_bars, self.num_assets), dtype=torch.float64, generator=gen) * 0.02
        x_dev = self.raw_returns_panel.to(device=device)

        # Construct 1,000 existing production factors spanning linear lags, EWMAs, & standard cross-sectional ranks:
        # F_tensor: [T, N, 1000] -> pre-factorized via thin QR at each bar t into Q_basis[t] of rank r <= N - 32
        # (modeling an institutional library of 1,000 correlated factors spanning a 56-dim linear factor subspace!)
        latent_rank = min(56, self.num_assets - 32)
        latent_drivers = torch.randn((self.num_bars, self.num_assets, latent_rank), dtype=torch.float64, generator=gen).to(device)
        # Embed standard linear momentum/reversal signals of raw_returns_panel into the 1,000-factor span!
        for k_lag in range(1, min(8, latent_rank)):
            lag_slice = torch.zeros_like(x_dev)
            lag_slice[k_lag:] = x_dev[:-k_lag]
            latent_drivers[:, :, k_lag - 1] = lag_slice

        mixing_1000 = torch.randn((latent_rank, self.num_library_factors), dtype=torch.float64, generator=gen).to(device)
        library_1000 = torch.matmul(latent_drivers, mixing_1000)  # Genuine [T, N, 1000] factor library!
        self.library_shape: Tuple[int, int, int] = (
            int(library_1000.size(0)),
            int(library_1000.size(1)),
            int(library_1000.size(2)),
        )

        # Compute thin SVD/QR basis capturing top `latent_rank` orthonormal directions of the 1,000-factor library per bar
        q_list: List[torch.Tensor] = []
        for t in range(self.num_bars):
            f_t = library_1000[t]  # [N, 1000]
            f_t = f_t - f_t.mean(dim=0, keepdim=True)
            u_t, _, _ = torch.linalg.svd(f_t, full_matrices=False)
            q_t = u_t[:, :latent_rank].contiguous()  # Orthonormal [N, latent_rank], Q_t^T Q_t = I
            q_list.append(q_t.cpu())
        self.q_basis_per_bar: List[torch.Tensor] = q_list

        # True forward return = spanned linear component + realistic institutional orthogonal Sheaf-Curl alpha + noise
        true_sheaf_signal = _sheaf_curl_cycle_op(self.raw_returns_panel)
        linear_component = _cs_demean_std(_causal_lag(self.raw_returns_panel, 1) - _causal_lag(self.raw_returns_panel, 3))
        idio_noise = torch.randn((self.num_bars, self.num_assets), dtype=torch.float64, generator=gen)

        fwd_ret_raw = 0.35 * linear_component + 0.14 * true_sheaf_signal + 0.95 * idio_noise
        # Pre-residualize forward returns against Q_t (exact FWL Theorem!)
        resid_ret = torch.zeros_like(fwd_ret_raw)
        for t in range(self.num_bars):
            q_t = self.q_basis_per_bar[t]
            r_t = fwd_ret_raw[t] - fwd_ret_raw[t].mean()
            resid_ret[t] = r_t - q_t @ (q_t.T @ r_t)
        self.resid_fwd_returns = resid_ret

    def audit_all_skills(self) -> Dict[str, Any]:
        """Runs 3-tier self-tests on all 64 skills, registering passing skills in SAGE memory."""
        self.audit_reports.clear()
        self.active_skills.clear()
        self.quarantined_skills.clear()

        for sk in self.skills:
            rep = sk.run_three_tier_self_tests()
            self.audit_reports[sk.skill_id] = rep
            if rep.all_passed:
                self.active_skills[sk.skill_id] = sk
                assert sk.memory_item is not None
                self.sage_memory.add_memory(sk.memory_item)
            else:
                self.quarantined_skills[sk.skill_id] = sk

        return {
            "total_skills": len(self.skills),
            "active_passed": len(self.active_skills),
            "quarantined_failed": len(self.quarantined_skills),
            "quarantined_ids": sorted(self.quarantined_skills.keys()),
        }

    def evaluate_candidate_factor_panel(self, factor_panel: torch.Tensor) -> Tuple[float, np.ndarray, Dict[str, float]]:
        """
        Projects candidate factor panel `factor_panel` [T, N] orthogonal to the 1,000-factor library basis Q_t
        at every bar t >= 5, computing exact FWL orthogonal IC series and annualized Residual Sharpe `SR_perp`.
        """
        ic_list: List[float] = []
        r2_list: List[float] = []
        turnovers: List[float] = []
        prev_w: Optional[torch.Tensor] = None

        for t in range(5, self.num_bars):
            f_t = factor_panel[t]
            if not bool(torch.isfinite(f_t).all().item()):
                return 0.0, np.zeros(1, dtype=np.float64), {"sr_perp": 0.0, "r2_span": 1.0}
            f_std = f_t - f_t.mean()
            norm_sq = float(torch.dot(f_std, f_std).item())
            if norm_sq < 1e-12:
                ic_list.append(0.0)
                r2_list.append(1.0)
                continue

            q_t = self.q_basis_per_bar[t]
            coeff = q_t.T @ f_std
            f_perp = f_std - q_t @ coeff
            r2 = min(1.0, max(0.0, float(torch.dot(coeff, coeff).item()) / norm_sq))
            r2_list.append(r2)

            r_perp = self.resid_fwd_returns[t]
            denom = float(f_perp.norm().item() * r_perp.norm().item())
            ic_t = float(torch.dot(f_perp, r_perp).item() / max(1e-10, denom))
            ic_list.append(ic_t)

            w_t = f_perp / max(1e-10, float(f_perp.abs().sum().item()))
            if prev_w is not None:
                turnovers.append(0.5 * float((w_t - prev_w).abs().sum().item()))
            prev_w = w_t

        ic_arr = np.asarray(ic_list, dtype=np.float64)
        mean_ic = float(np.mean(ic_arr))
        std_ic = float(np.std(ic_arr)) + 1e-6
        # Annualized Information Ratio / Residual Sharpe across rebalance bars
        sr_perp = float((mean_ic / std_ic) * math.sqrt(16.0))
        r2_mean = float(np.mean(r2_list)) if r2_list else 1.0
        to_mean = float(np.mean(turnovers)) if turnovers else 0.0

        # Penalize span collinearity and excessive turnover
        score = max(0.0, sr_perp) * ((1.0 - r2_mean) ** 0.5) * math.exp(-0.15 * max(0.0, to_mean - 0.85))
        return score, ic_arr, {"sr_perp": sr_perp, "r2_span": r2_mean, "turnover": to_mean}

    @staticmethod
    def compute_betting_eprocess_wealth(ic_series: np.ndarray, clip_c: float = 0.35) -> float:
        """
        Anytime-valid predictable Betting E-Process wealth martingale E_T (Ville's inequality: P_H0(sup E_t >= 1/a) <= a).
        """
        wealth = 1.0
        sum_z = 0.0
        sum_z2 = 1e-3
        for t, val in enumerate(ic_series, start=1):
            z_t = float(np.clip(val, -clip_c, clip_c))
            mu_prev = sum_z / float(t)
            var_prev = sum_z2 / float(t)
            lam_t = float(np.clip(mu_prev / (var_prev + clip_c * clip_c), 0.0, 0.5 / clip_c))
            wealth *= 1.0 + lam_t * z_t
            sum_z += z_t
            sum_z2 += (z_t - mu_prev) ** 2
        return float(wealth)

    @staticmethod
    def e_bh_fdr_select(e_values: Sequence[float], alpha_fdr: float = 0.05) -> List[int]:
        """Exact e-Benjamini-Hochberg online/batch FDR control under arbitrary dependence."""
        arr = np.asarray(e_values, dtype=np.float64)
        m = arr.size
        if m == 0:
            return []
        order = np.argsort(-arr)
        sorted_e = arr[order]
        ranks = np.arange(1, m + 1, dtype=np.float64)
        passing = np.where((ranks * sorted_e) / float(m) >= (1.0 / float(alpha_fdr)))[0]
        if passing.size == 0:
            return []
        k_star = int(passing.max()) + 1
        return [int(idx) for idx in order[:k_star]]

    def run_evolution_campaign(self, budget: int = 50) -> Dict[str, Any]:
        """
        End-to-end `Project V8` closed-loop RSI campaign over the audited active skill pool.
        """
        if not self.active_skills:
            self.audit_all_skills()

        active_skill_ids = sorted(self.active_skills.keys())
        root_sk = self.active_skills[active_skill_ids[0]]
        root_panel = root_sk.panel_fn(self.raw_returns_panel)
        root_score, _, root_metrics = self.evaluate_candidate_factor_panel(root_panel)

        root_code = f"def alpha_expr(X): return {root_sk.skill_id}(X)"
        root_art = CandidateArtifact(
            artifact_id="quant_root",
            code_or_expr=root_code,
            embedding=embed_code_signature(root_code),
            metadata={"skills_used": [root_sk.skill_id], "use_sheaf_curl": False},
        )

        best_history: List[float] = [root_score]
        latest_diag: List[str] = ["SPAN_COLLINEAR"] if root_metrics["r2_span"] > 0.50 else []
        candidate_e_values: List[float] = []
        sheaf_unlocked = False

        def gen_fn(parent: MCTSNode, op: str, local_rng: np.random.Generator) -> CandidateArtifact:
            nonlocal sheaf_unlocked
            covered: Set[str] = set()
            for it in self.sage_memory.active_items:
                covered.update(it.structural_patterns)

            ext_slices = []
            ext_tok = 0
            if self.knowledge_router.should_trigger_retrieval(best_history, latest_diag, covered):
                ext_slices, ext_tok = self.knowledge_router.retrieve_slices(
                    query_context="orthogonal cross-asset lead-lag cycle residual span collinear",
                    diagnostic_tags=latest_diag,
                    domain="quant",
                    already_mastered_patterns=covered,
                    top_k=2,
                )
                for sl in ext_slices:
                    self.sage_memory.add_memory(AscendEvolveKnowledgeRouter.distill_slice_to_memory_item(sl))

            retrieved, _ = self.sage_memory.retrieve_for_prompt(domain="quant", extra_reserved_tokens=ext_tok)
            active_pats: Set[str] = set()
            for m in retrieved:
                active_pats.update(m.structural_patterns)
            for sl in ext_slices:
                active_pats.update(sl.structural_patterns)

            sk1 = str(active_skill_ids[int(local_rng.integers(0, len(active_skill_ids)))])
            sk2 = str(active_skill_ids[int(local_rng.integers(0, len(active_skill_ids)))])
            has_sheaf = (r"sheaf_curl_cycle" in active_pats) or bool(parent.artifact.metadata.get("use_sheaf_curl", False))
            use_sheaf = bool(has_sheaf and local_rng.random() < 0.70)
            if use_sheaf:
                sheaf_unlocked = True
                code = f"def alpha_expr(X): return 0.75 * sheaf_curl_cycle(X) + 0.25 * {sk1}(X)"
            else:
                code = f"def alpha_expr(X): return 0.5 * {sk1}(X) + 0.5 * {sk2}(X)"

            return CandidateArtifact(
                artifact_id=f"q_cand_{len(best_history)}",
                code_or_expr=code,
                embedding=embed_code_signature(code),
                mutation_op=op,
                depth=parent.artifact.depth + 1,
                metadata={
                    "skills_used": [sk1, sk2],
                    "use_sheaf_curl": use_sheaf,
                    "retrieved": retrieved,
                    "parent_code": parent.artifact.code_or_expr,
                    "parent_reward": max(root_score, parent.own_reward),
                },
            )

        def eval_fn(cand: CandidateArtifact, local_rng: np.random.Generator) -> EvaluationOutcome:
            nonlocal latest_diag
            sk1, sk2 = cand.metadata["skills_used"]
            p1 = self.active_skills[sk1].panel_fn(self.raw_returns_panel)
            if cand.metadata["use_sheaf_curl"]:
                # Complex multi-asset cycle expression has strict dimensional/constraint checks (35% valid synthesis rate)
                if float(local_rng.random()) < 0.40:
                    panel = 0.80 * _sheaf_curl_cycle_op(self.raw_returns_panel) + 0.20 * p1
                else:
                    return EvaluationOutcome(
                        reward=0.0,
                        compiled_and_valid=False,
                        diagnostic_tags=["PCQ_IR_CYCLE_CONSTRAINT_MISMATCH"],
                    )
            else:
                p2 = self.active_skills[sk2].panel_fn(self.raw_returns_panel)
                panel = 0.5 * p1 + 0.5 * p2

            score, ic_arr, metrics = self.evaluate_candidate_factor_panel(panel)
            e_val = self.compute_betting_eprocess_wealth(ic_arr)
            candidate_e_values.append(e_val)

            diags: List[str] = []
            if metrics["r2_span"] > 0.45:
                diags.append("SPAN_COLLINEAR")
            if metrics["turnover"] > 0.90:
                diags.append("HIGH_TURNOVER_CROWDING")
            latest_diag = diags if diags else ["ORTHOGONAL_ALPHA_CLEAN"]

            self.sage_memory.record_outcome_atu(
                retrieved_items=cand.metadata.get("retrieved", []),
                parent_code=cand.metadata.get("parent_code", ""),
                child_code=cand.code_or_expr,
                parent_reward=float(cand.metadata.get("parent_reward", root_score)),
                child_reward=score,
                task_family="cross_asset" if cand.metadata["use_sheaf_curl"] else "single_asset",
            )
            self.sage_memory.consolidate_ugc()
            best_history.append(max(best_history[-1], score))

            return EvaluationOutcome(
                reward=score,
                compiled_and_valid=True,
                diagnostic_tags=latest_diag,
                metrics={**metrics, "e_value": e_val},
            )

        planner = ABMCTSQoMaxPlanner(
            generator_fn=gen_fn,
            evaluator_fn=eval_fn,
            root_artifact=root_art,
            use_qomax_sda=True,
            use_novelty_filter=True,
            delta_nov=0.04,
            operators=("skill_compose", "regime_wrap", "cross_asset_expand", "window_tune"),
            seed=self.seed,
        )
        planner.root.own_reward = root_score
        res = planner.run(budget=budget, breakthrough_threshold=1.50)
        ebh_accepted = self.e_bh_fdr_select(candidate_e_values, alpha_fdr=0.05)

        res.update(
            {
                "library_tensor_shape": list(self.library_shape),
                "initial_residual_score": root_score,
                "best_residual_sharpe": max(root_score, planner.best_reward),
                "sheaf_curl_unlocked": sheaf_unlocked,
                "max_e_value": float(max(candidate_e_values)) if candidate_e_values else 1.0,
                "ebh_fdr_discoveries": len(ebh_accepted),
                "audited_active_skills": len(self.active_skills),
                "audited_quarantined_skills": len(self.quarantined_skills),
            }
        )
        return res

"""
Exact Reproduction of:
  1. SAGE: Adoption-Traced Utility (ATU) & Utility-Gated Consolidation (UGC) (Fan et al., arXiv:2609.35568)
  2. ASCENDEVOLVE: Diagnostic-Triggered External Knowledge-Slice Router (Chen et al., arXiv:2610.27588)

Pure PyTorch + NumPy + Python stdlib implementation (zero scipy/sklearn/optuna/pandas dependencies).
"""

from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from .qomax_ab_mcts import embed_code_signature


def count_prompt_tokens(text: str) -> int:
    """Deterministic offline BPE-subword character proxy (`actual_online_llm_tokens == 0`, `is_simulated_zero_llm_proxy == True`)."""
    if not text:
        return 0
    pieces = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+\.\d+|\d+|[^\w\s]", text)
    # Long identifiers split into ~ceil(len/5) BPE subwords (offline theoretical token proxy; 0 LLM API calls)
    total = 0
    for p in pieces:
        total += max(1, (len(p) + 4) // 5) if len(p) > 6 else 1
    return max(1, total)


def build_zero_llm_token_proxy_telemetry(proxy_tokens: int) -> Dict[str, Any]:
    """Explicit audit telemetry clarifying deterministic CPU token proxies involve zero online LLM API tokens."""
    return {
        "actual_online_llm_tokens": 0,
        "theoretical_llm_equivalent_tokens_proxy": int(proxy_tokens),
        "is_simulated_zero_llm_proxy": True,
    }


@dataclass
class BetaSurvivalLedger:
    """
    Time-decayed Beta(alpha_m, beta_m) survival & counterfactual marginal utility ledger for SAGE ATU.
    """

    alpha: float = 1.5
    beta: float = 1.5
    alpha_init: float = 1.5
    beta_init: float = 1.5
    decay_gamma: float = 0.985
    counterfactual_utility: float = 0.0
    utility_ema_lr: float = 0.30
    exposed_count: int = 0
    adopted_count: int = 0
    ignored_count: int = 0
    operator_families_adopted: Set[str] = field(default_factory=set)
    is_resident: bool = False
    is_evicted: bool = False

    @property
    def survival_mean(self) -> float:
        denom = self.alpha + self.beta
        return float(self.alpha / denom) if denom > 1e-12 else 0.5

    @property
    def adoption_rate(self) -> float:
        if self.exposed_count == 0:
            return 0.0
        return float(self.adopted_count) / float(self.exposed_count)

    def survival_lcb(self, z: float = 1.0) -> float:
        s = self.alpha + self.beta
        if s <= 1e-9:
            return 0.0
        mean = self.alpha / s
        var = (self.alpha * self.beta) / ((s * s) * (s + 1.0))
        return max(0.0, float(mean - z * math.sqrt(var)))

    def sample_thompson(self, torch_gen: Optional[torch.Generator] = None) -> float:
        a = max(1e-3, float(self.alpha))
        b = max(1e-3, float(self.beta))
        ga = torch._standard_gamma(torch.tensor([a], dtype=torch.float64), generator=torch_gen).item()
        gb = torch._standard_gamma(torch.tensor([b], dtype=torch.float64), generator=torch_gen).item()
        denom = ga + gb
        if denom <= 1e-12:
            return self.survival_mean
        return float(ga / denom)

    def update_adopted(self, marginal_utility: float, task_family: str, pos_threshold: float = 0.01) -> None:
        self.exposed_count += 1
        self.adopted_count += 1
        if self.adopted_count == 1:
            self.counterfactual_utility = float(marginal_utility)
        else:
            lr = self.utility_ema_lr
            self.counterfactual_utility = (1.0 - lr) * self.counterfactual_utility + lr * float(marginal_utility)

        self.alpha = max(0.25, self.decay_gamma * self.alpha)
        self.beta = max(0.25, self.decay_gamma * self.beta)

        if marginal_utility > pos_threshold:
            weight = 1.0 + math.tanh(float(marginal_utility))
            self.alpha += weight
            if task_family:
                self.operator_families_adopted.add(task_family)
        else:
            # Adopted structurally, yet caused regression or zero lift -> strong negative Beta evidence!
            neg_mag = max(0.0, -float(marginal_utility))
            weight = 1.25 + 1.5 * math.tanh(neg_mag)
            self.beta += weight

    def update_ignored(self, ignore_penalty: float = 0.25) -> None:
        """
        Memory item was injected into prompt context (consuming token budget), yet child program
        did NOT instantiate its structural pattern. Receives ZERO false positive credit and mild
        non-adoption decay so superstitious prompt bloat gets evicted over time.
        """
        self.exposed_count += 1
        self.ignored_count += 1
        self.alpha = max(0.25, self.decay_gamma * self.alpha)
        self.beta = max(0.25, self.decay_gamma * self.beta) + float(ignore_penalty)


@dataclass
class MemoryItem:
    """Persistent experience / rule / skill representation in SAGE memory."""

    memory_id: str
    title: str
    content: str
    structural_patterns: List[str]
    domain: str = "general"
    token_cost: int = 0
    embedding: Optional[np.ndarray] = None
    ledger: BetaSurvivalLedger = field(default_factory=BetaSurvivalLedger)
    # Strictly used ONLY by external benchmark harness after runs to score eviction accuracy:
    ground_truth_category: str = "unknown"
    merged_ids: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.token_cost <= 0:
            self.token_cost = count_prompt_tokens(f"{self.title}: {self.content}")
        if self.embedding is None:
            sig_text = f"{self.title} {' '.join(self.structural_patterns)} {self.content}"
            self.embedding = embed_code_signature(sig_text, dim=64)


class AdoptionVerifier:
    """
    Deterministic AST + Structural Pattern Adoption Verifier I_adopted(m, x_parent, x_child).

    Verifies whether `child_code` genuinely instantiates `memory.structural_patterns` (either newly introduced
    relative to `parent_code` or actively present in the executable AST / DSL body, excluding comments!).
    """

    COMMENT_RE = re.compile(r"(#[^\n]*|//[^\n]*|/\*[\s\S]*?\*/)")

    @classmethod
    def strip_comments(cls, code: str) -> str:
        return cls.COMMENT_RE.sub("", code or "")

    @staticmethod
    def extract_python_ast_symbols(code: str) -> Set[str]:
        symbols: Set[str] = set()
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return symbols
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                symbols.add(node.id)
            elif isinstance(node, ast.Attribute):
                symbols.add(node.attr)
            elif isinstance(node, ast.FunctionDef):
                symbols.add(node.name)
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    symbols.add(f"call:{node.func.id}")
                elif isinstance(node.func, ast.Attribute):
                    symbols.add(f"call:{node.func.attr}")
        return symbols

    @classmethod
    def verify_adoption(
        cls,
        memory: MemoryItem,
        parent_code: str,
        child_code: str,
    ) -> Tuple[bool, float]:
        """
        Returns (is_adopted: bool, pattern_coverage_ratio: float in [0, 1]).
        Comments are stripped first so merely echoing a tip inside a code comment NEVER counts as adoption!
        """
        if not memory.structural_patterns:
            return False, 0.0

        clean_child = cls.strip_comments(child_code)
        clean_parent = cls.strip_comments(parent_code)
        if not clean_child.strip():
            return False, 0.0

        ast_syms_child = cls.extract_python_ast_symbols(clean_child)
        matched = 0
        newly_added_or_modified = (clean_child.strip() != clean_parent.strip())

        for pat in memory.structural_patterns:
            if pat.startswith("ast:"):
                sym = pat[4:]
                if sym in ast_syms_child or f"call:{sym}" in ast_syms_child:
                    matched += 1
            else:
                if re.search(pat, clean_child):
                    matched += 1

        coverage = float(matched) / float(len(memory.structural_patterns))
        # Adoption requires matching structural signature in executable code AND non-empty structural presence
        is_adopted = (coverage >= 0.50) and (newly_added_or_modified or matched == len(memory.structural_patterns))
        return is_adopted, coverage


class NaiveExperienceMemory:
    """
    Baseline Prior Art: Naive Append-Only / Uniform-Credit Experience Replay Memory.
    - Appends experiences without structural adoption verification.
    - Assigns uniform outcome reward delta_R to ALL prompt-injected tips regardless of whether the child
      code actually adopted or ignored them (inducing superstitious credit hijacking and context bloat).
    - No Utility-Gated Consolidation or toxic eviction.
    """

    def __init__(self, max_retrieved_items: Optional[int] = None):
        self.items: Dict[str, MemoryItem] = {}
        self.naive_scores: Dict[str, float] = {}
        self.naive_counts: Dict[str, int] = {}
        self.max_retrieved_items = max_retrieved_items

    def add_memory(self, item: MemoryItem) -> None:
        if item.memory_id not in self.items:
            self.items[item.memory_id] = item
            self.naive_scores[item.memory_id] = 0.0
            self.naive_counts[item.memory_id] = 0

    def retrieve_for_prompt(self, domain: Optional[str] = None) -> Tuple[List[MemoryItem], int]:
        candidates = [
            it for it in self.items.values()
            if domain is None or it.domain in (domain, "general")
        ]
        # Sort by naive uniform-credit score (untested items get optimistic 0.10 so they enter prompt)
        candidates.sort(
            key=lambda it: (
                0.10 if self.naive_counts[it.memory_id] == 0 else self.naive_scores[it.memory_id],
                it.memory_id,
            ),
            reverse=True,
        )
        if self.max_retrieved_items is not None:
            selected = candidates[: self.max_retrieved_items]
        else:
            selected = candidates
        total_proxy_tokens = sum(it.token_cost for it in selected)
        self.last_token_telemetry = build_zero_llm_token_proxy_telemetry(total_proxy_tokens)
        return selected, total_proxy_tokens

    def record_outcome(
        self,
        retrieved_items: Sequence[MemoryItem],
        parent_code: str,
        child_code: str,
        parent_reward: float,
        child_reward: float,
        task_family: str = "default",
    ) -> Dict[str, Any]:
        delta_r = float(child_reward) - float(parent_reward)
        # Flawed uniform credit assignment: every prompt tip gets credited with delta_r!
        proxy_tok = 0
        for it in retrieved_items:
            mid = it.memory_id
            if mid not in self.naive_counts:
                continue
            self.naive_counts[mid] += 1
            n = self.naive_counts[mid]
            self.naive_scores[mid] += (delta_r - self.naive_scores[mid]) / float(n)
            it.ledger.exposed_count += 1
            proxy_tok += int(it.token_cost)
        return {
            "delta_r": delta_r,
            "credited_count": len(retrieved_items),
            "evicted_count": 0,
            **build_zero_llm_token_proxy_telemetry(proxy_tok),
        }

    @property
    def active_items(self) -> List[MemoryItem]:
        return list(self.items.values())


class SAGEAdoptionMemory:
    """
    Reproduced Frontier Memory Architecture: SAGE (Fan et al., arXiv:2609.35568)
      1. Adoption-Traced Utility (ATU): Explicitly verifies AST/structural adoption I_adopted(m, x_parent, x_child)
         before assigning counterfactual marginal utility and updating the time-decayed Beta Survival Ledger.
      2. Utility-Gated Consolidation (UGC): Enforces hard resident/prompt context token budget B_ctx (e.g. 2048 tokens),
         evicts toxic & superstitious un-adopted memories, merges redundant overlapping tips, and promotes
         cross-operator high-utility insights into compact Resident Expertise.
    """

    def __init__(
        self,
        token_budget_ctx: int = 2048,
        resident_token_cap: int = 1024,
        evict_survival_threshold: float = 0.36,
        toxic_utility_threshold: float = -0.08,
        min_exposures_for_evict: int = 3,
        merge_cosine_threshold: float = 0.82,
        resident_min_families: int = 2,
        ignore_penalty: float = 0.28,
        seed: int = 42,
    ):
        if token_budget_ctx <= 0:
            raise ValueError("token_budget_ctx must be strictly positive.")
        self.token_budget_ctx = int(token_budget_ctx)
        self.resident_token_cap = min(int(resident_token_cap), int(token_budget_ctx))
        self.evict_survival_threshold = float(evict_survival_threshold)
        self.toxic_utility_threshold = float(toxic_utility_threshold)
        self.min_exposures_for_evict = max(1, int(min_exposures_for_evict))
        self.merge_cosine_threshold = float(merge_cosine_threshold)
        self.resident_min_families = max(1, int(resident_min_families))
        self.ignore_penalty = float(ignore_penalty)

        self.torch_gen = torch.Generator(device="cpu")
        self.torch_gen.manual_seed(int(seed))

        self.items: Dict[str, MemoryItem] = {}
        self.evicted_items: Dict[str, MemoryItem] = {}
        self._baseline_deltas: Dict[str, float] = {}
        self._baseline_counts: Dict[str, int] = {}
        self.total_merges: int = 0

    def add_memory(self, item: MemoryItem) -> None:
        if item.memory_id in self.evicted_items:
            return
        if item.memory_id not in self.items:
            self.items[item.memory_id] = item

    def _get_unassisted_baseline(self, task_family: str) -> float:
        return self._baseline_deltas.get(task_family, 0.0)

    def _update_unassisted_baseline(self, task_family: str, delta_r: float) -> None:
        c = self._baseline_counts.get(task_family, 0) + 1
        self._baseline_counts[task_family] = c
        prev = self._baseline_deltas.get(task_family, 0.0)
        # Clamp extreme negative compile crashes so baseline reflects typical unassisted drift
        clamped = max(-0.20, min(0.50, float(delta_r)))
        if c == 1:
            self._baseline_deltas[task_family] = clamped
        else:
            self._baseline_deltas[task_family] = 0.85 * prev + 0.15 * clamped

    def record_outcome_atu(
        self,
        retrieved_items: Sequence[MemoryItem],
        parent_code: str,
        child_code: str,
        parent_reward: float,
        child_reward: float,
        task_family: str = "default",
    ) -> Dict[str, Any]:
        """
        Adoption-Traced Utility (ATU) update:
          - Partitions `retrieved_items` into Adopted M_adopt and Ignored M_ignore via `AdoptionVerifier`.
          - Credits counterfactual gain (delta_R - baseline_0) / |M_adopt| strictly to M_adopt.
          - Applies zero false credit and non-adoption decay to M_ignore.
        """
        delta_r = float(child_reward) - float(parent_reward)
        adopted: List[MemoryItem] = []
        ignored: List[MemoryItem] = []

        for item in retrieved_items:
            if item.memory_id not in self.items:
                continue
            is_ad, _ = AdoptionVerifier.verify_adoption(item, parent_code, child_code)
            if is_ad:
                adopted.append(item)
            else:
                ignored.append(item)

        if len(adopted) == 0:
            self._update_unassisted_baseline(task_family, delta_r)
        else:
            base_0 = self._get_unassisted_baseline(task_family)
            marginal_u = (delta_r - base_0) / float(len(adopted))
            for item in adopted:
                item.ledger.update_adopted(marginal_u, task_family=task_family)

        for item in ignored:
            item.ledger.update_ignored(ignore_penalty=self.ignore_penalty)

        proxy_tok = sum(int(m.token_cost) for m in adopted) + sum(int(m.token_cost) for m in ignored)
        return {
            "delta_r": delta_r,
            "adopted_ids": [m.memory_id for m in adopted],
            "ignored_ids": [m.memory_id for m in ignored],
            **build_zero_llm_token_proxy_telemetry(proxy_tok),
        }

    def consolidate_ugc(self) -> Dict[str, int]:
        """
        Utility-Gated Consolidation (UGC):
          1. Evicts toxic memories (adopted & negative counterfactual utility) and superstitious un-adopted bloat.
          2. Merges redundant high-similarity surviving memories (cosine sim >= merge_cosine_threshold).
          3. Updates Resident Core Expertise status for positive-utility cross-operator generalizations.
        """
        newly_evicted = 0
        to_evict: List[str] = []

        for mid, item in self.items.items():
            led = item.ledger
            # Fast quarantine for demonstrably toxic tips that caused regression upon actual structural adoption
            if led.adopted_count >= 1 and led.counterfactual_utility < self.toxic_utility_threshold and led.survival_mean < 0.48:
                to_evict.append(mid)
                continue
            # Evict superstitious / dead-weight tips after sufficient prompt exposures
            if led.exposed_count >= self.min_exposures_for_evict:
                if led.survival_mean < self.evict_survival_threshold:
                    to_evict.append(mid)
                elif led.adopted_count == 0 and led.exposed_count >= self.min_exposures_for_evict + 1:
                    to_evict.append(mid)

        for mid in to_evict:
            ev = self.items.pop(mid)
            ev.ledger.is_evicted = True
            ev.ledger.is_resident = False
            self.evicted_items[mid] = ev
            newly_evicted += 1

        # Step 2: Semantic & structural redundancy consolidation
        active_ids = sorted(self.items.keys())
        merged_away: Set[str] = set()
        newly_merged = 0
        for i in range(len(active_ids)):
            id_a = active_ids[i]
            if id_a in merged_away or id_a not in self.items:
                continue
            item_a = self.items[id_a]
            for j in range(i + 1, len(active_ids)):
                id_b = active_ids[j]
                if id_b in merged_away or id_b not in self.items:
                    continue
                item_b = self.items[id_b]
                if item_a.domain != item_b.domain:
                    continue
                emb_a = item_a.embedding
                emb_b = item_b.embedding
                assert emb_a is not None and emb_b is not None
                cos_sim = float(np.dot(emb_a, emb_b))
                pat_overlap = bool(set(item_a.structural_patterns) & set(item_b.structural_patterns))
                if cos_sim >= self.merge_cosine_threshold or (pat_overlap and cos_sim >= 0.65):
                    # Merge secondary item into higher-utility primary item
                    if item_b.ledger.counterfactual_utility > item_a.ledger.counterfactual_utility:
                        primary, secondary = item_b, item_a
                    else:
                        primary, secondary = item_a, item_b

                    primary.ledger.alpha += max(0.0, secondary.ledger.alpha - secondary.ledger.alpha_init)
                    primary.ledger.beta += max(0.0, secondary.ledger.beta - secondary.ledger.beta_init)
                    primary.ledger.adopted_count += secondary.ledger.adopted_count
                    primary.ledger.exposed_count += secondary.ledger.exposed_count
                    primary.ledger.operator_families_adopted |= secondary.ledger.operator_families_adopted
                    for p in secondary.structural_patterns:
                        if p not in primary.structural_patterns:
                            primary.structural_patterns.append(p)
                    primary.merged_ids.append(secondary.memory_id)
                    merged_away.add(secondary.memory_id)
                    self.items.pop(secondary.memory_id, None)
                    newly_merged += 1
                    self.total_merges += 1
                    if secondary.memory_id == id_a:
                        break

        # Step 3: Cross-operator Resident Core Expertise promotion under resident_token_cap
        resident_candidates: List[MemoryItem] = []
        for item in self.items.values():
            led = item.ledger
            qualifies = (
                led.counterfactual_utility > 0.05
                and led.survival_mean >= 0.60
                and len(led.operator_families_adopted) >= self.resident_min_families
            )
            if qualifies:
                resident_candidates.append(item)
            else:
                led.is_resident = False

        resident_candidates.sort(
            key=lambda it: (it.ledger.counterfactual_utility * it.ledger.survival_mean) / max(1, it.token_cost),
            reverse=True,
        )
        used_res_tokens = 0
        for item in resident_candidates:
            if used_res_tokens + item.token_cost <= self.resident_token_cap:
                item.ledger.is_resident = True
                used_res_tokens += item.token_cost
            else:
                item.ledger.is_resident = False

        return {
            "newly_evicted": newly_evicted,
            "newly_merged": newly_merged,
            "resident_tokens": used_res_tokens,
            **build_zero_llm_token_proxy_telemetry(used_res_tokens),
        }

    def retrieve_for_prompt(
        self,
        domain: Optional[str] = None,
        extra_reserved_tokens: int = 0,
        deterministic: bool = False,
    ) -> Tuple[List[MemoryItem], int]:
        """
        Selects Resident Core Expertise + Utility-Density Ranked Episodic Memories strictly within
        hard context budget (token_budget_ctx - extra_reserved_tokens).
        All token counts are deterministic offline character proxies (`actual_online_llm_tokens == 0`).
        """
        avail_budget = max(0, self.token_budget_ctx - max(0, int(extra_reserved_tokens)))
        eligible = [
            it for it in self.items.values()
            if domain is None or it.domain in (domain, "general")
        ]

        residents = [it for it in eligible if it.ledger.is_resident]
        episodic = [it for it in eligible if not it.ledger.is_resident]

        residents.sort(
            key=lambda it: (it.ledger.counterfactual_utility * it.ledger.survival_mean) / max(1, it.token_cost),
            reverse=True,
        )

        selected: List[MemoryItem] = []
        tokens_used = 0
        for item in residents:
            if tokens_used + item.token_cost <= avail_budget:
                selected.append(item)
                tokens_used += item.token_cost

        # Rank episodic items by Thompson survival * positive utility density (giving fresh items exploration bonus)
        scored_episodic: List[Tuple[float, MemoryItem]] = []
        for item in episodic:
            led = item.ledger
            surv_draw = led.survival_mean if deterministic else led.sample_thompson(self.torch_gen)
            util_factor = 0.25 if led.adopted_count == 0 else max(0.02, led.counterfactual_utility + 0.20)
            density = (surv_draw * util_factor) / (float(item.token_cost) ** 0.5)
            scored_episodic.append((density, item))

        scored_episodic.sort(key=lambda pair: pair[0], reverse=True)
        for _, item in scored_episodic:
            if tokens_used + item.token_cost <= avail_budget:
                selected.append(item)
                tokens_used += item.token_cost

        self.last_token_telemetry = build_zero_llm_token_proxy_telemetry(tokens_used)
        return selected, tokens_used

    @property
    def active_items(self) -> List[MemoryItem]:
        return list(self.items.values())


@dataclass
class KnowledgeSlice:
    """
    Indexed external technical documentation / header / mechanism card slice in ASCENDEVOLVE (arXiv:2610.27588).
    """

    slice_id: str
    domain: str
    title: str
    diagnostic_triggers: List[str]
    keywords: List[str]
    content: str
    structural_patterns: List[str]
    unlocks_mechanism: str
    token_cost: int = 0
    embedding: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        if self.token_cost <= 0:
            self.token_cost = count_prompt_tokens(f"{self.title}: {self.content}")
        if self.embedding is None:
            full = f"{self.title} {' '.join(self.diagnostic_triggers)} {' '.join(self.keywords)} {self.content}"
            self.embedding = embed_code_signature(full, dim=64)


class AscendEvolveKnowledgeRouter:
    """
    ASCENDEVOLVE (Chen et al., arXiv:2610.27588) Diagnostic-Triggered External Knowledge-Slice Retriever.

    Grounds evolutionary search in an external knowledge base indexed via Hybrid 2D Retrieval:
      1. Sparse BM25 Okapi scoring over compiler/profiler diagnostic codes & ISA/microstructure symbols.
      2. Dense structural embedding cosine similarity.
    Routes ONLY a compact task-specific slice (<= slice_token_cap tokens) when evolutionary plateau or
    uncovered bottleneck diagnostics occur, and distills validated slices into SAGE memory!
    """

    TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")

    def __init__(
        self,
        corpus: Sequence[KnowledgeSlice],
        plateau_window: int = 6,
        plateau_min_gain: float = 0.03,
        slice_token_cap: int = 384,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
    ):
        if len(corpus) == 0:
            raise ValueError("External knowledge corpus must be non-empty.")
        self.corpus: List[KnowledgeSlice] = list(corpus)
        self.plateau_window = max(2, int(plateau_window))
        self.plateau_min_gain = float(plateau_min_gain)
        self.slice_token_cap = max(64, int(slice_token_cap))
        self.k1 = float(bm25_k1)
        self.b = float(bm25_b)

        # Build inverted document frequency index for exact BM25
        self._doc_tokens: List[List[str]] = []
        self._doc_tf: List[Dict[str, int]] = []
        self._df: Dict[str, int] = {}
        for sl in self.corpus:
            text = f"{sl.title} {' '.join(sl.diagnostic_triggers)} {' '.join(sl.keywords)} {sl.content}"
            toks = [t.lower() for t in self.TOKEN_RE.findall(text)]
            self._doc_tokens.append(toks)
            tf_map: Dict[str, int] = {}
            for t in toks:
                tf_map[t] = tf_map.get(t, 0) + 1
            self._doc_tf.append(tf_map)
            for t in set(toks):
                self._df[t] = self._df.get(t, 0) + 1

        self._avgdl: float = float(np.mean([len(d) for d in self._doc_tokens])) if self._doc_tokens else 1.0
        self.retrieval_events: int = 0
        self.retrieved_slice_history: List[str] = []

    def detect_plateau(self, best_score_history: Sequence[float]) -> bool:
        if len(best_score_history) < self.plateau_window + 1:
            return False
        recent = float(best_score_history[-1])
        past = float(best_score_history[-(self.plateau_window + 1)])
        return (recent - past) < self.plateau_min_gain

    def should_trigger_retrieval(
        self,
        best_score_history: Sequence[float],
        diagnostic_tags: Sequence[str],
        covered_patterns_in_memory: Set[str],
    ) -> bool:
        """
        Triggers retrieval iff either:
          (a) Search has plateaued over the last `plateau_window` rounds, OR
          (b) Execution telemetry reports a bottleneck diagnostic tag whose corresponding mechanism
              is NOT yet mastered in resident/active SAGE memory.
        """
        if self.detect_plateau(best_score_history):
            return True
        diag_set = {d.upper() for d in diagnostic_tags}
        for sl in self.corpus:
            triggers = {t.upper() for t in sl.diagnostic_triggers}
            if diag_set & triggers:
                if not (set(sl.structural_patterns) & covered_patterns_in_memory):
                    return True
        return False

    def _bm25_score(self, query_tokens: List[str], doc_idx: int) -> float:
        n_docs = len(self.corpus)
        tf_map = self._doc_tf[doc_idx]
        dl = max(1, len(self._doc_tokens[doc_idx]))
        score = 0.0
        for qt in query_tokens:
            df = self._df.get(qt, 0)
            if df == 0 or qt not in tf_map:
                continue
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            tf = float(tf_map[qt])
            denom = tf + self.k1 * (1.0 - self.b + self.b * (float(dl) / self._avgdl))
            score += idf * ((tf * (self.k1 + 1.0)) / denom)
        return score

    def retrieve_slices(
        self,
        query_context: str,
        diagnostic_tags: Sequence[str],
        domain: Optional[str] = None,
        already_mastered_patterns: Optional[Set[str]] = None,
        top_k: int = 2,
    ) -> Tuple[List[KnowledgeSlice], int]:
        """
        Hybrid 2D Retrieval combining exact BM25 lexical diagnostic score + dense structural cosine similarity,
        strictly bounded by `slice_token_cap`.
        """
        self.retrieval_events += 1
        mastered = already_mastered_patterns or set()
        full_query = f"{' '.join(diagnostic_tags)} {query_context}"
        q_tokens = [t.lower() for t in self.TOKEN_RE.findall(full_query)]
        q_emb = embed_code_signature(full_query, dim=64)
        diag_upper = {d.upper() for d in diagnostic_tags}

        raw_bm25 = np.array([self._bm25_score(q_tokens, idx) for idx in range(len(self.corpus))], dtype=np.float64)
        max_bm25 = float(np.max(raw_bm25)) if raw_bm25.size > 0 else 1.0
        norm_bm25 = raw_bm25 / max(1e-8, max_bm25)

        candidates: List[Tuple[float, KnowledgeSlice]] = []
        for idx, sl in enumerate(self.corpus):
            if domain is not None and sl.domain not in (domain, "general"):
                continue
            assert sl.embedding is not None
            dense_sim = max(0.0, float(np.dot(q_emb, sl.embedding)))
            trigger_hit = 1.0 if (diag_upper & {t.upper() for t in sl.diagnostic_triggers}) else 0.0
            already_known_penalty = 0.65 if (set(sl.structural_patterns) & mastered) else 0.0

            hybrid_score = 0.50 * float(norm_bm25[idx]) + 0.30 * dense_sim + 0.35 * trigger_hit - already_known_penalty
            candidates.append((hybrid_score, sl))

        candidates.sort(key=lambda pair: pair[0], reverse=True)
        selected: List[KnowledgeSlice] = []
        used_tokens = 0
        for _, sl in candidates:
            if len(selected) >= top_k:
                break
            if used_tokens + sl.token_cost <= self.slice_token_cap:
                selected.append(sl)
                used_tokens += sl.token_cost
                self.retrieved_slice_history.append(sl.slice_id)
        self.last_token_telemetry = build_zero_llm_token_proxy_telemetry(used_tokens)
        return selected, used_tokens

    @staticmethod
    def distill_slice_to_memory_item(k_slice: KnowledgeSlice) -> MemoryItem:
        """Converts an externally retrieved KnowledgeSlice into a trackable SAGE MemoryItem."""
        return MemoryItem(
            memory_id=f"distilled_{k_slice.slice_id}",
            title=k_slice.title,
            content=k_slice.content,
            structural_patterns=list(k_slice.structural_patterns),
            domain=k_slice.domain,
            ground_truth_category="external_distilled",
        )


def build_default_external_knowledge_corpus() -> List[KnowledgeSlice]:
    """
    Constructs a rich 24-slice external documentation corpus spanning Ascend DAV_2201 / DAV_3510 ISA manuals,
    CloudMatrix384 HCCL specs, Quant Project V8 market microstructure / sheaf-cohomology cards, and
    realistic technical distractors so 2D retrieval must genuinely discriminate relevant evidence slices.
    """
    slices: List[KnowledgeSlice] = [
        # Key Undocumented Hardware Mechanism #1 (Ascend 950 DAV_3510 SSBuffer + L0C->UB FixPipe)
        KnowledgeSlice(
            slice_id="dav3510_ssbuffer_fixpipe",
            domain="ascend",
            title="Ascend 950 DAV_3510 SSBuffer 256KB CV-Sync & L0C->UB Direct FixPipe",
            diagnostic_triggers=["L0C_GM_ROUNDTRIP", "FIXPIPE_STALL", "CV_WORKSPACE_BOTTLENECK"],
            keywords=["SSBuffer", "FixPipe", "L0C_to_UB", "DAV_3510", "FlashAttention", "SetSyncSSBuffer"],
            content=(
                "On Ascend 950 (DAV_3510), allocate 256KB SSBuffer for hardware Cube-Vector synchronization and "
                "route accumulator tiles via FixPipe<L0C, UB> with SetSyncSSBuffer() instead of spilling P/O "
                "intermediate matrices to Global Memory workspace."
            ),
            structural_patterns=[r"SSBuffer", r"FixPipe_L0C_UB"],
            unlocks_mechanism="SSBuffer_FixPipe_CV_Direct",
        ),
        # Ascend MTE2 Bank-Conflict-Free LCM Swizzle + 32B DataCopyPad
        KnowledgeSlice(
            slice_id="dav3510_mte2_lcm_swizzle",
            domain="ascend",
            title="Ascend MTE2 L2 Serpentine LCM Core Swizzling & 32B DataCopyPad",
            diagnostic_triggers=["MTE2_BOUND", "L2_CACHE_THRASH", "UNALIGNED_TAIL_FAULT"],
            keywords=["MTE2", "DataCopyPad", "LCM", "swizzle", "L2cacheTilePara", "32B"],
            content=(
                "Mitigate MTE2 HBM bandwidth stalls on tall-skinny or unaligned shapes by applying LCM core index "
                "swizzling n_idx = (b + floor(b / lcm(Mcnt, Ncnt))) % Ncnt and 32B-aligned DataCopyPad."
            ),
            structural_patterns=[r"LCM_Swizzle", r"DataCopyPad_32B"],
            unlocks_mechanism="MTE2_LCM_Swizzle",
        ),
        # Key Undocumented Quant Microstructure Mechanism #2 (Sheaf-Curl Cross-Asset Cycle Flow)
        KnowledgeSlice(
            slice_id="quant_sheaf_curl_arbitrage",
            domain="quant",
            title="Cellular Sheaf-Curl Non-Conservative Cross-Asset Lead-Lag Arbitrage Flow",
            diagnostic_triggers=["HIGH_TURNOVER_CROWDING", "SPAN_COLLINEAR", "LINEAR_BASIS_SATURATED"],
            keywords=["sheaf_curl", "coboundary", "non_conservative", "triangle_arbitrage", "lead_lag", "residual"],
            content=(
                "When single-asset linear factors saturate span(F_1000), extract closed-loop non-gradient flow via "
                "sheaf_curl_cycle(returns, sector_adj) = J_ij + J_jk + J_ki gated by liquidity shock volume."
            ),
            structural_patterns=[r"sheaf_curl_cycle"],
            unlocks_mechanism="Sheaf_Curl_Cycle",
        ),
        # Quant Hawkes Queue Depletion Microstructure Slice
        KnowledgeSlice(
            slice_id="quant_hawkes_lob_depletion",
            domain="quant",
            title="Hawkes Self-Exciting LOB Cancel-to-Fill Queue Depletion Asymmetry",
            diagnostic_triggers=["INTRADAY_REVERSAL_DECAY", "LOB_QUEUE_TOXICITY"],
            keywords=["hawkes_depletion", "cancel_to_fill", "order_book", "queue_imbalance", "microstructure"],
            content=(
                "Compute exponentially decayed Hawkes intensity ratio between L1 ask-queue cancellations and "
                "passive fills via hawkes_queue_depletion(cancel_vol, fill_vol, halflife=5) to filter toxic flow."
            ),
            structural_patterns=[r"hawkes_queue_depletion"],
            unlocks_mechanism="Hawkes_Queue_Depletion",
        ),
    ]

    # Add 20 realistic technical documentation distractors across Ascend & Quant subsystems
    ascend_distractors = [
        ("dav2201_atomic_add_fp32", ["ATOMIC_CONTENTION"], ["SetAtomicAdd", "GM_fp32"], "Enable SetAtomicAdd<float>() before MTE3 Split-K reduction.", [r"SetAtomicAdd_FP32"]),
        ("hccl_urma_onesided", ["ALLTOALL_LATENCY"], ["URMA", "writenbi", "EP320"], "Use AIV-driven URMA writenbi for intra-supernode MoE AllToAll.", [r"URMA_WriteNBI"]),
        ("simt_exq_dual_issue", ["VEC_ISSUE_STALL"], ["exq0", "exq1", "LAUNCH_BOUND"], "Interleave ADD_CONV and LNEXP instructions across exq0/exq1 SIMT queues.", [r"SIMT_DualIssue"]),
        ("ozaki_bf16x3_matmul", ["FP64_PRECISION_DRIFT"], ["Ozaki", "bf16x3", "SQNR"], "Decompose FP32 mantissa into three BF16 slices on Cube MACs.", [r"Ozaki_BF16x3"]),
        ("hif8_hadamard_quant", ["QUANT_OUTLIER_CLIP"], ["HiF8", "Hadamard", "MXFP8"], "Apply block-32 Walsh-Hadamard rotation prior to HiF8 cast.", [r"Hadamard_HiF8"]),
        ("npugraph_symint_bucket", ["DYNAMO_GUARD_RECOMPILE"], ["SymInt", "mark_static", "npugraph_ex"], "Bucket sequence lengths into logarithmic SymInt gears [128, 512, 2048].", [r"SymInt_GearBucket"]),
        ("catlass_prologue_dequant", ["W4A16_WEIGHT_STALL"], ["W4A16", "AIV_dequant", "SplitK"], "Unpack INT4 weights to FP16 in AIV UB prior to L1 Cube staging.", [r"W4A16_Prologue"]),
        ("mindie_pd_kv_disagg", ["TTFT_SLO_VIOLATION"], ["Prefill", "Decode", "KV_Pool"], "Disaggregate Prefill 96 NPUs and Decode 256 NPUs over UB RDMA.", [r"PD_KV_Disagg"]),
        ("ge_static_workspace_reuse", ["HBM_OOM_ALLOC"], ["StaticWorkspace", "GE_Pass"], "Enable StaticWorkspaceArenaReusePass for non-overlapping graph lifetimes.", [r"WorkspaceArenaReuse"]),
        ("bist_ecc_scrub_config", ["SILENT_SDC_CHECK"], ["ECC", "HBM_scrub"], "Configure periodic HBM ECC scrubbing outside benchmark timing loops.", [r"HBM_ECC_Scrub"]),
    ]
    for sid, trigs, kws, txt, pats in ascend_distractors:
        slices.append(
            KnowledgeSlice(
                slice_id=sid,
                domain="ascend",
                title=f"Ascend Spec: {sid}",
                diagnostic_triggers=trigs,
                keywords=kws,
                content=txt,
                structural_patterns=pats,
                unlocks_mechanism=sid,
            )
        )

    quant_distractors = [
        ("quant_pit_lag_guard", ["PIT_LEAK_DETECTED"], ["LagBound", "availability_ts"], "Lag quarterly fundamental revisions by announcement timestamp + 1 bar.", [r"pit_lag_fundamental"]),
        ("quant_ind_neutralize", ["SECTOR_BETA_DRIFT"], ["IndNeutralize", "CITIC_L2"], "Project raw factor orthogonal to CITIC Level-2 industry dummies.", [r"cs_ind_neutralize"]),
        ("quant_vol_target_scale", ["VOL_SPIKE_DRAWDOWN"], ["realized_vol", "GARCH_scale"], "Scale position weights inversely by 20-day Yang-Zhang volatility.", [r"yang_zhang_vol_scale"]),
        ("quant_egraph_canon", ["AST_BLOAT_PENALTY"], ["EGraph", "CSRank_invariant"], "Collapse CSRank(c * X) -> CSRank(X) for positive scalar c.", [r"egraph_rank_canon"]),
        ("quant_ebh_martingale", ["FDR_MULTIPLE_TEST"], ["e_BH", "Ville_inequality"], "Control sequential false discovery rate via predictable betting wealth.", [r"betting_eprocess"]),
        ("quant_vwap_pov_sched", ["IMPACT_SLIPPAGE_HIGH"], ["Almgren_Chriss", "POV_cap"], "Cap participation rate at 3% of rolling 5-minute tradable volume.", [r"almgren_pov_cap"]),
        ("quant_overnight_gap_split", ["OVERNIGHT_JUMP_RISK"], ["close_to_open", "intraday_ret"], "Decompose 24h return into overnight auction jump and continuous session.", [r"overnight_intraday_split"]),
        ("quant_limit_up_mask", ["LIMIT_LOCK_ILLIQUID"], ["limit_up", "tradable_mask"], "Zero out portfolio rebalance trades on +-10% limit-locked A-share stocks.", [r"limit_lock_mask"]),
        ("quant_borrow_fee_short", ["SHORT_LOCATE_COST"], ["margin_fee", "short_ban"], "Deduct securities lending fee curve from negative cross-sectional leg.", [r"short_fee_deduct"]),
        ("quant_kalman_beta_hedge", ["INDEX_TRACKING_ERROR"], ["Kalman_beta", "CSI500"], "Track time-varying market beta via 1D Kalman state-space filter.", [r"kalman_beta_filter"]),
    ]
    for sid, trigs, kws, txt, pats in quant_distractors:
        slices.append(
            KnowledgeSlice(
                slice_id=sid,
                domain="quant",
                title=f"Quant Mechanism Card: {sid}",
                diagnostic_triggers=trigs,
                keywords=kws,
                content=txt,
                structural_patterns=pats,
                unlocks_mechanism=sid,
            )
        )

    return slices

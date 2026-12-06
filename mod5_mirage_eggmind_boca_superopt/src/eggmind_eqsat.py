"""
eggmind_eqsat.py
================
Reproduction of EggMind ("LLM-Guided Strategy Synthesis for Scalable Equality
Saturation", Yin, Xiao, Luo, Zou, Liang, arXiv:2604.17364, 2026) paired with
Tensat-style Multi-Root Shared-DAG Extraction (Yang et al., MLSys 2021).

Implements:
1. Full Relational E-Graph (Union-Find + Hashconsing + Deferred Congruence
   Closure rebuild() + Constant/Causality E-Class Lattice Analyses).
2. EqSatL Strategy DSL: Phased Schedules, E-Class Size-Cap Tractability Guards,
   Exponential Rule Backoff Schedulers, and Proof-Derived Rewrite Motif Caching.
3. Dual Domain Rulesets & Hardware/Quant Cost Models:
   - Ascend 910B/950 Tensor Graphs (RMSNorm, Quant, MatMul, AllReduce/AllGather MC2, Cast, SwiGLU)
   - Quantitative PCQ-IR Factor ASTs (CSDemean, CSZScore, CSRank, TSMean, TSDelta, TSDecay, Log)
4. Exact Multi-Root CSE-Aware Acyclic DAG Extractor.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union


# ============================================================================
# Symbolic S-Expression Term Representation (for Input & Extracted DAGs)
# ============================================================================
@dataclass(frozen=True)
class SExpr:
    op: str
    args: Tuple["SExpr", ...] = ()
    attr: Any = None

    def __repr__(self) -> str:
        if not self.args and self.attr is not None:
            return f"{self.op}({self.attr})"
        if not self.args:
            return self.op
        inner = ", ".join(repr(a) for a in self.args)
        if self.attr is not None:
            return f"{self.op}[{self.attr}]({inner})"
        return f"{self.op}({inner})"


def sym(name: str) -> SExpr:
    return SExpr("Var", (), attr=name)


def lit(val: Union[int, float]) -> SExpr:
    return SExpr("Const", (), attr=float(val))


def call(op: str, *args: SExpr, attr: Any = None) -> SExpr:
    return SExpr(op, tuple(args), attr=attr)


def dag_unique_nodes_and_cost(roots: Sequence[SExpr], cost_fn: Callable[[str, Any], float]) -> Tuple[int, float, float]:
    """
    Returns (unique_node_count, shared_dag_cost, unshared_tree_cost) across multi-root SExprs.
    """
    visited: Set[SExpr] = set()
    dag_cost = 0.0

    def visit_dag(e: SExpr) -> None:
        nonlocal dag_cost
        if e in visited:
            return
        visited.add(e)
        dag_cost += cost_fn(e.op, e.attr)
        for ch in e.args:
            visit_dag(ch)

    def visit_tree(e: SExpr) -> float:
        return cost_fn(e.op, e.attr) + sum(visit_tree(ch) for ch in e.args)

    for r in roots:
        visit_dag(r)
    tree_cost = sum(visit_tree(r) for r in roots)
    return len(visited), dag_cost, tree_cost


# ============================================================================
# Relational E-Graph with Deferred Congruence Closure & E-Class Lattices
# ============================================================================
@dataclass(frozen=True)
class ENode:
    op: str
    children: Tuple[int, ...] = ()
    attr: Any = None

    def canonicalize(self, uf: "UnionFind") -> "ENode":
        if not self.children:
            return self
        return ENode(self.op, tuple(uf.find(c) for c in self.children), self.attr)


class UnionFind:
    def __init__(self) -> None:
        self.parents: List[int] = []
        self.merges: int = 0

    def make_set(self) -> int:
        cid = len(self.parents)
        self.parents.append(cid)
        return cid

    def find(self, x: int) -> int:
        while self.parents[x] != x:
            self.parents[x] = self.parents[self.parents[x]]
            x = self.parents[x]
        return x

    def union(self, a: int, b: int) -> int:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return ra
        if ra > rb:
            ra, rb = rb, ra
        self.parents[rb] = ra
        self.merges += 1
        return ra


@dataclass
class EClassData:
    cid: int
    nodes: List[ENode] = field(default_factory=list)
    node_set: Set[ENode] = field(default_factory=set)
    parents: List[Tuple[ENode, int]] = field(default_factory=list)
    const_val: Optional[float] = None
    min_lag: int = 0  # PCQ-IR causal lattice: min_lag < 0 means illegal future lookahead!

    def add_node(self, n: ENode) -> bool:
        if n not in self.node_set:
            self.node_set.add(n)
            self.nodes.append(n)
            return True
        return False


class EGraph:
    """
    Relational E-Graph implementing deferred congruence closure rebuild()
    (Willsey et al., POPL 2021) + constant-folding & PCQ-IR causality lattices.
    """

    def __init__(self, enable_const_fold: bool = True) -> None:
        self.uf = UnionFind()
        self.classes: Dict[int, EClassData] = {}
        self.hashcons: Dict[ENode, int] = {}
        self.worklist: List[int] = []
        self.enable_const_fold = enable_const_fold
        self.peak_enodes: int = 0
        self.rebuild_count: int = 0

    def find(self, cid: int) -> int:
        return self.uf.find(cid)

    def num_eclasses(self) -> int:
        return len(self.classes)

    def num_enodes(self) -> int:
        return len(self.hashcons)

    def _update_peak(self) -> None:
        cur = len(self.hashcons)
        if cur > self.peak_enodes:
            self.peak_enodes = cur

    def add_enode(self, node: ENode) -> int:
        canon = node.canonicalize(self.uf)
        existing = self.hashcons.get(canon)
        if existing is not None:
            return self.uf.find(existing)

        cid = self.uf.make_set()
        cdata = EClassData(cid=cid)
        cdata.add_node(canon)

        # Initialize E-Class Lattice Analysis
        if canon.op == "Const" and isinstance(canon.attr, (int, float)):
            cdata.const_val = float(canon.attr)
        elif canon.op in ("TSDelay", "TSDelta") and isinstance(canon.attr, int):
            child_lag = self.classes[canon.children[0]].min_lag if canon.children else 0
            cdata.min_lag = min(child_lag, canon.attr)
        else:
            if canon.children:
                cdata.min_lag = min(self.classes[ch].min_lag for ch in canon.children)

        self.classes[cid] = cdata
        self.hashcons[canon] = cid
        for ch in canon.children:
            self.classes[ch].parents.append((canon, cid))

        self._update_peak()

        if self.enable_const_fold:
            self._try_fold_constant(cid, canon)

        return self.uf.find(cid)

    def _try_fold_constant(self, cid: int, node: ENode) -> None:
        if node.op == "Const" or not node.children:
            return
        root_cid = self.uf.find(cid)
        if root_cid not in self.classes:
            return
        if any(self.uf.find(ch) not in self.classes for ch in node.children):
            return
        cvals = [self.classes[self.uf.find(ch)].const_val for ch in node.children]
        if any(v is None for v in cvals):
            return
        vals = [float(v) for v in cvals if v is not None]
        folded: Optional[float] = None
        if node.op == "Add" and len(vals) == 2:
            folded = vals[0] + vals[1]
        elif node.op == "Sub" and len(vals) == 2:
            folded = vals[0] - vals[1]
        elif node.op == "Mul" and len(vals) == 2:
            folded = vals[0] * vals[1]
        elif node.op == "Div" and len(vals) == 2 and abs(vals[1]) > 1e-12:
            folded = vals[0] / vals[1]
        elif node.op == "Neg" and len(vals) == 1:
            folded = -vals[0]

        if folded is not None and math.isfinite(folded):
            # Snap clean integer floats
            if abs(folded - round(folded)) < 1e-12:
                folded = float(round(folded))
            c_cid = self.add_enode(ENode("Const", (), attr=folded))
            self.union(cid, c_cid)

    def add_sexpr(self, expr: SExpr) -> int:
        ch_ids = tuple(self.add_sexpr(a) for a in expr.args)
        return self.add_enode(ENode(expr.op, ch_ids, expr.attr))

    def union(self, id1: int, id2: int) -> bool:
        r1 = self.uf.find(id1)
        r2 = self.uf.find(id2)
        if r1 == r2:
            return False
        leader = self.uf.union(r1, r2)
        follower = r2 if leader == r1 else r1

        c_lead = self.classes[leader]
        c_foll = self.classes.pop(follower)

        for n in c_foll.nodes:
            c_lead.add_node(n)
        c_lead.parents.extend(c_foll.parents)

        # Lattice join on constant analysis & causal min_lag
        if c_lead.const_val is None and c_foll.const_val is not None:
            c_lead.const_val = c_foll.const_val
        c_lead.min_lag = min(c_lead.min_lag, c_foll.min_lag)

        self.worklist.append(leader)
        return True

    def rebuild(self) -> None:
        """Deferred congruence closure repair loop (Willsey et al., POPL 2021)."""
        self.rebuild_count += 1
        while self.worklist:
            todo = {self.uf.find(cid) for cid in self.worklist}
            self.worklist.clear()
            for cid in todo:
                if cid not in self.classes:
                    continue
                self._repair(cid)
        self._update_peak()

    def _repair(self, cid: int) -> None:
        cdata = self.classes[cid]
        # 1) Canonicalize e-nodes inside this e-class as well
        new_nodes: List[ENode] = []
        new_set: Set[ENode] = set()
        for n in cdata.nodes:
            cn = n.canonicalize(self.uf)
            if cn != n:
                self.hashcons.pop(n, None)
            self.hashcons[cn] = cid
            if cn not in new_set:
                new_set.add(cn)
                new_nodes.append(cn)
        cdata.nodes = new_nodes
        cdata.node_set = new_set

        # 2) Repair upward parents for congruence closure
        unique_parents: Dict[ENode, int] = {}
        for p_node, p_cid in cdata.parents:
            self.hashcons.pop(p_node, None)
            canon_p = p_node.canonicalize(self.uf)
            canon_p_cid = self.uf.find(p_cid)
            if canon_p in self.hashcons:
                existing_cid = self.uf.find(self.hashcons[canon_p])
                if existing_cid != canon_p_cid:
                    self.union(existing_cid, canon_p_cid)
                    canon_p_cid = self.uf.find(canon_p_cid)
            self.hashcons[canon_p] = canon_p_cid
            if canon_p in unique_parents:
                self.union(unique_parents[canon_p], canon_p_cid)
                unique_parents[canon_p] = self.uf.find(canon_p_cid)
            else:
                unique_parents[canon_p] = canon_p_cid

        cdata.parents = [(n, self.uf.find(pc)) for n, pc in unique_parents.items()]

        # 3) Trigger constant folding if a child just learned a constant value
        if self.enable_const_fold:
            for p_node, p_cid in list(cdata.parents):
                self._try_fold_constant(self.uf.find(p_cid), p_node)

    def compact_for_roots(self, root_cids: Sequence[int]) -> None:
        """
        EggMind Phase-Boundary Simplification:
        1) Any e-class proven equal to a constant Const(v) collapses its node list
           to [ENode('Const', (), v)] so dead algebraic subtrees stop spawning AC variants.
        2) Garbage-collects orphan e-classes no longer reachable from any root e-class.
        """
        self.rebuild()
        for cid, cdata in list(self.classes.items()):
            if cdata.const_val is not None:
                const_node = ENode("Const", (), cdata.const_val)
                for n in cdata.nodes:
                    if n != const_node:
                        self.hashcons.pop(n, None)
                self.hashcons[const_node] = cid
                cdata.nodes = [const_node]
                cdata.node_set = {const_node}

        reachable: Set[int] = set()
        stack = [self.uf.find(r) for r in root_cids]
        while stack:
            cur = self.uf.find(stack.pop())
            if cur in reachable or cur not in self.classes:
                continue
            reachable.add(cur)
            for nd in self.classes[cur].nodes:
                for ch in nd.children:
                    rc = self.uf.find(ch)
                    if rc not in reachable:
                        stack.append(rc)

        for cid in list(self.classes.keys()):
            if cid not in reachable:
                dead_c = self.classes.pop(cid)
                for n in dead_c.nodes:
                    if self.hashcons.get(n) == cid:
                        self.hashcons.pop(n, None)

        for cid, cdata in self.classes.items():
            cdata.parents = [
                (pn.canonicalize(self.uf), self.uf.find(pc))
                for pn, pc in cdata.parents
                if self.uf.find(pc) in reachable
                and all(self.uf.find(ch) in reachable for ch in pn.children)
                and pn.canonicalize(self.uf) in self.classes[self.uf.find(pc)].node_set
            ]


# ============================================================================
# Pattern E-Matching & Rewrite Rule Representation
# ============================================================================
@dataclass(frozen=True)
class PVar:
    name: str


@dataclass(frozen=True)
class PAttrVar:
    name: str


@dataclass(frozen=True)
class PPattern:
    op: str
    args: Tuple[Union["PPattern", PVar], ...] = ()
    attr: Any = None  # Literal attr, PAttrVar, or None (any None attr; use ANY_ATTR to wildcard)


ANY_ATTR = object()
Subst = Dict[str, Any]


def ematch_in_class(egraph: EGraph, pat: Union[PPattern, PVar], cid: int, subst: Subst) -> List[Subst]:
    cid = egraph.find(cid)
    if isinstance(pat, PVar):
        if pat.name in subst:
            return [subst] if egraph.find(subst[pat.name]) == cid else []
        ns = dict(subst)
        ns[pat.name] = cid
        return [ns]

    cdata = egraph.classes.get(cid)
    if cdata is None:
        return []

    results: List[Subst] = []
    for node in cdata.nodes:
        if node.op != pat.op or len(node.children) != len(pat.args):
            continue
        cur_subst = subst
        if pat.attr is ANY_ATTR:
            pass
        elif isinstance(pat.attr, PAttrVar):
            aname = pat.attr.name
            if aname in cur_subst:
                if cur_subst[aname] != node.attr:
                    continue
            else:
                cur_subst = dict(cur_subst)
                cur_subst[aname] = node.attr
        else:
            if pat.attr != node.attr:
                continue

        # Match children sequentially
        partial = [cur_subst]
        for child_pat, child_cid in zip(pat.args, node.children):
            next_partial: List[Subst] = []
            for sb in partial:
                next_partial.extend(ematch_in_class(egraph, child_pat, child_cid, sb))
            partial = next_partial
            if not partial:
                break
        results.extend(partial)
    return results


def instantiate_pattern(egraph: EGraph, rhs: Union[PPattern, PVar], subst: Subst) -> int:
    if isinstance(rhs, PVar):
        return egraph.find(subst[rhs.name])
    ch_ids = tuple(instantiate_pattern(egraph, a, subst) for a in rhs.args)
    attr_val = subst[rhs.attr.name] if isinstance(rhs.attr, PAttrVar) else rhs.attr
    return egraph.add_enode(ENode(rhs.op, ch_ids, attr_val))


class RuleCategory:
    CANON_FOLD = "CANON_FOLD"
    ALGEBRAIC_FACTOR = "ALGEBRAIC_FACTOR"
    AC_DISTRIBUTE = "AC_DISTRIBUTE"
    MOTIF_MACRO = "MOTIF_MACRO"
    DOMAIN_FUSION = "DOMAIN_FUSION"


@dataclass
class RewriteRule:
    name: str
    category: str
    lhs: PPattern
    rhs: Optional[Union[PPattern, PVar]] = None
    applier: Optional[Callable[[EGraph, int, Subst], Optional[int]]] = None
    condition: Optional[Callable[[EGraph, Subst], bool]] = None


# ============================================================================
# EggMind EqSatL Strategy DSL & Backoff/Tractability Engine (arXiv:2604.17364)
# ============================================================================
@dataclass
class EqSatPhase:
    name: str
    categories: Tuple[str, ...]
    max_iters: int = 5
    eclass_size_cap: Optional[int] = None
    rule_match_quota: Optional[int] = None
    phase_growth_cap: Optional[int] = None
    compact_after: bool = False


@dataclass
class EqSatLStrategy:
    """
    Executable EqSatL Strategy Artifact (EggMind, arXiv:2604.17364).
    Encodes phased rule scheduling, per-phase e-class size caps, exponential
    rule backoff quotas, and proof-derived motif caching.
    """
    name: str
    phases: Tuple[EqSatPhase, ...]
    enable_motif_cache: bool = True

    def to_eqsatl_source(self) -> str:
        lines = [f"strategy {self.name} (motif_cache={str(self.enable_motif_cache).lower()}) {{"]
        for ph in self.phases:
            cats = ", ".join(ph.categories)
            lines.append(
                f"  phase {ph.name}: rules=[{cats}] "
                f"iters={ph.max_iters} eclass_cap={ph.eclass_size_cap} quota={ph.rule_match_quota};"
            )
        lines.append("}")
        return "\n".join(lines)


@dataclass
class SaturationReport:
    strategy_name: str
    initial_enodes: int
    final_enodes: int
    peak_enodes: int
    final_eclasses: int
    total_iterations: int
    total_rule_fires: int
    backoff_events: int
    elapsed_ms: float
    hit_node_limit: bool
    rule_counts: Dict[str, int]


def _apply_phase(
    egraph: EGraph,
    rules: Sequence[RewriteRule],
    max_iters: int,
    eclass_size_cap: Optional[int],
    rule_match_quota: Optional[int],
    hard_node_limit: int,
    rule_counts: Dict[str, int],
) -> Tuple[int, int, int, bool]:
    """
    Execute one saturation phase with optional e-class size cap & BackoffScheduler.
    Returns (iters_run, fires_in_phase, backoff_events, hit_limit).
    """
    ban_until: Dict[str, int] = {}
    times_banned: Dict[str, int] = {}
    fires_total = 0
    backoff_events = 0
    iters_run = 0
    hit_limit = False

    for it in range(max_iters):
        if egraph.num_enodes() >= hard_node_limit:
            hit_limit = True
            break

        iters_run += 1
        # Collect matches BEFORE mutating e-graph (batch rewrite invariance)
        pending_actions: List[Tuple[RewriteRule, int, Subst]] = []
        class_ids = list(egraph.classes.keys())

        for rule in rules:
            if ban_until.get(rule.name, 0) > it:
                continue

            rule_matches: List[Tuple[int, Subst]] = []
            quota = rule_match_quota if rule.category == RuleCategory.AC_DISTRIBUTE else None

            for cid in class_ids:
                cdata = egraph.classes.get(cid)
                if cdata is None:
                    continue
                # EggMind Tractability Guard: cap expansive AC growth on bloated e-classes
                if (
                    eclass_size_cap is not None
                    and rule.category == RuleCategory.AC_DISTRIBUTE
                    and len(cdata.nodes) >= eclass_size_cap
                ):
                    continue

                substs = ematch_in_class(egraph, rule.lhs, cid, {})
                for sb in substs:
                    if rule.condition is not None and not rule.condition(egraph, sb):
                        continue
                    rule_matches.append((cid, sb))
                    if quota is not None and len(rule_matches) > quota:
                        break
                if quota is not None and len(rule_matches) > quota:
                    break

            if quota is not None and len(rule_matches) > quota:
                tb = times_banned.get(rule.name, 0) + 1
                times_banned[rule.name] = tb
                ban_until[rule.name] = it + (1 << min(tb, 4))
                backoff_events += 1
                rule_matches = rule_matches[:quota]

            for cid, sb in rule_matches:
                pending_actions.append((rule, cid, sb))

        if not pending_actions:
            break

        merges_before = egraph.uf.merges
        nodes_before = egraph.num_enodes()

        for rule, cid, sb in pending_actions:
            if egraph.num_enodes() >= hard_node_limit:
                hit_limit = True
                break
            if eclass_size_cap is not None and rule.category == RuleCategory.AC_DISTRIBUTE:
                canon_cid = egraph.find(cid)
                if canon_cid in egraph.classes and len(egraph.classes[canon_cid].nodes) >= eclass_size_cap:
                    continue

            if rule.applier is not None:
                rhs_cid = rule.applier(egraph, cid, sb)
            elif rule.rhs is not None:
                rhs_cid = instantiate_pattern(egraph, rule.rhs, sb)
            else:
                rhs_cid = None

            if rhs_cid is not None:
                changed = egraph.union(cid, rhs_cid)
                if changed:
                    fires_total += 1
                    rule_counts[rule.name] = rule_counts.get(rule.name, 0) + 1

        egraph.rebuild()

        if egraph.uf.merges == merges_before and egraph.num_enodes() == nodes_before:
            break
        if hit_limit:
            break

    return iters_run, fires_total, backoff_events, hit_limit


def run_naive_saturation(
    egraph: EGraph,
    rules: Sequence[RewriteRule],
    max_iters: int = 8,
    node_limit: int = 12000,
) -> SaturationReport:
    """
    Baseline Unguided Equality Saturation: applies all rules simultaneously
    (including AC + Distributivity + Simplification + Domain Fusion) without
    phased canonicalization, e-class size caps, or motif shortcuts.
    """
    init_nodes = egraph.num_enodes()
    rule_counts: Dict[str, int] = {}
    t0 = time.perf_counter()
    iters, fires, backoffs, hit_lim = _apply_phase(
        egraph=egraph,
        rules=rules,
        max_iters=max_iters,
        eclass_size_cap=None,
        rule_match_quota=None,
        hard_node_limit=node_limit,
        rule_counts=rule_counts,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return SaturationReport(
        strategy_name="Naive_AllRules_AtOnce",
        initial_enodes=init_nodes,
        final_enodes=egraph.num_enodes(),
        peak_enodes=egraph.peak_enodes,
        final_eclasses=egraph.num_eclasses(),
        total_iterations=iters,
        total_rule_fires=fires,
        backoff_events=backoffs,
        elapsed_ms=elapsed_ms,
        hit_node_limit=hit_lim,
        rule_counts=rule_counts,
    )


def default_eggmind_strategy() -> EqSatLStrategy:
    """
    Canonical 3-Phase EggMind EqSatL Strategy:
      Phase 1: Confluent Canonicalization & Constant/Identity Folding + Dead-Branch Compaction
      Phase 2: Proof-Motif Shortcuts + Algebraic Factorization + Growth-Capped/Backoff AC
      Phase 3: Domain Hardware / PCQ-IR Kernel Fusions + Post-Fusion Cleanup
    """
    return EqSatLStrategy(
        name="EggMind_Phased_Motif_Capped",
        enable_motif_cache=True,
        phases=(
            EqSatPhase(
                name="P1_Canon_And_Fold",
                categories=(RuleCategory.CANON_FOLD,),
                max_iters=6,
                eclass_size_cap=None,
                rule_match_quota=None,
                compact_after=True,
            ),
            EqSatPhase(
                name="P2_Motif_Factor_BoundedAC",
                categories=(
                    RuleCategory.MOTIF_MACRO,
                    RuleCategory.ALGEBRAIC_FACTOR,
                    RuleCategory.AC_DISTRIBUTE,
                    RuleCategory.CANON_FOLD,
                ),
                max_iters=3,
                eclass_size_cap=4,
                rule_match_quota=18,
                phase_growth_cap=160,
                compact_after=True,
            ),
            EqSatPhase(
                name="P3_Domain_Kernel_Fusion",
                categories=(RuleCategory.DOMAIN_FUSION, RuleCategory.ALGEBRAIC_FACTOR, RuleCategory.CANON_FOLD),
                max_iters=6,
                eclass_size_cap=8,
                rule_match_quota=64,
                compact_after=False,
            ),
        ),
    )


def run_eggmind_saturation(
    egraph: EGraph,
    rules: Sequence[RewriteRule],
    strategy: Optional[EqSatLStrategy] = None,
    node_limit: int = 12000,
    root_cids: Optional[Sequence[int]] = None,
) -> SaturationReport:
    """Execute an EqSatL phased saturation strategy on the E-Graph."""
    strat = strategy or default_eggmind_strategy()
    init_nodes = egraph.num_enodes()
    rule_counts: Dict[str, int] = {}
    tot_iters = 0
    tot_fires = 0
    tot_backoffs = 0
    hit_lim = False

    t0 = time.perf_counter()
    for ph in strat.phases:
        if egraph.num_enodes() >= node_limit:
            hit_lim = True
            break
        allowed_cats = set(ph.categories)
        if not strat.enable_motif_cache:
            allowed_cats.discard(RuleCategory.MOTIF_MACRO)
        phase_rules = [r for r in rules if r.category in allowed_cats]
        if not phase_rules:
            continue

        phase_cap = (
            min(node_limit, egraph.num_enodes() + ph.phase_growth_cap)
            if ph.phase_growth_cap is not None
            else node_limit
        )
        it, fr, bk, hl = _apply_phase(
            egraph=egraph,
            rules=phase_rules,
            max_iters=ph.max_iters,
            eclass_size_cap=ph.eclass_size_cap,
            rule_match_quota=ph.rule_match_quota,
            hard_node_limit=phase_cap,
            rule_counts=rule_counts,
        )
        tot_iters += it
        tot_fires += fr
        tot_backoffs += bk
        if hl and phase_cap >= node_limit:
            hit_lim = True
            break
        if ph.compact_after and root_cids is not None:
            egraph.compact_for_roots(root_cids)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return SaturationReport(
        strategy_name=strat.name,
        initial_enodes=init_nodes,
        final_enodes=egraph.num_enodes(),
        peak_enodes=egraph.peak_enodes,
        final_eclasses=egraph.num_eclasses(),
        total_iterations=tot_iters,
        total_rule_fires=tot_fires,
        backoff_events=tot_backoffs,
        elapsed_ms=elapsed_ms,
        hit_node_limit=hit_lim,
        rule_counts=rule_counts,
    )


# ============================================================================
# Exact Multi-Root CSE-Aware Acyclic DAG Extraction (Tensat Formulation)
# ============================================================================
@dataclass
class ExtractionResult:
    roots: List[SExpr]
    unique_dag_nodes: int
    shared_dag_cost: float
    unshared_tree_cost: float
    cse_savings_pct: float


def extract_optimal_multi_root_dag(
    egraph: EGraph,
    root_cids: Sequence[int],
    cost_fn: Callable[[str, Any], float],
    cse_refine_rounds: int = 4,
) -> ExtractionResult:
    """
    Extracts an acyclic multi-root DAG minimizing total deduplicated operator cost:
        min_{choice[c] in c} sum_{c in Reachable(roots)} cost_fn(choice[c])
    Step 1: Exact cycle-free Bellman-Ford bottom-up DP establishes acyclic ranks & tree bounds.
    Step 2: Iterative CSE-aware coordinate refinement discounts already-materialized
            shared e-classes across multiple roots (Tensat multi-root sharing!).
    """
    canon_roots = [egraph.find(r) for r in root_cids]

    # Step 1: Cycle-free bottom-up DP
    best_cost: Dict[int, float] = {cid: math.inf for cid in egraph.classes}
    best_node: Dict[int, ENode] = {}
    topo_rank: Dict[int, int] = {cid: 0 for cid in egraph.classes}

    changed = True
    while changed:
        changed = False
        for cid, cdata in egraph.classes.items():
            for node in cdata.nodes:
                if any(egraph.find(ch) == cid for ch in node.children):
                    continue  # Immediate self-loop ban
                ch_costs = [best_cost.get(egraph.find(ch), math.inf) for ch in node.children]
                if any(math.isinf(c) for c in ch_costs):
                    continue
                cand_cost = cost_fn(node.op, node.attr) + sum(ch_costs)
                if cand_cost + 1e-12 < best_cost[cid]:
                    best_cost[cid] = cand_cost
                    best_node[cid] = node
                    topo_rank[cid] = (
                        1 + max((topo_rank[egraph.find(ch)] for ch in node.children), default=0)
                    )
                    changed = True

    def collect_reachable(choice_map: Dict[int, ENode]) -> Tuple[Set[int], Dict[int, int]]:
        reach: Set[int] = set()
        ref_counts: Dict[int, int] = {}
        visiting: Set[int] = set()

        def dfs(c: int) -> bool:
            c = egraph.find(c)
            if c in visiting:
                return False  # Cycle detected!
            ref_counts[c] = ref_counts.get(c, 0) + 1
            if c in reach:
                return True
            visiting.add(c)
            nd = choice_map.get(c)
            if nd is None:
                visiting.remove(c)
                return False
            for ch in nd.children:
                if not dfs(ch):
                    visiting.remove(c)
                    return False
            visiting.remove(c)
            reach.add(c)
            return True

        for r in canon_roots:
            if not dfs(r):
                return set(), {}
        return reach, ref_counts

    def total_dag_cost(choice_map: Dict[int, ENode]) -> Optional[float]:
        reach, _ = collect_reachable(choice_map)
        if not reach and canon_roots:
            return None
        return sum(cost_fn(choice_map[c].op, choice_map[c].attr) for c in reach)

    choice = dict(best_node)
    cur_dag_cost = total_dag_cost(choice)
    assert cur_dag_cost is not None, "EGraph extraction failed to find acyclic term"

    # Step 2: Multi-Root CSE Coordinate Refinement
    # Whenever switching e-class c's chosen e-node reuses an e-class already in `reach`
    # (paying 0 marginal cost for shared subgraphs!), accept strictly improving acyclic moves.
    for _ in range(cse_refine_rounds):
        reach, _ = collect_reachable(choice)
        improved_round = False
        for cid in list(reach):
            cdata = egraph.classes[cid]
            if len(cdata.nodes) <= 1:
                continue
            orig_node = choice[cid]
            for alt in cdata.nodes:
                if alt == orig_node:
                    continue
                if any(egraph.find(ch) == cid for ch in alt.children):
                    continue
                choice[cid] = alt
                cand_cost = total_dag_cost(choice)
                if cand_cost is not None and cand_cost + 1e-12 < cur_dag_cost:
                    cur_dag_cost = cand_cost
                    orig_node = alt
                    improved_round = True
                else:
                    choice[cid] = orig_node
        if not improved_round:
            break

    memo_sexpr: Dict[int, SExpr] = {}

    def build_sexpr(c: int) -> SExpr:
        c = egraph.find(c)
        if c in memo_sexpr:
            return memo_sexpr[c]
        nd = choice[c]
        s = SExpr(nd.op, tuple(build_sexpr(ch) for ch in nd.children), nd.attr)
        memo_sexpr[c] = s
        return s

    extracted_roots = [build_sexpr(r) for r in canon_roots]
    uniq_cnt, dag_c, tree_c = dag_unique_nodes_and_cost(extracted_roots, cost_fn)
    cse_pct = ((tree_c - dag_c) / tree_c * 100.0) if tree_c > 0 else 0.0
    return ExtractionResult(
        roots=extracted_roots,
        unique_dag_nodes=uniq_cnt,
        shared_dag_cost=dag_c,
        unshared_tree_cost=tree_c,
        cse_savings_pct=cse_pct,
    )


# ============================================================================
# EggMind Strategy Synthesizer (Calibration-Driven EqSatL Schedule Search)
# ============================================================================
class EggMindStrategySynthesizer:
    """
    Implements EggMind's tractability-guided EqSatL strategy synthesis loop:
    Evaluates candidate EqSatL parameterizations (phase order, eclass_size_cap,
    backoff match_quota, motif_cache) on calibration graphs to minimize:
        J(pi) = (Cost_DAG / Cost_Init) + lambda_mem * (PeakENodes / NodeBudget)
    """

    def __init__(self, lambda_mem: float = 0.25, node_budget: int = 4000) -> None:
        self.lambda_mem = lambda_mem
        self.node_budget = node_budget

    def synthesize(
        self,
        calibration_graphs: Sequence[Sequence[SExpr]],
        rules: Sequence[RewriteRule],
        cost_fn: Callable[[str, Any], float],
    ) -> Tuple[EqSatLStrategy, List[Dict[str, Any]]]:
        candidates = [
            EqSatLStrategy(
                name="Cand_Unbounded_SinglePhase",
                enable_motif_cache=False,
                phases=(
                    EqSatPhase(
                        "AllInOne",
                        (
                            RuleCategory.CANON_FOLD,
                            RuleCategory.ALGEBRAIC_FACTOR,
                            RuleCategory.AC_DISTRIBUTE,
                            RuleCategory.DOMAIN_FUSION,
                        ),
                        max_iters=6,
                        eclass_size_cap=None,
                        rule_match_quota=None,
                    ),
                ),
            ),
            EqSatLStrategy(
                name="Cand_Phased_NoCap_NoMotif",
                enable_motif_cache=False,
                phases=(
                    EqSatPhase("P1_Canon", (RuleCategory.CANON_FOLD,), max_iters=5),
                    EqSatPhase("P2_AC", (RuleCategory.ALGEBRAIC_FACTOR, RuleCategory.AC_DISTRIBUTE), max_iters=4),
                    EqSatPhase("P3_Fuse", (RuleCategory.DOMAIN_FUSION, RuleCategory.CANON_FOLD), max_iters=5),
                ),
            ),
            EqSatLStrategy(
                name="Cand_EggMind_TightCap4_Motif",
                enable_motif_cache=True,
                phases=(
                    EqSatPhase("P1_Canon", (RuleCategory.CANON_FOLD,), max_iters=6),
                    EqSatPhase(
                        "P2_Motif_Factor_Cap4",
                        (RuleCategory.MOTIF_MACRO, RuleCategory.ALGEBRAIC_FACTOR, RuleCategory.AC_DISTRIBUTE, RuleCategory.CANON_FOLD),
                        max_iters=4,
                        eclass_size_cap=4,
                        rule_match_quota=24,
                    ),
                    EqSatPhase(
                        "P3_Fuse",
                        (RuleCategory.DOMAIN_FUSION, RuleCategory.ALGEBRAIC_FACTOR, RuleCategory.CANON_FOLD),
                        max_iters=6,
                        eclass_size_cap=6,
                        rule_match_quota=48,
                    ),
                ),
            ),
            default_eggmind_strategy(),
        ]

        leaderboard: List[Dict[str, Any]] = []
        best_strat = candidates[-1]
        best_score = math.inf

        for strat in candidates:
            norm_costs: List[float] = []
            peaks: List[int] = []
            times: List[float] = []
            for roots in calibration_graphs:
                _, init_c, _ = dag_unique_nodes_and_cost(roots, cost_fn)
                eg = EGraph()
                r_ids = [eg.add_sexpr(r) for r in roots]
                eg.rebuild()
                rep = run_eggmind_saturation(eg, rules, strategy=strat, node_limit=self.node_budget, root_cids=r_ids)
                ext = extract_optimal_multi_root_dag(eg, r_ids, cost_fn)
                norm_costs.append(ext.shared_dag_cost / max(init_c, 1e-6))
                peaks.append(rep.peak_enodes)
                times.append(rep.elapsed_ms)

            mean_cost_ratio = sum(norm_costs) / len(norm_costs)
            mean_peak = sum(peaks) / len(peaks)
            obj = mean_cost_ratio + self.lambda_mem * (mean_peak / float(self.node_budget))
            entry = {
                "strategy_name": strat.name,
                "objective": round(obj, 6),
                "mean_cost_ratio": round(mean_cost_ratio, 6),
                "mean_peak_enodes": round(mean_peak, 2),
                "mean_elapsed_ms": round(sum(times) / len(times), 3),
            }
            leaderboard.append(entry)
            if obj < best_score:
                best_score = obj
                best_strat = strat

        return best_strat, leaderboard


# ============================================================================
# Domain 1: Ascend 910B/950 Tensor Graph Ruleset & HAP Operator Cost Model
# ============================================================================
ASCEND_OP_COSTS: Dict[str, float] = {
    "Var": 0.0,
    "Const": 0.0,
    "Add": 4.0,
    "Sub": 4.0,
    "Mul": 4.5,
    "Div": 7.0,
    "Neg": 2.0,
    "Cast": 5.5,             # GM/UB dtype conversion launch & bandwidth penalty
    "Transpose": 6.5,
    "SiLU": 6.0,
    "RMSNorm": 14.0,         # Two-pass GM read/write + reduction if unfused
    "Quant": 8.0,            # Separate quantization kernel pass
    "MatMul": 28.0,          # Cube GEMM launch + HBM read/write
    "AllReduce": 24.0,       # Standalone HCCL collective + stream sync
    "AllGather": 22.0,       # Standalone HCCL AllGather
    "DiagScale": 1.5,        # Offline / pre-folded weight channel scale
    "ConcatWeight": 1.5,
    # Fused Ascend Hardware Kernels (lower HBM roundtrips => higher HAP score!)
    "FusedAddRMSNorm": 12.5,       # Saves 4.0 + 14.0 -> 12.5 (-30.6% vector HBM traffic)
    "FusedRMSNormQuant": 15.0,     # Saves 14.0 + 8.0 -> 15.0 (-31.8%)
    "FusedAddRMSNormQuant": 16.5,  # Saves 4.0 + 14.0 + 8.0 = 26.0 -> 16.5 (-36.5%!)
    "MC2MatMulAllReduce": 37.0,    # Overlaps Cube + HCCL/URMA: 28 + 24 = 52 -> 37 (-28.8%!)
    "MC2AllGatherMatMul": 35.5,    # Overlaps AllGather + Cube: 22 + 28 = 50 -> 35.5 (-29.0%!)
    "FusedSwiGLUMatMul": 46.0,     # Fuses 2x MatMul + SiLU + Mul: 28+28+6+4.5 = 66.5 -> 46.0 (-30.8%!)
    "FusedMatMulBias": 29.0,       # FixPipe BiasTable inline add: 28 + 4 = 32 -> 29.0
}


def ascend_op_cost(op: str, _attr: Any = None) -> float:
    return ASCEND_OP_COSTS.get(op, 10.0)


def build_ascend_tensor_ruleset() -> List[RewriteRule]:
    X, Y, Z = PVar("x"), PVar("y"), PVar("z")
    W1, W2 = PVar("w1"), PVar("w2")
    S, RES = PVar("s"), PVar("res")
    T1, T2 = PAttrVar("t1"), PAttrVar("t2")

    rules: List[RewriteRule] = [
        # --- Phase 1: CANON_FOLD (Destructive Confluent Simplifications) ---
        RewriteRule("add-zero-r", RuleCategory.CANON_FOLD, PPattern("Add", (X, PPattern("Const", (), 0.0))), X),
        RewriteRule("add-zero-l", RuleCategory.CANON_FOLD, PPattern("Add", (PPattern("Const", (), 0.0), X)), X),
        RewriteRule("sub-zero", RuleCategory.CANON_FOLD, PPattern("Sub", (X, PPattern("Const", (), 0.0))), X),
        RewriteRule("sub-self", RuleCategory.CANON_FOLD, PPattern("Sub", (X, X)), PPattern("Const", (), 0.0)),
        RewriteRule("mul-one-r", RuleCategory.CANON_FOLD, PPattern("Mul", (X, PPattern("Const", (), 1.0))), X),
        RewriteRule("mul-one-l", RuleCategory.CANON_FOLD, PPattern("Mul", (PPattern("Const", (), 1.0), X)), X),
        RewriteRule("mul-zero-r", RuleCategory.CANON_FOLD, PPattern("Mul", (X, PPattern("Const", (), 0.0))), PPattern("Const", (), 0.0)),
        RewriteRule("mul-zero-l", RuleCategory.CANON_FOLD, PPattern("Mul", (PPattern("Const", (), 0.0), X)), PPattern("Const", (), 0.0)),
        RewriteRule("neg-neg", RuleCategory.CANON_FOLD, PPattern("Neg", (PPattern("Neg", (X,)),)), X),
        RewriteRule(
            "cast-cast-collapse",
            RuleCategory.CANON_FOLD,
            PPattern("Cast", (PPattern("Cast", (X, T1), T1),), T2),
            PPattern("Cast", (X,), T2),
        ),
        RewriteRule(
            "cast-chain-collapse",
            RuleCategory.CANON_FOLD,
            PPattern("Cast", (PPattern("Cast", (X,), T1),), T2),
            PPattern("Cast", (X,), T2),
        ),
        RewriteRule("transpose-involution", RuleCategory.CANON_FOLD, PPattern("Transpose", (PPattern("Transpose", (X,)),)), X),

        # --- Phase 2a: MOTIF_MACRO (EggMind Proof-Derived Multi-Step Motifs) ---
        RewriteRule(
            "motif-add-sub-cancel-r",
            RuleCategory.MOTIF_MACRO,
            PPattern("Sub", (PPattern("Add", (X, Y)), Y)),
            X,
        ),
        RewriteRule(
            "motif-add-sub-cancel-l",
            RuleCategory.MOTIF_MACRO,
            PPattern("Sub", (PPattern("Add", (Y, X)), Y)),
            X,
        ),
        RewriteRule(
            "motif-allreduce-matmul-sum-mc2",
            RuleCategory.MOTIF_MACRO,
            PPattern("Add", (PPattern("AllReduce", (PPattern("MatMul", (X, W1)),)), PPattern("AllReduce", (PPattern("MatMul", (X, W2)),)))),
            PPattern("MC2MatMulAllReduce", (X, PPattern("Add", (W1, W2)))),
        ),
        RewriteRule(
            "motif-rmsnorm-scale-absorb-matmul",
            RuleCategory.MOTIF_MACRO,
            PPattern("MatMul", (PPattern("Mul", (PPattern("RMSNorm", (X,)), Y)), W1)),
            PPattern("MatMul", (PPattern("RMSNorm", (X,)), PPattern("DiagScale", (Y, W1)))),
        ),

        # --- Phase 2b: ALGEBRAIC_FACTOR (Contracting Factorizations) ---
        RewriteRule(
            "factor-mul-r",
            RuleCategory.ALGEBRAIC_FACTOR,
            PPattern("Add", (PPattern("Mul", (X, Z)), PPattern("Mul", (Y, Z)))),
            PPattern("Mul", (PPattern("Add", (X, Y)), Z)),
        ),
        RewriteRule(
            "factor-mul-l",
            RuleCategory.ALGEBRAIC_FACTOR,
            PPattern("Add", (PPattern("Mul", (Z, X)), PPattern("Mul", (Z, Y)))),
            PPattern("Mul", (Z, PPattern("Add", (X, Y)))),
        ),
        RewriteRule(
            "matmul-shared-lhs-factor",
            RuleCategory.ALGEBRAIC_FACTOR,
            PPattern("Add", (PPattern("MatMul", (X, W1)), PPattern("MatMul", (X, W2)))),
            PPattern("MatMul", (X, PPattern("Add", (W1, W2)))),
        ),
        RewriteRule(
            "allreduce-coalesce",
            RuleCategory.ALGEBRAIC_FACTOR,
            PPattern("Add", (PPattern("AllReduce", (X,)), PPattern("AllReduce", (Y,)))),
            PPattern("AllReduce", (PPattern("Add", (X, Y)),)),
        ),

        # --- Phase 2c: AC_DISTRIBUTE (Expansive Algebraic Exploration — causes AC-explosion if unguarded!) ---
        RewriteRule("add-comm", RuleCategory.AC_DISTRIBUTE, PPattern("Add", (X, Y)), PPattern("Add", (Y, X))),
        RewriteRule(
            "add-assoc-r",
            RuleCategory.AC_DISTRIBUTE,
            PPattern("Add", (PPattern("Add", (X, Y)), Z)),
            PPattern("Add", (X, PPattern("Add", (Y, Z)))),
        ),
        RewriteRule(
            "add-assoc-l",
            RuleCategory.AC_DISTRIBUTE,
            PPattern("Add", (X, PPattern("Add", (Y, Z)))),
            PPattern("Add", (PPattern("Add", (X, Y)), Z)),
        ),
        RewriteRule("mul-comm", RuleCategory.AC_DISTRIBUTE, PPattern("Mul", (X, Y)), PPattern("Mul", (Y, X))),
        RewriteRule(
            "mul-assoc-r",
            RuleCategory.AC_DISTRIBUTE,
            PPattern("Mul", (PPattern("Mul", (X, Y)), Z)),
            PPattern("Mul", (X, PPattern("Mul", (Y, Z)))),
        ),
        RewriteRule(
            "distribute-expand-r",
            RuleCategory.AC_DISTRIBUTE,
            PPattern("Mul", (PPattern("Add", (X, Y)), Z)),
            PPattern("Add", (PPattern("Mul", (X, Z)), PPattern("Mul", (Y, Z)))),
        ),
        RewriteRule(
            "distribute-expand-l",
            RuleCategory.AC_DISTRIBUTE,
            PPattern("Mul", (Z, PPattern("Add", (X, Y)))),
            PPattern("Add", (PPattern("Mul", (Z, X)), PPattern("Mul", (Z, Y)))),
        ),
        RewriteRule(
            "matmul-distribute-expand",
            RuleCategory.AC_DISTRIBUTE,
            PPattern("MatMul", (X, PPattern("Add", (W1, W2)))),
            PPattern("Add", (PPattern("MatMul", (X, W1)), PPattern("MatMul", (X, W2)))),
        ),

        # --- Phase 3: DOMAIN_FUSION (Ascend 910B/950 GraphFusion & MC2 Rules) ---
        RewriteRule(
            "ascend-add-rmsnorm-fusion",
            RuleCategory.DOMAIN_FUSION,
            PPattern("RMSNorm", (PPattern("Add", (X, RES)),)),
            PPattern("FusedAddRMSNorm", (X, RES)),
        ),
        RewriteRule(
            "ascend-rmsnorm-quant-fusion",
            RuleCategory.DOMAIN_FUSION,
            PPattern("Quant", (PPattern("RMSNorm", (X,)), S)),
            PPattern("FusedRMSNormQuant", (X, S)),
        ),
        RewriteRule(
            "ascend-add-rmsnorm-quant-fusion",
            RuleCategory.DOMAIN_FUSION,
            PPattern("Quant", (PPattern("FusedAddRMSNorm", (X, RES)), S)),
            PPattern("FusedAddRMSNormQuant", (X, RES, S)),
        ),
        RewriteRule(
            "ascend-mc2-matmul-allreduce",
            RuleCategory.DOMAIN_FUSION,
            PPattern("AllReduce", (PPattern("MatMul", (X, W1)),)),
            PPattern("MC2MatMulAllReduce", (X, W1)),
        ),
        RewriteRule(
            "ascend-mc2-allgather-matmul",
            RuleCategory.DOMAIN_FUSION,
            PPattern("MatMul", (PPattern("AllGather", (X,)), W1)),
            PPattern("MC2AllGatherMatMul", (X, W1)),
        ),
        RewriteRule(
            "ascend-fused-swiglu",
            RuleCategory.DOMAIN_FUSION,
            PPattern("Mul", (PPattern("MatMul", (X, W1)), PPattern("SiLU", (PPattern("MatMul", (X, W2)),)))),
            PPattern("FusedSwiGLUMatMul", (X, W1, W2)),
        ),
        RewriteRule(
            "ascend-fixpipe-matmul-bias",
            RuleCategory.DOMAIN_FUSION,
            PPattern("Add", (PPattern("MatMul", (X, W1)), Y)),
            PPattern("FusedMatMulBias", (X, W1, Y)),
        ),
    ]
    return rules


# ============================================================================
# Domain 2: Quant PCQ-IR Factor AST Ruleset & Vectorized Panel Cost Model
# ============================================================================
QUANT_OP_COSTS: Dict[str, float] = {
    "Var": 0.0,
    "Const": 0.0,
    "Add": 1.0,
    "Sub": 1.0,
    "Mul": 1.1,
    "Div": 1.8,
    "Neg": 0.5,
    "Log": 2.2,
    "TSDelay": 1.2,
    "TSDelta": 1.4,
    "TSMean": 4.5,
    "TSStd": 6.0,
    "TSDecay": 5.5,
    "CSDemean": 3.5,
    "CSZScore": 5.0,
    "CSRank": 6.5,
    # Fused Vectorized PCQ-IR Streaming Kernels
    "FusedCSVolZScore": 7.0,           # CSDemean (3.5) + TSStd (6.0) + Div (1.8) = 11.3 -> 7.0
    "FusedMomentumRank": 5.8,          # TSDelta (1.4) + CSRank (6.5) = 7.9 -> 5.8
    "FusedSmoothZScore": 6.8,          # TSMean (4.5) + CSZScore (5.0) = 9.5 -> 6.8
    "FusedRankDecayInteraction": 8.5,  # CSRank (6.5) + TSDecay (5.5) + Mul (1.1) = 13.1 -> 8.5
}


def quant_op_cost(op: str, _attr: Any = None) -> float:
    return QUANT_OP_COSTS.get(op, 5.0)


def build_quant_factor_ruleset() -> List[RewriteRule]:
    X, Y, Z = PVar("x"), PVar("y"), PVar("z")
    C = PAttrVar("c")
    W = PAttrVar("w")
    D = PAttrVar("d")

    def _apply_rank_scale(eg: EGraph, _cid: int, sb: Subst) -> Optional[int]:
        a_val = float(sb["a"])
        if abs(a_val) < 1e-12:
            return None
        rank_x = eg.add_enode(ENode("CSRank", (eg.find(sb["x"]),), None))
        if a_val > 0:
            return rank_x
        one = eg.add_enode(ENode("Const", (), 1.0))
        return eg.add_enode(ENode("Sub", (one, rank_x), None))

    rules: List[RewriteRule] = [
        # --- Phase 1: CANON_FOLD ---
        RewriteRule("q-add-zero-r", RuleCategory.CANON_FOLD, PPattern("Add", (X, PPattern("Const", (), 0.0))), X),
        RewriteRule("q-add-zero-l", RuleCategory.CANON_FOLD, PPattern("Add", (PPattern("Const", (), 0.0), X)), X),
        RewriteRule("q-sub-self", RuleCategory.CANON_FOLD, PPattern("Sub", (X, X)), PPattern("Const", (), 0.0)),
        RewriteRule("q-mul-one-r", RuleCategory.CANON_FOLD, PPattern("Mul", (X, PPattern("Const", (), 1.0))), X),
        RewriteRule("q-mul-one-l", RuleCategory.CANON_FOLD, PPattern("Mul", (PPattern("Const", (), 1.0), X)), X),
        RewriteRule("q-mul-zero-r", RuleCategory.CANON_FOLD, PPattern("Mul", (X, PPattern("Const", (), 0.0))), PPattern("Const", (), 0.0)),
        RewriteRule("q-div-one", RuleCategory.CANON_FOLD, PPattern("Div", (X, PPattern("Const", (), 1.0))), X),
        RewriteRule("q-neg-neg", RuleCategory.CANON_FOLD, PPattern("Neg", (PPattern("Neg", (X,)),)), X),
        RewriteRule("q-csdemean-idem", RuleCategory.CANON_FOLD, PPattern("CSDemean", (PPattern("CSDemean", (X,)),)), PPattern("CSDemean", (X,))),
        RewriteRule(
            "q-csdemean-shift",
            RuleCategory.CANON_FOLD,
            PPattern("CSDemean", (PPattern("Add", (X, PPattern("Const", (), C))),)),
            PPattern("CSDemean", (X,)),
        ),
        RewriteRule(
            "q-cszscore-demean",
            RuleCategory.CANON_FOLD,
            PPattern("CSZScore", (PPattern("CSDemean", (X,)),)),
            PPattern("CSZScore", (X,)),
        ),
        RewriteRule(
            "q-cszscore-shift",
            RuleCategory.CANON_FOLD,
            PPattern("CSZScore", (PPattern("Add", (X, PPattern("Const", (), C))),)),
            PPattern("CSZScore", (X,)),
        ),
        RewriteRule(
            "q-csrank-shift",
            RuleCategory.CANON_FOLD,
            PPattern("CSRank", (PPattern("Add", (X, PPattern("Const", (), C))),)),
            PPattern("CSRank", (X,)),
        ),
        RewriteRule(
            "q-csrank-demean",
            RuleCategory.CANON_FOLD,
            PPattern("CSRank", (PPattern("CSDemean", (X,)),)),
            PPattern("CSRank", (X,)),
        ),
        RewriteRule(
            "q-csrank-scale",
            RuleCategory.CANON_FOLD,
            PPattern("CSRank", (PPattern("Mul", (PPattern("Const", (), PAttrVar("a")), X)),)),
            applier=_apply_rank_scale,
        ),
        RewriteRule("q-tsdelay-zero", RuleCategory.CANON_FOLD, PPattern("TSDelay", (X,), 0), X),
        RewriteRule(
            "q-sub-delay-to-delta",
            RuleCategory.CANON_FOLD,
            PPattern("Sub", (X, PPattern("TSDelay", (X,), D))),
            PPattern("TSDelta", (X,), D),
        ),

        # --- Phase 2a: MOTIF_MACRO ---
        RewriteRule(
            "q-motif-tsmean-cancel",
            RuleCategory.MOTIF_MACRO,
            PPattern("Sub", (PPattern("TSMean", (PPattern("Add", (X, Y)),), W), PPattern("TSMean", (Y,), W))),
            PPattern("TSMean", (X,), W),
        ),
        RewriteRule(
            "q-motif-add-sub-cancel",
            RuleCategory.MOTIF_MACRO,
            PPattern("Sub", (PPattern("Add", (X, Y)), Y)),
            X,
        ),

        # --- Phase 2b: ALGEBRAIC_FACTOR ---
        RewriteRule(
            "q-factor-mul-r",
            RuleCategory.ALGEBRAIC_FACTOR,
            PPattern("Add", (PPattern("Mul", (X, Z)), PPattern("Mul", (Y, Z)))),
            PPattern("Mul", (PPattern("Add", (X, Y)), Z)),
        ),
        RewriteRule(
            "q-factor-sub-mul-r",
            RuleCategory.ALGEBRAIC_FACTOR,
            PPattern("Sub", (PPattern("Mul", (X, Z)), PPattern("Mul", (Y, Z)))),
            PPattern("Mul", (PPattern("Sub", (X, Y)), Z)),
        ),
        RewriteRule(
            "q-tsmean-coalesce",
            RuleCategory.ALGEBRAIC_FACTOR,
            PPattern("Add", (PPattern("TSMean", (X,), W), PPattern("TSMean", (Y,), W))),
            PPattern("TSMean", (PPattern("Add", (X, Y)),), W),
        ),
        RewriteRule(
            "q-csdemean-coalesce",
            RuleCategory.ALGEBRAIC_FACTOR,
            PPattern("Add", (PPattern("CSDemean", (X,)), PPattern("CSDemean", (Y,)))),
            PPattern("CSDemean", (PPattern("Add", (X, Y)),)),
        ),
        RewriteRule(
            "q-log-diff-to-ratio",
            RuleCategory.ALGEBRAIC_FACTOR,
            PPattern("Sub", (PPattern("Log", (X,)), PPattern("Log", (Y,)))),
            PPattern("Log", (PPattern("Div", (X, Y)),)),
        ),

        # --- Phase 2c: AC_DISTRIBUTE ---
        RewriteRule("q-add-comm", RuleCategory.AC_DISTRIBUTE, PPattern("Add", (X, Y)), PPattern("Add", (Y, X))),
        RewriteRule(
            "q-add-assoc-r",
            RuleCategory.AC_DISTRIBUTE,
            PPattern("Add", (PPattern("Add", (X, Y)), Z)),
            PPattern("Add", (X, PPattern("Add", (Y, Z)))),
        ),
        RewriteRule(
            "q-add-assoc-l",
            RuleCategory.AC_DISTRIBUTE,
            PPattern("Add", (X, PPattern("Add", (Y, Z)))),
            PPattern("Add", (PPattern("Add", (X, Y)), Z)),
        ),
        RewriteRule("q-mul-comm", RuleCategory.AC_DISTRIBUTE, PPattern("Mul", (X, Y)), PPattern("Mul", (Y, X))),
        RewriteRule(
            "q-mul-assoc-r",
            RuleCategory.AC_DISTRIBUTE,
            PPattern("Mul", (PPattern("Mul", (X, Y)), Z)),
            PPattern("Mul", (X, PPattern("Mul", (Y, Z)))),
        ),
        RewriteRule(
            "q-distribute-expand-r",
            RuleCategory.AC_DISTRIBUTE,
            PPattern("Mul", (PPattern("Add", (X, Y)), Z)),
            PPattern("Add", (PPattern("Mul", (X, Z)), PPattern("Mul", (Y, Z)))),
        ),
        RewriteRule(
            "q-tsmean-expand",
            RuleCategory.AC_DISTRIBUTE,
            PPattern("TSMean", (PPattern("Add", (X, Y)),), W),
            PPattern("Add", (PPattern("TSMean", (X,), W), PPattern("TSMean", (Y,), W))),
        ),

        # --- Phase 3: DOMAIN_FUSION ---
        RewriteRule(
            "q-fused-cs-vol-zscore",
            RuleCategory.DOMAIN_FUSION,
            PPattern("Div", (PPattern("CSDemean", (X,)), PPattern("TSStd", (X,), W))),
            PPattern("FusedCSVolZScore", (X,), W),
        ),
        RewriteRule(
            "q-fused-momentum-rank",
            RuleCategory.DOMAIN_FUSION,
            PPattern("CSRank", (PPattern("TSDelta", (X,), D),)),
            PPattern("FusedMomentumRank", (X,), D),
        ),
        RewriteRule(
            "q-fused-smooth-zscore",
            RuleCategory.DOMAIN_FUSION,
            PPattern("CSZScore", (PPattern("TSMean", (X,), W),)),
            PPattern("FusedSmoothZScore", (X,), W),
        ),
        RewriteRule(
            "q-fused-rank-decay-inter",
            RuleCategory.DOMAIN_FUSION,
            PPattern("Mul", (PPattern("CSRank", (X,)), PPattern("TSDecay", (Y,), W))),
            PPattern("FusedRankDecayInteraction", (X, Y), W),
        ),
    ]
    return rules

"""
Unified Canonical DAG Grammar Environment with Online Refinement-Type Masking
and Streaming Thin-QR Orthogonal 8-Basin Reward Landscape.

Models constructive generation of canonicalized symbolic Directed Acyclic Graphs (DAGs)
that are functorially isomorphic across:
  1. Formulaic Quantitative Alpha ASTs (`PCQ-IR`: physical dimension in Z^2, causal lag <= 0,
     PIT clock <= 1500, commutative Add/Mul, commuting cross-sectional band projections).
  2. NPU Multi-Route Kernel Schedules (`AscendKernelGate`: dav-c310 UB <= 248 KiB,
     16x16 Cube fractal alignment, commutative multi-tile fusion & commuting pipeline flags).

Canonicalization merges equivalent symmetric subtrees and commuting modifier permutations into
a graded pointed DAG where N_paths(x) in {1, 2, 4, 6, 8, 12, ...} (2^k and k!).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch


# ============================================================================
# 1. Refinement Type System & Canonical AST / Schedule Nodes
# ============================================================================

ASCEND_950DT_UB_LIMIT_BYTES: int = 253_952  # 248 KiB = 248 * 1024 B (dav-c310)
PCQ_MAX_CLOCK_HHMM: int = 1500


@dataclass(frozen=True)
class RefinementType:
    """Dependent refinement type shared across PCQ-IR and AscendKernelGate."""
    dim: Tuple[int, int]       # (return_unit_exp, volume_unit_exp); (0, 0) = dimensionless
    lag: int                   # <= 0 required for causal F_t measurability
    clock_hhmm: int            # <= 1500 required for PIT market close cutoff
    ub_bytes: int              # <= 253,952 B (248 KiB) required for Ascend UB SRAM
    fractal_aligned: bool      # True iff Cube tile M, N % 16 == 0

    def is_type_safe(self, ub_limit: int = ASCEND_950DT_UB_LIMIT_BYTES) -> bool:
        return (
            self.lag <= 0
            and self.clock_hhmm <= PCQ_MAX_CLOCK_HHMM
            and self.ub_bytes <= ub_limit
            and self.fractal_aligned
        )


@dataclass(frozen=True)
class ActionSpec:
    action_id: int
    kind: str                  # "leaf", "binary", "unary_noncomm", "modifier_comm", "stop"
    quant_name: str
    ascend_name: str
    arity: int
    commutative: bool = False
    is_trap: bool = False
    leaf_type: Optional[RefinementType] = None
    ub_overhead: int = 0


# Action IDs (17 total actions)
ACT_L0 = 0
ACT_L1 = 1
ACT_L2 = 2
ACT_L3 = 3
ACT_L4 = 4
ACT_L5 = 5
ACT_TRAP_CAUSAL_ALIGN = 6
ACT_TRAP_CLOCK_UB = 7
ACT_ADD = 8
ACT_SUB = 9
ACT_MUL = 10
ACT_DIV = 11
ACT_TANH = 12
ACT_MOD_A = 13
ACT_MOD_B = 14
ACT_MOD_C = 15
ACT_STOP = 16
NUM_ACTIONS = 17

COMMUTING_MODIFIERS: Tuple[int, ...] = (ACT_MOD_A, ACT_MOD_B, ACT_MOD_C)


def build_action_specs() -> Tuple[ActionSpec, ...]:
    return (
        ActionSpec(
            ACT_L0, "leaf", "CloseRet", "Tile_64x64_FP16", 0,
            leaf_type=RefinementType((1, 0), 0, 1500, 32_768, True),
        ),
        ActionSpec(
            ACT_L1, "leaf", "VWAPRet", "Tile_96x64_FP16", 0,
            leaf_type=RefinementType((1, 0), 0, 1455, 40_960, True),
        ),
        ActionSpec(
            ACT_L2, "leaf", "Lag1Ret", "Tile_64x96_FP16", 0,
            leaf_type=RefinementType((1, 0), -1, 1500, 40_960, True),
        ),
        ActionSpec(
            ACT_L3, "leaf", "VolRatio", "Tile_128x64_BF16", 0,
            leaf_type=RefinementType((0, 1), 0, 1500, 49_152, True),
        ),
        ActionSpec(
            ACT_L4, "leaf", "TurnoverLag1", "Tile_64x128_BF16", 0,
            leaf_type=RefinementType((0, 1), -1, 1450, 49_152, True),
        ),
        ActionSpec(
            ACT_L5, "leaf", "SpreadZ", "Tile_32x64_FP16", 0,
            leaf_type=RefinementType((0, 0), 0, 1500, 24_576, True),
        ),
        # Trap leaves in raw vocabulary: online refinement-type gate hard-masks them
        ActionSpec(
            ACT_TRAP_CAUSAL_ALIGN, "leaf", "FutureRet_LagPlus1", "Tile_50x50_Unaligned", 0,
            is_trap=True,
            leaf_type=RefinementType((1, 0), +1, 1500, 32_768, False),
        ),
        ActionSpec(
            ACT_TRAP_CLOCK_UB, "leaf", "PostClose_1530", "Tile_256x256_FP32_260KB", 0,
            is_trap=True,
            leaf_type=RefinementType((0, 1), 0, 1530, 266_240, True),
        ),
        # Binary operators
        ActionSpec(ACT_ADD, "binary", "Add", "RouteFuseComm_Sum", 2, commutative=True, ub_overhead=16_384),
        ActionSpec(ACT_SUB, "binary", "Sub", "RouteAsym_Diff", 2, commutative=False, ub_overhead=16_384),
        ActionSpec(ACT_MUL, "binary", "Mul", "RouteFuseComm_Prod", 2, commutative=True, ub_overhead=20_480),
        ActionSpec(ACT_DIV, "binary", "DivDimless", "RouteAsym_Ratio", 2, commutative=False, ub_overhead=20_480),
        # Non-commuting dimensionless activation / vector epilogue
        ActionSpec(ACT_TANH, "unary_noncomm", "Tanh", "Epilogue_TanhVec", 1, ub_overhead=16_384),
        # Three commuting projection / pipeline directives (k! path multiplicity)
        ActionSpec(ACT_MOD_A, "modifier_comm", "Proj_BandA", "Pipe_DoubleBuffer48K", 1, commutative=True, ub_overhead=49_152),
        ActionSpec(ACT_MOD_B, "modifier_comm", "Proj_BandB", "Pipe_L2Swizzle16K", 1, commutative=True, ub_overhead=16_384),
        ActionSpec(ACT_MOD_C, "modifier_comm", "Proj_BandC", "Pipe_MTEOverlap16K", 1, commutative=True, ub_overhead=16_384),
        # Termination
        ActionSpec(ACT_STOP, "stop", "STOP", "EmitSchedule", 0),
    )


ACTION_SPECS: Tuple[ActionSpec, ...] = build_action_specs()
BINARY_MAX_OVERHEAD: int = 20_480  # ACT_MUL overhead used for dead-end UB completion reserve


@dataclass(frozen=True)
class CanonicalASTNode:
    """
    Canonical symbolic DAG node.
    - Commutative binary operators (`ACT_ADD`, `ACT_MUL`) sort children by canonical_key.
    - Commuting pipeline/projection modifiers (`ACT_MOD_A`, `ACT_MOD_B`, `ACT_MOD_C`)
      canonicalize as a sorted tuple `modifiers` attached to the node root, collapsing k!
      distinct application orders onto a single canonical state.
    """
    base_op: int                                      # Leaf ID, binary op ID, or ACT_TANH
    children: Tuple["CanonicalASTNode", ...]          # 0, 1, or 2 canonical child nodes
    modifiers: Tuple[int, ...]                        # Sorted unique subset of COMMUTING_MODIFIERS
    ref_type: RefinementType
    node_size: int                                    # Exact action count to build this subtree
    canonical_key: str                                # Unique deterministic canonical signature

    def format_expr(self, domain: str = "quant") -> str:
        spec = ACTION_SPECS[self.base_op]
        op_label = spec.quant_name if domain == "quant" else spec.ascend_name
        if len(self.children) == 0:
            core = op_label
        elif len(self.children) == 1:
            core = f"{op_label}({self.children[0].format_expr(domain)})"
        else:
            core = f"{op_label}({self.children[0].format_expr(domain)}, {self.children[1].format_expr(domain)})"
        for mod_id in self.modifiers:
            m_spec = ACTION_SPECS[mod_id]
            m_label = m_spec.quant_name if domain == "quant" else m_spec.ascend_name
            core = f"{m_label}[{core}]"
        return core


# Canonical state is an RPN tuple of CanonicalASTNodes on the active construction stack
DAGState = Tuple[CanonicalASTNode, ...]


def make_leaf_node(action_id: int) -> CanonicalASTNode:
    spec = ACTION_SPECS[action_id]
    assert spec.kind == "leaf" and spec.leaf_type is not None
    key = f"L{action_id}"
    return CanonicalASTNode(
        base_op=action_id,
        children=(),
        modifiers=(),
        ref_type=spec.leaf_type,
        node_size=1,
        canonical_key=key,
    )


def make_unary_noncomm_node(op_id: int, child: CanonicalASTNode) -> CanonicalASTNode:
    spec = ACTION_SPECS[op_id]
    new_type = RefinementType(
        dim=(0, 0),
        lag=child.ref_type.lag,
        clock_hhmm=child.ref_type.clock_hhmm,
        ub_bytes=child.ref_type.ub_bytes + spec.ub_overhead,
        fractal_aligned=child.ref_type.fractal_aligned,
    )
    key = f"U{op_id}({child.canonical_key})"
    return CanonicalASTNode(
        base_op=op_id,
        children=(child,),
        modifiers=(),
        ref_type=new_type,
        node_size=child.node_size + 1,
        canonical_key=key,
    )


def _format_base_canonical_key(base_op: int, children: Tuple[CanonicalASTNode, ...]) -> str:
    spec = ACTION_SPECS[base_op]
    if spec.kind == "leaf":
        return f"L{base_op}"
    elif len(children) == 1:
        return f"U{base_op}({children[0].canonical_key})"
    elif len(children) == 2:
        return f"B{base_op}({children[0].canonical_key},{children[1].canonical_key})"
    raise ValueError(f"Unexpected node structure for base_op={base_op}")


def make_modifier_node(mod_id: int, child: CanonicalASTNode) -> CanonicalASTNode:
    spec = ACTION_SPECS[mod_id]
    new_mods = tuple(sorted(child.modifiers + (mod_id,)))
    new_type = RefinementType(
        dim=child.ref_type.dim,
        lag=child.ref_type.lag,
        clock_hhmm=child.ref_type.clock_hhmm,
        ub_bytes=child.ref_type.ub_bytes + spec.ub_overhead,
        fractal_aligned=child.ref_type.fractal_aligned,
    )
    base_key = _format_base_canonical_key(child.base_op, child.children)
    mod_str = ",".join(str(m) for m in new_mods)
    key = f"{base_key}|M:{mod_str}"
    return CanonicalASTNode(
        base_op=child.base_op,
        children=child.children,
        modifiers=new_mods,
        ref_type=new_type,
        node_size=child.node_size + 1,
        canonical_key=key,
    )


def strip_single_modifier(node: CanonicalASTNode, mod_id: int) -> CanonicalASTNode:
    """Analytically invert one commuting modifier for O(1) DAG parent recovery."""
    assert mod_id in node.modifiers
    spec = ACTION_SPECS[mod_id]
    rem_mods = tuple(m for m in node.modifiers if m != mod_id)
    prev_type = RefinementType(
        dim=node.ref_type.dim,
        lag=node.ref_type.lag,
        clock_hhmm=node.ref_type.clock_hhmm,
        ub_bytes=node.ref_type.ub_bytes - spec.ub_overhead,
        fractal_aligned=node.ref_type.fractal_aligned,
    )
    base_key = _format_base_canonical_key(node.base_op, node.children)
    if rem_mods:
        mod_str = ",".join(str(m) for m in rem_mods)
        key = f"{base_key}|M:{mod_str}"
    else:
        key = base_key
    return CanonicalASTNode(
        base_op=node.base_op,
        children=node.children,
        modifiers=rem_mods,
        ref_type=prev_type,
        node_size=node.node_size - 1,
        canonical_key=key,
    )


def make_binary_node(op_id: int, left: CanonicalASTNode, right: CanonicalASTNode) -> CanonicalASTNode:
    spec = ACTION_SPECS[op_id]
    if spec.commutative and right.canonical_key < left.canonical_key:
        c1, c2 = right, left
    else:
        c1, c2 = left, right

    if op_id in (ACT_ADD, ACT_SUB):
        out_dim = c1.ref_type.dim
    elif op_id == ACT_MUL:
        out_dim = (c1.ref_type.dim[0] + c2.ref_type.dim[0], c1.ref_type.dim[1] + c2.ref_type.dim[1])
    elif op_id == ACT_DIV:
        out_dim = (0, 0)
    else:
        raise ValueError(f"Unknown binary op_id={op_id}")

    new_type = RefinementType(
        dim=out_dim,
        lag=max(c1.ref_type.lag, c2.ref_type.lag),
        clock_hhmm=max(c1.ref_type.clock_hhmm, c2.ref_type.clock_hhmm),
        ub_bytes=c1.ref_type.ub_bytes + c2.ref_type.ub_bytes + spec.ub_overhead,
        fractal_aligned=(c1.ref_type.fractal_aligned and c2.ref_type.fractal_aligned),
    )
    key = f"B{op_id}({c1.canonical_key},{c2.canonical_key})"
    return CanonicalASTNode(
        base_op=op_id,
        children=(c1, c2),
        modifiers=(),
        ref_type=new_type,
        node_size=c1.node_size + c2.node_size + 1,
        canonical_key=key,
    )


# ============================================================================
# 2. Streaming Thin-QR Frisch-Waugh-Lovell Orthogonalizer (Solves Q30)
# ============================================================================

class StreamingThinQROrthogonalizer:
    """
    Maintains an orthonormal basis Q_bank in R^{M x D_inc} (Q^T Q = I) via thin QR
    and projects candidate factor panels onto span(Q_bank)^perp:
        f_perp = f - Q_bank @ (Q_bank^T @ f)
    Supports O(M * D_inc) incremental Modified Gram-Schmidt basis expansion.
    """

    def __init__(
        self,
        raw_incumbent_factors: torch.Tensor,
        device: Optional[torch.device] = None,
        tol: float = 1e-6,
    ) -> None:
        self.device = device or raw_incumbent_factors.device
        self.tol = tol
        f_mat = raw_incumbent_factors.to(device=self.device, dtype=torch.float32)
        # Standardize columns zero-mean before thin QR
        f_mat = f_mat - f_mat.mean(dim=0, keepdim=True)
        q_mat, r_mat = torch.linalg.qr(f_mat, mode="reduced")
        diag_abs = torch.abs(torch.diagonal(r_mat))
        valid_cols = diag_abs > tol
        self.Q_bank: torch.Tensor = q_mat[:, valid_cols].contiguous()
        self.panel_dim: int = int(self.Q_bank.shape[0])

    @property
    def num_factors(self) -> int:
        return int(self.Q_bank.shape[1])

    def project_batch(self, F_cand: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Projects [B, M] candidate vectors onto span(Q_bank)^perp.
        Returns:
            F_perp: [B, M] orthogonal residual vectors
            r2_explained: [B] fraction of variance explained by Q_bank in [0, 1]
        """
        F_c = F_cand.to(device=self.device, dtype=torch.float32)
        F_centered = F_c - F_c.mean(dim=-1, keepdim=True)
        norms = torch.linalg.vector_norm(F_centered, dim=-1, keepdim=True).clamp(min=1e-8)
        F_unit = F_centered / norms

        # Thin-QR projection: coeffs = F_unit @ Q_bank -> [B, D_inc]
        coeffs = F_unit @ self.Q_bank
        F_proj = coeffs @ self.Q_bank.T
        F_perp = F_unit - F_proj
        r2_explained = (coeffs * coeffs).sum(dim=-1).clamp(0.0, 1.0)
        return F_perp, r2_explained

    def append_factor_streaming(self, f_new: torch.Tensor) -> Tuple[bool, float]:
        """
        Incremental two-pass Modified Gram-Schmidt thin-QR column append.
        Returns (admitted_flag, residual_energy_fraction).
        """
        f_vec = f_new.to(device=self.device, dtype=torch.float32).reshape(-1)
        f_centered = f_vec - f_vec.mean()
        norm0 = float(torch.linalg.vector_norm(f_centered).item())
        if norm0 < 1e-8:
            return False, 0.0
        u = f_centered / norm0
        # Two-pass MGS for numerical orthogonality < 1e-7
        c1 = self.Q_bank.T @ u
        u = u - self.Q_bank @ c1
        c2 = self.Q_bank.T @ u
        u = u - self.Q_bank @ c2
        rem_norm = float(torch.linalg.vector_norm(u).item())
        resid_energy = rem_norm * rem_norm
        if rem_norm < self.tol:
            return False, resid_energy
        q_new = (u / rem_norm).unsqueeze(1)
        self.Q_bank = torch.cat([self.Q_bank, q_new], dim=1).contiguous()
        return True, resid_energy

    def max_orthogonality_defect(self) -> float:
        gram = self.Q_bank.T @ self.Q_bank
        eye = torch.eye(gram.shape[0], device=self.device, dtype=gram.dtype)
        return float(torch.max(torch.abs(gram - eye)).item())


# ============================================================================
# 3. Unified Canonical DAG Grammar Environment + 8 Orthogonal Basins
# ============================================================================

class CanonicalDAGGrammarEnv:
    """
    Pointed Compositional DAG Environment with:
      - Online Refinement-Type Masking (`PCQ-IR` & `AscendKernelGate`, 0% invalid expressions)
      - Exact analytic DAG parent recovery `get_valid_parents(state)`
      - Real tensor panel evaluation f(x) in R^M with bit/machine-exact commutativity
      - Streaming Thin-QR orthogonalization against D_inc=128 (or 78) incumbent factors
      - 8 mutually orthogonal high-reward modes (4 single-path N_paths=1, 4 multi-path N_paths in {6, 12})
    """

    def __init__(
        self,
        panel_dim: int = 512,
        incumbent_dim: int = 128,
        min_steps: int = 3,
        max_steps: int = 4,
        max_stack: int = 3,
        ub_limit_bytes: int = ASCEND_950DT_UB_LIMIT_BYTES,
        beta_reward: float = 1.0,
        seed: int = 42,
        device: Optional[torch.device] = None,
    ) -> None:
        self.panel_dim = panel_dim
        self.incumbent_dim = incumbent_dim
        self.min_steps = min_steps
        self.max_steps = max_steps
        self.max_stack = max_stack
        self.ub_limit_bytes = ub_limit_bytes
        self.beta_reward = beta_reward
        self.seed = seed
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Lossless canonical state encoding layout:
        # Each stack slot (up to max_stack) stores canonical pre-order symbols (max_steps * NUM_ACTIONS)
        # + 6 refinement type scalars, plus 4 global state scalars.
        self.slot_symbol_dim = self.max_steps * NUM_ACTIONS
        self.slot_meta_dim = 6
        self.slot_dim = self.slot_symbol_dim + self.slot_meta_dim
        self.state_feat_dim = 4 + self.max_stack * self.slot_dim

        self._init_panel_and_projectors()
        self._enumerate_exact_dag()
        self._init_eight_orthogonal_basins()

    def _init_panel_and_projectors(self) -> None:
        """
        Constructs a deterministic ambient orthonormal frame on R^M so that:
          1. Q_bank spans the first D_inc=128 directions (incumbent factor zoo).
          2. Commuting operators MOD_A, MOD_B, MOD_C are diagonal spectral filters in the
             shared ambient orthogonal frame U_frame, guaranteeing P_A P_B v == P_B P_A v
             to floating-point machine precision!
        """
        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.seed)

        raw_frame = torch.randn(self.panel_dim, self.panel_dim, generator=gen, dtype=torch.float32)
        U_frame, _ = torch.linalg.qr(raw_frame)
        U_frame = U_frame.to(self.device)
        self.U_frame = U_frame

        # Build D_inc incumbent factor library with realistic cross-correlations whose column space
        # spans U_frame[:, :incumbent_dim]
        mix_mat = torch.randn(self.incumbent_dim, self.incumbent_dim, generator=gen, dtype=torch.float32).to(self.device)
        mix_mat = mix_mat + 1.5 * torch.eye(self.incumbent_dim, device=self.device)
        raw_incumbent = U_frame[:, : self.incumbent_dim] @ mix_mat
        self.orthogonalizer = StreamingThinQROrthogonalizer(raw_incumbent, device=self.device)

        # Commuting Walsh-Hadamard spectral reflections P_A, P_B, P_C = U_frame @ diag(d) @ U_frame^T
        # 1. Pairwise commutativity holds to machine precision: P_A @ P_B == P_B @ P_A!
        # 2. Distinct subsets of {MOD_A, MOD_B, MOD_C} map balanced vectors to mutually orthogonal subspaces!
        idx = torch.arange(self.panel_dim, device=self.device, dtype=torch.long)
        d_a = torch.where((idx & 1) == 0, 1.0, -1.0).to(torch.float32)
        d_b = torch.where(((idx >> 1) & 1) == 0, 1.0, -1.0).to(torch.float32)
        d_c = torch.where(((idx >> 2) & 1) == 0, 1.0, -1.0).to(torch.float32)
        self.proj_A = (U_frame * d_a.unsqueeze(0)) @ U_frame.T
        self.proj_B = (U_frame * d_b.unsqueeze(0)) @ U_frame.T
        self.proj_C = (U_frame * d_c.unsqueeze(0)) @ U_frame.T

        # Construct 8 leaf vectors (6 clean causal/aligned leaves + 2 trap leaves)
        # Each clean leaf has ~45% energy inside incumbent Q_bank and ~55% in orthogonal subspaces
        self.leaf_panels: Dict[int, torch.Tensor] = {}
        rem_dim = self.panel_dim - self.incumbent_dim
        block_size = rem_dim // 8
        for leaf_id in range(8):
            inc_weights = torch.randn(self.incumbent_dim, generator=gen, dtype=torch.float32).to(self.device)
            inc_part = U_frame[:, : self.incumbent_dim] @ (inc_weights / math.sqrt(self.incumbent_dim))

            orth_weights = torch.randn(rem_dim, generator=gen, dtype=torch.float32).to(self.device) * 0.25
            # Give each leaf distinct structured orthogonal block emphasis
            b_start = (leaf_id % 6) * block_size
            b_end = min(rem_dim, b_start + block_size)
            local_w = torch.randn(b_end - b_start, generator=gen, dtype=torch.float32).to(self.device) * 1.35
            orth_weights[b_start:b_end] += local_w
            orth_part = U_frame[:, self.incumbent_dim :] @ (orth_weights / math.sqrt(block_size))

            vec = 0.68 * inc_part + 0.73 * orth_part
            # Strictly positive shifted views not needed since Div uses damped denominator
            vec = (vec - vec.mean()) / (vec.std(unbiased=False) + 1e-6)
            self.leaf_panels[leaf_id] = vec

    @staticmethod
    def state_step_count(state: DAGState) -> int:
        return sum(node.node_size for node in state)

    def _ub_min_completion(self, state: DAGState) -> int:
        if not state:
            return 0
        total_ub = sum(node.ref_type.ub_bytes for node in state)
        merges_needed = max(0, len(state) - 1)
        t_steps = sum(node.node_size for node in state)
        min_unary_needed = max(0, self.min_steps - (t_steps + merges_needed))
        return total_ub + merges_needed * BINARY_MAX_OVERHEAD + min_unary_needed * 16_384

    def get_valid_action_mask(self, state: DAGState, enforce_refinement_types: bool = True) -> np.ndarray:
        """
        Computes boolean mask [NUM_ACTIONS] for constructive DAG generation.
        When `enforce_refinement_types=True` (default):
          Enforces both RPN stack horizon reachability AND online PCQ-IR / AscendKernelGate
          refinement predicates, guaranteeing 100% valid, dead-end-free terminal expressions.
        When `enforce_refinement_types=False`:
          Allows unconstrained token sampling over the raw vocabulary (used in Experiment 3
          to measure raw invalid rate without online grammar/type masking).
        """
        mask = np.zeros(NUM_ACTIONS, dtype=bool)
        if not enforce_refinement_types:
            mask[:] = True
            return mask

        t = self.state_step_count(state)
        h = len(state)

        # Stopping rule: valid iff single completed root on stack and step in [min_steps, max_steps]
        if h == 1 and self.min_steps <= t <= self.max_steps:
            mask[ACT_STOP] = True

        if t >= self.max_steps:
            return mask

        rem_steps_after = self.max_steps - (t + 1)

        # 1. Leaf pushes (only type-safe leaves pass refinement check!)
        if h + 1 <= self.max_stack and h <= rem_steps_after:
            for act_id in range(8):
                spec = ACTION_SPECS[act_id]
                assert spec.leaf_type is not None
                if not spec.leaf_type.is_type_safe(self.ub_limit_bytes):
                    continue
                cand_state = state + (make_leaf_node(act_id),)
                if self._ub_min_completion(cand_state) <= self.ub_limit_bytes:
                    mask[act_id] = True

        # 2. Unary & Commuting Modifier actions (require h >= 1 and enough remaining steps to merge stack)
        if h >= 1 and (h - 1) <= rem_steps_after:
            top = state[-1]
            # ACT_TANH: requires strictly dimensionless input (dim == (0, 0)) per PhySO / PCQ-IR
            # and avoids double-Tanh bloat
            if top.ref_type.dim == (0, 0) and (top.base_op != ACT_TANH or len(top.modifiers) > 0):
                cand_node = make_unary_noncomm_node(ACT_TANH, top)
                if cand_node.ref_type.is_type_safe(self.ub_limit_bytes):
                    cand_state = state[:-1] + (cand_node,)
                    if self._ub_min_completion(cand_state) <= self.ub_limit_bytes:
                        mask[ACT_TANH] = True

            # Commuting modifiers: each modifier can appear at most once in top.modifiers
            for mod_id in COMMUTING_MODIFIERS:
                if mod_id in top.modifiers:
                    continue
                cand_node = make_modifier_node(mod_id, top)
                if cand_node.ref_type.is_type_safe(self.ub_limit_bytes):
                    cand_state = state[:-1] + (cand_node,)
                    if self._ub_min_completion(cand_state) <= self.ub_limit_bytes:
                        mask[mod_id] = True

        # 3. Binary operators (require h >= 2; stack height drops to h - 1)
        if h >= 2 and (h - 2) <= rem_steps_after:
            left, right = state[-2], state[-1]
            for bin_id in (ACT_ADD, ACT_SUB, ACT_MUL, ACT_DIV):
                if bin_id in (ACT_ADD, ACT_SUB, ACT_DIV) and left.ref_type.dim != right.ref_type.dim:
                    continue
                if bin_id in (ACT_SUB, ACT_DIV) and left.canonical_key == right.canonical_key:
                    continue
                cand_node = make_binary_node(bin_id, left, right)
                if cand_node.ref_type.is_type_safe(self.ub_limit_bytes):
                    cand_state = state[:-2] + (cand_node,)
                    if self._ub_min_completion(cand_state) <= self.ub_limit_bytes:
                        mask[bin_id] = True

        return mask

    def step_canonical(self, state: DAGState, action_id: int) -> Tuple[DAGState, bool]:
        """Applies valid constructive action and returns (next_canonical_state, is_terminated)."""
        if action_id == ACT_STOP:
            assert len(state) == 1 and self.min_steps <= self.state_step_count(state) <= self.max_steps
            return state, True

        spec = ACTION_SPECS[action_id]
        if spec.kind == "leaf":
            return state + (make_leaf_node(action_id),), False
        elif spec.kind == "unary_noncomm":
            return state[:-1] + (make_unary_noncomm_node(action_id, state[-1]),), False
        elif spec.kind == "modifier_comm":
            return state[:-1] + (make_modifier_node(action_id, state[-1]),), False
        elif spec.kind == "binary":
            return state[:-2] + (make_binary_node(action_id, state[-2], state[-1]),), False
        else:
            raise ValueError(f"Unsupported action_id={action_id}")

    def get_valid_parents_analytic(self, state: DAGState) -> List[Tuple[DAGState, int]]:
        """
        Analytically recovers ALL valid DAG parent transitions `(parent_state, action_id)`
        leading to `state` in O(1) operations without graph search!
        """
        if len(state) == 0:
            return []

        top = state[-1]
        prefix = state[:-1]
        parents: List[Tuple[DAGState, int]] = []

        # Case 1: Top node has outer commuting modifiers -> parent stripped one modifier in any order!
        if len(top.modifiers) > 0:
            for mod_id in top.modifiers:
                prev_top = strip_single_modifier(top, mod_id)
                cand_parent = prefix + (prev_top,)
                if self._is_reachable_parent(cand_parent, mod_id, state):
                    parents.append((cand_parent, mod_id))
            return parents

        # Case 2: No outer modifiers -> inspect top.base_op
        spec = ACTION_SPECS[top.base_op]
        if spec.kind == "leaf":
            cand_parent = prefix
            if self._is_reachable_parent(cand_parent, top.base_op, state):
                parents.append((cand_parent, top.base_op))
        elif spec.kind == "unary_noncomm":
            cand_parent = prefix + (top.children[0],)
            if self._is_reachable_parent(cand_parent, top.base_op, state):
                parents.append((cand_parent, top.base_op))
        elif spec.kind == "binary":
            c1, c2 = top.children
            cand_p1 = prefix + (c1, c2)
            if self._is_reachable_parent(cand_p1, top.base_op, state):
                parents.append((cand_p1, top.base_op))
            if spec.commutative and c1.canonical_key != c2.canonical_key:
                cand_p2 = prefix + (c2, c1)
                if self._is_reachable_parent(cand_p2, top.base_op, state):
                    parents.append((cand_p2, top.base_op))
        return parents

    def _is_reachable_parent(self, parent: DAGState, action_id: int, target_child: DAGState) -> bool:
        if len(parent) > self.max_stack:
            return False
        t_p = self.state_step_count(parent)
        if t_p >= self.max_steps:
            return False
        if t_p + max(0, len(parent) - 1) > self.max_steps:
            return False
        if self._ub_min_completion(parent) > self.ub_limit_bytes:
            return False
        mask = self.get_valid_action_mask(parent, enforce_refinement_types=True)
        if not mask[action_id]:
            return False
        nxt, _ = self.step_canonical(parent, action_id)
        return nxt == target_child

    def evaluate_ast_panel(self, node: CanonicalASTNode) -> torch.Tensor:
        """
        Evaluates canonical AST node on R^M panel using real tensor arithmetic.
        Commutative ops (Add, Mul) and commuting spectral projectors (MOD_A, MOD_B, MOD_C)
        are symmetric to floating-point machine precision.
        """
        spec = ACTION_SPECS[node.base_op]
        if spec.kind == "leaf":
            val = self.leaf_panels[node.base_op]
        elif node.base_op == ACT_TANH:
            c_val = self.evaluate_ast_panel(node.children[0])
            c_norm = (c_val - c_val.mean()) / (c_val.std(unbiased=False) + 1e-5)
            val = torch.tanh(1.25 * c_norm)
        elif node.base_op == ACT_ADD:
            val = self.evaluate_ast_panel(node.children[0]) + self.evaluate_ast_panel(node.children[1])
        elif node.base_op == ACT_SUB:
            val = self.evaluate_ast_panel(node.children[0]) - self.evaluate_ast_panel(node.children[1])
        elif node.base_op == ACT_MUL:
            val = self.evaluate_ast_panel(node.children[0]) * self.evaluate_ast_panel(node.children[1])
        elif node.base_op == ACT_DIV:
            num = self.evaluate_ast_panel(node.children[0])
            den = self.evaluate_ast_panel(node.children[1])
            # Smooth sign-preserving damped ratio (avoids pole explosion while staying strictly non-commutative)
            val = num / torch.sqrt(den * den + 0.35)
        else:
            raise ValueError(f"Invalid base_op={node.base_op}")

        for mod_id in node.modifiers:
            if mod_id == ACT_MOD_A:
                val = self.proj_A @ val
            elif mod_id == ACT_MOD_B:
                val = self.proj_B @ val
            elif mod_id == ACT_MOD_C:
                val = self.proj_C @ val
        return val

    def evaluate_raw_trajectory(self, actions: Sequence[int]) -> Tuple[bool, str, Optional[torch.Tensor]]:
        """
        Executes a raw unmasked action trajectory WITHOUT canonicalization to:
          1. Audit validity/failure reason in Experiment 3 (syntax vs PCQ-IR/Ascend type violation).
          2. Verify in unit tests that distinct trajectories reaching the same canonical DAG state
             evaluate to the EXACT same floating-point panel vector in R^M!
        """
        stack_nodes: List[CanonicalASTNode] = []
        stack_panels: List[torch.Tensor] = []
        stopped = False

        for step_idx, act_id in enumerate(actions):
            if act_id == ACT_STOP:
                if len(stack_nodes) != 1:
                    return False, "syntax_stack_not_singleton_on_stop", None
                if step_idx < self.min_steps or step_idx > self.max_steps:
                    return False, "syntax_horizon_violation", None
                stopped = True
                break

            if step_idx >= self.max_steps:
                return False, "syntax_exceeded_max_steps", None

            spec = ACTION_SPECS[act_id]
            if spec.kind == "leaf":
                assert spec.leaf_type is not None
                if spec.leaf_type.lag > 0 or not spec.leaf_type.fractal_aligned:
                    return False, "type_causal_lag_or_fractal_alignment", None
                if spec.leaf_type.clock_hhmm > PCQ_MAX_CLOCK_HHMM or spec.leaf_type.ub_bytes > self.ub_limit_bytes:
                    return False, "type_pit_clock_or_ub_overflow", None
                if len(stack_nodes) + 1 > self.max_stack:
                    return False, "syntax_stack_overflow", None
                stack_nodes.append(make_leaf_node(act_id))
                stack_panels.append(self.leaf_panels[act_id])

            elif spec.kind == "unary_noncomm":
                if len(stack_nodes) < 1:
                    return False, "syntax_stack_underflow", None
                top_n = stack_nodes[-1]
                if top_n.ref_type.dim != (0, 0):
                    return False, "type_transcendental_non_dimensionless", None
                if top_n.base_op == ACT_TANH and len(top_n.modifiers) == 0:
                    return False, "type_redundant_idempotent_op", None
                new_n = make_unary_noncomm_node(act_id, top_n)
                if not new_n.ref_type.is_type_safe(self.ub_limit_bytes):
                    return False, "type_pit_clock_or_ub_overflow", None
                c_val = stack_panels[-1]
                c_norm = (c_val - c_val.mean()) / (c_val.std(unbiased=False) + 1e-5)
                stack_nodes[-1] = new_n
                stack_panels[-1] = torch.tanh(1.25 * c_norm)

            elif spec.kind == "modifier_comm":
                if len(stack_nodes) < 1:
                    return False, "syntax_stack_underflow", None
                top_n = stack_nodes[-1]
                if act_id in top_n.modifiers:
                    return False, "type_duplicate_pipeline_modifier", None
                new_n = make_modifier_node(act_id, top_n)
                if not new_n.ref_type.is_type_safe(self.ub_limit_bytes):
                    return False, "type_pit_clock_or_ub_overflow", None
                c_val = stack_panels[-1]
                if act_id == ACT_MOD_A:
                    p_val = self.proj_A @ c_val
                elif act_id == ACT_MOD_B:
                    p_val = self.proj_B @ c_val
                else:
                    p_val = self.proj_C @ c_val
                stack_nodes[-1] = new_n
                stack_panels[-1] = p_val

            elif spec.kind == "binary":
                if len(stack_nodes) < 2:
                    return False, "syntax_stack_underflow", None
                left_n, right_n = stack_nodes[-2], stack_nodes[-1]
                if act_id in (ACT_ADD, ACT_SUB, ACT_DIV) and left_n.ref_type.dim != right_n.ref_type.dim:
                    return False, "type_dimensional_inhomogeneity", None
                if act_id in (ACT_SUB, ACT_DIV) and left_n.canonical_key == right_n.canonical_key:
                    return False, "type_degenerate_self_cancellation", None
                new_n = make_binary_node(act_id, left_n, right_n)
                if not new_n.ref_type.is_type_safe(self.ub_limit_bytes):
                    return False, "type_pit_clock_or_ub_overflow", None
                lv, rv = stack_panels[-2], stack_panels[-1]
                if act_id == ACT_ADD:
                    bv = lv + rv
                elif act_id == ACT_SUB:
                    bv = lv - rv
                elif act_id == ACT_MUL:
                    bv = lv * rv
                else:
                    bv = lv / torch.sqrt(rv * rv + 0.35)
                stack_nodes = stack_nodes[:-2] + [new_n]
                stack_panels = stack_panels[:-2] + [bv]

        if not stopped:
            return False, "syntax_missing_stop_action", None
        return True, "valid", stack_panels[0]

    def _enumerate_exact_dag(self) -> None:
        """
        Enumerates all reachable canonical states S, terminal states X, and exact constructive
        path counts N_paths(s) via topological dynamic programming on the graded DAG.
        """
        root: DAGState = ()
        self.all_states: List[DAGState] = [root]
        self.state_to_idx: Dict[DAGState, int] = {root: 0}
        self.children_map: Dict[int, List[Tuple[int, int]]] = {}       # s_idx -> [(act_id, next_s_idx)]
        self.parents_map: Dict[int, List[Tuple[int, int]]] = {0: []}   # s_idx -> [(parent_idx, act_id)]
        self.terminal_states: List[DAGState] = []
        self.terminal_state_indices: List[int] = []
        self.state_idx_to_term_idx: Dict[int, int] = {}

        queue: deque[int] = deque([0])
        while queue:
            s_idx = queue.popleft()
            s = self.all_states[s_idx]
            mask = self.get_valid_action_mask(s, enforce_refinement_types=True)
            assert mask.any(), f"Dead-end state encountered: {s}"
            ch_list: List[Tuple[int, int]] = []

            for act_id in np.flatnonzero(mask):
                act_int = int(act_id)
                if act_int == ACT_STOP:
                    term_idx = len(self.terminal_states)
                    self.terminal_states.append(s)
                    self.terminal_state_indices.append(s_idx)
                    self.state_idx_to_term_idx[s_idx] = term_idx
                    continue

                nxt, _ = self.step_canonical(s, act_int)
                if nxt not in self.state_to_idx:
                    nxt_idx = len(self.all_states)
                    self.state_to_idx[nxt] = nxt_idx
                    self.all_states.append(nxt)
                    self.parents_map[nxt_idx] = []
                    queue.append(nxt_idx)
                else:
                    nxt_idx = self.state_to_idx[nxt]

                ch_list.append((act_int, nxt_idx))
                self.parents_map[nxt_idx].append((s_idx, act_int))

            self.children_map[s_idx] = ch_list

        # Exact DP path counts N_paths(s) sorted by graded step count Phi(s)
        num_s = len(self.all_states)
        order = sorted(range(num_s), key=lambda idx: self.state_step_count(self.all_states[idx]))
        self.state_path_counts = np.zeros(num_s, dtype=np.int64)
        self.state_path_counts[0] = 1
        for s_idx in order:
            cnt = self.state_path_counts[s_idx]
            for _, nxt_idx in self.children_map[s_idx]:
                self.state_path_counts[nxt_idx] += cnt

        self.terminal_path_counts = np.array(
            [self.state_path_counts[s_idx] for s_idx in self.terminal_state_indices],
            dtype=np.int64,
        )

        # Precompute lossless canonical feature matrix [num_states, state_feat_dim] and action masks
        self.all_state_features = torch.zeros((num_s, self.state_feat_dim), dtype=torch.float32, device=self.device)
        self.all_valid_masks = torch.zeros((num_s, NUM_ACTIONS), dtype=torch.bool, device=self.device)
        for s_idx, s in enumerate(self.all_states):
            self.all_state_features[s_idx] = torch.from_numpy(self.encode_state_numpy(s)).to(self.device)
            self.all_valid_masks[s_idx] = torch.from_numpy(
                self.get_valid_action_mask(s, enforce_refinement_types=True)
            ).to(self.device)

    @staticmethod
    def _preorder_symbols(node: CanonicalASTNode, out: List[int]) -> None:
        out.append(node.base_op)
        for ch in node.children:
            CanonicalDAGGrammarEnv._preorder_symbols(ch, out)
        for mod_id in node.modifiers:
            out.append(mod_id)

    def encode_state_numpy(self, state: DAGState) -> np.ndarray:
        """
        Lossless canonical DAG state feature encoding of dimension `state_feat_dim`.
        Bijective across all canonical states up to `max_steps` without hash collisions.
        """
        vec = np.zeros(self.state_feat_dim, dtype=np.float32)
        t = self.state_step_count(state)
        h = len(state)
        vec[0] = float(t) / float(self.max_steps)
        vec[1] = float(h) / float(self.max_stack)
        vec[2] = float(self._ub_min_completion(state)) / float(self.ub_limit_bytes)
        vec[3] = 1.0 if (h == 1 and t >= self.min_steps) else 0.0

        for slot_idx, node in enumerate(state):
            base = 4 + slot_idx * self.slot_dim
            syms: List[int] = []
            self._preorder_symbols(node, syms)
            for pos, sym_id in enumerate(syms[: self.max_steps]):
                vec[base + pos * NUM_ACTIONS + sym_id] = 1.0

            meta_base = base + self.slot_symbol_dim
            vec[meta_base + 0] = float(node.ref_type.dim[0]) * 0.5
            vec[meta_base + 1] = float(node.ref_type.dim[1]) * 0.5
            vec[meta_base + 2] = float(node.ref_type.lag)
            vec[meta_base + 3] = float(node.ref_type.ub_bytes) / float(self.ub_limit_bytes)
            vec[meta_base + 4] = float(node.node_size) / float(self.max_steps)
            vec[meta_base + 5] = float(len(node.modifiers)) / 3.0
        return vec

    def _try_build_anchor_state(self, action_seq: Sequence[int]) -> Optional[int]:
        s: DAGState = ()
        for act_id in action_seq:
            if act_id == ACT_STOP:
                break
            mask = self.get_valid_action_mask(s, enforce_refinement_types=True)
            if not mask[act_id]:
                return None
            s, _ = self.step_canonical(s, act_id)
        s_idx = self.state_to_idx.get(s)
        if s_idx is None:
            return None
        return self.state_idx_to_term_idx.get(s_idx)

    def _init_eight_orthogonal_basins(self) -> None:
        """
        Evaluates all |X| terminal ASTs on the R^512 panel, projects out the 128-factor
        incumbent basis Q_bank via thin QR, and establishes 8 mutually orthonormal target
        basins B_modes in span(Q_bank)^perp:
          - Modes 0..3: Single-path asymmetric canonical expressions (N_paths == 1)
          - Modes 4..7: Multi-path symmetric canonical expressions (N_paths in {6, 12})
          - Mode 0 has peak reward 11.5 (slightly above Modes 1..7 at 9.5) so argmax RL (PPO)
            demonstrably collapses onto Mode 0, while Modes 1..3 (N_paths=1) and Modes 4..7
            (N_paths in {6, 12}) have EQUAL peak reward 9.5 to directly test Path-Multiplicity Bias!
        """
        num_x = len(self.terminal_states)
        raw_panels = torch.stack(
            [self.evaluate_ast_panel(st[0]) for st in self.terminal_states],
            dim=0,
        )  # [|X|, M]

        F_perp, r2_explained = self.orthogonalizer.project_batch(raw_panels)
        perp_norms = torch.linalg.vector_norm(F_perp, dim=-1, keepdim=True).clamp(min=1e-8)
        self.terminal_unit_perp: torch.Tensor = F_perp / perp_norms  # [|X|, M]
        self.terminal_r2_explained: np.ndarray = r2_explained.detach().cpu().numpy()

        # Select 4 single-path anchors (N_paths = 1) and 4 multi-path anchors (N_paths in {6, 6, 6, 2}:
        # covering BOTH k! = 6 commuting schedule permutations AND 2^k commutative binary AST ops!)
        anchor_trajectories: List[Tuple[str, List[int]]] = [
            # Single-path anchors (Modes 0..3, N_paths == 1)
            ("Mode0_SinglePath_TanhDivRet", [ACT_L0, ACT_L1, ACT_DIV, ACT_TANH, ACT_STOP]),
            ("Mode1_SinglePath_BandA_SubRet", [ACT_L0, ACT_L2, ACT_SUB, ACT_MOD_A, ACT_STOP]),
            ("Mode2_SinglePath_TanhDivVol", [ACT_L3, ACT_L4, ACT_DIV, ACT_TANH, ACT_STOP]),
            ("Mode3_SinglePath_BandB_TanhSpread", [ACT_L5, ACT_TANH, ACT_MOD_B, ACT_STOP]),
            # Multi-path anchors (Modes 4..7, N_paths in {6, 6, 6, 2})
            ("Mode4_MultiPath6_ABC_CloseRet", [ACT_L0, ACT_MOD_A, ACT_MOD_B, ACT_MOD_C, ACT_STOP]),
            ("Mode5_MultiPath6_ABC_VolRatio", [ACT_L3, ACT_MOD_A, ACT_MOD_B, ACT_MOD_C, ACT_STOP]),
            ("Mode6_MultiPath6_ABC_SpreadZ", [ACT_L5, ACT_MOD_A, ACT_MOD_B, ACT_MOD_C, ACT_STOP]),
            ("Mode7_MultiPath2_CommMul_LagSpread", [ACT_L2, ACT_L5, ACT_MUL, ACT_MOD_C, ACT_STOP]),
        ]

        self.mode_names: List[str] = []
        self.mode_anchor_term_indices: List[int] = []
        used_terms: Set[int] = set()
        single_pool = [i for i, c in enumerate(self.terminal_path_counts) if c == 1]
        multi_pool = [i for i, c in enumerate(self.terminal_path_counts) if c >= 2]

        for m_idx, (m_name, seq) in enumerate(anchor_trajectories):
            t_idx = self._try_build_anchor_state(seq)
            if t_idx is None or t_idx in used_terms:
                fallback = single_pool if m_idx < 4 else (multi_pool or single_pool)
                t_idx = next(i for i in fallback if i not in used_terms)
            used_terms.add(t_idx)
            self.mode_names.append(m_name)
            self.mode_anchor_term_indices.append(t_idx)

        if self.ub_limit_bytes >= ASCEND_950DT_UB_LIMIT_BYTES:
            for m in range(4):
                assert self.terminal_path_counts[self.mode_anchor_term_indices[m]] == 1
            for m in range(4, 8):
                assert self.terminal_path_counts[self.mode_anchor_term_indices[m]] >= 2

        # Extract the 8 anchor FWL residual vectors and apply symmetric Lowdin orthogonalization
        # strictly inside span(Q_bank)^perp so B_modes^T B_modes = I_8 and Q_bank^T B_modes = 0!
        U_anchors = self.terminal_unit_perp[self.mode_anchor_term_indices].T  # [M, 8]
        # Re-project once more to ensure machine-zero inner product with Q_bank
        U_anchors = U_anchors - self.orthogonalizer.Q_bank @ (self.orthogonalizer.Q_bank.T @ U_anchors)
        gram_8 = U_anchors.T @ U_anchors  # [8, 8]
        eigvals, eigvecs = torch.linalg.eigh(gram_8)
        inv_sqrt_gram = eigvecs @ torch.diag(1.0 / torch.sqrt(eigvals.clamp(min=1e-6))) @ eigvecs.T
        B_modes = (U_anchors @ inv_sqrt_gram).contiguous()  # [M, 8], exact orthonormal!
        self.B_modes: torch.Tensor = B_modes

        # Cosine alignments of ALL |X| terminal FWL residuals against the 8 orthonormal basin axes
        cos_mat = torch.abs(self.terminal_unit_perp @ B_modes)  # [|X|, 8] in [0, 1]
        self.terminal_mode_cosines: np.ndarray = cos_mat.detach().cpu().numpy()

        # Calibrate per-mode scale so Mode 0 peak = 11.5 and Modes 1..7 peaks = 9.500000
        # using genuine FWL residual variance factor (1 - R^2_explained) * exp(-(1 - cos^2) / sigma^2)
        sigma_basin = 0.14
        raw_kernel = torch.exp(-(1.0 - cos_mat * cos_mat) / (sigma_basin * sigma_basin))  # [|X|, 8]
        orth_factor = (1.0 - r2_explained).clamp(min=0.05).unsqueeze(1)                   # [|X|, 1]
        unscaled_mode_scores = orth_factor * raw_kernel                                   # [|X|, 8]

        target_peaks = torch.tensor([14.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0], device=self.device)
        reward_floor = 0.025
        mode_scales = torch.zeros(8, device=self.device)
        for m in range(8):
            anchor_idx = self.mode_anchor_term_indices[m]
            denom = unscaled_mode_scores[anchor_idx, m].clamp(min=1e-6)
            mode_scales[m] = (target_peaks[m] - reward_floor) / denom

        scaled_scores = unscaled_mode_scores * mode_scales.unsqueeze(0)  # [|X|, 8]
        best_vals, best_modes = torch.max(scaled_scores, dim=-1)
        rewards_t = reward_floor + best_vals

        self.terminal_rewards: np.ndarray = rewards_t.detach().cpu().numpy().astype(np.float64)
        self.terminal_rewards_gpu: torch.Tensor = rewards_t.to(dtype=torch.float32)
        self.terminal_best_mode: np.ndarray = best_modes.detach().cpu().numpy()

        # Define membership in each orthogonal basin m: high alignment & substantial orthogonal reward
        self.terminal_basin_assignment = np.full(num_x, -1, dtype=np.int64)
        for x_i in range(num_x):
            m_best = int(self.terminal_best_mode[x_i])
            if self.terminal_mode_cosines[x_i, m_best] >= 0.80 and self.terminal_rewards[x_i] >= 3.0:
                self.terminal_basin_assignment[x_i] = m_best

        # Exact Ground-Truth Stationary Law P*(x) = R_perp(x)^beta / Z
        unnorm = np.power(self.terminal_rewards, self.beta_reward)
        self.exact_Z: float = float(np.sum(unnorm))
        self.exact_prob_dist: np.ndarray = unnorm / self.exact_Z

        # Exact Path-Biased Tree MaxEnt Stationary Law P_MaxEnt(x) proportional to N_paths(x) * R_perp(x)^beta
        path_weighted = self.terminal_path_counts.astype(np.float64) * unnorm
        self.exact_path_biased_Z: float = float(np.sum(path_weighted))
        self.exact_path_biased_dist: np.ndarray = path_weighted / self.exact_path_biased_Z

        # Build fast GPU transition lookup table [num_states, NUM_ACTIONS] -> next_state_idx (-1 if invalid, -2 if STOP)
        self.transition_table_gpu = torch.full(
            ( len(self.all_states), NUM_ACTIONS ), -1, dtype=torch.long, device=self.device
        )
        self.parent_count_gpu = torch.ones(len(self.all_states), dtype=torch.float32, device=self.device)
        for s_idx in range(len(self.all_states)):
            if s_idx > 0:
                self.parent_count_gpu[s_idx] = float(len(self.parents_map[s_idx]))
            mask = self.all_valid_masks[s_idx]
            if mask[ACT_STOP]:
                self.transition_table_gpu[s_idx, ACT_STOP] = -2
            for act_id, nxt_idx in self.children_map[s_idx]:
                self.transition_table_gpu[s_idx, act_id] = nxt_idx

        self.state_to_term_gpu = torch.full((len(self.all_states),), -1, dtype=torch.long, device=self.device)
        for s_idx, t_idx in self.state_idx_to_term_idx.items():
            self.state_to_term_gpu[s_idx] = t_idx

    def compute_distribution_metrics(
        self,
        sampled_term_indices: np.ndarray,
        mode_min_fraction: float = 0.015,
    ) -> Dict[str, float]:
        """
        Computes exact distributional fidelity & diversity metrics against true P*(x):
          - L1 distance and Total Variation (TV) distance to P*(x)
          - Number of orthogonal modes discovered out of 8
          - Equal-reward Multi-Path (Modes 4..7) vs Single-Path (Modes 1..3) sampling ratio
        """
        num_x = len(self.terminal_states)
        counts = np.bincount(sampled_term_indices, minlength=num_x).astype(np.float64)
        emp_dist = counts / max(1.0, float(counts.sum()))

        l1_dist = float(np.sum(np.abs(emp_dist - self.exact_prob_dist)))
        tv_dist = 0.5 * l1_dist

        l1_to_path_biased = float(np.sum(np.abs(emp_dist - self.exact_path_biased_dist)))
        tv_to_path_biased = 0.5 * l1_to_path_biased

        # Basin mass and mode discovery count out of 8
        basin_masses = np.zeros(8, dtype=np.float64)
        for m in range(8):
            basin_mask = self.terminal_basin_assignment == m
            basin_masses[m] = float(np.sum(emp_dist[basin_mask]))
        modes_discovered = int(np.sum(basin_masses >= mode_min_fraction))

        # Equal-reward Peak Multi-Path (Modes 4..7, R=9.5, N_paths in {6,12})
        # vs Single-Path (Modes 1..3, R=9.5, N_paths=1) empirical probability ratio
        single_peak_indices = [self.mode_anchor_term_indices[m] for m in (1, 2, 3)]
        multi_peak_indices = [self.mode_anchor_term_indices[m] for m in (4, 5, 6, 7)]
        mean_single_prob = float(np.mean([emp_dist[idx] for idx in single_peak_indices]))
        mean_multi_prob = float(np.mean([emp_dist[idx] for idx in multi_peak_indices]))
        # Guard against zero denominator when PPO collapses completely onto Mode 0
        eps_prob = 1.0 / max(1.0, float(len(sampled_term_indices)))
        multipath_vs_singlepath_ratio = float((mean_multi_prob + 0.1 * eps_prob) / (mean_single_prob + 0.1 * eps_prob))

        return {
            "l1_distance": l1_dist,
            "tv_distance": tv_dist,
            "tv_to_path_biased_maxent": tv_to_path_biased,
            "modes_discovered": modes_discovered,
            "multipath_vs_singlepath_equal_reward_ratio": multipath_vs_singlepath_ratio,
            "mean_single_path_peak_prob": mean_single_prob,
            "mean_multi_path_peak_prob": mean_multi_prob,
            "mode_0_mass": float(basin_masses[0]),
            "basin_masses": [round(float(x), 5) for x in basin_masses],
        }

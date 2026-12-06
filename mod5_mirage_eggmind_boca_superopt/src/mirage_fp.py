"""
mirage_fp.py
============
Python ctypes bindings, symbolic AST/muGraph compilers, pure-Python exact F_p
reference oracle, and PyTorch FP16/BF16 numerical diffing comparator for the
native GCC 16.1 C++17 AVX2 Mirage Dual-Prime Verifier (OSDI 2025, arXiv:2405.05751).
"""

from __future__ import annotations

import ctypes
import math
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

# Locate C++17 toolchain cleanly via PATH, MINGW_BIN_DIR, or Windows MSYS2 fallback
_GXX_IN_PATH = shutil.which("g++")
_DEFAULT_WIN_MINGW = r"C:\msys64\ucrt64\bin"
MINGW_BIN_DIR = (
    os.environ.get("MINGW_BIN_DIR")
    or (str(Path(_GXX_IN_PATH).resolve().parent) if _GXX_IN_PATH else "")
    or (_DEFAULT_WIN_MINGW if os.path.isdir(_DEFAULT_WIN_MINGW) else "")
)
if MINGW_BIN_DIR and os.path.isdir(MINGW_BIN_DIR):
    path_parts = os.environ.get("PATH", "").split(os.pathsep)
    if MINGW_BIN_DIR not in path_parts:
        os.environ["PATH"] = MINGW_BIN_DIR + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        try:
            os.add_dll_directory(MINGW_BIN_DIR)
        except OSError:
            pass

P1: int = 2147483647  # 2^31 - 1 (Mersenne prime, primitive root g1 = 7)
P2: int = 2147483629  # 2^31 - 19 (pseudo-Mersenne prime, primitive root g2 = 2)
G1: int = 7
G2: int = 2

PANEL_T_HIST: int = 8
PANEL_T_ACT: int = 8
PANEL_T_TOT: int = PANEL_T_HIST + PANEL_T_ACT  # 16
PANEL_N: int = 8
PANEL_TOT_SZ: int = PANEL_T_TOT * PANEL_N      # 128
PANEL_ACT_SZ: int = PANEL_T_ACT * PANEL_N      # 64

DEFAULT_SEED1: int = 0x243F6A8885A308D3
DEFAULT_SEED2: int = 0x13198A2E03707344


# AST Opcodes (must match mirage_fp_verifier.cpp)
class AstOp:
    INPUT = 0
    CONST = 1
    ADD = 2
    SUB = 3
    MUL = 4
    DIV = 5
    NEG = 6
    POW_INT = 7
    EXP_HOM = 8
    UNINTERP = 9
    LOG = 10
    TS_DELAY = 11
    TS_DELTA = 12
    TS_SUM = 13
    TS_MEAN = 14
    TS_DECAY = 15
    CS_MEAN = 16
    CS_DEMEAN = 17
    CS_ZSCORE = 18
    CS_RANK = 19


class UninterpFuncId:
    SILU = 1
    GELU = 2
    RSQRT = 3
    TANH = 4
    SIGMOID = 5


class NormMode:
    EXACT = 0
    PROJECTIVE_SCALE_SIGN = 1
    CS_SHIFT_AND_SCALE_SIGN = 2


# Tensor muGraph Opcodes (must match mirage_fp_verifier.cpp)
class TensorOpCode:
    INPUT = 0
    CONST_SCALAR = 1
    ADD = 2
    SUB = 3
    MUL = 4
    DIV = 5
    NEG = 6
    MATMUL = 7
    SLICE = 8
    CONCAT_ROWS = 9
    CONCAT_COLS = 10
    REDUCE_SUM_COLS = 11
    REDUCE_MEAN_COLS = 12
    EXP_HOM = 13
    UNINTERP = 14
    TRANSPOSE = 15


class CMirageAstNode(ctypes.Structure):
    _fields_ = [
        ("op", ctypes.c_int32),
        ("left", ctypes.c_int32),
        ("right", ctypes.c_int32),
        ("param", ctypes.c_int32),
        ("const_num", ctypes.c_int64),
        ("const_den", ctypes.c_int64),
    ]


class CMirageTensorOp(ctypes.Structure):
    _fields_ = [
        ("op", ctypes.c_int32),
        ("in0", ctypes.c_int32),
        ("in1", ctypes.c_int32),
        ("out_rows", ctypes.c_int32),
        ("out_cols", ctypes.c_int32),
        ("p0", ctypes.c_int32),
        ("p1", ctypes.c_int32),
        ("p2", ctypes.c_int32),
        ("p3", ctypes.c_int32),
        ("const_num", ctypes.c_int64),
        ("const_den", ctypes.c_int64),
    ]


_DLL_HANDLE: Optional[ctypes.CDLL] = None


def ensure_mirage_dll_compiled(force_rebuild: bool = False) -> Path:
    """Compile mirage_fp_verifier.cpp -> shared library with C++17 (-O3 -mavx2) if needed."""
    src_dir = Path(__file__).resolve().parent
    cpp_path = src_dir / "mirage_fp_verifier.cpp"
    lib_ext = ".dll" if os.name == "nt" else ".so"
    dll_path = src_dir / f"mirage_fp{lib_ext}"

    need_build = force_rebuild or (not dll_path.exists())
    if not need_build and cpp_path.exists():
        if cpp_path.stat().st_mtime > dll_path.stat().st_mtime:
            need_build = True

    if need_build:
        gpp_in_path = shutil.which("g++")
        if gpp_in_path:
            gpp_exe = Path(gpp_in_path)
        elif MINGW_BIN_DIR:
            gpp_exe = Path(MINGW_BIN_DIR) / ("g++.exe" if os.name == "nt" else "g++")
        else:
            raise FileNotFoundError("g++ compiler not found in PATH or MINGW_BIN_DIR")
        if not gpp_exe.exists():
            raise FileNotFoundError(f"GCC compiler not found at {gpp_exe}")
        env = os.environ.copy()
        if MINGW_BIN_DIR:
            env["PATH"] = MINGW_BIN_DIR + os.pathsep + env.get("PATH", "")
        cmd = [
            str(gpp_exe),
            "-O3",
            "-mavx2",
            "-shared",
            "-std=c++17",
            *(["-fPIC"] if os.name != "nt" else []),
            str(cpp_path),
            "-o",
            str(dll_path),
        ]
        subprocess.run(cmd, check=True, env=env, capture_output=True, text=True)
    return dll_path


def get_mirage_dll() -> ctypes.CDLL:
    global _DLL_HANDLE
    if _DLL_HANDLE is not None:
        return _DLL_HANDLE

    dll_path = ensure_mirage_dll_compiled(force_rebuild=False)
    lib = ctypes.CDLL(str(dll_path))

    lib.mirage_get_prime1.argtypes = []
    lib.mirage_get_prime1.restype = ctypes.c_uint32

    lib.mirage_get_prime2.argtypes = []
    lib.mirage_get_prime2.restype = ctypes.c_uint32

    lib.mirage_mod_inv_test.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
    lib.mirage_mod_inv_test.restype = ctypes.c_uint32

    lib.mirage_mod_mul_test.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
    lib.mirage_mod_mul_test.restype = ctypes.c_uint32

    lib.mirage_batch_ast_fingerprints.argtypes = [
        ctypes.POINTER(CMirageAstNode),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.mirage_batch_ast_fingerprints.restype = ctypes.c_int32

    lib.mirage_eval_single_ast_panel.argtypes = [
        ctypes.POINTER(CMirageAstNode),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.mirage_eval_single_ast_panel.restype = ctypes.c_int32

    lib.mirage_verify_tensor_mugraph_pair.argtypes = [
        ctypes.POINTER(CMirageTensorOp),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(CMirageTensorOp),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.mirage_verify_tensor_mugraph_pair.restype = ctypes.c_int32

    _DLL_HANDLE = lib
    return lib


# ============================================================================
# Symbolic Factor / Scalar / Panel Expression AST
# ============================================================================
def _to_rational(val: Union[int, float, Fraction]) -> Tuple[int, int]:
    if isinstance(val, int):
        return (val, 1)
    if isinstance(val, Fraction):
        return (int(val.numerator), int(val.denominator))
    frac = Fraction(float(val)).limit_denominator(1_000_000)
    return (int(frac.numerator), int(frac.denominator))


@dataclass(frozen=True)
class Expr:
    op: int
    children: Tuple["Expr", ...] = ()
    param: int = 0
    const_num: int = 0
    const_den: int = 1
    name: str = ""

    def _coerce(self, other: Union["Expr", int, float, Fraction]) -> "Expr":
        if isinstance(other, Expr):
            return other
        return Const(other)

    def __add__(self, other: Union["Expr", int, float, Fraction]) -> "Expr":
        return Expr(AstOp.ADD, (self, self._coerce(other)))

    def __radd__(self, other: Union["Expr", int, float, Fraction]) -> "Expr":
        return Expr(AstOp.ADD, (self._coerce(other), self))

    def __sub__(self, other: Union["Expr", int, float, Fraction]) -> "Expr":
        return Expr(AstOp.SUB, (self, self._coerce(other)))

    def __rsub__(self, other: Union["Expr", int, float, Fraction]) -> "Expr":
        return Expr(AstOp.SUB, (self._coerce(other), self))

    def __mul__(self, other: Union["Expr", int, float, Fraction]) -> "Expr":
        return Expr(AstOp.MUL, (self, self._coerce(other)))

    def __rmul__(self, other: Union["Expr", int, float, Fraction]) -> "Expr":
        return Expr(AstOp.MUL, (self._coerce(other), self))

    def __truediv__(self, other: Union["Expr", int, float, Fraction]) -> "Expr":
        return Expr(AstOp.DIV, (self, self._coerce(other)))

    def __rtruediv__(self, other: Union["Expr", int, float, Fraction]) -> "Expr":
        return Expr(AstOp.DIV, (self._coerce(other), self))

    def __neg__(self) -> "Expr":
        return Expr(AstOp.NEG, (self,))

    def __pow__(self, power: int) -> "Expr":
        if not isinstance(power, int):
            raise TypeError("Mirage exact F_p exponentiation requires integer power")
        return Expr(AstOp.POW_INT, (self,), param=int(power))


VAR_NAME_REGISTRY: Dict[str, int] = {
    "close": 0,
    "open": 1,
    "high": 2,
    "low": 3,
    "vwap": 4,
    "volume": 5,
    "amount": 6,
    "turnover": 7,
    "bid_sz1": 8,
    "ask_sz1": 9,
    "ret1": 10,
    "mktcap": 11,
}


def Var(name_or_id: Union[str, int]) -> Expr:
    if isinstance(name_or_id, int):
        return Expr(AstOp.INPUT, (), param=name_or_id, name=f"v{name_or_id}")
    if name_or_id not in VAR_NAME_REGISTRY:
        VAR_NAME_REGISTRY[name_or_id] = len(VAR_NAME_REGISTRY)
    vid = VAR_NAME_REGISTRY[name_or_id]
    return Expr(AstOp.INPUT, (), param=vid, name=name_or_id)


def Const(val: Union[int, float, Fraction]) -> Expr:
    num, den = _to_rational(val)
    return Expr(AstOp.CONST, (), const_num=num, const_den=den)


def ExpHom(x: Expr) -> Expr:
    return Expr(AstOp.EXP_HOM, (x,))


def Log(x: Expr) -> Expr:
    return Expr(AstOp.LOG, (x,))


def SiLU(x: Expr) -> Expr:
    return Expr(AstOp.UNINTERP, (x,), param=UninterpFuncId.SILU)


def Rsqrt(x: Expr) -> Expr:
    return Expr(AstOp.UNINTERP, (x,), param=UninterpFuncId.RSQRT)


def TSDelay(x: Expr, d: int) -> Expr:
    return Expr(AstOp.TS_DELAY, (x,), param=int(d))


def TSDelta(x: Expr, d: int) -> Expr:
    return Expr(AstOp.TS_DELTA, (x,), param=int(d))


def TSSum(x: Expr, w: int) -> Expr:
    return Expr(AstOp.TS_SUM, (x,), param=int(w))


def TSMean(x: Expr, w: int) -> Expr:
    return Expr(AstOp.TS_MEAN, (x,), param=int(w))


def TSDecay(x: Expr, w: int) -> Expr:
    return Expr(AstOp.TS_DECAY, (x,), param=int(w))


def CSMean(x: Expr) -> Expr:
    return Expr(AstOp.CS_MEAN, (x,))


def CSDemean(x: Expr) -> Expr:
    return Expr(AstOp.CS_DEMEAN, (x,))


def CSZScore(x: Expr) -> Expr:
    return Expr(AstOp.CS_ZSCORE, (x,))


def CSRank(x: Expr) -> Expr:
    return Expr(AstOp.CS_RANK, (x,))


def compile_expr_to_tuples(root: Expr) -> Tuple[List[Tuple[int, int, int, int, int, int]], int]:
    """Topological DAG serialization with subexpression memoization."""
    memo: Dict[Expr, int] = {}
    nodes: List[Tuple[int, int, int, int, int, int]] = []

    def visit(e: Expr) -> int:
        existing = memo.get(e)
        if existing is not None:
            return existing
        c_ids = [visit(ch) for ch in e.children]
        left = c_ids[0] if len(c_ids) >= 1 else -1
        right = c_ids[1] if len(c_ids) >= 2 else -1
        idx = len(nodes)
        nodes.append((e.op, left, right, e.param, e.const_num, e.const_den))
        memo[e] = idx
        return idx

    r_idx = visit(root)
    return nodes, r_idx


# Structured NumPy dtype matching CMirageAstNode (32 bytes: 4 x int32 + 2 x int64)
NP_AST_NODE_DTYPE = np.dtype(
    [
        ("op", np.int32),
        ("left", np.int32),
        ("right", np.int32),
        ("param", np.int32),
        ("const_num", np.int64),
        ("const_den", np.int64),
    ],
    align=True,
)


@dataclass(frozen=True)
class AlgebraicFingerprint:
    hi: int
    lo: int
    sample_p1: int = 0
    sample_p2: int = 0
    div_zero: bool = False

    def as_128bit_int(self) -> int:
        return (int(self.hi) << 64) | int(self.lo)

    def hex128(self) -> str:
        return f"{self.hi:016x}{self.lo:016x}"


class MirageDualPrimeVerifier:
    """
    High-throughput native C++17 Dual-Prime F_{p_1} x F_{p_2} Verifier.
    Collision bound by Schwartz-Zippel over independent draws in F_{p_1} x F_{p_2}:
        Pr[false_positive] <= (d / p_1) * (d / p_2) < 10^{-16} for degree d <= 20.
    """

    def __init__(self, seed1: int = DEFAULT_SEED1, seed2: int = DEFAULT_SEED2) -> None:
        self.lib = get_mirage_dll()
        self.seed1 = seed1
        self.seed2 = seed2
        assert int(self.lib.mirage_get_prime1()) == P1
        assert int(self.lib.mirage_get_prime2()) == P2

    @staticmethod
    def schwartz_zippel_bound(degree: int) -> float:
        return (float(degree) / float(P1)) * (float(degree) / float(P2))

    def pack_expr_batch(self, exprs: Sequence[Expr]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = len(exprs)
        offsets = np.zeros(n, dtype=np.int32)
        lengths = np.zeros(n, dtype=np.int32)
        roots = np.zeros(n, dtype=np.int32)
        flat_tuples: List[Tuple[int, int, int, int, int, int]] = []
        cursor = 0
        for i, ex in enumerate(exprs):
            nd_list, r_idx = compile_expr_to_tuples(ex)
            offsets[i] = cursor
            lengths[i] = len(nd_list)
            roots[i] = r_idx
            flat_tuples.extend(nd_list)
            cursor += len(nd_list)
        if not flat_tuples:
            all_nodes = np.zeros(1, dtype=NP_AST_NODE_DTYPE)
        else:
            all_nodes = np.array(flat_tuples, dtype=NP_AST_NODE_DTYPE)
        return all_nodes, offsets, lengths, roots

    def batch_fingerprint_packed(
        self,
        all_nodes: np.ndarray,
        offsets: np.ndarray,
        lengths: np.ndarray,
        roots: np.ndarray,
        scale_invariant: bool = True,
        cs_shift_invariant: bool = False,
    ) -> Tuple[List[AlgebraicFingerprint], float]:
        """Run pure C++17 AVX2 batch evaluation & projective normalization; returns (fingerprints, c_elapsed_ms)."""
        n = len(offsets)
        norm_mode = (
            NormMode.CS_SHIFT_AND_SCALE_SIGN
            if cs_shift_invariant
            else (NormMode.PROJECTIVE_SCALE_SIGN if scale_invariant else NormMode.EXACT)
        )
        out_hi = np.zeros(max(1, n), dtype=np.uint64)
        out_lo = np.zeros(max(1, n), dtype=np.uint64)
        out_s1 = np.zeros(max(1, n), dtype=np.uint32)
        out_s2 = np.zeros(max(1, n), dtype=np.uint32)
        out_st = np.zeros(max(1, n), dtype=np.int32)

        nodes_ptr = all_nodes.ctypes.data_as(ctypes.POINTER(CMirageAstNode))
        off_ptr = offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        len_ptr = lengths.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        root_ptr = roots.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        hi_ptr = out_hi.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
        lo_ptr = out_lo.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
        s1_ptr = out_s1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
        s2_ptr = out_s2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
        st_ptr = out_st.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))

        t0 = time.perf_counter()
        rc = self.lib.mirage_batch_ast_fingerprints(
            nodes_ptr,
            off_ptr,
            len_ptr,
            root_ptr,
            ctypes.c_int32(n),
            ctypes.c_int32(norm_mode),
            ctypes.c_uint64(self.seed1),
            ctypes.c_uint64(self.seed2),
            hi_ptr,
            lo_ptr,
            s1_ptr,
            s2_ptr,
            st_ptr,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if rc != 0:
            raise RuntimeError(f"mirage_batch_ast_fingerprints failed with rc={rc}")

        fps = [
            AlgebraicFingerprint(
                hi=int(out_hi[i]),
                lo=int(out_lo[i]),
                sample_p1=int(out_s1[i]),
                sample_p2=int(out_s2[i]),
                div_zero=bool(out_st[i] != 0),
            )
            for i in range(n)
        ]
        return fps, elapsed_ms

    def fingerprint_exprs(
        self,
        exprs: Sequence[Expr],
        scale_invariant: bool = True,
        cs_shift_invariant: bool = False,
    ) -> Tuple[List[AlgebraicFingerprint], float]:
        all_nodes, offsets, lengths, roots = self.pack_expr_batch(exprs)
        return self.batch_fingerprint_packed(
            all_nodes,
            offsets,
            lengths,
            roots,
            scale_invariant=scale_invariant,
            cs_shift_invariant=cs_shift_invariant,
        )

    def eval_single_panel(
        self,
        expr: Expr,
        scale_invariant: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, AlgebraicFingerprint]:
        nd_list, r_idx = compile_expr_to_tuples(expr)
        arr = np.array(nd_list, dtype=NP_AST_NODE_DTYPE)
        out_p1 = np.zeros(PANEL_ACT_SZ, dtype=np.uint32)
        out_p2 = np.zeros(PANEL_ACT_SZ, dtype=np.uint32)
        hi = ctypes.c_uint64(0)
        lo = ctypes.c_uint64(0)
        norm_mode = NormMode.PROJECTIVE_SCALE_SIGN if scale_invariant else NormMode.EXACT

        rc = self.lib.mirage_eval_single_ast_panel(
            arr.ctypes.data_as(ctypes.POINTER(CMirageAstNode)),
            ctypes.c_int32(len(nd_list)),
            ctypes.c_int32(r_idx),
            ctypes.c_int32(norm_mode),
            ctypes.c_uint64(self.seed1),
            ctypes.c_uint64(self.seed2),
            out_p1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            out_p2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            ctypes.byref(hi),
            ctypes.byref(lo),
        )
        if rc < 0:
            raise RuntimeError(f"mirage_eval_single_ast_panel failed with rc={rc}")
        fp = AlgebraicFingerprint(
            hi=int(hi.value),
            lo=int(lo.value),
            sample_p1=int(out_p1[0]),
            sample_p2=int(out_p2[0]),
            div_zero=(rc == 1),
        )
        return out_p1.reshape(PANEL_T_ACT, PANEL_N), out_p2.reshape(PANEL_T_ACT, PANEL_N), fp

    def verify_expr_equivalence(self, e1: Expr, e2: Expr, scale_invariant: bool = False) -> bool:
        p1_a, p2_a, fp_a = self.eval_single_panel(e1, scale_invariant=scale_invariant)
        p1_b, p2_b, fp_b = self.eval_single_panel(e2, scale_invariant=scale_invariant)
        if fp_a.div_zero or fp_b.div_zero:
            return False
        return bool(np.array_equal(p1_a, p1_b) and np.array_equal(p2_a, p2_b) and fp_a.hi == fp_b.hi and fp_a.lo == fp_b.lo)

    def verify_tensor_mugraphs(
        self,
        graph_a: "TensorMuGraph",
        out_a: "TensorRef",
        graph_b: "TensorMuGraph",
        out_b: "TensorRef",
    ) -> Dict[str, Union[bool, int, float]]:
        arr_a = graph_a.to_ctypes_array()
        arr_b = graph_b.to_ctypes_array()
        is_eq = ctypes.c_int32(0)
        mm1 = ctypes.c_int32(0)
        mm2 = ctypes.c_int32(0)
        tot = ctypes.c_int32(0)

        t0 = time.perf_counter()
        rc = self.lib.mirage_verify_tensor_mugraph_pair(
            arr_a.ctypes.data_as(ctypes.POINTER(CMirageTensorOp)),
            ctypes.c_int32(len(arr_a)),
            ctypes.c_int32(out_a.idx),
            arr_b.ctypes.data_as(ctypes.POINTER(CMirageTensorOp)),
            ctypes.c_int32(len(arr_b)),
            ctypes.c_int32(out_b.idx),
            ctypes.c_uint64(self.seed1),
            ctypes.c_uint64(self.seed2),
            ctypes.byref(is_eq),
            ctypes.byref(mm1),
            ctypes.byref(mm2),
            ctypes.byref(tot),
        )
        elapsed_us = (time.perf_counter() - t0) * 1e6
        if rc < 0:
            raise RuntimeError(f"mirage_verify_tensor_mugraph_pair failed with rc={rc}")
        return {
            "equivalent": bool(is_eq.value == 1),
            "mismatches_p1": int(mm1.value),
            "mismatches_p2": int(mm2.value),
            "total_elements": int(tot.value),
            "div_zero": bool(rc == 1),
            "verify_time_us": elapsed_us,
        }


# ============================================================================
# Pure-Python Exact F_p Reference Oracle (for Differential Testing & Speedup)
# ============================================================================
def _splitmix64_py(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


def _uninterp_hp_py(func_id: int, x: int, p: int) -> int:
    key = ((func_id & 0xFFFFFFFF) << 32) | (x & 0xFFFFFFFF)
    mix = (key ^ ((p * 0xD6E8FEB86659FD93) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
    h = _splitmix64_py(mix)
    return (h % (p - 1)) + 1


def eval_ast_python_reference(
    expr: Expr,
    p: int = P1,
    seed: int = DEFAULT_SEED1,
    scale_invariant: bool = False,
) -> np.ndarray:
    """Bit-exact pure-Python F_p panel evaluator matching C++17 mirage_fp_verifier.cpp."""
    nd_list, r_idx = compile_expr_to_tuples(expr)
    vals: List[List[int]] = []
    inv_n = pow(PANEL_N, p - 2, p)

    for op, left, right, param, c_num, c_den in nd_list:
        cur = [0] * PANEL_TOT_SZ
        if op == AstOp.INPUT:
            base_key = (
                seed
                ^ (((param + 1) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)
                ^ ((p * 0x517CC1B727220A95) & 0xFFFFFFFFFFFFFFFF)
            ) & 0xFFFFFFFFFFFFFFFF
            for idx in range(PANEL_TOT_SZ):
                h = _splitmix64_py((base_key + idx * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF)
                h2 = _splitmix64_py(h ^ 0xA5A5A5A55A5A5A5A)
                cur[idx] = (h2 % (p - 2)) + 2
        elif op == AstOp.CONST:
            num, den = c_num, c_den
            if den < 0:
                num, den = -num, -den
            cval = ((num % p) * pow(den % p, p - 2, p)) % p
            cur = [cval] * PANEL_TOT_SZ
        elif op == AstOp.ADD:
            L, R = vals[left], vals[right]
            cur = [(L[i] + R[i]) % p for i in range(PANEL_TOT_SZ)]
        elif op == AstOp.SUB:
            L, R = vals[left], vals[right]
            cur = [(L[i] - R[i]) % p for i in range(PANEL_TOT_SZ)]
        elif op == AstOp.MUL:
            L, R = vals[left], vals[right]
            cur = [(L[i] * R[i]) % p for i in range(PANEL_TOT_SZ)]
        elif op == AstOp.DIV:
            L, R = vals[left], vals[right]
            cur = [(L[i] * pow(R[i], p - 2, p)) % p for i in range(PANEL_TOT_SZ)]
        elif op == AstOp.NEG:
            L = vals[left]
            cur = [(-L[i]) % p for i in range(PANEL_TOT_SZ)]
        elif op == AstOp.POW_INT:
            L = vals[left]
            if param >= 0:
                cur = [pow(L[i], param, p) for i in range(PANEL_TOT_SZ)]
            else:
                cur = [pow(pow(L[i], -param, p), p - 2, p) for i in range(PANEL_TOT_SZ)]
        elif op == AstOp.TS_DELAY:
            L = vals[left]
            d = max(0, min(param, PANEL_T_HIST))
            for t in range(PANEL_T_TOT):
                st = max(0, t - d)
                for j in range(PANEL_N):
                    cur[t * PANEL_N + j] = L[st * PANEL_N + j]
        elif op == AstOp.TS_DELTA:
            L = vals[left]
            d = max(0, min(param, PANEL_T_HIST))
            for t in range(PANEL_T_TOT):
                st = max(0, t - d)
                for j in range(PANEL_N):
                    cur[t * PANEL_N + j] = (L[t * PANEL_N + j] - L[st * PANEL_N + j]) % p
        elif op in (AstOp.TS_SUM, AstOp.TS_MEAN):
            L = vals[left]
            w = max(1, min(param, PANEL_T_HIST + 1))
            inv_w = pow(w, p - 2, p) if op == AstOp.TS_MEAN else 1
            for t in range(PANEL_T_TOT):
                for j in range(PANEL_N):
                    s = sum(L[max(0, t - k) * PANEL_N + j] for k in range(w))
                    cur[t * PANEL_N + j] = (s * inv_w) % p
        elif op == AstOp.CS_DEMEAN:
            L = vals[left]
            for t in range(PANEL_T_TOT):
                m = (sum(L[t * PANEL_N : (t + 1) * PANEL_N]) * inv_n) % p
                for j in range(PANEL_N):
                    cur[t * PANEL_N + j] = (L[t * PANEL_N + j] - m) % p
        else:
            raise NotImplementedError(f"Opcode {op} not needed in minimal pure-Python subset")
        vals.append(cur)

    act = list(vals[r_idx][PANEL_T_HIST * PANEL_N :])
    if scale_invariant:
        anchor = next((i for i, v in enumerate(act) if v != 0), -1)
        if anchor >= 0:
            inv_a = pow(act[anchor], p - 2, p)
            act = [(v * inv_a) % p for v in act]
    return np.array(act, dtype=np.uint32).reshape(PANEL_T_ACT, PANEL_N)


# ============================================================================
# Multi-Level Tensor muGraph Builder & PyTorch FP16/BF16 Diffing Comparator
# ============================================================================
NP_TENSOR_OP_DTYPE = np.dtype(
    [
        ("op", np.int32),
        ("in0", np.int32),
        ("in1", np.int32),
        ("out_rows", np.int32),
        ("out_cols", np.int32),
        ("p0", np.int32),
        ("p1", np.int32),
        ("p2", np.int32),
        ("p3", np.int32),
        ("const_num", np.int64),
        ("const_den", np.int64),
    ],
    align=True,
)


@dataclass(frozen=True)
class TensorRef:
    idx: int
    rows: int
    cols: int


class TensorMuGraph:
    """
    Mirage-style Multi-Level Tensor muGraph supporting both:
    (1) Exact C++17 Dual-Prime F_{p_1} x F_{p_2} verification
    (2) PyTorch FP16 / BF16 / FP32 / FP64 random tensor numerical execution
    """

    def __init__(self, name: str = "mugraph") -> None:
        self.name = name
        self.ops: List[Tuple[int, int, int, int, int, int, int, int, int, int, int]] = []

    def _add_op(
        self,
        op: int,
        rows: int,
        cols: int,
        in0: int = -1,
        in1: int = -1,
        p0: int = 0,
        p1: int = 0,
        p2: int = 0,
        p3: int = 0,
        const_num: int = 0,
        const_den: int = 1,
    ) -> TensorRef:
        idx = len(self.ops)
        self.ops.append((op, in0, in1, rows, cols, p0, p1, p2, p3, const_num, const_den))
        return TensorRef(idx=idx, rows=rows, cols=cols)

    def input(self, var_id: int, rows: int, cols: int) -> TensorRef:
        return self._add_op(TensorOpCode.INPUT, rows, cols, p0=var_id)

    def const_scalar(self, val: Union[int, float, Fraction], rows: int = 1, cols: int = 1) -> TensorRef:
        num, den = _to_rational(val)
        return self._add_op(TensorOpCode.CONST_SCALAR, rows, cols, const_num=num, const_den=den)

    @staticmethod
    def _broadcast_shape(a: TensorRef, b: TensorRef) -> Tuple[int, int]:
        assert a.rows == b.rows or a.rows == 1 or b.rows == 1
        assert a.cols == b.cols or a.cols == 1 or b.cols == 1
        return max(a.rows, b.rows), max(a.cols, b.cols)

    def add(self, a: TensorRef, b: TensorRef) -> TensorRef:
        r, c = self._broadcast_shape(a, b)
        return self._add_op(TensorOpCode.ADD, r, c, in0=a.idx, in1=b.idx)

    def sub(self, a: TensorRef, b: TensorRef) -> TensorRef:
        r, c = self._broadcast_shape(a, b)
        return self._add_op(TensorOpCode.SUB, r, c, in0=a.idx, in1=b.idx)

    def mul(self, a: TensorRef, b: TensorRef) -> TensorRef:
        r, c = self._broadcast_shape(a, b)
        return self._add_op(TensorOpCode.MUL, r, c, in0=a.idx, in1=b.idx)

    def div(self, a: TensorRef, b: TensorRef) -> TensorRef:
        r, c = self._broadcast_shape(a, b)
        return self._add_op(TensorOpCode.DIV, r, c, in0=a.idx, in1=b.idx)

    def neg(self, a: TensorRef) -> TensorRef:
        return self._add_op(TensorOpCode.NEG, a.rows, a.cols, in0=a.idx)

    def matmul(self, a: TensorRef, b: TensorRef) -> TensorRef:
        assert a.cols == b.rows, f"MatMul shape mismatch: [{a.rows},{a.cols}] @ [{b.rows},{b.cols}]"
        return self._add_op(TensorOpCode.MATMUL, a.rows, b.cols, in0=a.idx, in1=b.idx)

    def slice(self, x: TensorRef, r0: int, r1: int, c0: int, c1: int, out_rows: Optional[int] = None, out_cols: Optional[int] = None) -> TensorRef:
        rr = (r1 - r0) if out_rows is None else out_rows
        cc = (c1 - c0) if out_cols is None else out_cols
        return self._add_op(TensorOpCode.SLICE, rr, cc, in0=x.idx, p0=r0, p1=r1, p2=c0, p3=c1)

    def concat_rows(self, a: TensorRef, b: TensorRef) -> TensorRef:
        assert a.cols == b.cols
        return self._add_op(TensorOpCode.CONCAT_ROWS, a.rows + b.rows, a.cols, in0=a.idx, in1=b.idx)

    def concat_cols(self, a: TensorRef, b: TensorRef) -> TensorRef:
        assert a.rows == b.rows
        return self._add_op(TensorOpCode.CONCAT_COLS, a.rows, a.cols + b.cols, in0=a.idx, in1=b.idx)

    def reduce_sum_cols(self, x: TensorRef) -> TensorRef:
        return self._add_op(TensorOpCode.REDUCE_SUM_COLS, x.rows, 1, in0=x.idx)

    def reduce_mean_cols(self, x: TensorRef) -> TensorRef:
        return self._add_op(TensorOpCode.REDUCE_MEAN_COLS, x.rows, 1, in0=x.idx)

    def exp_hom(self, x: TensorRef) -> TensorRef:
        return self._add_op(TensorOpCode.EXP_HOM, x.rows, x.cols, in0=x.idx)

    def rmsnorm_rsqrt(self, x: TensorRef) -> TensorRef:
        return self._add_op(TensorOpCode.UNINTERP, x.rows, x.cols, in0=x.idx, p0=UninterpFuncId.RSQRT)

    def silu(self, x: TensorRef) -> TensorRef:
        return self._add_op(TensorOpCode.UNINTERP, x.rows, x.cols, in0=x.idx, p0=UninterpFuncId.SILU)

    def transpose(self, x: TensorRef) -> TensorRef:
        return self._add_op(TensorOpCode.TRANSPOSE, x.cols, x.rows, in0=x.idx)

    def to_ctypes_array(self) -> np.ndarray:
        return np.array(self.ops, dtype=NP_TENSOR_OP_DTYPE)

    def eval_torch(
        self,
        out_ref: TensorRef,
        dtype: torch.dtype = torch.float16,
        seed: int = 42,
        heavy_tail_outliers: bool = True,
    ) -> torch.Tensor:
        """
        Execute the muGraph in PyTorch floating-point arithmetic (FP16 / BF16 / FP32 / FP64)
        to empirically observe floating-point non-associativity drift vs boundary bug masking.
        """
        bufs: List[torch.Tensor] = []
        for op, in0, in1, rows, cols, p0, p1, p2, p3, c_num, c_den in self.ops:
            if op == TensorOpCode.INPUT:
                gen = torch.Generator(device="cpu")
                gen.manual_seed(seed + int(p0) * 1009)
                t = torch.randn((rows, cols), generator=gen, dtype=torch.float32) * 0.35
                if heavy_tail_outliers and cols >= 4:
                    # Realistic LLM outlier channels (as in Ascend / Mirage transformer activations:
                    # col 0 has large outlier spikes canceling across K, while tail col -1 has subtle magnitude)
                    t[:, 0] *= 14.0
                    t[:, -1] *= 0.015
                bufs.append(t.to(dtype))
            elif op == TensorOpCode.CONST_SCALAR:
                val = float(c_num) / float(c_den)
                bufs.append(torch.full((rows, cols), val, dtype=dtype))
            elif op == TensorOpCode.ADD:
                bufs.append((bufs[in0] + bufs[in1]).to(dtype))
            elif op == TensorOpCode.SUB:
                bufs.append((bufs[in0] - bufs[in1]).to(dtype))
            elif op == TensorOpCode.MUL:
                bufs.append((bufs[in0] * bufs[in1]).to(dtype))
            elif op == TensorOpCode.DIV:
                bufs.append((bufs[in0] / bufs[in1]).to(dtype))
            elif op == TensorOpCode.NEG:
                bufs.append((-bufs[in0]).to(dtype))
            elif op == TensorOpCode.MATMUL:
                # Strict dtype accumulation without hidden FP64 upcast to reflect FP16/BF16 tiled partial sums
                a_t = bufs[in0].to(dtype)
                b_t = bufs[in1].to(dtype)
                acc = torch.zeros((rows, cols), dtype=dtype)
                for k in range(a_t.shape[1]):
                    acc = (acc + (a_t[:, k : k + 1] * b_t[k : k + 1, :]).to(dtype)).to(dtype)
                bufs.append(acc)
            elif op == TensorOpCode.SLICE:
                x = bufs[in0]
                out = torch.zeros((rows, cols), dtype=dtype)
                r_end = min(p1, x.shape[0], p0 + rows)
                c_end = min(p3, x.shape[1], p2 + cols)
                if r_end > p0 and c_end > p2:
                    out[: r_end - p0, : c_end - p2] = x[p0:r_end, p2:c_end]
                bufs.append(out)
            elif op == TensorOpCode.CONCAT_ROWS:
                bufs.append(torch.cat([bufs[in0], bufs[in1]], dim=0).to(dtype))
            elif op == TensorOpCode.CONCAT_COLS:
                bufs.append(torch.cat([bufs[in0], bufs[in1]], dim=1).to(dtype))
            elif op == TensorOpCode.REDUCE_SUM_COLS:
                x = bufs[in0]
                acc = torch.zeros((x.shape[0], 1), dtype=dtype)
                for c in range(x.shape[1]):
                    acc = (acc + x[:, c : c + 1]).to(dtype)
                bufs.append(acc)
            elif op == TensorOpCode.REDUCE_MEAN_COLS:
                x = bufs[in0]
                acc = torch.zeros((x.shape[0], 1), dtype=dtype)
                for c in range(x.shape[1]):
                    acc = (acc + x[:, c : c + 1]).to(dtype)
                bufs.append((acc / float(x.shape[1])).to(dtype))
            elif op == TensorOpCode.EXP_HOM:
                bufs.append(torch.exp(bufs[in0].float()).to(dtype))
            elif op == TensorOpCode.UNINTERP:
                x = bufs[in0].float()
                if p0 == UninterpFuncId.RSQRT:
                    res = torch.rsqrt(torch.clamp(torch.abs(x), min=1e-5) + 1e-5)
                elif p0 == UninterpFuncId.SILU:
                    res = x * torch.sigmoid(x)
                else:
                    res = torch.tanh(x)
                bufs.append(res.to(dtype))
            elif op == TensorOpCode.TRANSPOSE:
                bufs.append(bufs[in0].transpose(0, 1).contiguous().to(dtype))
            else:
                raise ValueError(f"Unsupported TensorOpCode: {op}")
        return bufs[out_ref.idx]

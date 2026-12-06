r"""ROLLER (OSDI'22) rTile Hardware-Quantum Enumerator + Welder (OSDI'23) Tile-Graph Propagator.

Implements:
1. `RTile`: Bottom-up hardware-aligned tile representation enforcing execution quanta
   `(16, K0, 16)` / `128B SIMD`, memory transaction quanta (`32B UB`, `512B HBM`), and
   exact bank-conflict-free stride padding (`gcd(padded_words, 32) == 1`).
2. `WelderTileGraphPropagator`: Backward subspace propagation `s_u = Phi_{u->v}(s_v)` across
   fused `MatMul -> Scale/RMSNorm -> Cast/HiF8Quant` (`1:2` AIC:AIV ratio, `L0C -> UB` direct
   path on `Ascend 950PR/DT` vs `L2_Rotating_Workspace` / `GM_Roundtrip`), verifying topological
   liveness peak SRAM capacities and ranking top-K warm-start seeds in `< 5 ms` (`< 15 ms` SLA).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .ascend_panko_physics_env import (
    CUBE_CHOICES,
    VEC_TRAILING_CHOICES,
    AscendChipSpec,
    FusedMatMulRMSNormQuantWorkload,
    PankoTileConfig,
    get_chip_spec,
    static_feasible,
)


@dataclass(frozen=True)
class RTile:
    """ROLLER (`OSDI'22`) hardware-aligned tensor tile."""

    logical_shape: Tuple[int, ...]
    padded_shape: Tuple[int, ...]
    level: str                      # "UB", "L0", "L1"
    dtype_bytes: int
    pad_32b_flag: int               # 1 if 32B bank-conflict-free pad applied, else 0

    @property
    def footprint_bytes(self) -> int:
        prod = 1
        for d in self.padded_shape:
            prod *= d
        return prod * self.dtype_bytes

    @property
    def contiguous_stride_bytes(self) -> int:
        return self.padded_shape[-1] * self.dtype_bytes


def compute_bank_conflict_free_pad_elems(
    contiguous_elems: int,
    dtype_bytes: int,
    bank_width_bytes: int = 32,
    num_banks: int = 32,
) -> Tuple[int, int]:
    """Compute minimal element padding so `gcd(padded_bytes // 32, 32) == 1`."""
    raw_bytes = contiguous_elems * dtype_bytes
    aligned_bytes = ((raw_bytes + bank_width_bytes - 1) // bank_width_bytes) * bank_width_bytes
    words = max(1, aligned_bytes // bank_width_bytes)
    if math.gcd(words, num_banks) == 1:
        pad_elems = (aligned_bytes - raw_bytes) // max(1, dtype_bytes)
        return pad_elems, 0
    padded_bytes = aligned_bytes + bank_width_bytes
    pad_elems = (padded_bytes - raw_bytes) // max(1, dtype_bytes)
    return pad_elems, 1


def construct_roller_cube_rtiles(
    workload: FusedMatMulRMSNormQuantWorkload,
    chip: AscendChipSpec,
    buffer_num: int = 2,
    require_double_l0c: bool = False,
    beam_width: int = 8,
) -> List[Tuple[int, int, int, float]]:
    """ROLLER $O(d \\log C_\\ell)$ beam constructive expansion for AIC L0 `(mL0, kL0, nL0)` rTiles."""
    k0 = workload.cube_k0
    b_in = workload.in_bytes
    b_acc = workload.acc_bytes
    l0c_depth = 2 if (require_double_l0c and buffer_num == 2) else 1

    m_ladder = [c for c in CUBE_CHOICES if c % 16 == 0 and c <= min(256, workload.M)]
    k_ladder = [c for c in CUBE_CHOICES if c % k0 == 0 and c <= min(256, workload.K)]
    n_ladder = [c for c in CUBE_CHOICES if c % 16 == 0 and c <= min(256, workload.N)]

    l0a_cap = chip.l0a_bytes
    l0b_cap = chip.l0b_bytes
    l0c_cap = chip.l0c_bytes

    def _l0_fits(m: int, k: int, n: int) -> bool:
        return (
            buffer_num * m * k * b_in <= l0a_cap
            and buffer_num * k * n * b_in <= l0b_cap
            and l0c_depth * m * n * b_acc <= l0c_cap
        )

    def _reuse_metric(m: int, k: int, n: int) -> float:
        vol = float(m * n * k)
        mem = float(m * k * b_in + k * n * b_in + 0.5 * m * n * b_acc)
        issue_eff = vol / (vol + 36044.8)
        return (2.0 * vol / max(1.0, mem)) * issue_eff

    idx_m = {v: i for i, v in enumerate(m_ladder)}
    idx_k = {v: i for i, v in enumerate(k_ladder)}
    idx_n = {v: i for i, v in enumerate(n_ladder)}

    seed = (m_ladder[0], k_ladder[0], n_ladder[0])
    if not _l0_fits(*seed):
        return []

    visited = {seed}
    beam = [seed]
    valid_rtiles: List[Tuple[int, int, int, float]] = [(*seed, _reuse_metric(*seed))]

    # Constructive level-by-level axis expansion (at most len(m)+len(k)+len(n) <= 24 levels)
    while beam:
        next_candidates: List[Tuple[float, Tuple[int, int, int]]] = []
        for m, k, n in beam:
            im, ik, in_ = idx_m[m], idx_k[k], idx_n[n]
            if im + 1 < len(m_ladder):
                nxt = (m_ladder[im + 1], k, n)
                if nxt not in visited and _l0_fits(*nxt):
                    visited.add(nxt)
                    sc = _reuse_metric(*nxt)
                    valid_rtiles.append((*nxt, sc))
                    next_candidates.append((sc, nxt))
            if ik + 1 < len(k_ladder):
                nxt = (m, k_ladder[ik + 1], n)
                if nxt not in visited and _l0_fits(*nxt):
                    visited.add(nxt)
                    sc = _reuse_metric(*nxt)
                    valid_rtiles.append((*nxt, sc))
                    next_candidates.append((sc, nxt))
            if in_ + 1 < len(n_ladder):
                nxt = (m, k, n_ladder[in_ + 1])
                if nxt not in visited and _l0_fits(*nxt):
                    visited.add(nxt)
                    sc = _reuse_metric(*nxt)
                    valid_rtiles.append((*nxt, sc))
                    next_candidates.append((sc, nxt))

        if not next_candidates:
            break
        next_candidates.sort(key=lambda item: item[0], reverse=True)
        beam = [item[1] for item in next_candidates[:beam_width]]

    valid_rtiles.sort(key=lambda t: t[3], reverse=True)
    return valid_rtiles


@dataclass(frozen=True)
class TileGraphEdge:
    """Directed edge `(src_op -> dst_op)` in a Welder Tile-Graph."""

    src_op: str
    dst_op: str
    memory_level: str   # "GM", "L2", "UB", "Reg"
    dtype_bytes: int


@dataclass
class WelderScheduleCandidate:
    """Propagated multi-op Tile-Graph schedule with analytical cost & SRAM footprints."""

    config: PankoTileConfig
    analytical_latency_us: float
    sram_peak_utilization: float
    edge_placements: Dict[str, str] = field(default_factory=dict)


class WelderTileGraphPropagator:
    """Welder (`OSDI'23`) Tile-Graph backward subspace propagation + ROLLER `rTile` enumerator."""

    def __init__(
        self,
        workload: Optional[FusedMatMulRMSNormQuantWorkload] = None,
        chip: Optional[AscendChipSpec] = None,
    ) -> None:
        self.workload = workload or FusedMatMulRMSNormQuantWorkload()
        self.chip = chip or get_chip_spec("Ascend950PR")
        self._cube_set = set(CUBE_CHOICES)

    def build_tile_graph_edges(self, route: str) -> List[TileGraphEdge]:
        """Instantiate Welder memory-placement edges for a given `O_ROUTE`."""
        if route in ("950_L0C_to_UB_Direct", "950_PingPong_Preload_Direct"):
            e01_level = "UB"
        elif route == "L2_Rotating_Workspace":
            e01_level = "L2"
        else:
            e01_level = "GM"
        return [
            TileGraphEdge("MatMul", "RMSNorm", e01_level, self.workload.acc_bytes),
            TileGraphEdge("RMSNorm", "HiF8Quant", "Reg", self.workload.acc_bytes),
        ]

    def propagate_sink_to_producer(
        self,
        sink_vec_m: int,
        sink_vec_n: int,
        kL0: int,
        mult_m: int,
        mult_k: int,
        mult_n: int,
        route: str,
        buffer_num: int = 2,
        cube_nbuffer: int = 2,
        l1_reuse: int = 4,
        unroll_factor: int = 8,
        precomputed_pad_flag: Optional[int] = None,
        precomputed_edge_map: Optional[Dict[str, str]] = None,
    ) -> Optional[WelderScheduleCandidate]:
        """Propagate sink `[sink_vec_m, sink_vec_n]` backward through `HiF8Quant -> RMSNorm -> MatMul`."""
        is_direct = route in ("950_L0C_to_UB_Direct", "950_PingPong_Preload_Direct")
        is_preload = route == "950_PingPong_Preload_Direct"
        if is_direct and not self.chip.supports_l0c_to_ub:
            return None

        mL0 = 2 * sink_vec_m
        nL0 = sink_vec_n
        if mL0 not in self._cube_set or nL0 not in self._cube_set or kL0 not in self._cube_set:
            return None

        if precomputed_pad_flag is None:
            _, pad_flag = compute_bank_conflict_free_pad_elems(
                sink_vec_n, self.workload.acc_bytes, self.chip.bank_width_bytes, self.chip.ub_banks
            )
        else:
            pad_flag = precomputed_pad_flag

        b_in = self.workload.in_bytes
        b_acc = self.workload.acc_bytes
        b_out = self.workload.out_bytes

        mL1 = mL0 * mult_m
        kL1 = kL0 * mult_k
        nL1 = nL0 * mult_n

        # Fast inline topological SRAM & event-ID capacity check BEFORE object allocation!
        l0a_b = buffer_num * mL0 * kL0 * b_in
        l0b_b = buffer_num * kL0 * nL0 * b_in
        if l0a_b > self.chip.l0a_bytes or l0b_b > self.chip.l0b_bytes:
            return None

        l0c_depth = 2 if (is_preload and buffer_num == 2) else 1
        l0c_b = l0c_depth * mL0 * nL0 * b_acc
        if l0c_b > self.chip.l0c_bytes:
            return None

        eff_l1_stages = 1 + (1 if buffer_num == 2 else 0) + (1 if cube_nbuffer >= 4 else 0)
        pad_l1 = (32 // b_in) if pad_flag > 0 else 0
        l1_b = eff_l1_stages * (mL1 * (kL1 + pad_l1) + kL1 * (nL1 + pad_l1)) * b_in + 32 * 64
        if l1_b > self.chip.l1_bytes:
            return None

        pad_ub = (self.chip.bank_width_bytes // b_acc) if pad_flag > 0 else 0
        stride_n = sink_vec_n + pad_ub
        reg_spill = max(0, unroll_factor * sink_vec_n * 4 - self.chip.vec_reg_budget_bytes) * 2
        ub_b = (
            buffer_num * sink_vec_m * stride_n * (b_acc + b_out)
            + sink_vec_m * 128
            + stride_n * 4
            + 4096
            + reg_spill
        )
        if ub_b > self.chip.ub_bytes:
            return None

        nbuf_ev = int(round(math.log2(max(1, cube_nbuffer)))) + 1
        ev_ids = buffer_num + nbuf_ev + (2 if is_preload else (1 if is_direct else 0))
        if ev_ids > self.chip.max_pipe_event_ids:
            return None

        cfg = PankoTileConfig(
            mL0=mL0,
            kL0=kL0,
            nL0=nL0,
            mL1=mL1,
            kL1=kL1,
            nL1=nL1,
            vec_m=sink_vec_m,
            vec_n=sink_vec_n,
            buffer_num=buffer_num,
            cube_nbuffer_setting=cube_nbuffer,
            cube_l1_reuse_setting=l1_reuse,
            device_sched_mode=1,
            stitch_function_max_num=32,
            unroll_factor=unroll_factor,
            pad_32b_banks=pad_flag,
            swizzle_offset=3,
            route=route,
        )

        sram_peak = max(
            ub_b / float(self.chip.ub_bytes),
            l1_b / float(self.chip.l1_bytes),
            l0c_b / float(self.chip.l0c_bytes),
            l0a_b / float(self.chip.l0a_bytes),
            l0b_b / float(self.chip.l0b_bytes),
        )

        M, N, K = self.workload.M, self.workload.N, self.workload.K
        tiles_m = (M + mL1 - 1) // mL1
        tiles_n = (N + nL1 - 1) // nL1
        total_tiles = tiles_m * tiles_n
        waves = (total_tiles + self.chip.aic_cores - 1) // self.chip.aic_cores
        wave_eff = total_tiles / float(waves * self.chip.aic_cores)
        vol = float(mL0 * nL0 * kL0)
        l0_eff = vol / (vol + 36044.8)

        peak_cube = (
            self.chip.peak_cube_tflops_hif8
            if (b_in == 1 and self.chip.supports_native_hif8)
            else self.chip.peak_cube_tflops_bf16
        )
        t_cube = self.workload.cube_flops / (peak_cube * wave_eff * l0_eff * 1.0e6)

        reloads_a = max(1.0, tiles_n / float(l1_reuse))
        reloads_b = max(1.0, tiles_m / float(l1_reuse))
        ab_hbm = float(M * K * b_in) * (1.0 + 0.44 * (reloads_a - 1.0)) + \
                 float(K * N * b_in) * (1.0 + 0.44 * (reloads_b - 1.0))
        burst_eff = (nL1 * b_in) / (nL1 * b_in + 128.0)
        epilog_fp32 = float(M * N * b_acc)

        if route == "GM_Roundtrip":
            cut_mem_us = (ab_hbm + 2.0 * epilog_fp32 + M * N * b_out) / (
                self.chip.hbm_bw_gbps * burst_eff * 1.0e3
            )
        elif route == "L2_Rotating_Workspace":
            cut_mem_us = (ab_hbm + 0.08 * epilog_fp32 + M * N * b_out) / (
                self.chip.hbm_bw_gbps * burst_eff * 1.0e3
            ) + (1.92 * epilog_fp32) / (self.chip.l2_bw_gbps * 1.0e3)
        else:
            cut_mem_us = (ab_hbm + M * N * b_out) / (
                self.chip.hbm_bw_gbps * burst_eff * 1.0e3
            ) + epilog_fp32 / (self.chip.l0c_to_ub_bw_gbps * 1.0e3)

        t_vec = self.workload.vec_flops / (self.chip.peak_vec_tflops_fp32 * 1.0e6)
        if is_preload and buffer_num == 2:
            est_us = max(t_cube, cut_mem_us, t_vec) + 0.08 * (t_cube + cut_mem_us + t_vec)
        elif is_direct and buffer_num == 2:
            est_us = max(t_cube, cut_mem_us, t_vec) + 0.18 * (t_cube + cut_mem_us + t_vec)
        elif route == "L2_Rotating_Workspace":
            est_us = max(t_cube, cut_mem_us, t_vec) + 0.30 * (t_cube + cut_mem_us + t_vec) + 1.5
        else:
            est_us = t_cube + cut_mem_us + t_vec + 4.0

        edge_map = precomputed_edge_map
        if edge_map is None:
            edges = self.build_tile_graph_edges(route)
            edge_map = {f"{e.src_op}->{e.dst_op}": e.memory_level for e in edges}

        return WelderScheduleCandidate(
            config=cfg,
            analytical_latency_us=float(est_us),
            sram_peak_utilization=float(sram_peak),
            edge_placements=edge_map,
        )

    def enumerate_top_k_seeds(
        self,
        route: Optional[str] = None,
        top_k: int = 8,
    ) -> Tuple[List[WelderScheduleCandidate], float]:
        """Enumerate hardware-aligned ROLLER `rTile` + Welder `TileGraph` top-K seeds in `< 5 ms`."""
        t0 = time.perf_counter()
        if route is not None:
            routes = [route]
        else:
            routes = (
                [
                    "950_PingPong_Preload_Direct",
                    "950_L0C_to_UB_Direct",
                    "L2_Rotating_Workspace",
                    "GM_Roundtrip",
                ]
                if self.chip.supports_l0c_to_ub
                else ["L2_Rotating_Workspace", "GM_Roundtrip"]
            )

        candidates: List[WelderScheduleCandidate] = []
        sink_n_valid = {c for c in VEC_TRAILING_CHOICES if 32 <= c <= 256 and c in self._cube_set}
        pad_cache: Dict[int, int] = {}
        for sn in sink_n_valid:
            _, pflag = compute_bank_conflict_free_pad_elems(
                sn, self.workload.acc_bytes, self.chip.bank_width_bytes, self.chip.ub_banks
            )
            pad_cache[sn] = pflag

        for rt in routes:
            is_preload = rt == "950_PingPong_Preload_Direct"
            edges = self.build_tile_graph_edges(rt)
            edge_map = {f"{e.src_op}->{e.dst_op}": e.memory_level for e in edges}

            # Top-10 ROLLER rTiles only (O(d log C) beam)
            roller_l0 = construct_roller_cube_rtiles(
                self.workload, self.chip, buffer_num=2, require_double_l0c=is_preload, beam_width=6
            )[:10]

            for (m0, k0_v, n0, _) in roller_l0:
                sm = m0 // 2
                if sm < 16 or n0 not in sink_n_valid:
                    continue
                pflag = pad_cache[n0]
                uf = 8 if n0 <= 128 else 4
                for mm in (1, 2):
                    for mk in (1, 2):
                        for mn in (1, 2):
                            cand = self.propagate_sink_to_producer(
                                sink_vec_m=sm,
                                sink_vec_n=n0,
                                kL0=k0_v,
                                mult_m=mm,
                                mult_k=mk,
                                mult_n=mn,
                                route=rt,
                                buffer_num=2,
                                cube_nbuffer=2,
                                l1_reuse=4,
                                unroll_factor=uf,
                                precomputed_pad_flag=pflag,
                                precomputed_edge_map=edge_map,
                            )
                            if cand is not None:
                                candidates.append(cand)

        if not candidates:
            k0 = self.workload.cube_k0
            for rt in routes:
                for sm in (16, 32, 64):
                    for sn in (32, 64, 128):
                        cand = self.propagate_sink_to_producer(
                            sink_vec_m=sm,
                            sink_vec_n=sn,
                            kL0=k0,
                            mult_m=1,
                            mult_k=1,
                            mult_n=1,
                            route=rt,
                            buffer_num=1,
                            cube_nbuffer=1,
                            l1_reuse=2,
                            unroll_factor=4,
                        )
                        if cand is not None:
                            candidates.append(cand)

        candidates.sort(key=lambda c: c.analytical_latency_us)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return candidates[:top_k], float(elapsed_ms)

# -*- coding: utf-8 -*-
"""Batch 4 #19: Exact Bilevel Skeleton-Parameter Optimization (LLM-SR, ICLR 2025 Oral)
and Library-Augmented Concept Abstraction (LaSR, NeurIPS 2024).

Strictly CPU-only (`CUDA_VISIBLE_DEVICES="-1"`) so background GPU daemons experience 0% load.
"""
from __future__ import annotations

import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import math
import numpy as np
import torch


@dataclass(frozen=True)
class ConceptMacro:
    """Reusable typed macro discovered across generations (LaSR ConceptLibrary)."""
    name: str
    arity: int
    description: str
    complexity_cost: float
    fn: Callable[[List[torch.Tensor]], torch.Tensor]


@dataclass
class ParametricSkeleton:
    """Discrete structural skeleton s(X; theta) with p continuous parameters."""
    skeleton_id: str
    expr_template: str
    num_params: int
    structural_nodes: int
    used_macros: Tuple[str, ...]
    forward_fn: Callable[[Dict[str, torch.Tensor], torch.Tensor], torch.Tensor]


@dataclass
class BilevelFitResult:
    skeleton_id: str
    expr_template: str
    theta_star: List[float]
    train_mse: float
    val_mse: float
    val_r2: float
    mdl_penalized_score: float
    lbfgs_steps: int


class LaSRConceptLibrary:
    """Maintains primitive ops + Induced Cross-Generation Concept Macros (LaSR)."""

    def __init__(self) -> None:
        self.macros: Dict[str, ConceptMacro] = {}
        self.adoption_counts: Dict[str, int] = {}
        self.marginal_gains: Dict[str, List[float]] = {}

    def register_macro(self, macro: ConceptMacro) -> None:
        self.macros[macro.name] = macro
        self.adoption_counts.setdefault(macro.name, 0)
        self.marginal_gains.setdefault(macro.name, [])

    def record_outcome(self, used_macros: Sequence[str], gain_over_baseline: float) -> None:
        for m in used_macros:
            if m in self.macros:
                self.adoption_counts[m] += 1
                self.marginal_gains[m].append(float(gain_over_baseline))

    def induce_macro_from_elites(
        self,
        elite_results: Sequence[Tuple[ParametricSkeleton, BilevelFitResult]],
        generation: int,
    ) -> Optional[ConceptMacro]:
        """Detects recurring high-performing structural patterns and compresses them into a typed macro."""
        if not elite_results:
            return None
        best_skel, best_fit = max(elite_results, key=lambda pair: pair[1].mdl_penalized_score)
        if best_fit.val_r2 < 0.55:
            return None

        # Compress gated saturation / Roofline bottleneck interaction into a 2-arg reusable macro
        macro_name = f"C_gen{generation}_gated_sat"
        if macro_name in self.macros:
            return None

        # Freeze normalized shape ratio from best theta* while keeping outer scale open
        tau = float(abs(best_fit.theta_star[1])) if len(best_fit.theta_star) >= 2 else 1.0
        tau = max(0.05, min(tau, 10.0))

        def _macro_fn(args: List[torch.Tensor]) -> torch.Tensor:
            u, v = args[0], args[1]
            return u / (1.0 + torch.abs(v) / tau)

        macro = ConceptMacro(
            name=macro_name,
            arity=2,
            description=f"Induced saturation gate u / (1 + |v|/{tau:.3f})",
            complexity_cost=1.5,  # Cheaper MDL than 5 raw AST nodes!
            fn=_macro_fn,
        )
        self.register_macro(macro)
        return macro

    def top_macros(self, k: int = 5) -> List[Tuple[str, float, int]]:
        ranked = []
        for name in self.macros:
            gains = self.marginal_gains.get(name, [])
            mean_gain = float(np.mean(gains)) if gains else 0.0
            ranked.append((name, mean_gain, self.adoption_counts.get(name, 0)))
        ranked.sort(key=lambda item: (item[1], item[2]), reverse=True)
        return ranked[:k]


class BilevelSkeletonOptimizer:
    """Implements LLM-SR (ICLR 2025 Oral) Bilevel Optimization:
    Outer loop searches discrete skeletons s in S(L_t);
    Inner loop solves theta* = argmin_theta L_train(s(X; theta)) via multi-start L-BFGS.
    """

    def __init__(
        self,
        mdl_weight: float = 0.015,
        n_restarts: int = 3,
        max_lbfgs_iter: int = 40,
        seed: int = 42,
    ) -> None:
        self.mdl_weight = float(mdl_weight)
        self.n_restarts = int(n_restarts)
        self.max_lbfgs_iter = int(max_lbfgs_iter)
        self.rng = np.random.default_rng(seed)

    def fit_skeleton(
        self,
        skeleton: ParametricSkeleton,
        x_train: Dict[str, torch.Tensor],
        y_train: torch.Tensor,
        x_val: Dict[str, torch.Tensor],
        y_val: torch.Tensor,
        library: Optional[LaSRConceptLibrary] = None,
    ) -> BilevelFitResult:
        best_loss = float("inf")
        best_theta: Optional[torch.Tensor] = None
        total_steps = 0

        if skeleton.num_params == 0:
            with torch.no_grad():
                pred_tr = skeleton.forward_fn(x_train, torch.zeros(0, dtype=torch.float64))
                best_loss = float(torch.mean((pred_tr - y_train) ** 2).item())
                best_theta = torch.zeros(0, dtype=torch.float64)
        else:
            for r in range(self.n_restarts):
                init_vals = (
                    np.ones(skeleton.num_params, dtype=np.float64)
                    if r == 0
                    else self.rng.normal(loc=0.5, scale=0.8, size=skeleton.num_params)
                )
                theta = torch.tensor(init_vals, dtype=torch.float64, requires_grad=True)
                opt = torch.optim.LBFGS(
                    [theta],
                    lr=0.8,
                    max_iter=self.max_lbfgs_iter,
                    history_size=10,
                    line_search_fn="strong_wolfe",
                )
                step_counter = [0]

                def closure() -> torch.Tensor:
                    opt.zero_grad()
                    step_counter[0] += 1
                    pred = skeleton.forward_fn(x_train, theta)
                    reg = 1e-6 * torch.sum(theta ** 2)
                    loss = torch.mean((pred - y_train) ** 2) + reg
                    if torch.isnan(loss) or torch.isinf(loss):
                        return torch.tensor(1e12, dtype=torch.float64, requires_grad=True)
                    loss.backward()
                    return loss

                try:
                    opt.step(closure)
                except RuntimeError:
                    pass
                total_steps += step_counter[0]

                with torch.no_grad():
                    pred_tr = skeleton.forward_fn(x_train, theta)
                    tr_mse = float(torch.mean((pred_tr - y_train) ** 2).item())
                    if math.isfinite(tr_mse) and tr_mse < best_loss:
                        best_loss = tr_mse
                        best_theta = theta.detach().clone()

        if best_theta is None:
            best_theta = torch.zeros(skeleton.num_params, dtype=torch.float64)
            best_loss = 1e9

        with torch.no_grad():
            pred_val = skeleton.forward_fn(x_val, best_theta)
            val_mse = float(torch.mean((pred_val - y_val) ** 2).item())
            if not math.isfinite(val_mse):
                val_mse = 1e9
            var_y = float(torch.var(y_val, unbiased=False).item()) + 1e-12
            val_r2 = max(-5.0, 1.0 - val_mse / var_y)

        # Compute MDL description length cost (macros compress subtree description length)
        macro_discount = 0.0
        if library is not None:
            for m_name in skeleton.used_macros:
                if m_name in library.macros:
                    macro_discount += (3.5 - library.macros[m_name].complexity_cost)
        effective_nodes = max(1.0, float(skeleton.structural_nodes) - macro_discount + 0.5 * skeleton.num_params)
        mdl_score = val_r2 - self.mdl_weight * effective_nodes

        return BilevelFitResult(
            skeleton_id=skeleton.skeleton_id,
            expr_template=skeleton.expr_template,
            theta_star=[float(v) for v in best_theta.tolist()],
            train_mse=best_loss,
            val_mse=val_mse,
            val_r2=val_r2,
            mdl_penalized_score=mdl_score,
            lbfgs_steps=total_steps,
        )

    def evaluate_single_level_guessed_params(
        self,
        skeleton: ParametricSkeleton,
        guessed_theta: Sequence[float],
        x_val: Dict[str, torch.Tensor],
        y_val: torch.Tensor,
    ) -> Tuple[float, float]:
        """Simulates single-level LLM/GP where raw numeric constants are guessed without inner L-BFGS."""
        theta_t = torch.tensor(list(guessed_theta), dtype=torch.float64)
        with torch.no_grad():
            pred = skeleton.forward_fn(x_val, theta_t)
            val_mse = float(torch.mean((pred - y_val) ** 2).item())
            var_y = float(torch.var(y_val, unbiased=False).item()) + 1e-12
            val_r2 = max(-5.0, 1.0 - val_mse / var_y)
        return val_mse, val_r2

r"""Exact HEBO (JAIR 2022) + BaCO (ASPLOS 2023) Constrained Optimizer.

Implemented from scratch in PyTorch (`float64`, `torch.linalg.cholesky_ex`) + NumPy with ZERO
external BO libraries (`scipy`/`sklearn`/`optuna` free) and strict CPU-default execution.

Core Mathematical Components:
1. `KumaraswamyInputWarp`: $w_d(x_d) = 1 - (1 - x_d^{a_d})^{b_d}$ handling non-stationary SRAM cliffs.
2. `YeoJohnsonTransform`: Parametric power transform + exact Jacobian profile log-likelihood
   stabilizing heavy-tailed / skewed latency & alpha distributions, with exact inverse mapping.
3. `HEBOWarpedGP`: Exact Cholesky ARD Matérn-3/2 Warped Gaussian Process trained via
   Negative Marginal Log-Likelihood (NMLL) with adaptive jitter escalation.
4. `CalibratedFeasibilityClassifier`: BaCO hidden-constraint probabilistic classifier
   $\hat{p}_{\mathrm{feas}}(x) = \mathbb{P}(\mathrm{valid} \mid x)$ combining bootstrap tree ensembles
   (with pairwise capacity-hyperplane splits $x_i + x_j \le \tau$) and ARD kernel smoothing.
5. `NSGA-II Multi-Acquisition Pareto Selection`: Non-dominated Pareto front over strictly positive
   feasibility-coupled acquisitions $(\mathrm{cEI}, \mathrm{cUCB}, \mathrm{cTS})$ with asymptotic
   `LogEI` underflow protection.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


def resolve_safe_torch_device(device: str = "cpu") -> torch.device:
    """Resolve PyTorch device safely; defaults to CPU and caps VRAM < 4% if CUDA requested."""
    if device == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")
    try:
        torch.cuda.set_per_process_memory_fraction(0.04)
        _ = torch.zeros(4, device="cuda", dtype=torch.float64)
        return torch.device("cuda")
    except Exception:
        return torch.device("cpu")


# ============================================================================
# 1. Kumaraswamy Bijective Input Warping (HEBO Section 3.1)
# ============================================================================

def kumaraswamy_warp(
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    eps: float = 1.0e-6,
) -> torch.Tensor:
    """Apply Kumaraswamy CDF input warping $w_d(x_d) = 1 - (1 - x_d^{a_d})^{b_d}$ on $[0, 1]^D$."""
    x_clamped = torch.clamp(x, min=eps, max=1.0 - eps)
    x_pow_a = torch.pow(x_clamped, a)
    inner = torch.clamp(1.0 - x_pow_a, min=eps, max=1.0)
    return 1.0 - torch.pow(inner, b)


def kumaraswamy_inverse_warp(
    w: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    eps: float = 1.0e-12,
) -> torch.Tensor:
    """Exact analytical inverse $w_d^{-1}(u_d) = (1 - (1 - u_d)^{1/b_d})^{1/a_d}$."""
    w_clamped = torch.clamp(w, min=eps, max=1.0 - eps)
    term = 1.0 - torch.pow(1.0 - w_clamped, 1.0 / b)
    return torch.pow(torch.clamp(term, min=eps, max=1.0), 1.0 / a)


# ============================================================================
# 2. Yeo-Johnson Parametric Output Power Transform (HEBO Section 3.2)
# ============================================================================

class YeoJohnsonTransform:
    r"""Exact Yeo-Johnson power transform with profile MLE $\lambda^*$ and exact inverse."""

    def __init__(self, lmbda_bounds: Tuple[float, float] = (-0.5, 2.0)) -> None:
        self.lmbda_bounds = lmbda_bounds
        self.lmbda: float = 0.0
        self.pre_shift: float = 0.0
        self.pre_scale: float = 1.0
        self.post_mean: float = 0.0
        self.post_std: float = 1.0
        self._fitted: bool = False

    @staticmethod
    def _yj_raw_forward(y: np.ndarray, lmbda: float) -> np.ndarray:
        out = np.empty_like(y, dtype=np.float64)
        pos = y >= 0.0
        neg = ~pos
        if np.any(pos):
            yp = y[pos]
            if abs(lmbda) < 1.0e-6:
                out[pos] = np.log1p(yp)
            else:
                out[pos] = (np.power(yp + 1.0, lmbda) - 1.0) / lmbda
        if np.any(neg):
            yn = y[neg]
            two_minus = 2.0 - lmbda
            if abs(two_minus) < 1.0e-6:
                out[neg] = -np.log1p(-yn)
            else:
                out[neg] = -(np.power(-yn + 1.0, two_minus) - 1.0) / two_minus
        return out

    @staticmethod
    def _yj_raw_inverse(z: np.ndarray, lmbda: float) -> np.ndarray:
        out = np.empty_like(z, dtype=np.float64)
        pos = z >= 0.0
        neg = ~pos
        if np.any(pos):
            zp = z[pos]
            if abs(lmbda) < 1.0e-6:
                out[pos] = np.expm1(np.clip(zp, -30.0, 30.0))
            else:
                base = np.maximum(1.0e-9, lmbda * zp + 1.0)
                out[pos] = np.power(base, 1.0 / lmbda) - 1.0
        if np.any(neg):
            zn = z[neg]
            two_minus = 2.0 - lmbda
            if abs(two_minus) < 1.0e-6:
                out[neg] = 1.0 - np.exp(np.clip(-zn, -30.0, 30.0))
            else:
                base = np.maximum(1.0e-9, 1.0 - two_minus * zn)
                out[neg] = 1.0 - np.power(base, 1.0 / two_minus)
        return out

    def fit(self, y: np.ndarray) -> "YeoJohnsonTransform":
        r"""Fit optimal $\lambda$ via exact Jacobian-corrected Gaussian profile log-likelihood."""
        y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
        if y_arr.size < 2:
            self.pre_shift = float(y_arr[0]) if y_arr.size == 1 else 0.0
            self.pre_scale = 1.0
            self.lmbda = 1.0
            self.post_mean = 0.0
            self.post_std = 1.0
            self._fitted = True
            return self

        med = float(np.median(y_arr))
        q75, q25 = np.percentile(y_arr, [75.0, 25.0])
        iqr = float(q75 - q25)
        std_raw = float(np.std(y_arr))
        scale = iqr if iqr > 1.0e-9 else (std_raw if std_raw > 1.0e-9 else 1.0)
        self.pre_shift = med
        self.pre_scale = scale

        y_pre = (y_arr - self.pre_shift) / self.pre_scale
        if np.max(np.abs(y_pre)) > 1.0e4:
            self.pre_shift = float(np.mean(y_arr))
            self.pre_scale = max(1.0, std_raw)
            y_pre = (y_arr - self.pre_shift) / self.pre_scale

        sign_log_term = np.sum(np.sign(y_pre) * np.log1p(np.abs(y_pre)))
        n = float(y_pre.size)

        def _profile_loglik(lmb: float) -> float:
            try:
                transformed = self._yj_raw_forward(y_pre, lmb)
                if not np.all(np.isfinite(transformed)):
                    return -1.0e30
                var = float(np.var(transformed))
                if var <= 1.0e-18 or not math.isfinite(var):
                    return -1.0e30
                return -0.5 * n * math.log(var) + (lmb - 1.0) * float(sign_log_term)
            except Exception:
                return -1.0e30

        lo, hi = self.lmbda_bounds
        grid = np.linspace(lo, hi, 31)
        scores = [_profile_loglik(float(g)) for g in grid]
        best_idx = int(np.argmax(scores))
        best_lmb = float(grid[best_idx])

        left = float(grid[max(0, best_idx - 1)])
        right = float(grid[min(len(grid) - 1, best_idx + 1)])
        gr = (math.sqrt(5.0) - 1.0) / 2.0
        for _ in range(12):
            c = right - gr * (right - left)
            d = left + gr * (right - left)
            if _profile_loglik(c) > _profile_loglik(d):
                right = d
            else:
                left = c
        refined_lmb = 0.5 * (left + right)
        self.lmbda = refined_lmb if _profile_loglik(refined_lmb) >= scores[best_idx] else best_lmb

        z_raw = self._yj_raw_forward(y_pre, self.lmbda)
        self.post_mean = float(np.mean(z_raw))
        post_s = float(np.std(z_raw))
        self.post_std = post_s if post_s > 1.0e-9 else 1.0
        self._fitted = True
        return self

    def transform(self, y: np.ndarray) -> np.ndarray:
        y_arr = np.asarray(y, dtype=np.float64)
        y_pre = (y_arr - self.pre_shift) / self.pre_scale
        z_raw = self._yj_raw_forward(y_pre, self.lmbda)
        return (z_raw - self.post_mean) / self.post_std

    def inverse_transform(self, z_std: np.ndarray) -> np.ndarray:
        z_arr = np.asarray(z_std, dtype=np.float64)
        z_raw = z_arr * self.post_std + self.post_mean
        y_pre = self._yj_raw_inverse(z_raw, self.lmbda)
        return y_pre * self.pre_scale + self.pre_shift


# ============================================================================
# 3. Exact HEBO Non-Stationary Warped GP in PyTorch (`torch.linalg.cholesky_ex`)
# ============================================================================

class HEBOWarpedGP:
    """Exact Warped Gaussian Process with Kumaraswamy Input Warping + Yeo-Johnson Output Warping.

    Kernel: Bounded ARD Matérn-3/2 over Kumaraswamy-warped coordinates $w(x; a, b)$.
    Bounded stationarity in warped space prevents wild out-of-support polynomial blowups!
    """

    def __init__(
        self,
        input_dim: int,
        use_input_warp: bool = True,
        use_output_warp: bool = True,
        train_steps: int = 16,
        lr: float = 0.08,
        device: str = "cpu",
    ) -> None:
        self.input_dim = int(input_dim)
        self.use_input_warp = bool(use_input_warp)
        self.use_output_warp = bool(use_output_warp)
        self.train_steps = int(train_steps)
        self.lr = float(lr)
        self.device = resolve_safe_torch_device(device)

        self.yj = YeoJohnsonTransform()
        self._y_mean_raw: float = 0.0
        self._y_std_raw: float = 1.0

        self.log_a = torch.zeros(self.input_dim, dtype=torch.float64, device=self.device)
        self.log_b = torch.zeros(self.input_dim, dtype=torch.float64, device=self.device)
        self.log_lengthscales = torch.full(
            (self.input_dim,), -0.5, dtype=torch.float64, device=self.device
        )
        self.log_outputscale = torch.tensor(0.0, dtype=torch.float64, device=self.device)
        self.log_noise = torch.tensor(-4.0, dtype=torch.float64, device=self.device)

        self.X_train: Optional[torch.Tensor] = None
        self.z_train: Optional[torch.Tensor] = None
        self.L_chol: Optional[torch.Tensor] = None
        self.alpha_vec: Optional[torch.Tensor] = None
        self.is_fitted: bool = False

    def _warp_inputs(self, X: torch.Tensor, log_a: torch.Tensor, log_b: torch.Tensor) -> torch.Tensor:
        if not self.use_input_warp:
            return torch.clamp(X, 0.0, 1.0)
        a = torch.exp(torch.clamp(log_a, -1.8, 1.8))
        b = torch.exp(torch.clamp(log_b, -1.8, 1.8))
        return kumaraswamy_warp(X, a, b)

    @staticmethod
    def _kernel_matrix(
        W1: torch.Tensor,
        W2: torch.Tensor,
        log_ls: torch.Tensor,
        log_sf2: torch.Tensor,
    ) -> torch.Tensor:
        ls = torch.exp(torch.clamp(log_ls, -3.5, 2.5))
        sf2 = torch.exp(torch.clamp(log_sf2, -4.0, 4.0))

        diff = (W1.unsqueeze(1) - W2.unsqueeze(0)) / ls.view(1, 1, -1)
        dist_sq = torch.sum(diff * diff, dim=-1)
        r = torch.sqrt(dist_sq + 1.0e-12)
        sqrt3_r = math.sqrt(3.0) * r
        return sf2 * (1.0 + sqrt3_r) * torch.exp(-sqrt3_r)

    @staticmethod
    def _robust_cholesky(K: torch.Tensor, base_jitter: float = 1.0e-6) -> torch.Tensor:
        n = K.shape[0]
        eye = torch.eye(n, dtype=K.dtype, device=K.device)
        jitter = base_jitter
        for _ in range(7):
            L, info = torch.linalg.cholesky_ex(K + jitter * eye)
            if int(info.item()) == 0 and torch.all(torch.isfinite(L)):
                return L
            jitter *= 10.0
        evals, evecs = torch.linalg.eigh(0.5 * (K + K.T))
        evals_clamped = torch.clamp(evals, min=1.0e-5)
        K_spd = (evecs * evals_clamped.unsqueeze(0)) @ evecs.T
        return torch.linalg.cholesky(K_spd + 1.0e-6 * eye)

    def fit(self, X_np: np.ndarray, y_np: np.ndarray, optimize_hypers: bool = True) -> "HEBOWarpedGP":
        """Fit Yeo-Johnson transform and exact Cholesky Warped GP."""
        X_arr = np.asarray(X_np, dtype=np.float64)
        y_arr = np.asarray(y_np, dtype=np.float64).reshape(-1)
        assert X_arr.ndim == 2 and X_arr.shape[0] == y_arr.shape[0]
        assert X_arr.shape[1] == self.input_dim

        if self.use_output_warp and y_arr.size >= 3:
            self.yj.fit(y_arr)
            z_arr = self.yj.transform(y_arr)
        else:
            self._y_mean_raw = float(np.mean(y_arr))
            s = float(np.std(y_arr))
            self._y_std_raw = s if s > 1.0e-9 else 1.0
            z_arr = (y_arr - self._y_mean_raw) / self._y_std_raw

        X_t = torch.tensor(X_arr, dtype=torch.float64, device=self.device)
        z_t = torch.tensor(z_arr, dtype=torch.float64, device=self.device)
        n = X_t.shape[0]

        if optimize_hypers and n >= 5 and self.train_steps > 0:
            log_a = self.log_a.detach().clone().requires_grad_(self.use_input_warp)
            log_b = self.log_b.detach().clone().requires_grad_(self.use_input_warp)
            log_ls = self.log_lengthscales.detach().clone().requires_grad_(True)
            log_sf2 = self.log_outputscale.detach().clone().requires_grad_(True)
            log_sn2 = self.log_noise.detach().clone().requires_grad_(True)

            params = [log_ls, log_sf2, log_sn2]
            if self.use_input_warp:
                params.extend([log_a, log_b])

            opt = torch.optim.Adam(params, lr=self.lr)
            eye = torch.eye(n, dtype=torch.float64, device=self.device)

            for _ in range(self.train_steps):
                opt.zero_grad()
                W = self._warp_inputs(X_t, log_a, log_b)
                K = self._kernel_matrix(W, W, log_ls, log_sf2)
                sn2 = torch.exp(torch.clamp(log_sn2, -8.0, 0.5))
                K_y = K + (sn2 + 1.0e-6) * eye
                L, info = torch.linalg.cholesky_ex(K_y)
                if int(info.item()) != 0:
                    L = self._robust_cholesky(K_y, base_jitter=1.0e-4)

                alpha = torch.cholesky_solve(z_t.unsqueeze(-1), L).squeeze(-1)
                data_fit = 0.5 * torch.dot(z_t, alpha)
                complexity = torch.sum(torch.log(torch.diagonal(L)))
                reg = 0.05 * (torch.sum(log_a ** 2) + torch.sum(log_b ** 2)) + \
                      0.02 * torch.sum((log_ls + 0.4) ** 2) + 0.02 * (log_sf2 ** 2)
                loss = data_fit + complexity + reg
                if torch.isfinite(loss):
                    loss.backward()
                    opt.step()

            self.log_a = log_a.detach()
            self.log_b = log_b.detach()
            self.log_lengthscales = log_ls.detach()
            self.log_outputscale = log_sf2.detach()
            self.log_noise = log_sn2.detach()

        with torch.no_grad():
            W_tr = self._warp_inputs(X_t, self.log_a, self.log_b)
            K_tr = self._kernel_matrix(W_tr, W_tr, self.log_lengthscales, self.log_outputscale)
            sn2 = float(torch.exp(torch.clamp(self.log_noise, -8.0, 0.5)).item())
            K_y = K_tr + sn2 * torch.eye(n, dtype=torch.float64, device=self.device)
            L = self._robust_cholesky(K_y, base_jitter=1.0e-6)
            alpha = torch.cholesky_solve(z_t.unsqueeze(-1), L).squeeze(-1)

        self.X_train = X_t
        self.z_train = z_t
        self.L_chol = L
        self.alpha_vec = alpha
        self.is_fitted = True
        return self

    def predict_warped(
        self,
        X_cand_np: np.ndarray,
        return_cov: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Predict posterior `(mean, std, [cov])` in standardized warped latent space."""
        assert self.is_fitted and self.X_train is not None and self.L_chol is not None
        X_c = torch.tensor(np.asarray(X_cand_np, dtype=np.float64), dtype=torch.float64, device=self.device)
        with torch.no_grad():
            W_tr = self._warp_inputs(self.X_train, self.log_a, self.log_b)
            W_c = self._warp_inputs(X_c, self.log_a, self.log_b)
            K_s = self._kernel_matrix(W_c, W_tr, self.log_lengthscales, self.log_outputscale)
            mu = (K_s @ self.alpha_vec).cpu().numpy()

            V = torch.linalg.solve_triangular(self.L_chol, K_s.T, upper=False)
            if return_cov:
                K_ss = self._kernel_matrix(W_c, W_c, self.log_lengthscales, self.log_outputscale)
                cov = K_ss - V.T @ V
                var = torch.clamp(torch.diagonal(cov), min=1.0e-10)
                return mu, torch.sqrt(var).cpu().numpy(), cov.cpu().numpy()
            else:
                sf2 = torch.exp(torch.clamp(self.log_outputscale, -4.0, 4.0))
                var = torch.clamp(sf2 - torch.sum(V * V, dim=0), min=1.0e-10)
                return mu, torch.sqrt(var).cpu().numpy(), None

    def predict_physical_median(self, X_cand_np: np.ndarray) -> np.ndarray:
        """Predict physical-space median outcome by inverting Yeo-Johnson transform."""
        mu_z, _, _ = self.predict_warped(X_cand_np, return_cov=False)
        if self.use_output_warp and self.yj._fitted:
            return self.yj.inverse_transform(np.clip(mu_z, -4.5, 4.5))
        return mu_z * self._y_std_raw + self._y_mean_raw

    def sample_thompson(self, X_cand_np: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Draw GP posterior Thompson sample over `X_cand_np`."""
        m = X_cand_np.shape[0]
        if m <= 128:
            mu, _, cov = self.predict_warped(X_cand_np, return_cov=True)
            assert cov is not None
            cov_t = torch.tensor(cov, dtype=torch.float64, device=self.device)
            L_ts = self._robust_cholesky(cov_t, base_jitter=1.0e-6).cpu().numpy()
            z_norm = rng.standard_normal(size=m)
            return mu + L_ts @ z_norm
        mu, std, _ = self.predict_warped(X_cand_np, return_cov=False)
        return mu + std * rng.standard_normal(size=m)


# ============================================================================
# 4. Numerically Stable LogEI + Multi-Acquisition NSGA-II Pareto Selection
# ============================================================================

def log_expected_improvement_min(
    mu: np.ndarray,
    sigma: np.ndarray,
    best_z: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact `(EI, LogEI)` for minimization with asymptotic tail protection (NeurIPS'23)."""
    sig = np.maximum(np.asarray(sigma, dtype=np.float64), 1.0e-12)
    u = (float(best_z) - np.asarray(mu, dtype=np.float64)) / sig

    u_t = torch.tensor(u, dtype=torch.float64)
    cdf = 0.5 * torch.erfc(-u_t / math.sqrt(2.0)).numpy()
    pdf = (1.0 / math.sqrt(2.0 * math.pi)) * np.exp(-0.5 * np.minimum(u * u, 700.0))

    ei = np.empty_like(u)
    log_ei = np.empty_like(u)

    mask_reg = u > -4.0
    if np.any(mask_reg):
        h_reg = np.maximum(1.0e-300, u[mask_reg] * cdf[mask_reg] + pdf[mask_reg])
        ei[mask_reg] = sig[mask_reg] * h_reg
        log_ei[mask_reg] = np.log(sig[mask_reg]) + np.log(h_reg)

    mask_tail = ~mask_reg
    if np.any(mask_tail):
        ut = u[mask_tail]
        log_h_tail = (
            -0.5 * ut * ut
            - 0.5 * math.log(2.0 * math.pi)
            - 2.0 * np.log(-ut)
            + np.log(np.maximum(0.1, 1.0 - 3.0 / (ut * ut + 3.5)))
        )
        log_ei[mask_tail] = np.log(sig[mask_tail]) + log_h_tail
        ei[mask_tail] = np.exp(np.maximum(-700.0, log_ei[mask_tail]))

    return ei, log_ei


def pareto_non_dominated_indices(objectives_max: np.ndarray) -> np.ndarray:
    """Return indices of non-dominated Pareto front maximizing every column of `objectives_max`."""
    n = objectives_max.shape[0]
    is_efficient = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_efficient[i]:
            continue
        ge_all = np.all(objectives_max >= objectives_max[i], axis=1)
        gt_any = np.any(objectives_max > objectives_max[i], axis=1)
        if np.any(ge_all & gt_any):
            is_efficient[i] = False
    return np.nonzero(is_efficient)[0]


def nsga2_crowding_select(
    objectives_max: np.ndarray,
    batch_size: int = 1,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Select `batch_size` diverse Pareto-optimal candidates via NSGA-II non-dominated sorting."""
    n = objectives_max.shape[0]
    batch_size = min(batch_size, n)
    remaining = np.arange(n, dtype=np.int64)
    selected: List[int] = []

    while len(selected) < batch_size and remaining.size > 0:
        sub_obj = objectives_max[remaining]
        front_rel = pareto_non_dominated_indices(sub_obj)
        front_idx = remaining[front_rel]

        need = batch_size - len(selected)
        if front_idx.size <= need:
            selected.extend(front_idx.tolist())
            mask = np.ones(remaining.size, dtype=bool)
            mask[front_rel] = False
            remaining = remaining[mask]
        else:
            f_vals = objectives_max[front_idx]
            f_min = np.min(f_vals, axis=0)
            f_span = np.maximum(1.0e-12, np.max(f_vals, axis=0) - f_min)
            f_norm = (f_vals - f_min) / f_span

            if need == 1:
                compromise = 0.50 * f_norm[:, 0] + 0.30 * f_norm[:, 1] + 0.20 * f_norm[:, 2]
                if rng is not None and front_idx.size >= 3:
                    compromise = compromise + 0.015 * rng.uniform(size=front_idx.size)
                best_pos = int(np.argmax(compromise))
                selected.append(int(front_idx[best_pos]))
            else:
                m_f, n_obj = f_norm.shape
                crowding = np.zeros(m_f, dtype=np.float64)
                for col in range(n_obj):
                    order = np.argsort(f_norm[:, col])
                    crowding[order[0]] += 10.0
                    crowding[order[-1]] += 10.0
                    for k in range(1, m_f - 1):
                        crowding[order[k]] += f_norm[order[k + 1], col] - f_norm[order[k - 1], col]
                top_pos = np.argsort(-(crowding + 0.5 * np.mean(f_norm, axis=1)))[:need]
                selected.extend(front_idx[top_pos].tolist())
            break

    return np.asarray(selected, dtype=np.int64)


# ============================================================================
# 5. BaCO Calibrated Hidden-Constraint Feasibility Classifier (ASPLOS 2023)
# ============================================================================

@dataclass
class _TreeNode:
    is_leaf: bool
    prob: float
    feat_a: int = 0
    feat_b: int = -1
    threshold: float = 0.5
    left: Optional["_TreeNode"] = None
    right: Optional["_TreeNode"] = None


class CalibratedFeasibilityClassifier:
    r"""BaCO probabilistic feasibility model $\hat{p}_{\mathrm{feas}}(x) = \mathbb{P}(\mathrm{valid} \mid x)$."""

    def __init__(
        self,
        n_trees: int = 20,
        max_depth: int = 4,
        laplace_alpha: float = 0.08,
        seed: int = 42,
    ) -> None:
        self.n_trees = int(n_trees)
        self.max_depth = int(max_depth)
        self.laplace_alpha = float(laplace_alpha)
        self.rng = np.random.default_rng(seed)
        self.trees: List[_TreeNode] = []
        self.X_obs: Optional[np.ndarray] = None
        self.s_obs: Optional[np.ndarray] = None
        self.base_rate: float = 0.5
        self._fitted: bool = False

    def _build_tree(self, X: np.ndarray, s: np.ndarray, depth: int) -> _TreeNode:
        n, d = X.shape
        pos = float(np.sum(s))
        leaf_prob = (pos + self.laplace_alpha) / (float(n) + 2.0 * self.laplace_alpha)
        if depth >= self.max_depth or n < 5 or pos == 0.0 or pos == float(n):
            return _TreeNode(is_leaf=True, prob=leaf_prob)

        best_gain = 0.0
        best_spec: Optional[Tuple[int, int, float, np.ndarray]] = None
        parent_gini = 2.0 * (pos / n) * (1.0 - pos / n)

        n_cand_splits = min(d + 5, 14)
        for trial in range(n_cand_splits):
            if trial < min(d, 8):
                fa = int(self.rng.integers(0, d))
                fb = -1
                vals = X[:, fa]
            else:
                if d >= 2:
                    pair = self.rng.choice(d, size=2, replace=False)
                    fa, fb = int(pair[0]), int(pair[1])
                    vals = X[:, fa] + X[:, fb]
                else:
                    fa, fb = 0, -1
                    vals = X[:, 0]

            vmin, vmax = float(np.min(vals)), float(np.max(vals))
            if vmax - vmin < 1.0e-8:
                continue
            thr = float(self.rng.uniform(vmin + 0.1 * (vmax - vmin), vmax - 0.1 * (vmax - vmin)))
            left_mask = vals <= thr
            n_l = int(np.sum(left_mask))
            n_r = n - n_l
            if n_l < 2 or n_r < 2:
                continue

            p_l = float(np.sum(s[left_mask])) / float(n_l)
            p_r = float(np.sum(s[~left_mask])) / float(n_r)
            gini_children = (n_l / n) * (2.0 * p_l * (1.0 - p_l)) + \
                            (n_r / n) * (2.0 * p_r * (1.0 - p_r))
            gain = parent_gini - gini_children
            if gain > best_gain:
                best_gain = gain
                best_spec = (fa, fb, thr, left_mask)

        if best_spec is None or best_gain <= 1.0e-6:
            return _TreeNode(is_leaf=True, prob=leaf_prob)

        fa, fb, thr, left_mask = best_spec
        left_child = self._build_tree(X[left_mask], s[left_mask], depth + 1)
        right_child = self._build_tree(X[~left_mask], s[~left_mask], depth + 1)
        return _TreeNode(
            is_leaf=False,
            prob=leaf_prob,
            feat_a=fa,
            feat_b=fb,
            threshold=thr,
            left=left_child,
            right=right_child,
        )

    @staticmethod
    def _eval_tree(node: _TreeNode, X: np.ndarray) -> np.ndarray:
        if node.is_leaf:
            return np.full(X.shape[0], node.prob, dtype=np.float64)
        vals = X[:, node.feat_a] if node.feat_b < 0 else (X[:, node.feat_a] + X[:, node.feat_b])
        mask = vals <= node.threshold
        out = np.empty(X.shape[0], dtype=np.float64)
        if np.any(mask):
            assert node.left is not None
            out[mask] = CalibratedFeasibilityClassifier._eval_tree(node.left, X[mask])
        if np.any(~mask):
            assert node.right is not None
            out[~mask] = CalibratedFeasibilityClassifier._eval_tree(node.right, X[~mask])
        return out

    def fit(self, X_all: np.ndarray, s_all: np.ndarray, rebuild_trees: bool = True) -> "CalibratedFeasibilityClassifier":
        """Fit classifier on ALL trials `(X_all, s_all)` where `s_all in {0, 1}`."""
        X_arr = np.asarray(X_all, dtype=np.float64)
        s_arr = np.asarray(s_all, dtype=np.float64).reshape(-1)
        n = X_arr.shape[0]
        self.X_obs = X_arr.copy()
        self.s_obs = s_arr.copy()
        self.base_rate = float(np.sum(s_arr) + 0.5) / float(n + 1.0)

        if (rebuild_trees or not self.trees) and n >= 4 and len(np.unique(s_arr)) > 1:
            self.trees = []
            for _ in range(self.n_trees):
                boot_idx = self.rng.integers(0, n, size=n)
                self.trees.append(self._build_tree(X_arr[boot_idx], s_arr[boot_idx], depth=0))
        self._fitted = True
        return self

    def predict_proba(self, X_cand: np.ndarray) -> np.ndarray:
        r"""Predict calibrated feasibility probability $\hat{p}_{\mathrm{feas}}(x) \in [10^{-4}, 1 - 10^{-4}]$."""
        X_c = np.asarray(X_cand, dtype=np.float64)
        if not self._fitted or self.X_obs is None or self.s_obs is None or self.X_obs.shape[0] == 0:
            return np.full(X_c.shape[0], 0.5, dtype=np.float64)

        if self.trees:
            rf_preds = np.mean([self._eval_tree(t, X_c) for t in self.trees], axis=0)
        else:
            rf_preds = np.full(X_c.shape[0], self.base_rate, dtype=np.float64)

        d = max(1, X_c.shape[1])
        diff = X_c[:, None, :] - self.X_obs[None, :, :]
        dist_sq = np.sum(diff * diff, axis=-1) / (0.025 * float(d))
        weights = np.exp(-np.minimum(dist_sq, 60.0))
        kernel_num = weights @ self.s_obs + 0.08 * self.base_rate
        kernel_den = np.sum(weights, axis=-1) + 0.08
        kde_preds = kernel_num / kernel_den

        p_blend = 0.55 * rf_preds + 0.45 * kde_preds
        return np.clip(p_blend, 1.0e-4, 1.0 - 1.0e-4)


# ============================================================================
# 6. Unified BaCO + HEBO Optimizer & Baseline Penalty=1e12 Surrogate Optimizer
# ============================================================================

def _softplus_np(u: np.ndarray) -> np.ndarray:
    return np.where(u > 30.0, u, np.log1p(np.exp(np.clip(u, -50.0, 30.0))))


class BaCOHEBOOptimizer:
    """Coupled BaCO Feasibility Classifier + Exact HEBO Warped GP Multi-Acquisition Optimizer.

    Minimizes physical scalar objective `y` (e.g., `latency_us` directly, or `-t_stat`) over
    `[0, 1]^D` while strictly isolating valid observations from invalid cliffs!
    """

    def __init__(
        self,
        input_dim: int,
        use_input_warp: bool = True,
        use_output_warp: bool = True,
        refit_interval: int = 4,
        ucb_kappa: float = 1.96,
        seed: int = 42,
        device: str = "cpu",
    ) -> None:
        self.input_dim = int(input_dim)
        self.refit_interval = max(1, int(refit_interval))
        self.ucb_kappa = float(ucb_kappa)
        self.rng = np.random.default_rng(seed)

        self.gp = HEBOWarpedGP(
            input_dim=self.input_dim,
            use_input_warp=use_input_warp,
            use_output_warp=use_output_warp,
            train_steps=14,
            lr=0.08,
            device=device,
        )
        self.feas_clf = CalibratedFeasibilityClassifier(n_trees=20, max_depth=4, seed=seed)

        self.X_all: List[np.ndarray] = []
        self.s_all: List[int] = []
        self.X_valid: List[np.ndarray] = []
        self.y_valid: List[float] = []
        self._obs_count: int = 0
        self._dirty: bool = True

    @property
    def num_observations(self) -> int:
        return self._obs_count

    @property
    def num_valid(self) -> int:
        return len(self.y_valid)

    def observe(self, x: np.ndarray, y: float, valid: bool) -> None:
        """Record trial outcome: classifier sees ALL trials; HEBO GP sees ONLY valid trials!"""
        x_vec = np.asarray(x, dtype=np.float64).reshape(self.input_dim)
        self.X_all.append(x_vec)
        is_ok = bool(valid and math.isfinite(y))
        self.s_all.append(1 if is_ok else 0)
        if is_ok:
            self.X_valid.append(x_vec)
            self.y_valid.append(float(y))
        self._obs_count += 1
        self._dirty = True

    def _ensure_fitted(self, force_hyper_opt: bool = False) -> None:
        if not self._dirty and not force_hyper_opt:
            return
        do_full = force_hyper_opt or (self._obs_count % self.refit_interval == 0)
        if len(self.X_all) > 0:
            self.feas_clf.fit(
                np.vstack(self.X_all),
                np.asarray(self.s_all, dtype=np.float64),
                rebuild_trees=do_full,
            )
        if len(self.X_valid) >= 3:
            do_opt = do_full or (not self.gp.is_fitted)
            self.gp.fit(
                np.vstack(self.X_valid),
                np.asarray(self.y_valid, dtype=np.float64),
                optimize_hypers=do_opt,
            )
        self._dirty = False

    def score_candidates(self, X_cand: np.ndarray) -> Dict[str, np.ndarray]:
        """Compute `p_feas` and strictly positive feasibility-weighted `(cEI, cUCB, cTS, log_cEI)`."""
        self._ensure_fitted()
        X_c = np.asarray(X_cand, dtype=np.float64)
        p_feas = self.feas_clf.predict_proba(X_c)

        if len(self.X_valid) < 3 or not self.gp.is_fitted:
            jitter = self.rng.uniform(0.0, 0.05, size=X_c.shape[0])
            c_cold = p_feas + jitter
            return {
                "p_feas": p_feas,
                "cEI": c_cold,
                "cUCB": c_cold,
                "cTS": c_cold,
                "log_cEI": np.log(p_feas),
            }

        mu_z, std_z, _ = self.gp.predict_warped(X_c, return_cov=False)
        z_ts = self.gp.sample_thompson(X_c, self.rng)
        z_train_np = self.gp.z_train.cpu().numpy()  # type: ignore[union-attr]
        best_z = float(np.min(z_train_np))
        ref_z = float(np.percentile(z_train_np, 75.0)) + 0.5

        ei, log_ei = log_expected_improvement_min(mu_z, std_z, best_z)

        kappa_t = self.ucb_kappa * math.sqrt(max(1.0, 0.5 * math.log(1.0 + self._obs_count)))
        lcb = mu_z - kappa_t * std_z
        acq_ucb = _softplus_np(ref_z - lcb)
        acq_ts = _softplus_np(ref_z - z_ts)

        c_ei = p_feas * ei
        c_ucb = p_feas * acq_ucb
        c_ts = p_feas * acq_ts
        log_cei = np.log(p_feas) + log_ei

        return {
            "p_feas": p_feas,
            "cEI": c_ei,
            "cUCB": c_ucb,
            "cTS": c_ts,
            "log_cEI": log_cei,
            "mu_warped": mu_z,
            "std_warped": std_z,
        }

    def suggest_from_pool(
        self,
        X_pool: np.ndarray,
        exclude_indices: Optional[Sequence[int]] = None,
        batch_size: int = 1,
    ) -> np.ndarray:
        """Select optimal indices from discrete pool `X_pool` via BaCO-HEBO NSGA-II Pareto front."""
        n_pool = X_pool.shape[0]
        avail_mask = np.ones(n_pool, dtype=bool)
        if exclude_indices:
            for idx in exclude_indices:
                if 0 <= idx < n_pool:
                    avail_mask[idx] = False
        avail_idx = np.nonzero(avail_mask)[0]
        if avail_idx.size == 0:
            avail_idx = np.arange(n_pool, dtype=np.int64)

        scores = self.score_candidates(X_pool[avail_idx])
        objectives_max = np.column_stack([scores["cEI"], scores["cUCB"], scores["cTS"]])
        chosen_rel = nsga2_crowding_select(objectives_max, batch_size=batch_size, rng=self.rng)
        return avail_idx[chosen_rel]

    def suggest_continuous(self, batch_size: int = 1, n_candidates: int = 256) -> np.ndarray:
        """Suggest continuous `[0, 1]^D` points combining global quasi-random + local trust-region."""
        n_global = n_candidates // 2
        n_local = n_candidates - n_global
        X_glob = self.rng.uniform(0.0, 1.0, size=(n_global, self.input_dim))

        if len(self.X_valid) >= 1:
            best_idx = int(np.argmin(self.y_valid))
            x_center = self.X_valid[best_idx]
            X_loc = np.clip(
                x_center[None, :] + self.rng.normal(0.0, 0.12, size=(n_local, self.input_dim)),
                0.0,
                1.0,
            )
            X_cand = np.vstack([X_glob, X_loc])
        else:
            X_cand = self.rng.uniform(0.0, 1.0, size=(n_candidates, self.input_dim))

        chosen = self.suggest_from_pool(X_cand, batch_size=batch_size)
        return X_cand[chosen]

    def predict_latency_us(self, X_query: np.ndarray) -> np.ndarray:
        """Predict physical outcome `y` (latency in us) on valid query points."""
        self._ensure_fitted(force_hyper_opt=True)
        if len(self.X_valid) < 3 or not self.gp.is_fitted:
            med = float(np.median(self.y_valid)) if self.y_valid else 100.0
            return np.full(X_query.shape[0], med, dtype=np.float64)
        return np.maximum(1.0e-3, self.gp.predict_physical_median(X_query))


class PenaltySurrogateBO:
    """Upstream `PANKO v1` Baseline: Stationary GP assigning flat `PENALTY = 1e12` to invalid trials."""

    def __init__(
        self,
        input_dim: int,
        penalty_value: float = 1.0e12,
        refit_interval: int = 4,
        seed: int = 42,
        device: str = "cpu",
    ) -> None:
        self.input_dim = int(input_dim)
        self.penalty_value = float(penalty_value)
        self.refit_interval = max(1, int(refit_interval))
        self.rng = np.random.default_rng(seed)
        self.gp = HEBOWarpedGP(
            input_dim=self.input_dim,
            use_input_warp=False,
            use_output_warp=False,
            train_steps=12,
            lr=0.08,
            device=device,
        )
        self.X_obs: List[np.ndarray] = []
        self.y_obs: List[float] = []
        self._dirty: bool = True

    def observe(self, x: np.ndarray, latency_us: float, valid: bool) -> None:
        x_vec = np.asarray(x, dtype=np.float64).reshape(self.input_dim)
        y_val = float(latency_us) if (valid and math.isfinite(latency_us)) else self.penalty_value
        self.X_obs.append(x_vec)
        self.y_obs.append(y_val)
        self._dirty = True

    def _ensure_fitted(self, force_hyper_opt: bool = False) -> None:
        if not self._dirty and not force_hyper_opt:
            return
        if len(self.X_obs) >= 4:
            do_opt = force_hyper_opt or (len(self.X_obs) % self.refit_interval == 0) or (not self.gp.is_fitted)
            self.gp.fit(
                np.vstack(self.X_obs),
                np.asarray(self.y_obs, dtype=np.float64),
                optimize_hypers=do_opt,
            )
        self._dirty = False

    def suggest_from_pool(
        self,
        X_pool: np.ndarray,
        exclude_indices: Optional[Sequence[int]] = None,
        batch_size: int = 1,
    ) -> np.ndarray:
        n_pool = X_pool.shape[0]
        avail_mask = np.ones(n_pool, dtype=bool)
        if exclude_indices:
            for idx in exclude_indices:
                if 0 <= idx < n_pool:
                    avail_mask[idx] = False
        avail_idx = np.nonzero(avail_mask)[0]
        if avail_idx.size == 0:
            avail_idx = np.arange(n_pool, dtype=np.int64)

        self._ensure_fitted()
        if len(self.X_obs) < 5 or not self.gp.is_fitted:
            chosen = self.rng.choice(avail_idx, size=min(batch_size, avail_idx.size), replace=False)
            return np.atleast_1d(chosen)

        mu_z, std_z, _ = self.gp.predict_warped(X_pool[avail_idx], return_cov=False)
        best_z = float(np.min(self.gp.z_train.cpu().numpy()))  # type: ignore[union-attr]
        _, log_ei = log_expected_improvement_min(mu_z, std_z, best_z)
        top_rel = np.argsort(-log_ei)[:batch_size]
        return avail_idx[top_rel]

    def predict_latency_us(self, X_query: np.ndarray) -> np.ndarray:
        """Predict raw latency (us) from the penalty-contaminated surrogate."""
        self._ensure_fitted(force_hyper_opt=True)
        if len(self.X_obs) < 4 or not self.gp.is_fitted:
            return np.full(X_query.shape[0], float(np.mean(self.y_obs)) if self.y_obs else 100.0)
        return self.gp.predict_physical_median(X_query)

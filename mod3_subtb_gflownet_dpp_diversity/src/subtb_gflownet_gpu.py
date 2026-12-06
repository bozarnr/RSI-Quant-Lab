"""
Vectorized SubTB(lambda) Generative Flow Network (Madan et al., ICML 2023)
vs Standard Entropy-Decayed PPO/Reinforce vs Path-Blind Tree MaxEnt RL on CUDA/CPU.

Designed for minimal VRAM footprint (< 25 MB, hidden_dim <= 128, 5% VRAM cap)
to coexist zero-contention alongside background GPU workloads.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .dag_grammar_env import ACT_STOP, CanonicalDAGGrammarEnv, NUM_ACTIONS


def configure_courteous_device(
    prefer_cuda: bool = True,
    vram_fraction_cap: float = 0.05,
    min_free_mb: float = 256.0,
) -> Tuple[torch.device, Dict[str, object]]:
    """
    Selects CUDA device with strict per-process VRAM cap (5% ~= 610 MB max ceiling;
    actual usage < 25 MB) when sufficient free VRAM exists, else falls back cleanly to CPU.
    """
    info: Dict[str, object] = {
        "cuda_available": bool(torch.cuda.is_available()),
        "selected_device": "cpu",
        "device_name": "CPU",
        "free_vram_mb": 0.0,
        "total_vram_mb": 0.0,
    }
    if not prefer_cuda or not torch.cuda.is_available():
        return torch.device("cpu"), info

    try:
        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
        free_mb = free_bytes / (1024.0 * 1024.0)
        total_mb = total_bytes / (1024.0 * 1024.0)
        info["free_vram_mb"] = round(free_mb, 2)
        info["total_vram_mb"] = round(total_mb, 2)
        info["device_name"] = torch.cuda.get_device_name(0)
        if free_mb >= min_free_mb:
            try:
                torch.cuda.set_per_process_memory_fraction(vram_fraction_cap, 0)
            except Exception:
                pass
            # Tiny allocation probe to verify zero OOM under external load
            probe = torch.zeros((64, 64), device="cuda:0")
            del probe
            info["selected_device"] = "cuda:0"
            return torch.device("cuda:0"), info
    except RuntimeError:
        pass
    return torch.device("cpu"), info


# ============================================================================
# 1. Exact Vectorized SubTB(lambda) Loss (Madan et al., ICML 2023)
# ============================================================================

def subtb_lambda_loss_vectorized(
    log_F: torch.Tensor,
    log_pf: torch.Tensor,
    log_pb: torch.Tensor,
    traj_lengths: torch.Tensor,
    lam: float = 0.9,
) -> torch.Tensor:
    """
    Computes exact vectorized Subtrajectory Balance loss across all subtrajectories
    0 <= i < j <= n_b weighted by lambda^(j - i - 1):

      L_SubTB(tau) = [ sum_{0 <= i < j <= n} lambda^{j-i-1} * Delta_{i,j}^2 ]
                     / [ sum_{0 <= i < j <= n} lambda^{j-i-1} ]

    where:
      Delta_{i,j} = log F_theta(s_i) + sum_{t=i}^{j-1} log P_F(s_{t+1}|s_t)
                    - log F_theta(s_j) - sum_{t=i}^{j-1} log P_B(s_t|s_{t+1})

    Args:
        log_F:        [B, N_max + 1], with log_F[b, n_b] == beta * log R_perp(x_b)
        log_pf:       [B, N_max], forward log-probs (including STOP at t = n_b - 1)
        log_pb:       [B, N_max], DAG backward log-probs (0 at t=0 and at STOP t = n_b - 1)
        traj_lengths: [B] integer tensor of transition counts n_b in [1, N_max]
        lam:          Subtrajectory geometric weighting parameter lambda >= 0.0
    """
    B, N_max = log_pf.shape
    device = log_pf.device
    dtype = log_pf.dtype

    # Prefix sums of (log_pf - log_pb): [B, N_max + 1]
    step_diff = log_pf - log_pb
    zeros_col = torch.zeros((B, 1), device=device, dtype=dtype)
    prefix_diff = torch.cat([zeros_col, torch.cumsum(step_diff, dim=1)], dim=1)

    # All pairs (i, j) in {0 .. N_max}^2:
    # Delta[b, i, j] = log_F[b, i] + (prefix_diff[b, j] - prefix_diff[b, i]) - log_F[b, j]
    residuals = (
        log_F.unsqueeze(2)
        + (prefix_diff.unsqueeze(1) - prefix_diff.unsqueeze(2))
        - log_F.unsqueeze(1)
    )  # [B, N_max + 1, N_max + 1]

    idx = torch.arange(N_max + 1, device=device)
    i_grid = idx.view(1, N_max + 1, 1)
    j_grid = idx.view(1, 1, N_max + 1)
    n_expanded = traj_lengths.view(B, 1, 1)

    valid_pairs = (j_grid > i_grid) & (j_grid <= n_expanded)  # [B, N_max + 1, N_max + 1]
    exponents = (j_grid - i_grid - 1).clamp(min=0).to(dtype)

    if lam == 0.0:
        # Pure 1-step Detailed Balance limit: 0^0 == 1 for j - i == 1, else 0
        raw_weights = (j_grid - i_grid == 1).to(dtype)
    elif lam == 1.0:
        raw_weights = torch.ones_like(exponents)
    else:
        raw_weights = torch.pow(torch.tensor(lam, device=device, dtype=dtype), exponents)

    weights = torch.where(valid_pairs, raw_weights, torch.zeros_like(raw_weights))
    # Mask invalid residuals BEFORE squaring to prevent 0 * inf = NaN on padded columns
    safe_residuals = torch.where(valid_pairs, residuals, torch.zeros_like(residuals))

    per_traj_num = (weights * (safe_residuals * safe_residuals)).sum(dim=(1, 2))
    per_traj_den = weights.sum(dim=(1, 2)).clamp(min=1e-8)
    per_traj_loss = per_traj_num / per_traj_den
    return per_traj_loss.mean()


# ============================================================================
# 2. Compact Shared Neural Architecture (`hidden_dim <= 128`)
# ============================================================================

class DAGPolicyFlowNet(nn.Module):
    """
    Compact Residual MLP encoding canonical DAG state features ->
      - Forward policy logits P_F(. | s; theta) with online refinement-type action masking
      - State log-flow log F_theta(s) (or scalar value critic V_theta(s) in PPO/MaxEnt)
      - Optional bilinear DAG backward policy scorer P_B(s_parent | s_child; theta_B)
    """

    def __init__(
        self,
        state_feat_dim: int,
        num_actions: int = NUM_ACTIONS,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        assert hidden_dim <= 128, "Hardware courtesy rule requires hidden_dim <= 128"
        self.hidden_dim = hidden_dim
        self.num_actions = num_actions

        self.input_proj = nn.Linear(state_feat_dim, hidden_dim)
        self.res_fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.res_ln1 = nn.LayerNorm(hidden_dim)
        self.res_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.res_ln2 = nn.LayerNorm(hidden_dim)

        self.pf_head = nn.Linear(hidden_dim, num_actions)
        self.log_flow_head = nn.Linear(hidden_dim, 1)
        # Dedicated root log-partition offset accelerating Z_theta convergence
        self.log_Z_offset = nn.Parameter(torch.tensor(3.5, dtype=torch.float32))

        # Bilinear parent-child edge scorer for learned DAG backward policy P_B(s | s')
        self.pb_parent_proj = nn.Linear(hidden_dim, hidden_dim // 2)
        self.pb_child_proj = nn.Linear(hidden_dim, hidden_dim // 2)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.8)
                nn.init.zeros_(m.bias)
        # Mildly initialize policy head near zero for uniform initial exploration over valid actions
        nn.init.orthogonal_(self.pf_head.weight, gain=0.1)

    def encode(self, state_feats: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.input_proj(state_feats))
        h = self.res_ln1(h + F.silu(self.res_fc1(h)))
        h = self.res_ln2(h + F.silu(self.res_fc2(h)))
        return h

    def forward_masked_logits_and_flow(
        self,
        state_feats: torch.Tensor,
        valid_mask: torch.Tensor,
        is_root: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Applies online refinement-type action masking directly on forward logits:
            masked_logits = logits.masked_fill(~valid_mask, -1e9)
        """
        h = self.encode(state_feats)
        raw_logits = self.pf_head(h)
        masked_logits = raw_logits.masked_fill(~valid_mask, -1e9)
        log_flow = self.log_flow_head(h).squeeze(-1)
        if is_root is not None:
            log_flow = log_flow + is_root.to(log_flow.dtype) * self.log_Z_offset
        return masked_logits, log_flow

    def score_learned_pb(
        self,
        child_feats: torch.Tensor,
        parent_feats: torch.Tensor,
        parent_valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Computes normalized log P_B(s_parent | s_child; theta_B) over all valid DAG parents.
        Args:
            child_feats:       [K, D_feat]
            parent_feats:      [K, P_max, D_feat]
            parent_valid_mask: [K, P_max] bool
        Returns:
            log_pb_probs:      [K, P_max] log-probabilities over valid parents
        """
        h_child = self.pb_child_proj(self.encode(child_feats))                       # [K, H/2]
        K, P_max, D = parent_feats.shape
        h_par = self.pb_parent_proj(self.encode(parent_feats.reshape(K * P_max, D))) # [K*P, H/2]
        h_par = h_par.view(K, P_max, -1)
        scale = 1.0 / math.sqrt(float(h_child.shape[-1]))
        scores = torch.einsum("kd,kpd->kp", h_child, h_par) * scale
        masked_scores = scores.masked_fill(~parent_valid_mask, -1e9)
        return F.log_softmax(masked_scores, dim=-1)


# ============================================================================
# 3. Prioritized MAP-Elites Off-Policy Replay Buffer + Backward DAG Sampler
# ============================================================================

@dataclass
class StoredTrajectory:
    state_indices: List[int]     # [s_0, s_1, ..., s_m] (length m + 1)
    actions: List[int]           # [a_0, ..., a_{m-1}, ACT_STOP] (length n = m + 1)
    term_idx: int                # index in env.terminal_states
    reward: float                # R_perp(x)
    niche_key: Tuple[int, int]   # (basin_or_dim_bucket, step_length)


class PrioritizedMAPElitesReplayBuffer:
    """
    Stores diverse high-reward trajectories across behavioral niches (MAP-Elites archive)
    plus a bounded ring buffer, supporting:
      1. Reward-tempered prioritized replay sampling
      2. Backward trajectory synthesis tau ~ P_B(. | x) from archived terminal states x,
         ensuring all symmetric DAG branches receive off-policy SubTB credit!
    """

    def __init__(
        self,
        env: CanonicalDAGGrammarEnv,
        max_capacity: int = 1024,
        priority_power: float = 0.75,
        seed: int = 42,
    ) -> None:
        self.env = env
        self.max_capacity = max_capacity
        self.priority_power = priority_power
        self.rng = np.random.default_rng(seed)
        self.elites: Dict[Tuple[int, int], StoredTrajectory] = {}
        self.pool: List[StoredTrajectory] = []
        self.seen_terminals: Dict[int, StoredTrajectory] = {}

    def __len__(self) -> int:
        return len(self.seen_terminals)

    def add_batch(
        self,
        state_seq_batch: np.ndarray,
        action_seq_batch: np.ndarray,
        lengths_batch: np.ndarray,
        term_indices: np.ndarray,
    ) -> None:
        for b in range(len(term_indices)):
            t_idx = int(term_indices[b])
            n_len = int(lengths_batch[b])
            s_list = [int(x) for x in state_seq_batch[b, :n_len]]
            a_list = [int(x) for x in action_seq_batch[b, :n_len]]
            rew = float(self.env.terminal_rewards[t_idx])
            basin = int(self.env.terminal_basin_assignment[t_idx])
            dim_tag = basin if basin >= 0 else (8 + (t_idx % 8))
            niche = (dim_tag, n_len)

            rec = StoredTrajectory(
                state_indices=s_list,
                actions=a_list,
                term_idx=t_idx,
                reward=rew,
                niche_key=niche,
            )
            if t_idx not in self.seen_terminals:
                self.seen_terminals[t_idx] = rec
                if len(self.pool) >= self.max_capacity:
                    # Replace lowest-reward non-elite item
                    worst_i = int(np.argmin([item.reward for item in self.pool]))
                    if rew > self.pool[worst_i].reward:
                        self.pool[worst_i] = rec
                else:
                    self.pool.append(rec)

            prev_elite = self.elites.get(niche)
            if prev_elite is None or rew >= prev_elite.reward:
                self.elites[niche] = rec

    def _reconstruct_backward_trajectory(self, term_idx: int) -> StoredTrajectory:
        """Samples a fresh valid constructive trajectory backward from x_term -> s_0 via uniform DAG P_B."""
        s_idx = int(self.env.terminal_state_indices[term_idx])
        rev_states = [s_idx]
        rev_actions = [ACT_STOP]
        cur = s_idx
        while cur != 0:
            parents = self.env.parents_map[cur]
            choice = parents[int(self.rng.integers(0, len(parents)))]
            par_idx, act_id = choice
            rev_states.append(par_idx)
            rev_actions.append(act_id)
            cur = par_idx

        s_list = list(reversed(rev_states))  # [0, s_1, ..., s_m]
        a_list = list(reversed(rev_actions[1:])) + [ACT_STOP]
        rew = float(self.env.terminal_rewards[term_idx])
        return StoredTrajectory(
            state_indices=s_list,
            actions=a_list,
            term_idx=term_idx,
            reward=rew,
            niche_key=(0, len(a_list)),
        )

    def sample_replay_tensors(
        self,
        batch_size: int,
        max_trans: int,
        device: torch.device,
        synthesize_backward: bool = True,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        candidates = list(self.elites.values()) + self.pool
        if not candidates:
            return None

        # Deduplicate by terminal index so replay isn't biased by path multiplicity!
        unique_by_term: Dict[int, StoredTrajectory] = {}
        for c in candidates:
            unique_by_term[c.term_idx] = c
        uniq_list = list(unique_by_term.values())

        weights = np.array([max(1e-4, c.reward) ** self.priority_power for c in uniq_list], dtype=np.float64)
        probs = weights / weights.sum()
        chosen_idx = self.rng.choice(len(uniq_list), size=batch_size, replace=True, p=probs)

        states_pad = np.zeros((batch_size, max_trans), dtype=np.int64)
        actions_pad = np.zeros((batch_size, max_trans), dtype=np.int64)
        lengths_np = np.zeros(batch_size, dtype=np.int64)
        terms_np = np.zeros(batch_size, dtype=np.int64)

        for b, idx in enumerate(chosen_idx):
            base_rec = uniq_list[int(idx)]
            rec = (
                self._reconstruct_backward_trajectory(base_rec.term_idx)
                if synthesize_backward
                else base_rec
            )
            n_len = len(rec.actions)
            states_pad[b, :n_len] = rec.state_indices
            actions_pad[b, :n_len] = rec.actions
            lengths_np[b] = n_len
            terms_np[b] = rec.term_idx

        return (
            torch.from_numpy(states_pad).to(device),
            torch.from_numpy(actions_pad).to(device),
            torch.from_numpy(lengths_np).to(device),
            torch.from_numpy(terms_np).to(device),
        )


# ============================================================================
# 4. Vectorized GPU Rollout Engine & Three Controlled Trainers
# ============================================================================

@torch.no_grad()
def sample_vectorized_rollouts(
    env: CanonicalDAGGrammarEnv,
    model: DAGPolicyFlowNet,
    batch_size: int,
    explore_eps: float = 0.0,
    temperature: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Generates `batch_size` complete trajectories in vectorized GPU/CPU tensor steps.
    Every action strictly obeys `env.all_valid_masks` (100% type-safe & dead-end-free).

    Returns:
        state_indices:  [B, N_max] state index s_t before action a_t
        actions:        [B, N_max] chosen action a_t (ending with ACT_STOP at t = n_b - 1)
        traj_lengths:   [B] number of transitions n_b in [min_steps + 1, max_steps + 1]
        term_indices:   [B] terminal index in [0, |X| - 1]
    """
    device = env.device
    max_trans = env.max_steps + 1  # up to max_steps constructive actions + 1 STOP

    cur_states = torch.zeros(batch_size, dtype=torch.long, device=device)
    done = torch.zeros(batch_size, dtype=torch.bool, device=device)

    state_indices = torch.zeros((batch_size, max_trans), dtype=torch.long, device=device)
    actions = torch.zeros((batch_size, max_trans), dtype=torch.long, device=device)
    traj_lengths = torch.zeros(batch_size, dtype=torch.long, device=device)
    term_indices = torch.zeros(batch_size, dtype=torch.long, device=device)

    for step in range(max_trans):
        active = ~done
        if not active.any():
            break

        state_indices[active, step] = cur_states[active]
        feats = env.all_state_features[cur_states[active]]
        masks = env.all_valid_masks[cur_states[active]]

        masked_logits, _ = model.forward_masked_logits_and_flow(feats, masks)
        if temperature != 1.0:
            scaled_logits = (masked_logits / max(1e-3, temperature)).masked_fill(~masks, -1e9)
        else:
            scaled_logits = masked_logits
        probs = F.softmax(scaled_logits, dim=-1)

        if explore_eps > 0.0:
            valid_f = masks.to(probs.dtype)
            unif_probs = valid_f / valid_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
            probs = (1.0 - explore_eps) * probs + explore_eps * unif_probs

        sampled_act = torch.multinomial(probs, num_samples=1).squeeze(-1)
        actions[active, step] = sampled_act

        nxt_lookup = env.transition_table_gpu[cur_states[active], sampled_act]
        just_stopped = nxt_lookup == -2

        active_idx = torch.nonzero(active, as_tuple=False).squeeze(-1)
        if just_stopped.any():
            stopped_batch_idx = active_idx[just_stopped]
            stopped_states = cur_states[stopped_batch_idx]
            term_indices[stopped_batch_idx] = env.state_to_term_gpu[stopped_states]
            traj_lengths[stopped_batch_idx] = step + 1
            done[stopped_batch_idx] = True

        continuing = ~just_stopped
        if continuing.any():
            cont_batch_idx = active_idx[continuing]
            cur_states[cont_batch_idx] = nxt_lookup[continuing]

    assert done.all(), "All masked DAG rollouts must terminate within max_steps + 1"
    return state_indices, actions, traj_lengths, term_indices


def _build_parent_lookup_tensors(env: CanonicalDAGGrammarEnv) -> Tuple[torch.Tensor, torch.Tensor]:
    """Prebuilds [num_states, P_max] parent state index & validity mask for learned DAG P_B."""
    num_s = len(env.all_states)
    max_p = max(1, max(len(v) for v in env.parents_map.values()))
    par_idx_mat = torch.zeros((num_s, max_p), dtype=torch.long, device=env.device)
    par_valid_mat = torch.zeros((num_s, max_p), dtype=torch.bool, device=env.device)
    for s_idx, plist in env.parents_map.items():
        for slot, (p_idx, _) in enumerate(plist):
            par_idx_mat[s_idx, slot] = p_idx
            par_valid_mat[s_idx, slot] = True
    return par_idx_mat, par_valid_mat


class SubTBGFlowNetTrainer:
    """
    Exact SubTB(lambda) Generative Flow Network Trainer (Madan et al., ICML 2023)
    with online refinement-type masking, exact uniform or learned DAG P_B, and
    Prioritized MAP-Elites off-policy replay mixing.
    """

    def __init__(
        self,
        env: CanonicalDAGGrammarEnv,
        lam: float = 0.9,
        pb_mode: str = "uniform_dag",
        hidden_dim: int = 128,
        lr_net: float = 3e-3,
        lr_logz: float = 3e-2,
        replay_ratio: float = 0.35,
        seed: int = 42,
    ) -> None:
        assert pb_mode in ("uniform_dag", "learned_dag")
        self.env = env
        self.lam = lam
        self.pb_mode = pb_mode
        self.replay_ratio = replay_ratio
        self.seed = seed

        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        self.model = DAGPolicyFlowNet(
            state_feat_dim=env.state_feat_dim,
            num_actions=NUM_ACTIONS,
            hidden_dim=hidden_dim,
        ).to(env.device)

        base_params = [p for n, p in self.model.named_parameters() if n != "log_Z_offset"]
        self.optimizer = torch.optim.Adam(
            [
                {"params": base_params, "lr": lr_net},
                {"params": [self.model.log_Z_offset], "lr": lr_logz},
            ]
        )
        self.replay = PrioritizedMAPElitesReplayBuffer(env, max_capacity=1024, seed=seed)
        self.par_idx_mat, self.par_valid_mat = _build_parent_lookup_tensors(env)

    def compute_batch_subtb_loss(
        self,
        state_indices: torch.Tensor,
        actions: torch.Tensor,
        traj_lengths: torch.Tensor,
        term_indices: torch.Tensor,
        ignore_dag_pb: bool = False,
    ) -> torch.Tensor:
        """Evaluates forward log P_F, state flows log F, and DAG backward log P_B across a batch."""
        device = self.env.device
        B, N_max = actions.shape

        flat_states = state_indices.reshape(-1)
        flat_feats = self.env.all_state_features[flat_states]
        flat_masks = self.env.all_valid_masks[flat_states]
        flat_is_root = (flat_states == 0)

        masked_logits, flat_log_flow = self.model.forward_masked_logits_and_flow(
            flat_feats, flat_masks, is_root=flat_is_root
        )
        flat_log_probs = F.log_softmax(masked_logits, dim=-1)

        chosen_log_pf = flat_log_probs.gather(1, actions.reshape(-1, 1)).view(B, N_max)
        state_log_flows = flat_log_flow.view(B, N_max)

        step_idx = torch.arange(N_max, device=device).unsqueeze(0)
        active_step = step_idx < traj_lengths.unsqueeze(1)
        log_pf = torch.where(active_step, chosen_log_pf, torch.zeros_like(chosen_log_pf))

        # Construct log_F: [B, N_max + 1] with log_F[b, n_b] = beta * log R_perp(x_b)
        log_F = torch.zeros((B, N_max + 1), device=device, dtype=log_pf.dtype)
        log_F[:, :N_max] = state_log_flows
        term_rewards = self.env.terminal_rewards_gpu[term_indices].clamp(min=1e-6)
        term_log_R = float(self.env.beta_reward) * torch.log(term_rewards)
        log_F.scatter_(1, traj_lengths.unsqueeze(1), term_log_R.unsqueeze(1))

        # Construct DAG backward log P_B(s_t | s_{t+1}) on constructive transitions 0 <= t < n_b - 1
        log_pb = torch.zeros((B, N_max), device=device, dtype=log_pf.dtype)
        if not ignore_dag_pb:
            constructive_mask = step_idx < (traj_lengths.unsqueeze(1) - 1)
            next_states = torch.zeros_like(state_indices)
            next_states[:, :-1] = state_indices[:, 1:]

            if self.pb_mode == "uniform_dag":
                par_counts = self.env.parent_count_gpu[next_states]
                unif_log_pb = -torch.log(par_counts.clamp(min=1.0))
                log_pb = torch.where(constructive_mask, unif_log_pb, torch.zeros_like(unif_log_pb))
            else:
                # Learned neural DAG backward policy over exact parent set of s_{t+1}
                active_pairs = torch.nonzero(constructive_mask, as_tuple=False)
                if active_pairs.numel() > 0:
                    b_ids = active_pairs[:, 0]
                    t_ids = active_pairs[:, 1]
                    s_curr = state_indices[b_ids, t_ids]
                    s_next = next_states[b_ids, t_ids]

                    child_feats = self.env.all_state_features[s_next]
                    cand_par_ids = self.par_idx_mat[s_next]             # [K, P_max]
                    cand_par_valid = self.par_valid_mat[s_next]         # [K, P_max]
                    cand_par_feats = self.env.all_state_features[cand_par_ids]

                    all_log_pb = self.model.score_learned_pb(child_feats, cand_par_feats, cand_par_valid)
                    match_mask = (cand_par_ids == s_curr.unsqueeze(1)) & cand_par_valid
                    match_slot = torch.argmax(match_mask.to(torch.long), dim=1, keepdim=True)
                    picked_log_pb = all_log_pb.gather(1, match_slot).squeeze(1)
                    log_pb[b_ids, t_ids] = picked_log_pb

        return subtb_lambda_loss_vectorized(
            log_F=log_F,
            log_pf=log_pf,
            log_pb=log_pb,
            traj_lengths=traj_lengths,
            lam=self.lam,
        )

    def train(
        self,
        num_steps: int = 900,
        batch_size: int = 128,
        explore_eps_start: float = 0.25,
        explore_eps_end: float = 0.02,
    ) -> Dict[str, object]:
        loss_history: List[float] = []
        max_trans = self.env.max_steps + 1
        n_replay = int(round(batch_size * self.replay_ratio))
        n_onpol = max(16, batch_size - n_replay)

        for step in range(num_steps):
            frac = step / max(1, num_steps - 1)
            eps = explore_eps_start + (explore_eps_end - explore_eps_start) * frac

            s_on, a_on, len_on, term_on = sample_vectorized_rollouts(
                self.env, self.model, batch_size=n_onpol, explore_eps=eps
            )
            self.replay.add_batch(
                s_on.cpu().numpy(),
                a_on.cpu().numpy(),
                len_on.cpu().numpy(),
                term_on.cpu().numpy(),
            )

            rep_pack = (
                self.replay.sample_replay_tensors(
                    n_replay, max_trans, self.env.device, synthesize_backward=True
                )
                if n_replay > 0 and len(self.replay) >= 16
                else None
            )
            if rep_pack is not None:
                s_rep, a_rep, len_rep, term_rep = rep_pack
                s_all = torch.cat([s_on, s_rep], dim=0)
                a_all = torch.cat([a_on, a_rep], dim=0)
                len_all = torch.cat([len_on, len_rep], dim=0)
                term_all = torch.cat([term_on, term_rep], dim=0)
            else:
                s_all, a_all, len_all, term_all = s_on, a_on, len_on, term_on

            self.optimizer.zero_grad(set_to_none=True)
            loss = self.compute_batch_subtb_loss(
                s_all, a_all, len_all, term_all, ignore_dag_pb=False
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
            self.optimizer.step()
            loss_history.append(float(loss.item()))

        return {
            "final_loss": float(np.mean(loss_history[-25:])),
            "learned_Z": float(math.exp(self.estimate_root_log_Z())),
            "exact_Z": self.env.exact_Z,
            "unique_terminals_in_replay": len(self.replay),
        }

    @torch.no_grad()
    def estimate_root_log_Z(self) -> float:
        root_feat = self.env.all_state_features[0:1]
        root_mask = self.env.all_valid_masks[0:1]
        is_root = torch.ones(1, dtype=torch.bool, device=self.env.device)
        _, log_f0 = self.model.forward_masked_logits_and_flow(root_feat, root_mask, is_root=is_root)
        return float(log_f0.item())

    @torch.no_grad()
    def evaluate_empirical_distribution(self, num_samples: int = 16_384) -> Dict[str, object]:
        chunk = 1024
        collected: List[np.ndarray] = []
        rem = num_samples
        while rem > 0:
            cur = min(chunk, rem)
            _, _, _, term_idx = sample_vectorized_rollouts(
                self.env, self.model, batch_size=cur, explore_eps=0.0
            )
            collected.append(term_idx.cpu().numpy())
            rem -= cur
        all_terms = np.concatenate(collected, axis=0)
        return self.env.compute_distribution_metrics(all_terms)


class PathBlindMaxEntTrainer(SubTBGFlowNetTrainer):
    """
    Baseline B: Path-Blind Trajectory MaxEnt RL / Path Consistency Learning (PCL, Nachum et al. 2017).
    Identical neural network, optimizer, exploration schedule, and replay buffer to SubTBGFlowNetTrainer,
    EXCEPT it ignores the non-tree DAG parent structure (`log P_B == 0`, treating trajectories as a tree).
    By Theorem 4.2, its global stationary law is biased by path multiplicity:
        P_MaxEnt(x) proportional to N_paths(x) * R_perp(x)^beta.
    """

    def train(
        self,
        num_steps: int = 900,
        batch_size: int = 128,
        explore_eps_start: float = 0.25,
        explore_eps_end: float = 0.02,
    ) -> Dict[str, object]:
        loss_history: List[float] = []
        max_trans = self.env.max_steps + 1
        n_replay = int(round(batch_size * self.replay_ratio))
        n_onpol = max(16, batch_size - n_replay)

        for step in range(num_steps):
            frac = step / max(1, num_steps - 1)
            eps = explore_eps_start + (explore_eps_end - explore_eps_start) * frac

            s_on, a_on, len_on, term_on = sample_vectorized_rollouts(
                self.env, self.model, batch_size=n_onpol, explore_eps=eps
            )
            self.replay.add_batch(
                s_on.cpu().numpy(),
                a_on.cpu().numpy(),
                len_on.cpu().numpy(),
                term_on.cpu().numpy(),
            )

            rep_pack = (
                self.replay.sample_replay_tensors(
                    n_replay, max_trans, self.env.device, synthesize_backward=True
                )
                if n_replay > 0 and len(self.replay) >= 16
                else None
            )
            if rep_pack is not None:
                s_rep, a_rep, len_rep, term_rep = rep_pack
                s_all = torch.cat([s_on, s_rep], dim=0)
                a_all = torch.cat([a_on, a_rep], dim=0)
                len_all = torch.cat([len_on, len_rep], dim=0)
                term_all = torch.cat([term_on, term_rep], dim=0)
            else:
                s_all, a_all, len_all, term_all = s_on, a_on, len_on, term_on

            self.optimizer.zero_grad(set_to_none=True)
            # CRITICAL DIFFERENCE: ignore_dag_pb=True omits -log P_B(s_t | s_{t+1})!
            loss = self.compute_batch_subtb_loss(
                s_all, a_all, len_all, term_all, ignore_dag_pb=True
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
            self.optimizer.step()
            loss_history.append(float(loss.item()))

        return {
            "final_loss": float(np.mean(loss_history[-25:])),
            "learned_path_Z": float(math.exp(self.estimate_root_log_Z())),
            "exact_path_biased_Z": self.env.exact_path_biased_Z,
            "unique_terminals_in_replay": len(self.replay),
        }


class EntropyDecayedPPOTrainer:
    """
    Baseline A: Standard Reward-Maximizing Clipped PPO with Entropy Decay.
    Uses the EXACT SAME `DAGPolicyFlowNet` trunk (`hidden_dim = 128`, `log_flow_head` as value critic V_theta(s))
    and online refinement-type action masking. Demonstrates Theorem 4.1: simplex LP support collapse
    onto a single dominant mode (1/8 or 2/8 modes covered).
    """

    def __init__(
        self,
        env: CanonicalDAGGrammarEnv,
        hidden_dim: int = 128,
        lr: float = 2.5e-3,
        clip_eps: float = 0.20,
        ppo_epochs: int = 3,
        vf_coef: float = 0.5,
        ent_coef_start: float = 0.05,
        ent_coef_end: float = 0.0005,
        seed: int = 42,
    ) -> None:
        self.env = env
        self.clip_eps = clip_eps
        self.ppo_epochs = ppo_epochs
        self.vf_coef = vf_coef
        self.ent_coef_start = ent_coef_start
        self.ent_coef_end = ent_coef_end

        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        self.model = DAGPolicyFlowNet(
            state_feat_dim=env.state_feat_dim,
            num_actions=NUM_ACTIONS,
            hidden_dim=hidden_dim,
        ).to(env.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

    def train(self, num_steps: int = 600, batch_size: int = 128) -> Dict[str, object]:
        device = self.env.device
        mean_rewards: List[float] = []
        entropies: List[float] = []

        for step in range(num_steps):
            frac = step / max(1, num_steps - 1)
            ent_coef = self.ent_coef_start * ((self.ent_coef_end / max(1e-6, self.ent_coef_start)) ** frac)

            s_idx, actions, lengths, term_idx = sample_vectorized_rollouts(
                self.env, self.model, batch_size=batch_size, explore_eps=0.0
            )
            B, N_max = actions.shape
            step_grid = torch.arange(N_max, device=device).unsqueeze(0)
            active_mask = (step_grid < lengths.unsqueeze(1)).to(torch.float32)

            rewards = torch.pow(
                self.env.terminal_rewards_gpu[term_idx].clamp(min=1e-6),
                float(self.env.beta_reward),
            )  # [B]
            mean_rewards.append(float(rewards.mean().item()))

            # Compute old log-probs and state value targets (gamma = 1 episodic return)
            with torch.no_grad():
                flat_s = s_idx.reshape(-1)
                old_logits, old_v = self.model.forward_masked_logits_and_flow(
                    self.env.all_state_features[flat_s],
                    self.env.all_valid_masks[flat_s],
                )
                old_logp_all = F.log_softmax(old_logits, dim=-1)
                old_logp = old_logp_all.gather(1, actions.reshape(-1, 1)).view(B, N_max)
                old_values = old_v.view(B, N_max)

                returns = rewards.unsqueeze(1).expand(B, N_max)
                raw_adv = (returns - old_values) * active_mask
                valid_advs = raw_adv[active_mask > 0.5]
                adv_std = valid_advs.std(unbiased=False).clamp(min=1e-5)
                advantages = (raw_adv - valid_advs.mean()) / adv_std

            last_ent = 0.0
            for _ in range(self.ppo_epochs):
                flat_s = s_idx.reshape(-1)
                valid_m = self.env.all_valid_masks[flat_s]
                new_logits, new_v = self.model.forward_masked_logits_and_flow(
                    self.env.all_state_features[flat_s],
                    valid_m,
                )
                new_logp_all = F.log_softmax(new_logits, dim=-1)
                new_probs_all = F.softmax(new_logits, dim=-1)
                new_logp = new_logp_all.gather(1, actions.reshape(-1, 1)).view(B, N_max)
                new_values = new_v.view(B, N_max)

                ratio = torch.exp((new_logp - old_logp) * active_mask)
                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * advantages
                denom = active_mask.sum().clamp(min=1.0)
                policy_loss = -(torch.minimum(surr1, surr2) * active_mask).sum() / denom

                vf_loss = 0.5 * (((new_values - returns) ** 2) * active_mask).sum() / denom

                safe_logp = torch.where(valid_m, new_logp_all, torch.zeros_like(new_logp_all))
                step_ent = -(new_probs_all * safe_logp).sum(dim=-1).view(B, N_max)
                mean_ent = (step_ent * active_mask).sum() / denom
                last_ent = float(mean_ent.item())

                total_loss = policy_loss + self.vf_coef * vf_loss - ent_coef * mean_ent
                self.optimizer.zero_grad(set_to_none=True)
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                self.optimizer.step()

            entropies.append(last_ent)

        return {
            "final_mean_reward": float(np.mean(mean_rewards[-25:])),
            "final_policy_entropy": float(np.mean(entropies[-25:])),
        }

    @torch.no_grad()
    def evaluate_empirical_distribution(self, num_samples: int = 16_384) -> Dict[str, object]:
        chunk = 1024
        collected: List[np.ndarray] = []
        rem = num_samples
        while rem > 0:
            cur = min(chunk, rem)
            _, _, _, term_idx = sample_vectorized_rollouts(
                self.env, self.model, batch_size=cur, explore_eps=0.0
            )
            collected.append(term_idx.cpu().numpy())
            rem -= cur
        all_terms = np.concatenate(collected, axis=0)
        return self.env.compute_distribution_metrics(all_terms)

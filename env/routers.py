"""Lower-level multi-AGV conflict-free routers (PIBT baseline & MAPF-World wrapper)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

# Action convention matches model/tokenizer.py MOVES:
# 0: wait, 1: up (-1, 0), 2: down (+1, 0), 3: left (0, -1), 4: right (0, +1)
MOVES = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]], dtype=np.int32)


@dataclass
class RolloutBranchSummary:
    """Result of an H-tick side-effect-free multi-AGV lookahead rollout for one candidate action."""

    final_positions: List[Tuple[int, int]]
    moved_ticks: List[int] = field(default_factory=list)
    wait_ticks_per_agv: List[int] = field(default_factory=list)
    total_wait_ticks: int = 0
    focal_wait_ticks: int = 0
    wm_pred_risk: float = 0.0
    infer_ms: float = 0.0
    picked_up_ticks: List[int] = field(default_factory=list)
    arrived_final_ticks: List[int] = field(default_factory=list)


class BaseAGVRouter(ABC):
    """Unified interface for lower-level multi-AGV grid routers."""

    @abstractmethod
    def reset(self, grid: np.ndarray, seed: int = 0) -> None:
        """Reset internal caches/states for a new episode.

        Args:
            grid: (H, W) int8 array without border (0=free, 1=obstacle).
        """

    @abstractmethod
    def act(
        self,
        positions: List[Tuple[int, int]],
        targets: List[Tuple[int, int]],
        priorities: Optional[List[float]] = None,
        agv_meta: Optional[List[dict]] = None,
    ) -> List[int]:
        """Return one discrete action in {0..4} per AGV."""

    def estimate_congestion(
        self,
        positions: List[Tuple[int, int]],
        targets: List[Tuple[int, int]],
        machine_positions: List[Tuple[int, int]],
        horizon: int = 3,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Estimate short-horizon congestion scores in [0, 1] for each AGV and machine port.

        Default implementation computes local Manhattan density within radius 5.
        Subclasses (PIBTRouter / MAPFWorldRouter) override with rollout-based prediction.
        """
        n_agv = len(positions)
        n_mach = len(machine_positions)
        agv_cong = np.zeros(n_agv, dtype=np.float32)
        mach_cong = np.zeros(n_mach, dtype=np.float32)
        if n_agv == 0:
            return agv_cong, mach_cong

        pos_arr = np.asarray(positions, dtype=np.int32)
        for i in range(n_agv):
            d = np.abs(pos_arr - pos_arr[i]).sum(axis=1)
            agv_cong[i] = min(1.0, (np.sum((d > 0) & (d <= 5))) / 6.0)
        for m_idx, mp in enumerate(machine_positions):
            d = np.abs(pos_arr - np.asarray(mp, dtype=np.int32)).sum(axis=1)
            mach_cong[m_idx] = min(1.0, np.sum(d <= 5) / 5.0)
        return agv_cong, mach_cong

    def rollout_horizon_batch(
        self,
        positions_batch: List[List[Tuple[int, int]]],
        targets_batch: List[List[Tuple[int, int]]],
        priorities_batch: Optional[List[List[float]]] = None,
        agv_meta_batch: Optional[List[List[dict]]] = None,
        focal_agv_batch: Optional[List[int]] = None,
        frozen_mask_batch: Optional[List[List[bool]]] = None,
        horizon: int = 6,
        next_targets_batch: Optional[List[List[Optional[Tuple[int, int]]]]] = None,
    ) -> List[RolloutBranchSummary]:
        """Side-effect-free H-tick multi-AGV lookahead rollout across K candidate branches.

        Supports two-leg transport transitions (`next_targets_batch`): when an AGV reaches
        its pickup target mid-horizon, it immediately switches to its dropoff target instead
        of stalling at the pickup port for the remainder of the horizon.
        """
        import time

        t0 = time.perf_counter()
        H = max(1, int(horizon))
        results: List[RolloutBranchSummary] = []
        for b, (positions, targets) in enumerate(zip(positions_batch, targets_batch)):
            n = len(positions)
            prios = None if priorities_batch is None else priorities_batch[b]
            meta = None if agv_meta_batch is None else agv_meta_batch[b]
            focal = -1 if focal_agv_batch is None else int(focal_agv_batch[b])
            frozen = None if frozen_mask_batch is None else frozen_mask_batch[b]
            sim_pos = list(positions)
            sim_tgt = list(targets)
            sim_nxt = [None] * n if next_targets_batch is None else list(next_targets_batch[b])
            moved = [0] * n
            waits = [0] * n
            picked_t = [-1] * n
            arrived_t = [-1] * n
            for h_i in range(H):
                acts = self.act(sim_pos, sim_tgt, priorities=prios, agv_meta=meta)
                nxt_pos = []
                for i, a in enumerate(acts):
                    if frozen is not None and frozen[i]:
                        nxt_pos.append(sim_pos[i])
                        continue
                    dx, dy = MOVES[int(a)]
                    np_i = (sim_pos[i][0] + int(dx), sim_pos[i][1] + int(dy))
                    if np_i != sim_pos[i]:
                        moved[i] += 1
                    elif sim_pos[i] != sim_tgt[i]:
                        waits[i] += 1
                    if np_i == sim_tgt[i]:
                        if sim_nxt[i] is not None:
                            picked_t[i] = h_i + 1
                            sim_tgt[i] = sim_nxt[i]
                            sim_nxt[i] = None
                        elif arrived_t[i] < 0:
                            arrived_t[i] = h_i + 1
                    nxt_pos.append(np_i)
                sim_pos = nxt_pos
            results.append(
                RolloutBranchSummary(
                    final_positions=sim_pos,
                    moved_ticks=moved,
                    wait_ticks_per_agv=waits,
                    total_wait_ticks=int(sum(waits)),
                    focal_wait_ticks=int(waits[focal]) if 0 <= focal < n else 0,
                    wm_pred_risk=float(sum(waits)) / max(1.0, float(n * H)),
                    infer_ms=(time.perf_counter() - t0) * 1000.0 / max(1, len(positions_batch)),
                    picked_up_ticks=picked_t,
                    arrived_final_ticks=arrived_t,
                )
            )
        return results

    def predict_branch_spatial_risks(
        self,
        positions_batch: List[List[Tuple[int, int]]],
        targets_batch: List[List[Tuple[int, int]]],
        agv_meta_batch: Optional[List[List[dict]]] = None,
    ) -> List[np.ndarray]:
        """Default per-AGV local congestion risk estimate in [0, 1] for each candidate branch."""
        out: List[np.ndarray] = []
        for positions in positions_batch:
            n = len(positions)
            if n == 0:
                out.append(np.zeros(0, dtype=np.float32))
                continue
            pos_arr = np.asarray(positions, dtype=np.int32)
            r = np.zeros(n, dtype=np.float32)
            for i in range(n):
                d = np.abs(pos_arr - pos_arr[i]).sum(axis=1)
                r[i] = min(1.0, float(np.sum((d > 0) & (d <= 4))) / 5.0)
            out.append(r)
        return out


class PIBTRouter(BaseAGVRouter):
    """Priority Inheritance with Backtracking (PIBT) conflict-free grid router.

    Guarantees zero vertex and edge-swap collisions in O(N log N) + backtracking time per step.
    Used both as a fast built-in router (no checkpoint needed) and as a classical MAPF baseline.
    """

    def __init__(self):
        self.grid: Optional[np.ndarray] = None
        self.dist_cache: Dict[Tuple[int, int], np.ndarray] = {}
        self.rng = np.random.default_rng(0)
        self.step_count = 0
        self.aging_priorities: Optional[np.ndarray] = None
        self.last_candidate_conflicts: int = 0
        self.last_shield_overrides: int = 0
        self.last_infer_ms: float = 0.0
        self.last_shield_ms: float = 0.0

    def reset(self, grid: np.ndarray, seed: int = 0) -> None:
        self.grid = np.asarray(grid, dtype=np.int8)
        self.dist_cache.clear()
        self.rng = np.random.default_rng(seed)
        self.step_count = 0
        self.aging_priorities = None
        self.last_candidate_conflicts = 0
        self.last_shield_overrides = 0
        self.last_infer_ms = 0.0
        self.last_shield_ms = 0.0

    def bfs_distance(self, target: Tuple[int, int]) -> np.ndarray:
        if target in self.dist_cache:
            return self.dist_cache[target]
        assert self.grid is not None
        H, W = self.grid.shape
        dist = np.full((H, W), 10**6, dtype=np.int32)
        tx, ty = target
        if 0 <= tx < H and 0 <= ty < W and self.grid[tx, ty] == 0:
            dist[tx, ty] = 0
            q = deque([(tx, ty)])
            while q:
                x, y = q.popleft()
                d = dist[x, y] + 1
                for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < H and 0 <= ny < W and self.grid[nx, ny] == 0 and dist[nx, ny] > d:
                        dist[nx, ny] = d
                        q.append((nx, ny))
        self.dist_cache[target] = dist
        return dist

    def act(
        self,
        positions: List[Tuple[int, int]],
        targets: List[Tuple[int, int]],
        priorities: Optional[List[float]] = None,
        agv_meta: Optional[List[dict]] = None,
    ) -> List[int]:
        import time

        t0 = time.perf_counter()
        assert self.grid is not None
        n = len(positions)
        H, W = self.grid.shape
        self.step_count += 1

        # Precompute distance-to-goal & maintain persistent PIBT aging priorities
        # to eliminate head-on ping-pong livelocks in 1-cell narrow corridors.
        dists = [int(self.bfs_distance(targets[i])[positions[i]]) for i in range(n)]
        if self.aging_priorities is None or len(self.aging_priorities) != n:
            self.aging_priorities = np.array([i * 1e-4 for i in range(n)], dtype=np.float64)
        for i in range(n):
            if dists[i] > 0:
                self.aging_priorities[i] += 1.0
            else:
                self.aging_priorities[i] = i * 1e-4

        if priorities is None:
            order = sorted(
                range(n),
                key=lambda i: (
                    0 if dists[i] > 0 else 1,
                    -self.aging_priorities[i],
                ),
            )
        else:
            order = sorted(
                range(n),
                key=lambda i: (
                    0 if dists[i] > 0 else 1,
                    -(self.aging_priorities[i] + 3.0 * priorities[i]),
                ),
            )

        pos_to_agent: Dict[Tuple[int, int], int] = {positions[i]: i for i in range(n)}
        occupied_next: Dict[Tuple[int, int], int] = {}
        assigned: List[Optional[Tuple[int, int]]] = [None] * n

        def pibt_rec(agent_i: int, blocked_from: Optional[Tuple[int, int]] = None) -> bool:
            cx, cy = positions[agent_i]
            dmap = self.bfs_distance(targets[agent_i])
            candidates: List[Tuple[int, float, int, Tuple[int, int]]] = []
            for a_idx, (dx, dy) in enumerate(MOVES):
                nx, ny = cx + int(dx), cy + int(dy)
                if 0 <= nx < H and 0 <= ny < W and self.grid[nx, ny] == 0:
                    if blocked_from is not None and (nx, ny) == blocked_from:
                        continue
                    occ_pen = 1 if (nx, ny) in pos_to_agent and pos_to_agent[(nx, ny)] != agent_i else 0
                    candidates.append((int(dmap[nx, ny]), occ_pen, float(self.rng.random()), (nx, ny)))
            candidates.sort(key=lambda item: (item[0], item[1], item[2]))

            for _, _, _, nxt in candidates:
                if nxt in occupied_next:
                    continue
                # Prevent edge swap with another already-assigned agent
                other_at_nxt = pos_to_agent.get(nxt)
                if other_at_nxt is not None and other_at_nxt != agent_i:
                    if assigned[other_at_nxt] == (cx, cy):
                        continue

                # Reserve nxt tentatively
                occupied_next[nxt] = agent_i
                assigned[agent_i] = nxt

                if other_at_nxt is not None and other_at_nxt != agent_i and assigned[other_at_nxt] is None:
                    if not pibt_rec(other_at_nxt, blocked_from=(cx, cy)):
                        # Backtrack
                        del occupied_next[nxt]
                        assigned[agent_i] = None
                        continue
                return True

            # Fallback: stay in place if unoccupied
            if (cx, cy) not in occupied_next:
                occupied_next[(cx, cy)] = agent_i
                assigned[agent_i] = (cx, cy)
            return False

        for i in order:
            if assigned[i] is None:
                pibt_rec(i)

        actions: List[int] = []
        for i in range(n):
            nxt = assigned[i] if assigned[i] is not None else positions[i]
            dx = nxt[0] - positions[i][0]
            dy = nxt[1] - positions[i][1]
            act_id = 0
            for idx, (mx, my) in enumerate(MOVES):
                if dx == int(mx) and dy == int(my):
                    act_id = idx
                    break
            actions.append(act_id)
        self.last_shield_ms = (time.perf_counter() - t0) * 1000.0
        self.last_infer_ms = 0.0
        return actions

    def estimate_congestion(
        self,
        positions: List[Tuple[int, int]],
        targets: List[Tuple[int, int]],
        machine_positions: List[Tuple[int, int]],
        horizon: int = 3,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Short-horizon shadow PIBT rollout without mutating real router RNG state."""
        n = len(positions)
        n_m = len(machine_positions)
        if n == 0:
            return np.zeros(0, dtype=np.float32), np.zeros(n_m, dtype=np.float32)

        saved_rng_state = self.rng.bit_generator.state
        saved_steps = self.step_count
        saved_aging = None if self.aging_priorities is None else self.aging_priorities.copy()
        sim_pos = list(positions)
        wait_counts = np.zeros(n, dtype=np.float32)
        H = max(1, int(horizon))

        try:
            for _ in range(H):
                acts = self.act(sim_pos, targets)
                nxt_pos = []
                for i, a in enumerate(acts):
                    dx, dy = MOVES[a]
                    np_i = (sim_pos[i][0] + int(dx), sim_pos[i][1] + int(dy))
                    if a == 0 and sim_pos[i] != targets[i]:
                        wait_counts[i] += 1.0
                    nxt_pos.append(np_i)
                sim_pos = nxt_pos
        finally:
            self.rng.bit_generator.state = saved_rng_state
            self.step_count = saved_steps
            self.aging_priorities = saved_aging

        pos_arr = np.asarray(positions, dtype=np.int32)
        density = np.zeros(n, dtype=np.float32)
        for i in range(n):
            d = np.abs(pos_arr - pos_arr[i]).sum(axis=1)
            density[i] = min(1.0, np.sum((d > 0) & (d <= 4)) / 5.0)
        agv_cong = np.clip(0.65 * (wait_counts / H) + 0.35 * density, 0.0, 1.0)

        mach_cong = np.zeros(n_m, dtype=np.float32)
        for m_idx, mp in enumerate(machine_positions):
            d = np.abs(pos_arr - np.asarray(mp, dtype=np.int32)).sum(axis=1)
            near = d <= 5
            if np.any(near):
                mach_cong[m_idx] = float(
                    np.clip(0.5 * np.mean(agv_cong[near]) + 0.5 * min(1.0, np.sum(near) / 4.0), 0.0, 1.0)
                )
        return agv_cong.astype(np.float32), mach_cong.astype(np.float32)

    def rollout_horizon_batch(
        self,
        positions_batch: List[List[Tuple[int, int]]],
        targets_batch: List[List[Tuple[int, int]]],
        priorities_batch: Optional[List[List[float]]] = None,
        agv_meta_batch: Optional[List[List[dict]]] = None,
        focal_agv_batch: Optional[List[int]] = None,
        frozen_mask_batch: Optional[List[List[bool]]] = None,
        horizon: int = 6,
        next_targets_batch: Optional[List[List[Optional[Tuple[int, int]]]]] = None,
    ) -> List[RolloutBranchSummary]:
        """Side-effect-free H-tick PIBT lookahead rollout preserving RNG & aging state."""
        saved_rng_state = self.rng.bit_generator.state
        saved_steps = self.step_count
        saved_aging = None if self.aging_priorities is None else self.aging_priorities.copy()
        try:
            results = []
            for b in range(len(positions_batch)):
                # Reset per-branch aging from identical snapshot for fair paired branch comparison
                self.rng.bit_generator.state = saved_rng_state
                self.step_count = saved_steps
                self.aging_priorities = None if saved_aging is None else saved_aging.copy()
                sub = super().rollout_horizon_batch(
                    [positions_batch[b]],
                    [targets_batch[b]],
                    None if priorities_batch is None else [priorities_batch[b]],
                    None if agv_meta_batch is None else [agv_meta_batch[b]],
                    None if focal_agv_batch is None else [focal_agv_batch[b]],
                    None if frozen_mask_batch is None else [frozen_mask_batch[b]],
                    horizon=horizon,
                    next_targets_batch=None if next_targets_batch is None else [next_targets_batch[b]],
                )
                results.append(sub[0])
            return results
        finally:
            self.rng.bit_generator.state = saved_rng_state
            self.step_count = saved_steps
            self.aging_priorities = saved_aging


class _StandaloneWorldPolicy:
    """Self-contained MAPF-World policy wrapper (no pogema_toolbox dependency required)."""

    def __init__(
        self,
        checkpoint: str,
        device: str = "cuda",
        mode: str = "hybrid",
        model_size: str = "auto",
        batch_size: int = 256,
        sample: bool = True,
    ):
        from pathlib import Path
        import torch
        from model.tokenizer import ObservationEncoder
        from model.world import FastAndSlow_B_2, FastAndSlow_S_2

        self.device = torch.device(device if (device != "cpu" and torch.cuda.is_available()) else "cpu")
        content = torch.load(Path(checkpoint).resolve(strict=True), map_location="cpu", weights_only=True)
        saved_size = content.get("config", {}).get("model_size", "small")
        size = saved_size if model_size == "auto" else model_size
        self.model = (FastAndSlow_S_2 if size == "small" else FastAndSlow_B_2)()
        self.model.load_state_dict(content["model"], strict=True)
        self.model.to(self.device).eval()
        self.mode = mode
        self.batch_size = batch_size
        self.sample = sample
        self.encoder = ObservationEncoder()
        self.previous_intent = None
        self.last_agv_cong: Optional[np.ndarray] = None
        self.last_agv_wm_pred: Optional[np.ndarray] = None
        self.last_cong_step: int = -1
        self.last_infer_ms: float = 0.0
        self.step = 0

    def reset(self, seed: int = 0, keep_dist_cache: bool = False) -> None:
        import torch

        if keep_dist_cache and self.encoder.grid is not None:
            saved_cache = self.encoder.cache
            saved_bytes = self.encoder.cached_bytes
            self.encoder.reset()
            self.encoder.cache = saved_cache
            self.encoder.cached_bytes = saved_bytes
        else:
            self.encoder.reset()
        self.previous_intent = None
        self.last_agv_cong = None
        self.last_agv_wm_pred = None
        self.last_cong_step = -1
        self.last_infer_ms = 0.0
        self.step = 0
        torch.manual_seed(seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed(seed)

    def act_tokens(self, tokens: np.ndarray, return_probs: bool = False):
        import time
        import torch

        t0 = time.perf_counter()
        actions: List[int] = []
        probs_list = []
        intents = []
        congs = []
        pure_preds = []
        use_amp = self.device.type == "cuda"
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            for start in range(0, len(tokens), self.batch_size):
                idx = torch.as_tensor(
                    tokens[start : start + self.batch_size], dtype=torch.long, device=self.device
                )
                if self.mode == "fast" or self.step % 3 == 0:
                    result, probs = self.model.fast_inference(
                        idx, do_sample=self.sample, return_probs=True
                    )
                    probs = probs.float()
                else:
                    prev = (
                        None
                        if self.previous_intent is None
                        else self.previous_intent[start : start + len(idx)]
                    )
                    # Inline hybrid_forward so we simultaneously cache world-model congestion
                    # with ZERO extra Transformer passes!
                    if prev is not None:
                        positions = [130 + i * 10 for i in range(13)]
                        mask = idx[:, positions] != 66
                        idx_in = idx.clone()
                        idx_in[:, positions] = torch.where(mask, prev, idx[:, positions])
                    else:
                        idx_in = idx
                    world_logits, act_logits = self.model.hybrid_forward(idx_in)
                    wait_p, stall_r, dens = self.model.congestion_components_from_logits(
                        idx_in, world_logits, act_logits
                    )
                    congs.append(
                        (0.45 * wait_p + 0.35 * stall_r + 0.20 * dens)
                        .clamp(0.0, 1.0)
                        .float()
                        .cpu()
                        .numpy()
                    )
                    pure_preds.append(
                        (0.55 * wait_p + 0.45 * stall_r)
                        .clamp(0.0, 1.0)
                        .float()
                        .cpu()
                        .numpy()
                    )
                    _, intent = self.model.sample_dream(
                        world_logits, idx=idx_in, do_sample=self.sample
                    )
                    logits_5 = act_logits[:, -1, :5].float()
                    probs = torch.softmax(logits_5, dim=-1)
                    if self.sample:
                        result = torch.multinomial(probs, num_samples=1).squeeze(-1)
                    else:
                        result = probs.argmax(dim=-1)
                    intents.append(intent.reshape(len(idx), 13))
                actions.extend(result.reshape(-1).cpu().tolist())
                if return_probs:
                    probs_list.append(probs.cpu().numpy())
        self.previous_intent = torch.cat(intents) if intents else None
        if congs:
            self.last_agv_cong = np.concatenate(congs, axis=0).astype(np.float32)
            self.last_agv_wm_pred = np.concatenate(pure_preds, axis=0).astype(np.float32)
            self.last_cong_step = self.step
        self.step += 1
        self.last_infer_ms = (time.perf_counter() - t0) * 1000.0
        if return_probs:
            return actions, np.concatenate(probs_list, axis=0).astype(np.float32)
        return actions


class MAPFWorldRouter(BaseAGVRouter):
    """Wrapper around MAPF-World with 5-cell POGEMA padding, priority tokens, and CS-PIBT Safety Shield."""

    def __init__(
        self,
        checkpoint: str,
        device: str = "cuda",
        mode: str = "hybrid",
        model_size: str = "auto",
        batch_size: int = 256,
        use_priority_tokens: bool = True,
        safety_shield: str = "prob_pibt",  # "prob_pibt" (CS-PIBT) or "naive"
        stall_escape_threshold: int = 18,
    ):
        self.policy = _StandaloneWorldPolicy(
            checkpoint=checkpoint,
            device=device,
            mode=mode,
            model_size=model_size,
            batch_size=batch_size,
        )
        self.use_priority_tokens = use_priority_tokens
        self.safety_shield = safety_shield
        self.stall_escape_threshold = int(stall_escape_threshold)
        self.grid: Optional[np.ndarray] = None
        self.padded_grid: Optional[np.ndarray] = None
        self._bfs_dist_cache: Dict[Tuple[int, int], np.ndarray] = {}
        self.last_tokens: Optional[np.ndarray] = None
        self.aging_priorities: Optional[np.ndarray] = None
        self.stall_counters: Optional[np.ndarray] = None
        self.min_dist_to_target: Optional[np.ndarray] = None
        self.prev_targets: Optional[List[Tuple[int, int]]] = None
        self.rng = np.random.default_rng(0)
        # Fine-grained execution & latency diagnostics
        self.last_candidate_conflicts: int = 0
        self.last_shield_overrides: int = 0
        self.last_liveness_triggers: int = 0
        self.last_infer_ms: float = 0.0
        self.last_shield_ms: float = 0.0

    def reset(self, grid: np.ndarray, seed: int = 0) -> None:
        new_grid = np.asarray(grid, dtype=np.int8)
        same_grid = self.grid is not None and np.array_equal(new_grid, self.grid)
        self.grid = new_grid
        if not same_grid:
            self._bfs_dist_cache.clear()
        # MAPF-World ObservationEncoder requires a 5-cell obstacle border
        self.padded_grid = np.pad(self.grid, pad_width=5, mode="constant", constant_values=1)
        self.policy.reset(seed=seed, keep_dist_cache=same_grid)
        self.last_tokens = None
        self.aging_priorities = None
        self.stall_counters = None
        self.min_dist_to_target = None
        self.prev_targets = None
        self.rng = np.random.default_rng(seed)
        self.last_candidate_conflicts = 0
        self.last_shield_overrides = 0
        self.last_liveness_triggers = 0
        self.last_infer_ms = 0.0
        self.last_shield_ms = 0.0

    def _bfs_distance(self, target: Tuple[int, int]) -> np.ndarray:
        """Cached grid BFS distance map used solely by the rare stall-escape liveness safeguard."""
        if target in self._bfs_dist_cache:
            return self._bfs_dist_cache[target]
        assert self.grid is not None
        H, W = self.grid.shape
        dist = np.full((H, W), 10**6, dtype=np.int32)
        tx, ty = target
        if 0 <= tx < H and 0 <= ty < W and self.grid[tx, ty] == 0:
            dist[tx, ty] = 0
            q = deque([(tx, ty)])
            while q:
                x, y = q.popleft()
                d = dist[x, y] + 1
                for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < H and 0 <= ny < W and self.grid[nx, ny] == 0 and dist[nx, ny] > d:
                        dist[nx, ny] = d
                        q.append((nx, ny))
        self._bfs_dist_cache[target] = dist
        return dist

    def build_pogema_observations(
        self,
        positions: List[Tuple[int, int]],
        targets: List[Tuple[int, int]],
    ) -> List[dict]:
        assert self.padded_grid is not None
        return [
            {
                "global_obstacles": self.padded_grid,
                "global_xy": (pos[0] + 5, pos[1] + 5),
                "global_target_xy": (tgt[0] + 5, tgt[1] + 5),
            }
            for pos, tgt in zip(positions, targets)
        ]

    def _apply_prob_pibt_shield(
        self,
        positions: List[Tuple[int, int]],
        targets: List[Tuple[int, int]],
        probs: np.ndarray,
        priorities: Optional[List[float]] = None,
    ) -> List[int]:
        """Probability-Guided PIBT Safety Shield (CS-PIBT style).

        Ranks every AGV's 5 candidate moves strictly by MAPF-World's neural probability
        distribution (no BFS override), resolving vertex/edge-swap conflicts via
        priority inheritance so blocked vehicles take their next-best neural move
        instead of freezing both vehicles.
        """
        assert self.grid is not None
        n = len(positions)
        H, W = self.grid.shape

        if self.aging_priorities is None or len(self.aging_priorities) != n:
            self.aging_priorities = np.array([i * 1e-4 for i in range(n)], dtype=np.float64)
        for i in range(n):
            if positions[i] != targets[i]:
                self.aging_priorities[i] += 1.0
            else:
                self.aging_priorities[i] = i * 1e-4

        # Stall-aware liveness detector: strictly inactive (< threshold) during normal neural routing.
        # Only activates when an AGV fails to make strict BFS progress toward its target for
        # `stall_escape_threshold` consecutive ticks (breaking rare symmetric corridor livelocks).
        dist_maps: List[Optional[np.ndarray]] = [None] * n
        liveness_triggers = 0
        if self.stall_escape_threshold > 0:
            if (
                self.stall_counters is None
                or len(self.stall_counters) != n
                or self.min_dist_to_target is None
                or len(self.min_dist_to_target) != n
            ):
                self.stall_counters = np.zeros(n, dtype=np.int32)
                self.min_dist_to_target = np.full(n, 10**6, dtype=np.int32)
                self.prev_targets = None
            for i in range(n):
                if positions[i] == targets[i]:
                    self.stall_counters[i] = 0
                    self.min_dist_to_target[i] = 0
                else:
                    dm = self._bfs_distance(targets[i])
                    dist_maps[i] = dm
                    d_cur = int(dm[positions[i][0], positions[i][1]])
                    tgt_changed = self.prev_targets is None or self.prev_targets[i] != targets[i]
                    if tgt_changed or d_cur < int(self.min_dist_to_target[i]):
                        self.stall_counters[i] = 0
                        self.min_dist_to_target[i] = d_cur
                    else:
                        self.stall_counters[i] += 1
                    if int(self.stall_counters[i]) >= self.stall_escape_threshold:
                        liveness_triggers += 1
            self.prev_targets = list(targets)
        self.last_liveness_triggers = liveness_triggers

        def _stall_prio_boost(i: int) -> float:
            if self.stall_escape_threshold <= 0 or self.stall_counters is None:
                return 0.0
            st = int(self.stall_counters[i])
            if st < self.stall_escape_threshold:
                return 0.0
            return 2.5 * float(st - self.stall_escape_threshold + 1)

        if priorities is None:
            order = sorted(
                range(n),
                key=lambda i: (
                    0 if positions[i] != targets[i] else 1,
                    -(self.aging_priorities[i] + _stall_prio_boost(i)),
                ),
            )
        else:
            order = sorted(
                range(n),
                key=lambda i: (
                    0 if positions[i] != targets[i] else 1,
                    -(self.aging_priorities[i] + 3.0 * priorities[i] + _stall_prio_boost(i)),
                ),
            )

        pos_to_agent: Dict[Tuple[int, int], int] = {positions[i]: i for i in range(n)}
        occupied_next: Dict[Tuple[int, int], int] = {}
        assigned: List[Optional[Tuple[int, int]]] = [None] * n

        def pibt_neural_rec(agent_i: int, blocked_from: Optional[Tuple[int, int]] = None) -> bool:
            cx, cy = positions[agent_i]
            dm_i = dist_maps[agent_i]
            stalled_i = (
                self.stall_escape_threshold > 0
                and dm_i is not None
                and self.stall_counters is not None
                and int(self.stall_counters[agent_i]) >= self.stall_escape_threshold
            )
            alpha_i = (
                min(3.0, 0.5 * float(int(self.stall_counters[agent_i]) - self.stall_escape_threshold + 1))
                if stalled_i
                else 0.0
            )
            d_cur_i = int(dm_i[cx, cy]) if stalled_i else 0
            # Rank feasible actions strictly by MAPF-World neural probability
            # (augmented with gentle BFS liveness tie-breaker ONLY when genuinely stalled)
            candidates: List[Tuple[float, Tuple[int, int]]] = []
            for a_idx, (dx, dy) in enumerate(MOVES):
                nx, ny = cx + int(dx), cy + int(dy)
                if 0 <= nx < H and 0 <= ny < W and self.grid[nx, ny] == 0:
                    if blocked_from is not None and (nx, ny) == blocked_from:
                        continue
                    score = float(probs[agent_i, a_idx]) + float(self.rng.random()) * 1e-4
                    if stalled_i:
                        d_nxt = int(dm_i[nx, ny])
                        step_prog = max(-1, min(1, d_cur_i - d_nxt))
                        score += alpha_i * float(step_prog)
                        if nx == cx and ny == cy:
                            score -= 0.08 * alpha_i
                    candidates.append((-score, (nx, ny)))
            candidates.sort(key=lambda item: item[0])

            for _, nxt in candidates:
                if nxt in occupied_next:
                    continue
                other_at_nxt = pos_to_agent.get(nxt)
                if other_at_nxt is not None and other_at_nxt != agent_i:
                    if assigned[other_at_nxt] == (cx, cy):
                        continue

                occupied_next[nxt] = agent_i
                assigned[agent_i] = nxt

                if other_at_nxt is not None and other_at_nxt != agent_i and assigned[other_at_nxt] is None:
                    if not pibt_neural_rec(other_at_nxt, blocked_from=(cx, cy)):
                        del occupied_next[nxt]
                        assigned[agent_i] = None
                        continue
                return True

            if (cx, cy) not in occupied_next:
                occupied_next[(cx, cy)] = agent_i
                assigned[agent_i] = (cx, cy)
            return False

        for i in order:
            if assigned[i] is None:
                pibt_neural_rec(i)

        actions: List[int] = []
        for i in range(n):
            nxt = assigned[i] if assigned[i] is not None else positions[i]
            dx = nxt[0] - positions[i][0]
            dy = nxt[1] - positions[i][1]
            act_id = 0
            for idx, (mx, my) in enumerate(MOVES):
                if dx == int(mx) and dy == int(my):
                    act_id = idx
                    break
            actions.append(act_id)
        return actions

    @staticmethod
    def _count_candidate_conflicts(
        grid: np.ndarray,
        positions: List[Tuple[int, int]],
        raw_actions: List[int],
    ) -> int:
        """Count vertex, edge-swap, and obstacle conflicts in raw neural actions before shield."""
        H, W = grid.shape
        n = len(positions)
        prop: List[Tuple[int, int]] = []
        conflicts = 0
        for i, a in enumerate(raw_actions):
            dx, dy = MOVES[int(a)]
            nx, ny = positions[i][0] + int(dx), positions[i][1] + int(dy)
            if 0 <= nx < H and 0 <= ny < W and grid[nx, ny] == 0:
                prop.append((nx, ny))
            else:
                conflicts += 1
                prop.append(positions[i])
        # Edge-swap conflicts
        for i in range(n):
            if prop[i] == positions[i]:
                continue
            for j in range(i + 1, n):
                if prop[i] == positions[j] and prop[j] == positions[i]:
                    conflicts += 1
        # Vertex conflicts
        occ: Dict[Tuple[int, int], int] = {}
        for p in prop:
            occ[p] = occ.get(p, 0) + 1
        for cnt in occ.values():
            if cnt > 1:
                conflicts += cnt - 1
        return conflicts

    def act(
        self,
        positions: List[Tuple[int, int]],
        targets: List[Tuple[int, int]],
        priorities: Optional[List[float]] = None,
        agv_meta: Optional[List[dict]] = None,
    ) -> List[int]:
        import time

        assert self.grid is not None
        t_enc0 = time.perf_counter()
        obs = self.build_pogema_observations(positions, targets)
        meta = agv_meta if self.use_priority_tokens else None
        tokens = self.policy.encoder.encode(obs, agv_meta=meta)
        t_enc_ms = (time.perf_counter() - t_enc0) * 1000.0
        self.last_tokens = tokens

        if self.safety_shield == "prob_pibt":
            raw_actions, probs = self.policy.act_tokens(tokens, return_probs=True)
            self.last_infer_ms = t_enc_ms + self.policy.last_infer_ms
            self.last_candidate_conflicts = self._count_candidate_conflicts(
                self.grid, positions, raw_actions
            )
            t_sh0 = time.perf_counter()
            shielded = self._apply_prob_pibt_shield(positions, targets, probs, priorities=priorities)
            self.last_shield_ms = (time.perf_counter() - t_sh0) * 1000.0
            # Count how many AGVs differed from their raw top-1/sampled neural candidate
            top1_actions = probs.argmax(axis=-1).tolist()
            self.last_shield_overrides = sum(
                1 for a_raw, a_sh in zip(top1_actions, shielded) if int(a_raw) != int(a_sh)
            )
            return shielded
        raw_actions = self.policy.act_tokens(tokens, return_probs=False)
        self.last_infer_ms = t_enc_ms + self.policy.last_infer_ms
        self.last_candidate_conflicts = self._count_candidate_conflicts(
            self.grid, positions, raw_actions
        )
        self.last_shield_overrides = 0
        self.last_shield_ms = 0.0
        return raw_actions

    def get_pure_wm_prediction(
        self,
        positions: List[Tuple[int, int]],
        targets: List[Tuple[int, int]],
        machine_positions: List[Tuple[int, int]],
        agv_meta: Optional[List[dict]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        """Pure world-model future prediction readout (excludes current density terms).

        Returns:
            (agv_wm_pred, mach_wm_pred, cache_lag_steps)
        """
        import torch

        n = len(positions)
        n_m = len(machine_positions)
        if n == 0:
            return np.zeros(0, dtype=np.float32), np.zeros(n_m, dtype=np.float32), 0

        if self.policy.last_agv_wm_pred is not None and len(self.policy.last_agv_wm_pred) == n:
            agv_pred = self.policy.last_agv_wm_pred
            lag = max(0, (self.policy.step - 1) - self.policy.last_cong_step)
        else:
            if self.last_tokens is not None and len(self.last_tokens) == n:
                tokens = self.last_tokens
            else:
                obs = self.build_pogema_observations(positions, targets)
                meta = agv_meta if self.use_priority_tokens else None
                enc = self.policy.encoder
                saved_prev = None if enc.previous is None else enc.previous.copy()
                saved_hist = None if enc.history is None else enc.history.copy()
                saved_grid = None if enc.grid is None else enc.grid.copy()
                try:
                    tokens = enc.encode(obs, agv_meta=meta)
                finally:
                    enc.previous = saved_prev
                    enc.history = saved_hist
                    enc.grid = saved_grid
            idx = torch.as_tensor(tokens, dtype=torch.long, device=self.policy.device)
            use_amp = self.policy.device.type == "cuda"
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                w_logits, a_logits = self.policy.model.hybrid_forward(idx)
                agv_pred = (
                    self.policy.model.pure_wm_congestion_from_logits(idx, w_logits, a_logits)
                    .float()
                    .cpu()
                    .numpy()
                )
            self.policy.last_agv_wm_pred = agv_pred.astype(np.float32)
            self.policy.last_cong_step = max(0, self.policy.step - 1)
            lag = 0

        pos_arr = np.asarray(positions, dtype=np.int32)
        mach_pred = np.zeros(n_m, dtype=np.float32)
        for m_idx, mp in enumerate(machine_positions):
            d = np.abs(pos_arr - np.asarray(mp, dtype=np.int32)).sum(axis=1)
            near = d <= 5
            if np.any(near):
                # Pure average of predicted risk among nearby AGVs (no density count term!)
                mach_pred[m_idx] = float(np.mean(agv_pred[near]))
        return agv_pred.astype(np.float32), mach_pred.astype(np.float32), lag

    def estimate_congestion(
        self,
        positions: List[Tuple[int, int]],
        targets: List[Tuple[int, int]],
        machine_positions: List[Tuple[int, int]],
        horizon: int = 1,
        agv_meta: Optional[List[dict]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Zero-overhead world-model congestion readout (reuses cached half_dream logits).

        When lower-level `half_dream` has already computed `last_agv_cong`, reuses it
        directly in <0.5 ms with zero redundant Transformer passes. Falls back to a
        single bfloat16 1-step world-head query only on tick 0 or fast-only mode.
        """
        import torch

        n = len(positions)
        n_m = len(machine_positions)
        if n == 0:
            return np.zeros(0, dtype=np.float32), np.zeros(n_m, dtype=np.float32)

        if self.policy.last_agv_cong is not None and len(self.policy.last_agv_cong) == n:
            agv_cong = self.policy.last_agv_cong
        else:
            if self.last_tokens is not None and len(self.last_tokens) == n:
                tokens = self.last_tokens
            else:
                obs = self.build_pogema_observations(positions, targets)
                meta = agv_meta if self.use_priority_tokens else None
                enc = self.policy.encoder
                saved_prev = None if enc.previous is None else enc.previous.copy()
                saved_hist = None if enc.history is None else enc.history.copy()
                saved_grid = None if enc.grid is None else enc.grid.copy()
                try:
                    tokens = enc.encode(obs, agv_meta=meta)
                finally:
                    enc.previous = saved_prev
                    enc.history = saved_hist
                    enc.grid = saved_grid
            idx = torch.as_tensor(tokens, dtype=torch.long, device=self.policy.device)
            use_amp = self.policy.device.type == "cuda"
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                agv_cong = (
                    self.policy.model.predict_congestion(idx, horizon=1).float().cpu().numpy()
                )
            self.policy.last_agv_cong = agv_cong.astype(np.float32)

        pos_arr = np.asarray(positions, dtype=np.int32)
        mach_cong = np.zeros(n_m, dtype=np.float32)
        for m_idx, mp in enumerate(machine_positions):
            d = np.abs(pos_arr - np.asarray(mp, dtype=np.int32)).sum(axis=1)
            near = d <= 5
            if np.any(near):
                mach_cong[m_idx] = float(
                    np.clip(0.6 * np.mean(agv_cong[near]) + 0.4 * min(1.0, np.sum(near) / 4.0), 0.0, 1.0)
                )
        return agv_cong.astype(np.float32), mach_cong.astype(np.float32)

    def rollout_horizon_batch(
        self,
        positions_batch: List[List[Tuple[int, int]]],
        targets_batch: List[List[Tuple[int, int]]],
        priorities_batch: Optional[List[List[float]]] = None,
        agv_meta_batch: Optional[List[List[dict]]] = None,
        focal_agv_batch: Optional[List[int]] = None,
        frozen_mask_batch: Optional[List[List[bool]]] = None,
        horizon: int = 6,
        next_targets_batch: Optional[List[List[Optional[Tuple[int, int]]]]] = None,
    ) -> List[RolloutBranchSummary]:
        """Batched GPU MAPF-World H-tick imagination rollout across K candidate branches.

        Runs all K branches in a single batched Transformer pass per horizon step (Fast
        action head + Slow world-model congestion head + CS-PIBT conflict shield) while
        strictly preserving the live encoder & aging state via snapshot restoration.
        """
        import time
        import torch

        assert self.grid is not None
        K = len(positions_batch)
        if K == 0:
            return []
        H_steps = max(1, int(horizon))
        t0 = time.perf_counter()

        enc = self.policy.encoder
        saved_prev = None if enc.previous is None else enc.previous.copy()
        saved_hist = None if enc.history is None else enc.history.copy()
        saved_grid = None if enc.grid is None else enc.grid.copy()
        saved_aging = None if self.aging_priorities is None else self.aging_priorities.copy()
        saved_stalls = None if self.stall_counters is None else self.stall_counters.copy()
        saved_mindist = None if self.min_dist_to_target is None else self.min_dist_to_target.copy()
        saved_prev_tgts = None if self.prev_targets is None else list(self.prev_targets)
        saved_liveness = self.last_liveness_triggers
        saved_rng = self.rng.bit_generator.state
        saved_step = self.policy.step
        saved_last_tokens = self.last_tokens

        sim_pos_all = [list(p) for p in positions_batch]
        sim_tgt_all = [list(t) for t in targets_batch]
        sim_nxt_all = [
            [None] * len(p) if next_targets_batch is None else list(next_targets_batch[b])
            for b, p in enumerate(positions_batch)
        ]
        moved_all = [[0] * len(p) for p in positions_batch]
        waits_all = [[0] * len(p) for p in positions_batch]
        picked_all = [[-1] * len(p) for p in positions_batch]
        arrived_all = [[-1] * len(p) for p in positions_batch]
        risk_accum = [0.0] * K
        branch_agings = [
            None if saved_aging is None else saved_aging.copy() for _ in range(K)
        ]
        branch_stalls = [
            None if saved_stalls is None else saved_stalls.copy() for _ in range(K)
        ]
        branch_mindists = [
            None if saved_mindist is None else saved_mindist.copy() for _ in range(K)
        ]
        branch_prev_tgts = [
            None if saved_prev_tgts is None else list(saved_prev_tgts) for _ in range(K)
        ]
        # Reuse live encoder history only when branch positions are adjacent (<=1 cell)
        # to `saved_prev`; deeper Ply-2 imagined states start cleanly with fresh history.
        branch_prevs = []
        branch_hists = []
        for b in range(K):
            can_reuse = False
            if saved_prev is not None and len(saved_prev) == len(sim_pos_all[b]):
                cur_xy = np.asarray([(p[0] + 5, p[1] + 5) for p in sim_pos_all[b]], dtype=np.int32)
                max_step = int(np.abs(cur_xy - saved_prev).sum(axis=1).max()) if len(cur_xy) else 0
                can_reuse = max_step <= 1
            if can_reuse:
                branch_prevs.append(saved_prev.copy())
                branch_hists.append(None if saved_hist is None else saved_hist.copy())
            else:
                branch_prevs.append(None)
                branch_hists.append(None)

        try:
            use_amp = self.policy.device.type == "cuda"
            for h_idx in range(H_steps):
                token_chunks: List[np.ndarray] = []
                offsets: List[Tuple[int, int]] = []
                cur_off = 0
                for b in range(K):
                    n_b = len(sim_pos_all[b])
                    enc.previous = branch_prevs[b]
                    enc.history = branch_hists[b]
                    enc.grid = None if branch_prevs[b] is None else (None if saved_grid is None else saved_grid.copy())
                    obs = self.build_pogema_observations(sim_pos_all[b], sim_tgt_all[b])
                    meta = (
                        None
                        if (not self.use_priority_tokens or agv_meta_batch is None)
                        else agv_meta_batch[b]
                    )
                    toks = enc.encode(obs, agv_meta=meta)
                    branch_prevs[b] = None if enc.previous is None else enc.previous.copy()
                    branch_hists[b] = None if enc.history is None else enc.history.copy()
                    token_chunks.append(toks)
                    offsets.append((cur_off, cur_off + n_b))
                    cur_off += n_b

                all_tokens = np.concatenate(token_chunks, axis=0)
                # Batched GPU forward: run full hybrid Fast+Slow World Head on step 0 to
                # extract multi-step world congestion risk, then Fast Action Head on steps 1..H-1
                # (2x faster GPU rollout with full Slow-Head readout).
                probs_chunks: List[np.ndarray] = []
                wm_risk_chunks: List[np.ndarray] = []
                bs = self.policy.batch_size
                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    for s_i in range(0, len(all_tokens), bs):
                        batch_idx = torch.as_tensor(
                            all_tokens[s_i : s_i + bs], dtype=torch.long, device=self.policy.device
                        )
                        if h_idx == 0:
                            w_logits, a_logits = self.policy.model.hybrid_forward(batch_idx)
                            p_act = torch.softmax(a_logits[:, -1, :5].float(), dim=-1).cpu().numpy()
                            r_wm = (
                                self.policy.model.pure_wm_congestion_from_logits(batch_idx, w_logits, a_logits)
                                .float()
                                .cpu()
                                .numpy()
                            )
                        else:
                            _, p_t = self.policy.model.fast_inference(
                                batch_idx, do_sample=False, return_probs=True
                            )
                            p_act = p_t.float().cpu().numpy()
                            r_wm = np.zeros(len(batch_idx), dtype=np.float32)
                        probs_chunks.append(p_act)
                        wm_risk_chunks.append(r_wm)

                all_probs = np.concatenate(probs_chunks, axis=0)
                all_risks = np.concatenate(wm_risk_chunks, axis=0)

                for b in range(K):
                    st, ed = offsets[b]
                    probs_b = all_probs[st:ed].copy()
                    if h_idx == 0:
                        risk_b = all_risks[st:ed]
                        risk_accum[b] = float(np.mean(risk_b)) if len(risk_b) else 0.0
                    frozen = None if frozen_mask_batch is None else frozen_mask_batch[b]
                    if frozen is not None:
                        for i, is_frz in enumerate(frozen):
                            if is_frz:
                                probs_b[i] = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

                    self.aging_priorities = branch_agings[b]
                    self.stall_counters = branch_stalls[b]
                    self.min_dist_to_target = branch_mindists[b]
                    self.prev_targets = branch_prev_tgts[b]
                    prios_b = None if priorities_batch is None else priorities_batch[b]
                    acts_b = self._apply_prob_pibt_shield(
                        sim_pos_all[b], sim_tgt_all[b], probs_b, priorities=prios_b
                    )
                    branch_agings[b] = None if self.aging_priorities is None else self.aging_priorities.copy()
                    branch_stalls[b] = None if self.stall_counters is None else self.stall_counters.copy()
                    branch_mindists[b] = None if self.min_dist_to_target is None else self.min_dist_to_target.copy()
                    branch_prev_tgts[b] = None if self.prev_targets is None else list(self.prev_targets)

                    nxt_pos = []
                    for i, a in enumerate(acts_b):
                        if frozen is not None and frozen[i]:
                            nxt_pos.append(sim_pos_all[b][i])
                            continue
                        dx, dy = MOVES[int(a)]
                        np_i = (sim_pos_all[b][i][0] + int(dx), sim_pos_all[b][i][1] + int(dy))
                        if np_i != sim_pos_all[b][i]:
                            moved_all[b][i] += 1
                        elif sim_pos_all[b][i] != sim_tgt_all[b][i]:
                            waits_all[b][i] += 1
                        # Two-leg transport transition: switch TO_PICKUP -> TO_DROPOFF immediately on arrival
                        if np_i == sim_tgt_all[b][i]:
                            if sim_nxt_all[b][i] is not None:
                                picked_all[b][i] = h_idx + 1
                                sim_tgt_all[b][i] = sim_nxt_all[b][i]
                                sim_nxt_all[b][i] = None
                            elif arrived_all[b][i] < 0:
                                arrived_all[b][i] = h_idx + 1
                        nxt_pos.append(np_i)
                    sim_pos_all[b] = nxt_pos
        finally:
            enc.previous = saved_prev
            enc.history = saved_hist
            enc.grid = saved_grid
            self.aging_priorities = saved_aging
            self.stall_counters = saved_stalls
            self.min_dist_to_target = saved_mindist
            self.prev_targets = saved_prev_tgts
            self.last_liveness_triggers = saved_liveness
            self.rng.bit_generator.state = saved_rng
            self.policy.step = saved_step
            self.last_tokens = saved_last_tokens

        total_ms = (time.perf_counter() - t0) * 1000.0
        results: List[RolloutBranchSummary] = []
        for b in range(K):
            n_b = len(sim_pos_all[b])
            focal = -1 if focal_agv_batch is None else int(focal_agv_batch[b])
            results.append(
                RolloutBranchSummary(
                    final_positions=sim_pos_all[b],
                    moved_ticks=moved_all[b],
                    wait_ticks_per_agv=waits_all[b],
                    total_wait_ticks=int(sum(waits_all[b])),
                    focal_wait_ticks=int(waits_all[b][focal]) if 0 <= focal < n_b else 0,
                    wm_pred_risk=risk_accum[b],
                    infer_ms=total_ms / K,
                    picked_up_ticks=picked_all[b],
                    arrived_final_ticks=arrived_all[b],
                )
            )
        return results

    def predict_branch_spatial_risks(
        self,
        positions_batch: List[List[Tuple[int, int]]],
        targets_batch: List[List[Tuple[int, int]]],
        agv_meta_batch: Optional[List[List[dict]]] = None,
    ) -> List[np.ndarray]:
        """Single-pass batched GPU MAPF-World Slow-Head spatial congestion readout across K branches.

        Returns per-AGV predicted future congestion/stall risk vectors `r_b in [0, 1]^{N_agv}`
        with strict encoder snapshot restoration (100% side-effect-free, ~5 ms for K=4 branches).
        """
        import torch

        assert self.grid is not None
        K = len(positions_batch)
        if K == 0:
            return []

        enc = self.policy.encoder
        saved_prev = None if enc.previous is None else enc.previous.copy()
        saved_hist = None if enc.history is None else enc.history.copy()
        saved_grid = None if enc.grid is None else enc.grid.copy()

        try:
            token_chunks: List[np.ndarray] = []
            offsets: List[Tuple[int, int]] = []
            cur_off = 0
            for b in range(K):
                n_b = len(positions_batch[b])
                can_reuse = False
                if saved_prev is not None and len(saved_prev) == n_b:
                    cur_xy = np.asarray([(p[0] + 5, p[1] + 5) for p in positions_batch[b]], dtype=np.int32)
                    max_step = int(np.abs(cur_xy - saved_prev).sum(axis=1).max()) if len(cur_xy) else 0
                    can_reuse = max_step <= 1
                enc.previous = saved_prev.copy() if can_reuse else None
                enc.history = (None if saved_hist is None else saved_hist.copy()) if can_reuse else None
                enc.grid = (None if saved_grid is None else saved_grid.copy()) if can_reuse else None
                obs = self.build_pogema_observations(positions_batch[b], targets_batch[b])
                meta = None if (not self.use_priority_tokens or agv_meta_batch is None) else agv_meta_batch[b]
                toks = enc.encode(obs, agv_meta=meta)
                token_chunks.append(toks)
                offsets.append((cur_off, cur_off + n_b))
                cur_off += n_b

            all_tokens = np.concatenate(token_chunks, axis=0)
            risk_chunks: List[np.ndarray] = []
            bs = self.policy.batch_size
            use_amp = self.policy.device.type == "cuda"
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                for s_i in range(0, len(all_tokens), bs):
                    batch_idx = torch.as_tensor(
                        all_tokens[s_i : s_i + bs], dtype=torch.long, device=self.policy.device
                    )
                    w_logits, a_logits = self.policy.model.hybrid_forward(batch_idx)
                    r_wm = (
                        self.policy.model.pure_wm_congestion_from_logits(batch_idx, w_logits, a_logits)
                        .float()
                        .cpu()
                        .numpy()
                    )
                    risk_chunks.append(r_wm)
            all_risks = np.concatenate(risk_chunks, axis=0).astype(np.float32)
            return [all_risks[st:ed].copy() for st, ed in offsets]
        finally:
            enc.previous = saved_prev
            enc.history = saved_hist
            enc.grid = saved_grid

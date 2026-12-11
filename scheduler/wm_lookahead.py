"""World-Model-Driven Online Lookahead & Depth-Limited Neural MCTS Engine
for Green Dynamic FJSP-AGV-C Rescheduling.

Implements Section 4 of the Stage 2 specification:
  1. Prior Pruning: Preference-conditioned MO-HGNN-PPO prunes the large mixed
     (Dispatch + Charge) action space to Top-K candidates while safeguarding
     mandatory low-SoC charging options.
  2. Batched World-Model Imagination Rollout: Forks K lightweight environment
     snapshots and invokes `router.rollout_horizon_batch(..., horizon=H)` so all
     K branches are predicted in parallel (capturing multi-AGV externality
     congestion, travel energy, and charging bay queuing).
  3. Event-Triggered Adaptive Budget + Depth-Limited PUCT Neural MCTS:
     Under steady low-risk states, executes fast mode; upon dynamic disruptions
     (machine breakdowns, urgent rush orders, low fleet SoC, or high policy
     entropy), activates deeper world-model tree search with 2D Vector Critic
     truncation.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from env.dfjsp_agv_env import DFJSPAGVEnv
from env.routers import RolloutBranchSummary
from scheduler.mo_hgnn_ppo import (
    MOPPOConfig,
    PreferenceMOActorCritic,
    estimate_time_and_energy_lb,
    extract_tripartite_graph_state,
    preference_green_teacher,
)


@dataclass
class LookaheadConfig:
    top_k: int = 5
    rollout_horizon: int = 8
    search_depth: int = 1  # 0=Policy-Only, 1=Batched 1-ply WM Rollout, >=2=Depth-Limited WM-MCTS
    mcts_simulations: int = 10
    c_puct: float = 1.25
    gamma: float = 0.99
    # Adaptive event-triggered search parameters
    adaptive_trigger: bool = True
    adaptive_d2_on_disruption: bool = False  # Escalate to 2-ply Beam search right after disruptions
    disruption_window: int = 10
    entropy_trigger_thresh: float = 0.65
    congestion_trigger_thresh: float = 0.15
    # Two-scale spatial world-model lookahead parameters:
    # Single-pass batched GPU MAPF-World Slow-Head spatial risk field -> causal macro discrete-event rollout
    use_two_scale_macro: bool = True
    use_wm_spatial_macro: bool = True  # Use single-pass spatial WM risk field directly inside macro rollout
    use_wm_risk: bool = True           # Set False for the non-WM `Macro_BFS_Only` ablation
    wm_k_agv: float = 0.25             # Calibrated per-AGV Slow-Head travel inflation coefficient
    wm_k_port: float = 0.15            # Calibrated per-port local congestion inflation coefficient
    z_time: float = 10.0
    z_eng: float = 80.0
    alpha_tard: float = 0.04
    alpha_flow: float = 0.0
    focal_loss_coef: float = 0.12     # Used only in legacy H-tick micro rollout mode
    ext_wait_coef: float = 0.030      # Used only in legacy H-tick micro rollout mode
    wm_risk_coef: float = 0.25        # Used only in legacy H-tick micro rollout mode
    charger_queue_coef: float = 0.08  # Used only in legacy H-tick micro rollout mode
    macro_viol_coef: float = 0.18     # Macro-rollout predicted low-battery safety violation penalty
    prior_tie_coef: float = 0.20      # RL policy log-prior anchor
    critic_bootstrap_weight: float = 0.0


@dataclass
class LookaheadDiagnostics:
    num_decisions: int = 0
    num_lookahead_calls: int = 0
    num_mcts_calls: int = 0
    num_policy_overrides: int = 0
    decision_times_ms: List[float] = field(default_factory=list)

    @property
    def mean_decision_ms(self) -> float:
        return float(np.mean(self.decision_times_ms)) if self.decision_times_ms else 0.0

    @property
    def p95_decision_ms(self) -> float:
        return float(np.percentile(self.decision_times_ms, 95)) if self.decision_times_ms else 0.0

    @property
    def override_rate(self) -> float:
        return self.num_policy_overrides / max(1, self.num_decisions)

    @property
    def trigger_rate(self) -> float:
        return self.num_lookahead_calls / max(1, self.num_decisions)


class _MCTSNode:
    """Lightweight tree node for depth-limited PUCT search in imagined space."""

    __slots__ = ("env", "feasible", "cand_indices", "priors", "N", "W", "children", "expanded")

    def __init__(self, env: DFJSPAGVEnv):
        self.env = env
        self.feasible: List[Tuple] = []
        self.cand_indices: List[int] = []
        self.priors: np.ndarray = np.zeros(0, dtype=np.float32)
        self.N: np.ndarray = np.zeros(0, dtype=np.int32)
        self.W: np.ndarray = np.zeros((0, 2), dtype=np.float64)  # Cumulative 2D vector value
        self.children: Dict[int, Tuple[_MCTSNode, np.ndarray]] = {}
        self.expanded: bool = False


class WMLookaheadScheduler:
    """Online World-Model Lookahead & Adaptive Neural MCTS Scheduler."""

    def __init__(
        self,
        model: PreferenceMOActorCritic,
        cfg: Optional[LookaheadConfig] = None,
        device: str = "cuda",
    ):
        self.model = model
        self.cfg = cfg if cfg is not None else LookaheadConfig()
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()
        self.diag = LookaheadDiagnostics()

    def reset_diagnostics(self) -> None:
        self.diag = LookaheadDiagnostics()

    @staticmethod
    def _extract_router_inputs(
        env: DFJSPAGVEnv,
    ) -> Tuple[
        List[Tuple[int, int]],
        List[Tuple[int, int]],
        List[float],
        List[dict],
        List[bool],
        List[Optional[Tuple[int, int]]],
    ]:
        positions = [a.pos for a in env.agvs]
        targets = [a.pos if a.mode == "CHARGING" else a.target for a in env.agvs]
        next_targets: List[Optional[Tuple[int, int]]] = [
            env.machines[a.dst_machine].pos
            if (a.mode == "TO_PICKUP" and a.dst_machine is not None)
            else None
            for a in env.agvs
        ]
        frozen = [a.mode == "CHARGING" for a in env.agvs]
        priorities: List[float] = []
        for a in env.agvs:
            if a.mode == "CHARGING":
                priorities.append(0.05)
            elif a.mode == "TO_CHARGE":
                priorities.append(2.5 + max(0.0, 1.0 - a.soc) * 2.0)
            elif a.job_id is not None:
                priorities.append(env.jobs[a.job_id].spec.priority + (1.0 if a.loaded else 0.5))
            else:
                priorities.append(0.1)
        meta = env.get_agv_meta()
        return positions, targets, priorities, meta, frozen, next_targets

    @staticmethod
    def _focal_agv_of_action(act: Tuple) -> int:
        if len(act) == 3 and act[0] == "CHG":
            return int(act[1])
        if len(act) == 5 and act[0] == "DISP":
            return int(act[4])
        return int(act[3])

    def _select_top_k_indices(
        self, env: DFJSPAGVEnv, feasible: List[Tuple], probs: np.ndarray, k: int
    ) -> List[int]:
        n = len(feasible)
        if n <= k:
            return list(range(n))
        ranked = np.argsort(-probs).tolist()
        selected = ranked[:k]

        # Safeguard: ensure a charging option is considered only if an IDLE AGV is genuinely below battery_warn
        # and the policy assigned nontrivial probability (prevents premature CHG spam)
        has_low_soc = any(a.mode == "IDLE" and a.soc < env.cfg.battery_warn for a in env.agvs)
        if has_low_soc and not any(len(feasible[i]) == 3 and feasible[i][0] == "CHG" for i in selected):
            chg_ranked = [
                i for i in ranked
                if len(feasible[i]) == 3 and feasible[i][0] == "CHG" and float(probs[i]) >= 0.05
            ]
            if chg_ranked:
                selected[-1] = chg_ranked[0]
        return selected

    def _is_high_risk_state(self, env: DFJSPAGVEnv, probs: np.ndarray) -> bool:
        """Event-triggered risk detector deciding whether to invoke deep WM lookahead."""
        if (env.tick - env.last_disruption_tick) <= self.cfg.disruption_window:
            return True
        # Trigger on genuinely endangered IDLE AGVs (ignore AGVs already charging or en-route to charger)
        if any(a.mode == "IDLE" and a.soc < env.cfg.battery_safe + 0.10 for a in env.agvs):
            return True
        # Recent fleet congestion check
        waits = [float(np.mean(a.recent_waits)) for a in env.agvs if a.recent_waits]
        if waits and float(np.mean(waits)) >= self.cfg.congestion_trigger_thresh:
            return True
        # Normalized policy entropy (high uncertainty => lookahead has highest value)
        n = len(probs)
        if n > 1:
            p = np.clip(probs, 1e-8, 1.0)
            ent = float(-np.sum(p * np.log(p)) / math.log(n))
            if ent >= self.cfg.entropy_trigger_thresh:
                return True
        return False

    @staticmethod
    def _branch_potential(env: DFJSPAGVEnv) -> Tuple[float, float, float, float]:
        """Symmetric post-rollout physical potential (C_lb, Wtard_lb, Flow_lb, E_lb).

        Crucially accounts for unavoidable travel time & travel/processing energy for BOTH
        dispatched AND undispatched operations so dispatching a critical-path / rush job
        never suffers a spurious jump in `dC` or `dE` relative to leaving it unassigned.
        Also accounts for committed remaining charging-loss energy for `TO_CHARGE`/`CHARGING` AGVs.
        """
        if env.is_done():
            m = env.get_metrics()
            c_fin = float(m["makespan"])
            return c_fin, float(m["weighted_tardiness"]), c_fin, float(m["total_energy"])

        t = float(env.tick)
        cfg = env.cfg
        scale = float(cfg.battery_energy_scale)
        e_drain = float(cfg.agv_empty_drain)
        l_drain = float(cfg.agv_load_drain)

        # 1. Machine committed workload & running/queued maps
        m_load = [float(m.remaining_proc + m.breakdown_remaining) for m in env.machines]
        running_rem: Dict[Tuple[int, int], Tuple[int, float]] = {}
        queued_wait: Dict[Tuple[int, int], Tuple[int, float]] = {}
        for m in env.machines:
            if m.current_op is not None:
                running_rem[m.current_op] = (m.machine_id, float(m.remaining_proc + m.breakdown_remaining))
            acc_w = float(m.remaining_proc + m.breakdown_remaining)
            for qj, qo in m.in_buffer:
                pt = float(env.jobs[qj].spec.operations[qo].eligible_machines[m.machine_id])
                queued_wait[(qj, qo)] = (m.machine_id, acc_w)
                acc_w += pt
            m_load[m.machine_id] = acc_w

        # 2. In-transit AGVs (exact post-MAPF-World-rollout positions) & committed charging loss
        in_transit_info: Dict[Tuple[int, int], Tuple[int, float, float]] = {}
        idle_agv_positions: List[Tuple[int, int]] = []
        rem_chg_loss = 0.0
        loss_factor = ((1.0 - cfg.charge_efficiency) / max(1e-6, cfg.charge_efficiency)) * scale
        target_cap = min(cfg.battery_max, cfg.battery_target_charge)

        for agv in env.agvs:
            if agv.mode == "IDLE":
                idle_agv_positions.append(agv.pos)
            elif agv.mode in ("TO_CHARGE", "CHARGING"):
                rem_chg_loss += loss_factor * max(0.0, target_cap - agv.soc)
                if agv.mode == "TO_CHARGE":
                    d_c = float(env.distance_between(agv.pos, agv.target))
                    rem_chg_loss += d_c * e_drain * scale
            elif (
                agv.mode in ("TO_PICKUP", "TO_DROPOFF")
                and agv.job_id is not None
                and agv.op_idx is not None
                and agv.dst_machine is not None
            ):
                d_leg1 = float(env.distance_between(agv.pos, agv.target))
                if agv.mode == "TO_PICKUP":
                    dst_pos = env.machines[agv.dst_machine].pos
                    d_leg2 = float(env.distance_between(agv.target, dst_pos))
                    d_rem = d_leg1 + d_leg2
                    e_tr = (d_leg1 * e_drain + d_leg2 * l_drain) * scale
                else:
                    d_rem = d_leg1
                    e_tr = d_leg1 * l_drain * scale
                pt = float(env.jobs[agv.job_id].spec.operations[agv.op_idx].eligible_machines[agv.dst_machine])
                # Record queue ahead on dst_machine BEFORE adding this op's pt
                in_transit_info[(agv.job_id, agv.op_idx)] = (agv.dst_machine, d_rem, e_tr)
                m_load[agv.dst_machine] += pt

        # 3. Symmetric per-job completion & energy lower bounds
        max_lb = t + (max(m_load) if m_load else 0.0)
        wtard_lb = 0.0
        rem_proc_and_tr_eng = 0.0
        job_lbs: List[float] = []

        for jr in env.jobs.values():
            if jr.finished:
                j_end = float(jr.completion_tick)
                job_lbs.append(j_end)
                wtard_lb += jr.spec.priority * max(0.0, j_end - float(jr.spec.due_date))
                continue

            rem_w = 0.0
            src_pos = jr.current_loc_pos
            for oidx in range(jr.completed_ops, len(jr.spec.operations)):
                op = jr.spec.operations[oidx]
                key = (jr.spec.job_id, oidx)
                if key in running_rem:
                    mid, r_t = running_rem[key]
                    rem_w += r_t
                    rem_proc_and_tr_eng += float(env.machines[mid].remaining_proc) * env.machines[mid].proc_power
                elif key in queued_wait:
                    mid, w_ahead = queued_wait[key]
                    pt = float(op.eligible_machines[mid])
                    rem_w += w_ahead + pt
                    rem_proc_and_tr_eng += pt * env.machines[mid].proc_power
                elif key in in_transit_info:
                    mid, d_rem, e_tr = in_transit_info[key]
                    pt = float(op.eligible_machines[mid])
                    q_before = max(0.0, m_load[mid] - pt)
                    rem_w += max(d_rem, q_before) + pt
                    rem_proc_and_tr_eng += pt * env.machines[mid].proc_power + e_tr
                elif oidx == jr.next_op_to_dispatch:
                    # Symmetric unavoidable travel + processing LB for next undispatched op
                    d_pick_lb = (
                        min(float(env.distance_between(vp, src_pos)) for vp in idle_agv_positions)
                        if idle_agv_positions
                        else 6.0
                    )
                    best_t_op = min(
                        float(env.distance_between(src_pos, env.machines[mid].pos)) + float(pt)
                        for mid, pt in op.eligible_machines.items()
                    )
                    best_e_op = min(
                        float(env.distance_between(src_pos, env.machines[mid].pos)) * l_drain * scale
                        + float(pt) * env.machines[mid].proc_power
                        for mid, pt in op.eligible_machines.items()
                    )
                    rem_w += d_pick_lb + best_t_op
                    rem_proc_and_tr_eng += d_pick_lb * e_drain * scale + best_e_op
                else:
                    rem_w += float(min(op.eligible_machines.values()))
                    rem_proc_and_tr_eng += float(
                        min(pt * env.machines[mid].proc_power for mid, pt in op.eligible_machines.items())
                    )

            job_lb = max(t, float(jr.spec.release_time)) + rem_w
            job_lbs.append(job_lb)
            if job_lb > max_lb:
                max_lb = job_lb
            wtard_lb += jr.spec.priority * max(0.0, job_lb - float(jr.spec.due_date))

        # 4. Consumed + remaining idle + committed charging loss energy
        e_consumed = (
            sum(m.proc_energy + m.idle_energy for m in env.machines)
            + sum(a.move_energy + a.charge_loss_energy for a in env.agvs)
        )
        rem_horizon = max(0.0, max_lb - t)
        rem_idle_eng = sum(
            max(0.0, rem_horizon - m_load[m.machine_id]) * m.idle_power
            for m in env.machines
        )
        flow_lb = float(np.mean(job_lbs)) if job_lbs else max_lb
        e_total_lb = float(e_consumed + rem_proc_and_tr_eng + rem_idle_eng + rem_chg_loss)
        return float(max_lb), float(wtard_lb), flow_lb, e_total_lb

    @staticmethod
    def _advance_branch_with_rollout_summary(
        b_env: DFJSPAGVEnv,
        summary: RolloutBranchSummary,
        horizon: int,
    ) -> float:
        """Fast deterministic physics projection on a cloned branch using WM rollout summary.

        Applies the H-tick imagined multi-AGV motion/congestion/energy from `summary`,
        advances machine processing & charger replenishment by H ticks, and returns
        the estimated charger queue wait penalty incurred during the horizon.
        """
        H = max(1, int(horizon))
        cfg = b_env.cfg
        b_env.tick += H
        est_chg_wait = 0.0

        # 1. Advance existing machine processing & idle energy by H ticks first
        # (newly dropped-off jobs arriving at tick `arr_t <= H` get exact remaining `H - arr_t` ticks below)
        for m in b_env.machines:
            rem_h = H
            if m.breakdown_remaining > 0:
                used = min(rem_h, m.breakdown_remaining)
                m.breakdown_remaining -= used
                rem_h -= used
            while rem_h > 0:
                if m.current_op is None and m.in_buffer:
                    jid, oidx = m.in_buffer.pop(0)
                    m.current_op = (jid, oidx)
                    m.remaining_proc = b_env.jobs[jid].spec.operations[oidx].eligible_machines[m.machine_id]
                if m.current_op is not None:
                    step_p = min(rem_h, m.remaining_proc)
                    m.remaining_proc -= step_p
                    m.busy_ticks += step_p
                    m.proc_energy += step_p * m.proc_power
                    rem_h -= step_p
                    if m.remaining_proc <= 0:
                        jid, oidx = m.current_op
                        m.current_op = None
                        jr = b_env.jobs[jid]
                        jr.completed_ops += 1
                        if jr.completed_ops >= len(jr.spec.operations):
                            jr.finished = True
                            jr.completion_tick = b_env.tick - rem_h
                        else:
                            m.out_buffer.append((jid, oidx))
                            jr.ready_for_pickup = True
                else:
                    m.idle_ticks += rem_h
                    m.idle_energy += rem_h * m.idle_power
                    rem_h = 0

        # 2. Advance AGV positions, two-leg pickup/dropoff transitions, battery/energy & charging
        for i, agv in enumerate(b_env.agvs):
            if agv.mode == "CHARGING":
                assert agv.charger_id is not None
                chg = b_env.chargers[agv.charger_id]
                target_cap = min(cfg.battery_max, cfg.battery_target_charge)
                gain = min(max(0.0, target_cap - agv.soc), chg.charge_rate * H)
                agv.soc = min(cfg.battery_max, agv.soc + gain)
                if gain > 0.0:
                    agv.charge_loss_energy += (
                        ((1.0 - cfg.charge_efficiency) / max(1e-6, cfg.charge_efficiency))
                        * gain
                        * cfg.battery_energy_scale
                    )
                if agv.soc >= target_cap - 1e-6:
                    b_env._release_from_charger(agv)
                continue

            if i < len(summary.final_positions):
                agv.pos = summary.final_positions[i]
            moved_t = summary.moved_ticks[i] if i < len(summary.moved_ticks) else 0
            wait_t = summary.wait_ticks_per_agv[i] if i < len(summary.wait_ticks_per_agv) else 0
            picked_t = summary.picked_up_ticks[i] if i < len(summary.picked_up_ticks) else -1
            arrived_t = summary.arrived_final_ticks[i] if i < len(summary.arrived_final_ticks) else -1

            if agv.mode != "IDLE":
                agv.total_active_ticks += H
                agv.total_wait_ticks += wait_t
                if agv.mode == "TO_PICKUP" and picked_t >= 1:
                    empty_m = min(moved_t, picked_t)
                    loaded_m = max(0, moved_t - empty_m)
                    drain_move = cfg.agv_empty_drain * empty_m + cfg.agv_load_drain * loaded_m
                else:
                    drain_move = (cfg.agv_load_drain if agv.loaded else cfg.agv_empty_drain) * moved_t
                drain_wait = cfg.agv_wait_drain * wait_t
                total_drain = drain_move + drain_wait
                agv.move_energy += total_drain * cfg.battery_energy_scale
                if cfg.enable_green_charging:
                    agv.soc = max(0.0, agv.soc - total_drain)
                    agv.min_soc_seen = min(agv.min_soc_seen, agv.soc)

                if agv.mode == "TO_CHARGE" and agv.charger_id is not None:
                    chg = b_env.chargers[agv.charger_id]
                    d_rem = b_env.distance_between(agv.pos, chg.pos)
                    if d_rem <= 1 or arrived_t >= 1:
                        if len(chg.charging_agvs) < chg.capacity:
                            b_env._start_charging(agv, chg)
                            rem_chg_h = max(0, H - arrived_t) if arrived_t >= 1 else 0
                            if rem_chg_h > 0:
                                target_cap = min(cfg.battery_max, cfg.battery_target_charge)
                                gain = min(max(0.0, target_cap - agv.soc), chg.charge_rate * rem_chg_h)
                                agv.soc = min(cfg.battery_max, agv.soc + gain)
                                if gain > 0.0:
                                    agv.charge_loss_energy += (
                                        ((1.0 - cfg.charge_efficiency) / max(1e-6, cfg.charge_efficiency))
                                        * gain
                                        * cfg.battery_energy_scale
                                    )
                        else:
                            est_chg_wait += float(len(chg.charging_agvs) + len(chg.waiting_agvs))
                else:
                    # Two-leg pickup -> dropoff transition during horizon
                    if agv.mode == "TO_PICKUP" and agv.job_id is not None and (picked_t >= 1 or agv.pos == agv.target):
                        b_env._pickup_job(agv, b_env.jobs[agv.job_id])
                    if agv.mode == "TO_DROPOFF" and (arrived_t >= 1 or agv.pos == agv.target):
                        dst_mid = agv.dst_machine
                        b_env._dropoff_job(agv)
                        # Credit exact remaining `H - arrived_t` ticks on an idle destination machine
                        if dst_mid is not None and 1 <= arrived_t < H:
                            m = b_env.machines[dst_mid]
                            rem_p = H - arrived_t
                            if m.breakdown_remaining <= 0 and m.current_op is None and m.in_buffer:
                                jid, oidx = m.in_buffer.pop(0)
                                m.current_op = (jid, oidx)
                                m.remaining_proc = b_env.jobs[jid].spec.operations[oidx].eligible_machines[m.machine_id]
                                step_p = min(rem_p, m.remaining_proc)
                                m.remaining_proc -= step_p
                                m.busy_ticks += step_p
                                m.proc_energy += step_p * m.proc_power
                                reclaim = min(step_p, m.idle_ticks)
                                m.idle_ticks -= reclaim
                                m.idle_energy = max(0.0, m.idle_energy - reclaim * m.idle_power)
                                if m.remaining_proc <= 0:
                                    m.current_op = None
                                    jr = b_env.jobs[jid]
                                    jr.completed_ops += 1
                                    if jr.completed_ops >= len(jr.spec.operations):
                                        jr.finished = True
                                        jr.completion_tick = b_env.tick - (rem_p - step_p)
                                    else:
                                        m.out_buffer.append((jid, oidx))
                                        jr.ready_for_pickup = True

        # 3. Release any dynamic jobs arriving during the H-tick window
        for jr in b_env.jobs.values():
            if not jr.finished and jr.next_op_to_dispatch == 0 and not jr.in_transit:
                if jr.spec.release_time <= b_env.tick:
                    jr.ready_for_pickup = True

        return est_chg_wait

    @staticmethod
    def _focal_remaining_dist(env: DFJSPAGVEnv, focal_id: int) -> float:
        """Exact remaining BFS travel distance of focal AGV (both legs if TO_PICKUP)."""
        if not (0 <= focal_id < len(env.agvs)):
            return 0.0
        agv = env.agvs[focal_id]
        if agv.mode in ("IDLE", "CHARGING"):
            return 0.0
        d1 = float(env.distance_between(agv.pos, agv.target))
        if agv.mode == "TO_PICKUP" and agv.dst_machine is not None:
            d2 = float(env.distance_between(agv.target, env.machines[agv.dst_machine].pos))
            return d1 + d2
        return d1

    @staticmethod
    def _causal_macro_rollout(
        b_env: DFJSPAGVEnv,
        root_tick: int,
        preference: Tuple[float, float],
        wm_risk: float = 0.0,
        agv_risks: Optional[np.ndarray] = None,
        k_agv: float = 0.25,
        k_port: float = 0.15,
    ) -> Tuple[float, float, float, float]:
        """Strictly causal macro-scale discrete-event rollout to known-work completion.

        Guarantees ZERO future information leakage:
          - Removes all unreleased future dynamic jobs (`release_time > root_tick`).
          - Uses only currently active machine breakdowns (`m.breakdown_remaining > 0`).
          - Maps `MAPF-World`'s per-AGV Slow-Head spatial risk vector `agv_risks` (and
            local port risk field within Manhattan radius 5) directly into per-leg travel
            durations, congested wait energy, and BMS limp-mode slowdowns.
        """
        cfg = b_env.cfg
        known_jids = [jid for jid, jr in b_env.jobs.items() if jr.spec.release_time <= root_tick]
        for jid in list(b_env.jobs.keys()):
            if jid not in known_jids:
                del b_env.jobs[jid]
        if not known_jids:
            return float(b_env.tick), 0.0, 0.0, 0.0

        use_spatial = agv_risks is not None and len(agv_risks) > 0 and (k_agv > 0.0 or k_port > 0.0)
        pos_arr = np.asarray([a.pos for a in b_env.agvs], dtype=np.int32) if use_spatial else None

        def _port_risk(pt: Tuple[int, int]) -> float:
            if not use_spatial or k_port <= 0.0 or pos_arr is None or agv_risks is None:
                return 0.0
            d_p = np.abs(pos_arr - np.asarray(pt, dtype=np.int32)).sum(axis=1)
            near = d_p <= 5
            return float(np.mean(agv_risks[near])) if np.any(near) else 0.0

        scalar_mult = 1.0 + 0.35 * min(1.0, max(0.0, float(wm_risk)))
        agv_eta: Dict[int, int] = {}
        agv_bfs: Dict[int, int] = {}
        for a in b_env.agvs:
            if a.mode in ("TO_PICKUP", "TO_DROPOFF", "TO_CHARGE"):
                if (
                    a.mode == "TO_CHARGE"
                    and a.charger_id is not None
                    and a.agv_id in b_env.chargers[a.charger_id].waiting_agvs
                ):
                    continue
                d = b_env.distance_between(a.pos, a.target)
                if use_spatial and agv_risks is not None:
                    r_v = float(agv_risks[a.agv_id]) if a.agv_id < len(agv_risks) else 0.0
                    mult = 1.0 + k_agv * r_v + k_port * _port_risk(a.target)
                else:
                    mult = scalar_mult
                if cfg.enable_battery_limp_mode and a.soc < cfg.battery_safe - 1e-6:
                    mult *= 2.0
                agv_bfs[a.agv_id] = d
                agv_eta[a.agv_id] = max(1, int(math.ceil(d * mult))) if d > 0 else 0

        viol = 0
        for _ in range(360):
            if all(b_env.jobs[jid].finished for jid in known_jids):
                break
            # Dispatch feasible known-job / charging actions using fast O(1) preference base policy
            for _d in range(16):
                feas = b_env.get_feasible_actions()
                if not feas:
                    break
                act = feas[preference_green_teacher(b_env, feas, preference)]
                b_env.assign_action(act)
                aid = int(act[1]) if (len(act) == 3 and act[0] == "CHG") else int(act[-1])
                ag = b_env.agvs[aid]
                if ag.mode in ("TO_PICKUP", "TO_DROPOFF", "TO_CHARGE"):
                    d = b_env.distance_between(ag.pos, ag.target)
                    mult = (1.0 + k_port * _port_risk(ag.target)) if use_spatial else 1.0
                    if cfg.enable_battery_limp_mode and ag.soc < cfg.battery_safe - 1e-6:
                        mult *= 2.0
                    agv_bfs[aid] = d
                    agv_eta[aid] = max(1, int(math.ceil(d * mult))) if d > 0 else 0

            if all(b_env.jobs[jid].finished for jid in known_jids):
                break

            # Next discrete event jump dt (ignoring AGVs parked in charger waiting queues)
            dt = 10**6
            for m in b_env.machines:
                if m.breakdown_remaining > 0:
                    dt = min(dt, m.breakdown_remaining)
                elif m.current_op is not None and m.remaining_proc > 0:
                    dt = min(dt, m.remaining_proc)
                elif m.in_buffer:
                    dt = 1
            for a in b_env.agvs:
                if a.mode in ("TO_PICKUP", "TO_DROPOFF"):
                    dt = min(dt, max(1, agv_eta.get(a.agv_id, 1)))
                elif a.mode == "TO_CHARGE" and a.charger_id is not None:
                    if a.agv_id not in b_env.chargers[a.charger_id].waiting_agvs:
                        dt = min(dt, max(1, agv_eta.get(a.agv_id, 1)))
                elif a.mode == "CHARGING" and a.charger_id is not None:
                    chg = b_env.chargers[a.charger_id]
                    rem_soc = max(0.0, min(cfg.battery_max, cfg.battery_target_charge) - a.soc)
                    dt = min(dt, max(1, int(math.ceil(rem_soc / max(1e-4, chg.charge_rate)))))
            if dt >= 10**6 or dt <= 0:
                break
            b_env.tick += dt

            # Advance machines by dt
            for m in b_env.machines:
                rem = dt
                if m.breakdown_remaining > 0:
                    u = min(rem, m.breakdown_remaining)
                    m.breakdown_remaining -= u
                    rem -= u
                while rem > 0:
                    if m.current_op is None and m.in_buffer:
                        jid, oidx = m.in_buffer.pop(0)
                        m.current_op = (jid, oidx)
                        m.remaining_proc = b_env.jobs[jid].spec.operations[oidx].eligible_machines[m.machine_id]
                    if m.current_op is not None:
                        sp = min(rem, m.remaining_proc)
                        m.remaining_proc -= sp
                        m.busy_ticks += sp
                        m.proc_energy += sp * m.proc_power
                        rem -= sp
                        if m.remaining_proc <= 0:
                            jid, oidx = m.current_op
                            m.current_op = None
                            jr = b_env.jobs[jid]
                            jr.completed_ops += 1
                            if jr.completed_ops >= len(jr.spec.operations):
                                jr.finished = True
                                jr.completion_tick = b_env.tick - rem
                            else:
                                m.out_buffer.append((jid, oidx))
                                jr.ready_for_pickup = True
                    else:
                        m.idle_ticks += rem
                        m.idle_energy += rem * m.idle_power
                        rem = 0

            # Advance AGVs & chargers by dt
            for a in b_env.agvs:
                if a.mode == "CHARGING" and a.charger_id is not None:
                    chg = b_env.chargers[a.charger_id]
                    tcap = min(cfg.battery_max, cfg.battery_target_charge)
                    gain = min(max(0.0, tcap - a.soc), chg.charge_rate * dt)
                    a.soc = min(cfg.battery_max, a.soc + gain)
                    if gain > 0.0:
                        a.charge_loss_energy += (
                            ((1.0 - cfg.charge_efficiency) / max(1e-6, cfg.charge_efficiency))
                            * gain
                            * cfg.battery_energy_scale
                        )
                    if a.soc >= tcap - 1e-6:
                        b_env._release_from_charger(a)
                elif a.mode in ("TO_PICKUP", "TO_DROPOFF", "TO_CHARGE"):
                    if (
                        a.mode == "TO_CHARGE"
                        and a.charger_id is not None
                        and a.agv_id in b_env.chargers[a.charger_id].waiting_agvs
                    ):
                        continue
                    rem_t = agv_eta.get(a.agv_id, 1)
                    rem_b = agv_bfs.get(a.agv_id, rem_t)
                    step_t = min(dt, rem_t)
                    move_s = min(step_t, rem_b)
                    wait_s = max(0, step_t - move_s)
                    drain = (cfg.agv_load_drain if a.loaded else cfg.agv_empty_drain) * move_s + cfg.agv_wait_drain * wait_s
                    a.move_energy += drain * cfg.battery_energy_scale
                    if cfg.enable_green_charging:
                        a.soc = max(0.0, a.soc - drain)
                        if a.soc < cfg.battery_safe - 1e-6:
                            viol += step_t
                            if cfg.enable_battery_limp_mode:
                                a.move_energy += 0.5 * cfg.agv_load_drain * cfg.battery_energy_scale * step_t
                    agv_eta[a.agv_id] = rem_t - step_t
                    agv_bfs[a.agv_id] = max(0, rem_b - move_s)
                    if agv_eta[a.agv_id] <= 0:
                        a.pos = a.target
                        if a.mode == "TO_PICKUP" and a.job_id is not None:
                            b_env._pickup_job(a, b_env.jobs[a.job_id])
                            d2 = b_env.distance_between(a.pos, a.target)
                            mult2 = (1.0 + k_port * _port_risk(a.target)) if use_spatial else 1.0
                            if cfg.enable_battery_limp_mode and a.soc < cfg.battery_safe - 1e-6:
                                mult2 *= 2.0
                            agv_bfs[a.agv_id] = d2
                            agv_eta[a.agv_id] = max(1, int(math.ceil(d2 * mult2))) if d2 > 0 else 0
                        elif a.mode == "TO_DROPOFF":
                            b_env._dropoff_job(a)
                        elif a.mode == "TO_CHARGE" and a.charger_id is not None:
                            chg = b_env.chargers[a.charger_id]
                            if len(chg.charging_agvs) < chg.capacity:
                                b_env._start_charging(a, chg)
                            else:
                                if a.agv_id in chg.reserved_agvs:
                                    chg.reserved_agvs.remove(a.agv_id)
                                if a.agv_id not in chg.waiting_agvs:
                                    chg.waiting_agvs.append(a.agv_id)

        c_end = max(
            (float(b_env.jobs[j].completion_tick) if b_env.jobs[j].finished else float(b_env.tick + 50))
            for j in known_jids
        )
        wt_end = sum(
            b_env.jobs[j].spec.priority
            * max(
                0.0,
                (float(b_env.jobs[j].completion_tick) if b_env.jobs[j].finished else float(b_env.tick + 50))
                - float(b_env.jobs[j].spec.due_date),
            )
            for j in known_jids
        )
        e_end = sum(m.proc_energy + m.idle_energy for m in b_env.machines) + sum(
            a.move_energy + a.charge_loss_energy for a in b_env.agvs
        )
        return float(c_end), float(wt_end), float(e_end), float(viol)

    def _rollout_candidate_batch(
        self,
        env: DFJSPAGVEnv,
        feasible: List[Tuple],
        cand_indices: List[int],
        preference: Tuple[float, float],
        horizon: int,
    ) -> Tuple[List[DFJSPAGVEnv], List[np.ndarray], List[np.ndarray]]:
        """Evaluate K candidate actions via Spatial World-Model Coupled Lookahead.

        Primary mode (`use_wm_spatial_macro=True`):
          1. Single-pass batched GPU `MAPF-World` Slow-Head inference across all K branches
             extracts per-AGV and per-port spatial congestion risk fields (~5 ms total).
          2. Strictly causal discrete-event macro rollout directly propagates those spatial
             travel delays, wait energy, and BMS limp-mode physics to known-work completion
             with zero artificial H-tick dispatch freeze and zero double-counting penalties.
          3. Setting `use_wm_risk=False` cleanly isolates the non-WM `Macro_BFS_Only` ablation.
        """
        branches: List[DFJSPAGVEnv] = []
        pos_b, tgt_b, nxt_b, prio_b, meta_b, frz_b, focal_b = [], [], [], [], [], [], []
        d0_focals: List[float] = []

        for idx in cand_indices:
            act = feasible[idx]
            b_env = env.clone_lightweight()
            b_env.assign_action(act)
            focal_id = self._focal_agv_of_action(act)
            d0_focals.append(self._focal_remaining_dist(b_env, focal_id))
            sim_cap = len(b_env.agvs)
            while sim_cap > 0 and not b_env.is_done():
                rem_feas = b_env.get_feasible_actions()
                if not rem_feas:
                    break
                rem_idx = preference_green_teacher(b_env, rem_feas, preference)
                b_env.assign_action(rem_feas[rem_idx])
                sim_cap -= 1

            p, t, pr, mt, fr, nt = self._extract_router_inputs(b_env)
            branches.append(b_env)
            pos_b.append(p)
            tgt_b.append(t)
            nxt_b.append(nt)
            prio_b.append(pr)
            meta_b.append(mt)
            frz_b.append(fr)
            focal_b.append(focal_id)

        root_tick = env.tick
        if self.cfg.use_two_scale_macro and self.cfg.use_wm_spatial_macro:
            if self.cfg.use_wm_risk:
                risks_b = env.router.predict_branch_spatial_risks(pos_b, tgt_b, meta_b)
            else:
                risks_b = [np.zeros(len(p), dtype=np.float32) for p in pos_b]

            post_c, post_wt, post_e, macro_viols = [], [], [], []
            for b_env, r_vec in zip(branches, risks_b):
                c_val, wt_val, e_val, v_val = self._causal_macro_rollout(
                    b_env.clone_lightweight(),
                    root_tick,
                    preference,
                    wm_risk=0.0,
                    agv_risks=r_vec if self.cfg.use_wm_risk else None,
                    k_agv=self.cfg.wm_k_agv if self.cfg.use_wm_risk else 0.0,
                    k_port=self.cfg.wm_k_port if self.cfg.use_wm_risk else 0.0,
                )
                post_c.append(c_val)
                post_wt.append(wt_val)
                post_e.append(e_val)
                macro_viols.append(v_val)

            c_ref = float(np.mean(post_c)) if post_c else 0.0
            wt_ref = float(np.mean(post_wt)) if post_wt else 0.0
            e_ref = float(np.mean(post_e)) if post_e else 0.0
            step_rewards = []
            for bi in range(len(branches)):
                d_time = (post_c[bi] - c_ref) + self.cfg.alpha_tard * (post_wt[bi] - wt_ref)
                d_eng = post_e[bi] - e_ref
                r_time = -d_time / self.cfg.z_time - self.cfg.macro_viol_coef * macro_viols[bi]
                r_eng = -d_eng / self.cfg.z_eng - self.cfg.macro_viol_coef * macro_viols[bi]
                step_rewards.append(np.clip(np.array([r_time, r_eng], dtype=np.float32), -6.0, 6.0))
            return branches, step_rewards, [np.zeros(2, dtype=np.float32) for _ in branches]

        # Legacy H-tick micro rollout path (retained for `SingleScale_NoMacro` & horizon ablations)
        summaries = env.router.rollout_horizon_batch(
            positions_batch=pos_b,
            targets_batch=tgt_b,
            priorities_batch=prio_b,
            agv_meta_batch=meta_b,
            focal_agv_batch=focal_b,
            frozen_mask_batch=frz_b,
            horizon=horizon,
            next_targets_batch=nxt_b,
        )

        post_c = []
        post_wt = []
        post_e = []
        macro_viols = []
        chg_waits: List[float] = []
        focal_losses: List[float] = []
        fleet_waits: List[float] = []
        wm_risks: List[float] = []
        leaf_values: List[np.ndarray] = [np.zeros(2, dtype=np.float32) for _ in branches]
        eval_indices: List[int] = []
        eval_states = []
        H_f = float(max(1, int(horizon)))

        for bi, (b_env, summ) in enumerate(zip(branches, summaries)):
            est_chg_wait = self._advance_branch_with_rollout_summary(b_env, summ, horizon)

            fid = focal_b[bi]
            d0 = d0_focals[bi]
            d1 = self._focal_remaining_dist(b_env, fid)
            f_loss = max(0.0, min(H_f, d0) - max(0.0, d0 - d1))

            if self.cfg.use_two_scale_macro:
                macro_env = b_env.clone_lightweight()
                c_val, wt_val, e_val, v_val = self._causal_macro_rollout(
                    macro_env, root_tick, preference, wm_risk=summ.wm_pred_risk
                )
            else:
                c_val, wt_val, _, e_val = self._branch_potential(b_env)
                v_val = 0.0

            post_c.append(c_val)
            post_wt.append(wt_val)
            post_e.append(e_val)
            macro_viols.append(v_val)
            chg_waits.append(est_chg_wait)
            focal_losses.append(f_loss)
            fleet_waits.append(float(summ.total_wait_ticks))
            wm_risks.append(float(summ.wm_pred_risk))

            if not b_env.is_done() and self.cfg.critic_bootstrap_weight > 0.0:
                dummy_act = feasible[0]
                eval_states.append(extract_tripartite_graph_state(b_env, [dummy_act], preference=preference))
                eval_indices.append(bi)

        c_ref = float(np.mean(post_c)) if post_c else 0.0
        wt_ref = float(np.mean(post_wt)) if post_wt else 0.0
        e_ref = float(np.mean(post_e)) if post_e else 0.0
        fw_ref = float(np.mean(fleet_waits)) if fleet_waits else 0.0

        step_rewards = []
        for bi in range(len(branches)):
            d_time = (post_c[bi] - c_ref) + self.cfg.alpha_tard * (post_wt[bi] - wt_ref)
            d_eng = post_e[bi] - e_ref
            d_fw = fleet_waits[bi] - fw_ref

            r_time = (
                -d_time / self.cfg.z_time
                - self.cfg.focal_loss_coef * focal_losses[bi]
                - self.cfg.ext_wait_coef * d_fw
                - self.cfg.wm_risk_coef * wm_risks[bi]
                - self.cfg.charger_queue_coef * chg_waits[bi]
                - self.cfg.macro_viol_coef * macro_viols[bi]
            )
            r_eng = (
                -d_eng / self.cfg.z_eng
                - 0.20 * self.cfg.ext_wait_coef * max(0.0, d_fw)
                - self.cfg.macro_viol_coef * macro_viols[bi]
            )
            r_vec = np.clip(np.array([r_time, r_eng], dtype=np.float32), -6.0, 6.0)
            step_rewards.append(r_vec)

        if eval_states:
            with torch.no_grad():
                _, vals_b = self.model.forward_batch(eval_states, self.device)
                vals_np = vals_b.cpu().numpy().astype(np.float32)
            for pos_i, bi in enumerate(eval_indices):
                leaf_values[bi] = vals_np[pos_i]

        return branches, step_rewards, leaf_values

    def _run_depth_limited_mcts(
        self,
        root_env: DFJSPAGVEnv,
        root_feasible: List[Tuple],
        root_probs: np.ndarray,
        preference: Tuple[float, float],
    ) -> int:
        """Horizon-aligned Depth-2 Batched Beam World-Model Tree Search.

        Eliminates asymmetric depth-mismatch bias of unbalanced PUCT by evaluating
        all surviving Top-B beam finalists over the exact same total physical horizon
        (H1 + H2) via two batched world-model rollouts + 2D Vector Critic truncation.
        """
        w_vec = np.array([float(preference[0]), float(preference[1])], dtype=np.float64)
        cand_indices = self._select_top_k_indices(root_env, root_feasible, root_probs, self.cfg.top_k)
        sub_p = root_probs[cand_indices]
        priors = (sub_p / max(1e-8, float(sub_p.sum()))).astype(np.float32)

        # Ply 1: Batched H1-tick world-model imagination across all Top-K candidates
        root_envs, root_rews, root_vals = self._rollout_candidate_batch(
            root_env, root_feasible, cand_indices, preference, self.cfg.rollout_horizon
        )
        ply1_scores = np.array(
            [
                float(w_vec @ (r_v.astype(np.float64) + self.cfg.gamma * self.cfg.critic_bootstrap_weight * l_v.astype(np.float64)))
                + self.cfg.prior_tie_coef * math.log(max(1e-6, float(priors[ci])))
                for ci, (r_v, l_v) in enumerate(zip(root_rews, root_vals))
            ],
            dtype=np.float64,
        )

        # Retain Top-B finalists for horizon-aligned Ply-2 tree expansion
        beam_width = min(3, len(cand_indices))
        if beam_width <= 1:
            return cand_indices[int(np.argmax(ply1_scores))]

        beam_ids = np.argsort(-ply1_scores)[:beam_width].tolist()
        sub_horizon = max(4, self.cfg.rollout_horizon // 2)
        ply2_best_scores: Dict[int, float] = {}

        for bi in beam_ids:
            c_env = root_envs[bi]
            r1 = root_rews[bi].astype(np.float64)
            tie1 = self.cfg.prior_tie_coef * math.log(max(1e-6, float(priors[bi])))

            if c_env.is_done():
                ply2_best_scores[bi] = float(w_vec @ r1) + tie1
                continue

            feas2 = c_env.get_feasible_actions()
            if not feas2:
                # Advance up to sub_horizon ticks to reach next decision point, else evaluate pure horizon
                ply2_best_scores[bi] = float(
                    w_vec @ (r1 + self.cfg.gamma * self.cfg.critic_bootstrap_weight * root_vals[bi].astype(np.float64))
                ) + tie1
                continue

            gs2 = extract_tripartite_graph_state(c_env, feas2, preference=preference)
            with torch.no_grad():
                lg2, _ = self.model(gs2.to(self.device))
                probs2 = torch.softmax(lg2, dim=-1).cpu().numpy()
            cands2 = self._select_top_k_indices(c_env, feas2, probs2, min(2, len(feas2)))
            _, rews2, vals2 = self._rollout_candidate_batch(
                c_env, feas2, cands2, preference, sub_horizon
            )
            best_ply2 = max(
                float(
                    w_vec
                    @ (
                        r1
                        + self.cfg.gamma * r2.astype(np.float64)
                        + (self.cfg.gamma ** 2) * self.cfg.critic_bootstrap_weight * v2.astype(np.float64)
                    )
                )
                for r2, v2 in zip(rews2, vals2)
            )
            ply2_best_scores[bi] = best_ply2 + tie1

        best_bi = max(beam_ids, key=lambda bi: ply2_best_scores[bi])
        return cand_indices[best_bi]

    @torch.no_grad()
    def select_action(
        self,
        env: DFJSPAGVEnv,
        feasible: List[Tuple],
        preference: Tuple[float, float] = (0.5, 0.5),
    ) -> int:
        """Select action index in `feasible` using policy + adaptive WM lookahead / MCTS."""
        t0 = time.perf_counter()
        self.diag.num_decisions += 1

        if len(feasible) == 1:
            self.diag.decision_times_ms.append((time.perf_counter() - t0) * 1000.0)
            return 0

        g_state = extract_tripartite_graph_state(env, feasible, preference=preference)
        logits, _ = self.model(g_state.to(self.device))
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        policy_top1 = int(np.argmax(probs))

        if self.cfg.search_depth <= 0:
            self.diag.decision_times_ms.append((time.perf_counter() - t0) * 1000.0)
            return policy_top1

        high_risk = True if not self.cfg.adaptive_trigger else self._is_high_risk_state(env, probs)
        if self.cfg.adaptive_trigger and not high_risk:
            # Steady low-risk state: instant policy execution
            self.diag.decision_times_ms.append((time.perf_counter() - t0) * 1000.0)
            return policy_top1

        self.diag.num_lookahead_calls += 1
        w_vec = np.array([float(preference[0]), float(preference[1])], dtype=np.float64)

        use_d2_now = (self.cfg.search_depth >= 2) or (
            self.cfg.adaptive_d2_on_disruption
            and (env.tick - env.last_disruption_tick) <= self.cfg.disruption_window
        )
        if use_d2_now:
            self.diag.num_mcts_calls += 1
            chosen_idx = self._run_depth_limited_mcts(env, feasible, probs, preference)
        else:
            cand_indices = self._select_top_k_indices(env, feasible, probs, self.cfg.top_k)
            _, step_rews, leaf_vals = self._rollout_candidate_batch(
                env, feasible, cand_indices, preference, self.cfg.rollout_horizon
            )
            scores = []
            for idx, r_v, l_v in zip(cand_indices, step_rews, leaf_vals):
                q_vec = r_v.astype(np.float64) + self.cfg.gamma * self.cfg.critic_bootstrap_weight * l_v.astype(np.float64)
                sc = float(w_vec @ q_vec) + self.cfg.prior_tie_coef * math.log(max(1e-6, float(probs[idx])))
                scores.append(sc)
            chosen_idx = cand_indices[int(np.argmax(scores))]

        if chosen_idx != policy_top1:
            self.diag.num_policy_overrides += 1
        self.diag.decision_times_ms.append((time.perf_counter() - t0) * 1000.0)
        return chosen_idx

    def run_episode(
        self,
        env: DFJSPAGVEnv,
        seed: int,
        preference: Tuple[float, float] = (0.5, 0.5),
    ) -> Tuple[Dict[str, float], LookaheadDiagnostics]:
        """Run one complete episode with lookahead scheduling and return metrics + latency stats."""
        self.reset_diagnostics()
        env.reset(seed=seed)
        if not env.get_feasible_actions() and not env.is_done():
            env.step(None)
        while not env.is_done():
            feasible = env.get_feasible_actions()
            if not feasible:
                env.step(None)
                continue
            act_idx = self.select_action(env, feasible, preference=preference)
            env.step(feasible[act_idx])
        return env.get_metrics(), self.diag

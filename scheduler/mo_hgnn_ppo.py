"""Preference-Conditioned Tripartite Heterogeneous Graph Actor-Critic (MO-HGNN-PPO)
for Green Dynamic FJSP-AGV-C Scheduling.

Implements Section 3 of the Stage 2 specification:
  - Tripartite heterogeneous graph over Machines (10D), AGVs (9D), and Chargers (5D)
    with unified 16D mixed action edge features (Dispatch + Proactive Charging).
  - FiLM preference modulation conditioning both Actor and 2D Vector Critic on
    omega = (w_time, w_energy), enabling a single model to span the Pareto front.
  - Exact Dual Lower-Bound (Time + Energy) potential-based dense vector reward shaping.
  - Multi-objective GAE + PPO-Clip trainer with preference-aware BC warm-start.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from env.dfjsp_agv_env import DFJSPAGVEnv

MACHINE_FEAT_DIM = 10
AGV_FEAT_DIM = 9
CHARGER_FEAT_DIM = 5
ACTION_FEAT_DIM = 16


@dataclass
class TripartiteGraphState:
    machine_feats: torch.Tensor   # (M, 10)
    agv_feats: torch.Tensor       # (V, 9)
    charger_feats: torch.Tensor   # (C, 5)
    action_feats: torch.Tensor    # (K, 16)
    action_type: torch.Tensor     # (K,) long: 0=DISP, 1=CHG
    action_m_idx: torch.Tensor    # (K,) long (0 dummy for CHG)
    action_c_idx: torch.Tensor    # (K,) long (0 dummy for DISP)
    action_v_idx: torch.Tensor    # (K,) long
    preference: torch.Tensor      # (2,) float32 [w_time, w_energy]
    feasible_actions: List[Tuple]

    def to(self, device: torch.device) -> "TripartiteGraphState":
        return TripartiteGraphState(
            machine_feats=self.machine_feats.to(device),
            agv_feats=self.agv_feats.to(device),
            charger_feats=self.charger_feats.to(device),
            action_feats=self.action_feats.to(device),
            action_type=self.action_type.to(device),
            action_m_idx=self.action_m_idx.to(device),
            action_c_idx=self.action_c_idx.to(device),
            action_v_idx=self.action_v_idx.to(device),
            preference=self.preference.to(device),
            feasible_actions=self.feasible_actions,
        )


def estimate_time_and_energy_lb(env: DFJSPAGVEnv) -> Tuple[float, float, float]:
    """Exact dense lower bounds for Makespan, Weighted Tardiness, and Total Energy.

    Guarantees telescoping potential consistency:
      - Completed ops are already accounted for in `m.proc_energy`.
      - Running ops contribute `m.remaining_proc * m.proc_power`.
      - Committed in-buffer / in-transit ops contribute exact `pt[m] * m.proc_power`.
      - Unassigned future ops contribute `min_{m in elig} (pt[m] * m.proc_power)`.
      - Unavoidable machine idle gaps contribute `gap * m.idle_power`.
    At episode completion (`done == True`), `energy_lb == exact total_energy`.
    """
    t = float(env.tick)
    max_lb = t
    wtard_lb = 0.0

    # Track currently executing, queued, and in-transit operations
    running_rem: Dict[Tuple[int, int], Tuple[int, float]] = {}
    committed_ops: Dict[Tuple[int, int], Tuple[int, float]] = {}
    machine_committed_work = np.zeros(len(env.machines), dtype=np.float64)

    for m in env.machines:
        q_work = float(m.remaining_proc + m.breakdown_remaining)
        if m.current_op is not None:
            running_rem[m.current_op] = (m.machine_id, float(m.remaining_proc))
        for qj, qo in m.in_buffer:
            pt = float(env.jobs[qj].spec.operations[qo].eligible_machines[m.machine_id])
            committed_ops[(qj, qo)] = (m.machine_id, pt)
            q_work += pt
        machine_committed_work[m.machine_id] = q_work
        if t + q_work > max_lb:
            max_lb = t + q_work

    # In-transit AGVs already committed to a destination machine or charger:
    # Include both exact remaining nominal travel time (arrival lower bound) AND
    # committed remaining nominal travel energy so H-tick lookahead has ZERO horizon bias!
    rem_agv_energy_lb = 0.0
    in_transit_eta: Dict[Tuple[int, int], float] = {}
    if not env.is_done():
        for agv in env.agvs:
            if agv.mode == "TO_PICKUP" and agv.job_id is not None and agv.op_idx is not None and agv.dst_machine is not None:
                key = (agv.job_id, agv.op_idx)
                jr = env.jobs[agv.job_id]
                d_pick = float(env.distance_between(agv.pos, jr.current_loc_pos))
                d_drop = float(env.distance_between(jr.current_loc_pos, env.machines[agv.dst_machine].pos))
                in_transit_eta[key] = d_pick + d_drop
                rem_agv_energy_lb += (
                    d_pick * env.cfg.agv_empty_drain + d_drop * env.cfg.agv_load_drain
                ) * env.cfg.battery_energy_scale
                if key not in running_rem and key not in committed_ops:
                    pt = float(jr.spec.operations[agv.op_idx].eligible_machines[agv.dst_machine])
                    committed_ops[key] = (agv.dst_machine, pt)
                    machine_committed_work[agv.dst_machine] += pt
                    if t + max(machine_committed_work[agv.dst_machine], d_pick + d_drop + pt) > max_lb:
                        max_lb = t + max(machine_committed_work[agv.dst_machine], d_pick + d_drop + pt)
            elif agv.mode == "TO_DROPOFF" and agv.job_id is not None and agv.op_idx is not None and agv.dst_machine is not None:
                key = (agv.job_id, agv.op_idx)
                jr = env.jobs[agv.job_id]
                d_drop = float(env.distance_between(agv.pos, env.machines[agv.dst_machine].pos))
                in_transit_eta[key] = d_drop
                rem_agv_energy_lb += d_drop * env.cfg.agv_load_drain * env.cfg.battery_energy_scale
                if key not in running_rem and key not in committed_ops:
                    pt = float(jr.spec.operations[agv.op_idx].eligible_machines[agv.dst_machine])
                    committed_ops[key] = (agv.dst_machine, pt)
                    machine_committed_work[agv.dst_machine] += pt
                    if t + max(machine_committed_work[agv.dst_machine], d_drop + pt) > max_lb:
                        max_lb = t + max(machine_committed_work[agv.dst_machine], d_drop + pt)
            elif agv.mode == "TO_CHARGE" and agv.charger_id is not None:
                d_chg = float(env.distance_between(agv.pos, env.chargers[agv.charger_id].pos))
                rem_agv_energy_lb += d_chg * env.cfg.agv_empty_drain * env.cfg.battery_energy_scale

    rem_proc_energy_lb = 0.0
    for jid, jr in env.jobs.items():
        if jr.finished:
            job_lb = float(jr.completion_tick)
            if job_lb > max_lb:
                max_lb = job_lb
        else:
            rem_work = 0.0
            for op in jr.spec.operations[jr.completed_ops :]:
                key = (jid, op.op_idx)
                if key in running_rem:
                    mid, rem_t = running_rem[key]
                    rem_work += rem_t + float(env.machines[mid].breakdown_remaining)
                    rem_proc_energy_lb += rem_t * env.machines[mid].proc_power
                elif key in committed_ops:
                    mid, pt = committed_ops[key]
                    rem_work += in_transit_eta.get(key, 0.0) + pt
                    rem_proc_energy_lb += pt * env.machines[mid].proc_power
                else:
                    rem_work += float(min(op.eligible_machines.values()))
                    rem_proc_energy_lb += float(
                        min(pt * env.machines[mid].proc_power for mid, pt in op.eligible_machines.items())
                    )
            job_lb = max(t, float(jr.spec.release_time)) + rem_work
            if job_lb > max_lb:
                max_lb = job_lb
        wtard_lb += jr.spec.priority * max(0.0, job_lb - float(jr.spec.due_date))

    # Consumed energy so far (machines + AGVs + charging loss)
    e_consumed = (
        sum(m.proc_energy + m.idle_energy for m in env.machines)
        + sum(a.move_energy + a.charge_loss_energy for a in env.agvs)
    )

    # Lower bound on future machine idle energy given max_lb
    rem_idle_energy_lb = 0.0
    rem_horizon = max(0.0, max_lb - t)
    for m in env.machines:
        est_rem_busy = float(machine_committed_work[m.machine_id])
        unavoidable_idle = max(0.0, rem_horizon - est_rem_busy)
        rem_idle_energy_lb += unavoidable_idle * m.idle_power

    energy_lb = float(e_consumed + rem_proc_energy_lb + rem_idle_energy_lb + rem_agv_energy_lb)
    return float(max_lb), float(wtard_lb), energy_lb


def extract_tripartite_graph_state(
    env: DFJSPAGVEnv,
    feasible_actions: List[Tuple],
    preference: Tuple[float, float] = (0.5, 0.5),
) -> TripartiteGraphState:
    """Construct scale-invariant tripartite graph features for Machines, AGVs, and Chargers."""
    n_m = len(env.machines)
    n_v = len(env.agvs)
    n_c = max(1, len(env.chargers))

    # 1. Machine node features (M, 10) — include committed in-transit AGV workload!
    m_queue_work = np.zeros(n_m, dtype=np.float32)
    for idx, m in enumerate(env.machines):
        m_queue_work[idx] = float(m.remaining_proc + m.breakdown_remaining) + sum(
            float(env.jobs[qj].spec.operations[qo].eligible_machines[m.machine_id])
            for qj, qo in m.in_buffer
        )
    for agv in env.agvs:
        if agv.mode in ("TO_PICKUP", "TO_DROPOFF") and agv.job_id is not None and agv.op_idx is not None and agv.dst_machine is not None:
            m_queue_work[agv.dst_machine] += float(
                env.jobs[agv.job_id].spec.operations[agv.op_idx].eligible_machines[agv.dst_machine]
            )
    max_q_work = max(1.0, float(np.max(m_queue_work))) if n_m else 1.0
    max_rem_proc = max(1.0, max((float(m.remaining_proc) for m in env.machines), default=1.0))
    max_proc_p = max(1e-3, max((float(m.proc_power) for m in env.machines), default=1.0))
    max_idle_p = max(1e-3, max((float(m.idle_power) for m in env.machines), default=1.0))
    total_m_eng = max(1.0, sum(m.proc_energy + m.idle_energy for m in env.machines))

    m_feats = np.zeros((n_m, MACHINE_FEAT_DIM), dtype=np.float32)
    for idx, m in enumerate(env.machines):
        m_feats[idx] = [
            1.0 if m.current_op is not None else 0.0,
            float(m.remaining_proc) / max_rem_proc,
            len(m.in_buffer) / max(1, m.in_buffer_cap),
            m.reserved_in / max(1, m.in_buffer_cap),
            float(m_queue_work[idx]) / max_q_work,
            1.0 if m.breakdown_remaining > 0 else 0.0,
            float(m.proc_power) / max_proc_p,
            float(m.idle_power) / max_idle_p,
            min(1.0, float(m.breakdown_remaining) / 30.0),
            float(m.proc_energy + m.idle_energy) / total_m_eng,
        ]

    # 2. AGV node features (V, 9)
    agv_dists = np.array(
        [float(env.distance_between(agv.pos, agv.target)) for agv in env.agvs], dtype=np.float32
    )
    max_agv_dist = max(1.0, float(np.max(agv_dists))) if n_v else 1.0
    v_feats = np.zeros((n_v, AGV_FEAT_DIM), dtype=np.float32)
    for idx, agv in enumerate(env.agvs):
        wait_r = agv.total_wait_ticks / max(1, agv.total_active_ticks)
        recent_w = float(np.mean(agv.recent_waits)) if agv.recent_waits else 0.0
        d_chg, _ = env.nearest_charger_distance(agv.pos)
        need_chg = float(d_chg * env.cfg.agv_empty_drain) + env.cfg.battery_safe
        soc_margin = float(np.clip(agv.soc - need_chg, -0.5, 1.0))
        v_feats[idx] = [
            1.0 if agv.mode == "IDLE" else 0.0,
            1.0 if agv.loaded else 0.0,
            float(agv_dists[idx]) / max_agv_dist,
            min(1.0, wait_r),
            float(agv.soc),
            1.0 if agv.mode in ("TO_CHARGE", "CHARGING") else 0.0,
            min(1.0, float(d_chg) / max(1.0, max_agv_dist)),
            soc_margin,
            recent_w,
        ]

    # 3. Charger node features (C, 5)
    c_feats = np.zeros((n_c, CHARGER_FEAT_DIM), dtype=np.float32)
    if env.chargers:
        max_rate = max(1e-4, max(c.charge_rate for c in env.chargers))
        agv_pos_arr = np.asarray([a.pos for a in env.agvs], dtype=np.int32)
        for idx, c in enumerate(env.chargers):
            free_ratio = max(0.0, float(c.available_slots)) / max(1, c.capacity)
            active_ratio = min(2.0, float(c.active_load) / max(1, c.capacity))
            # Estimate min remaining charging ticks among currently docked AGVs
            est_wait = 0.0
            if len(c.charging_agvs) >= c.capacity:
                rems = [
                    max(0.0, env.cfg.battery_target_charge - env.agvs[aid].soc) / max(1e-4, c.charge_rate)
                    for aid in c.charging_agvs
                ]
                est_wait = (min(rems) if rems else 0.0) + len(c.waiting_agvs) * 12.0
            d_near = np.abs(agv_pos_arr - np.asarray(c.pos, dtype=np.int32)).sum(axis=1)
            local_dens = min(1.0, float(np.sum(d_near <= 5)) / 4.0)
            c_feats[idx] = [
                free_ratio,
                active_ratio,
                min(1.0, est_wait / 30.0),
                float(c.charge_rate) / max_rate,
                local_dens,
            ]

    # 4. Unified mixed action edge features (K, 16)
    k = len(feasible_actions)
    raw_is_chg = np.zeros(k, dtype=np.float32)
    raw_proc = np.zeros(k, dtype=np.float32)
    raw_m_wait = np.zeros(k, dtype=np.float32)
    raw_dpick = np.zeros(k, dtype=np.float32)
    raw_ddrop = np.zeros(k, dtype=np.float32)
    raw_travel = np.zeros(k, dtype=np.float32)
    raw_direct_eng = np.zeros(k, dtype=np.float32)
    raw_speed = np.zeros(k, dtype=np.float32)
    raw_prog = np.zeros(k, dtype=np.float32)
    raw_slack = np.zeros(k, dtype=np.float32)
    raw_prio = np.zeros(k, dtype=np.float32)
    raw_last = np.zeros(k, dtype=np.float32)
    raw_slots = np.zeros(k, dtype=np.float32)
    raw_soc_after = np.zeros(k, dtype=np.float32)
    raw_total_t = np.zeros(k, dtype=np.float32)

    a_type = np.zeros(k, dtype=np.int64)
    a_m_idx = np.zeros(k, dtype=np.int64)
    a_c_idx = np.zeros(k, dtype=np.int64)
    a_v_idx = np.zeros(k, dtype=np.int64)

    for i, act in enumerate(feasible_actions):
        if len(act) == 3 and act[0] == "CHG":
            _, aid, cid = act
            agv = env.agvs[aid]
            chg = env.chargers[cid]
            d_to_c = float(env.distance_between(agv.pos, chg.pos))
            chg_ticks = max(1.0, (env.cfg.battery_target_charge - agv.soc) / max(1e-4, chg.charge_rate))
            e_move = d_to_c * env.cfg.agv_empty_drain * env.cfg.battery_energy_scale
            e_loss = (
                ((1.0 - env.cfg.charge_efficiency) / max(1e-6, env.cfg.charge_efficiency))
                * max(0.0, env.cfg.battery_target_charge - agv.soc)
                * env.cfg.battery_energy_scale
            )
            raw_is_chg[i] = 1.0
            raw_proc[i] = chg_ticks
            raw_m_wait[i] = float(chg.active_load) * 10.0
            raw_dpick[i] = d_to_c
            raw_ddrop[i] = 0.0
            raw_travel[i] = d_to_c
            raw_direct_eng[i] = e_move + e_loss
            raw_speed[i] = 1.0
            raw_prog[i] = float(agv.soc)  # encode current SoC urgency
            raw_slack[i] = (agv.soc - env.cfg.battery_warn) * 100.0
            raw_prio[i] = max(0.0, (env.cfg.battery_warn - agv.soc) * 3.0)
            raw_last[i] = 0.0
            raw_slots[i] = max(0.0, float(chg.available_slots)) / max(1, chg.capacity)
            raw_soc_after[i] = float(env.cfg.battery_target_charge - env.cfg.battery_safe)
            raw_total_t[i] = d_to_c + chg_ticks + float(chg.active_load) * 10.0

            a_type[i] = 1
            a_m_idx[i] = 0
            a_c_idx[i] = cid
            a_v_idx[i] = aid
        else:
            if len(act) == 5 and act[0] == "DISP":
                _, jid, op_idx, mid, aid = act
            else:
                jid, op_idx, mid, aid = act
            jr = env.jobs[jid]
            op = jr.spec.operations[op_idx]
            m = env.machines[mid]
            agv = env.agvs[aid]

            proc_t = float(op.eligible_machines[mid])
            est_m_wait = float(m_queue_work[mid])
            same_m = jr.current_loc_machine == mid
            d_pick = 0.0 if same_m else float(env.distance_between(agv.pos, jr.current_loc_pos))
            d_drop = 0.0 if same_m else float(env.distance_between(jr.current_loc_pos, m.pos))
            static_travel = d_pick + d_drop

            trip_drain = 0.0 if same_m else (
                d_pick * env.cfg.agv_empty_drain + d_drop * env.cfg.agv_load_drain
            )
            e_direct = proc_t * m.proc_power + trip_drain * env.cfg.battery_energy_scale

            total_ops = len(jr.spec.operations)
            rem_proc_min = sum(
                float(min(o.eligible_machines.values())) for o in jr.spec.operations[op_idx:]
            )
            min_elig_pt = float(min(op.eligible_machines.values()))
            d_ret, _ = env.nearest_charger_distance(m.pos)
            soc_after_margin = agv.soc - trip_drain - float(d_ret * env.cfg.agv_empty_drain) - env.cfg.battery_safe

            raw_is_chg[i] = 0.0
            raw_proc[i] = proc_t
            raw_m_wait[i] = est_m_wait
            raw_dpick[i] = d_pick
            raw_ddrop[i] = d_drop
            raw_travel[i] = static_travel
            raw_direct_eng[i] = e_direct
            raw_speed[i] = proc_t / max(1.0, min_elig_pt)
            raw_prog[i] = op_idx / max(1, total_ops)
            raw_slack[i] = float(jr.spec.due_date - env.tick - rem_proc_min)
            raw_prio[i] = jr.spec.priority / 4.0
            raw_last[i] = 1.0 if op_idx == total_ops - 1 else 0.0
            raw_slots[i] = m.available_in_slots / max(1, m.in_buffer_cap)
            raw_soc_after[i] = float(np.clip(soc_after_margin, -0.5, 1.0))
            raw_total_t[i] = proc_t + max(est_m_wait, static_travel)

            a_type[i] = 0
            a_m_idx[i] = mid
            a_c_idx[i] = 0
            a_v_idx[i] = aid

    max_proc = max(1.0, float(np.max(raw_proc)))
    max_wait = max(1.0, float(np.max(raw_m_wait)))
    max_dp = max(1.0, float(np.max(raw_dpick)))
    max_dd = max(1.0, float(np.max(raw_ddrop)))
    max_tr = max(1.0, float(np.max(raw_travel)))
    max_eng = max(1.0, float(np.max(raw_direct_eng)))
    min_tot = float(np.min(raw_total_t))
    span_tot = max(1.0, float(np.max(raw_total_t) - min_tot))
    min_eng = float(np.min(raw_direct_eng))
    span_eng = max(1.0, float(np.max(raw_direct_eng) - min_eng))
    slack_scale = max(20.0, float(np.max(np.abs(raw_slack))))

    a_feats = np.stack(
        [
            raw_is_chg,
            raw_proc / max_proc,
            raw_m_wait / max_wait,
            raw_dpick / max_dp,
            raw_ddrop / max_dd,
            raw_travel / max_tr,
            raw_direct_eng / max_eng,
            np.clip(raw_speed - 1.0, 0.0, 2.0),
            raw_prog,
            np.clip(raw_slack / slack_scale, -1.5, 1.5),
            raw_prio,
            raw_last,
            raw_slots,
            raw_soc_after,
            (raw_total_t - min_tot) / span_tot,
            (raw_direct_eng - min_eng) / span_eng,
        ],
        axis=-1,
    ).astype(np.float32)

    pref_arr = np.array([float(preference[0]), float(preference[1])], dtype=np.float32)
    return TripartiteGraphState(
        machine_feats=torch.from_numpy(m_feats),
        agv_feats=torch.from_numpy(v_feats),
        charger_feats=torch.from_numpy(c_feats),
        action_feats=torch.from_numpy(a_feats),
        action_type=torch.from_numpy(a_type),
        action_m_idx=torch.from_numpy(a_m_idx),
        action_c_idx=torch.from_numpy(a_c_idx),
        action_v_idx=torch.from_numpy(a_v_idx),
        preference=torch.from_numpy(pref_arr),
        feasible_actions=feasible_actions,
    )


class TripartiteAttnLayer(nn.Module):
    """Heterogeneous cross-attention layer coupling Machines <-> AGVs <-> Chargers."""

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__()
        self.m2v = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.v2m = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.c2v = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.v2c = nn.MultiheadAttention(d_model, n_heads, batch_first=True)

        self.norm_m1 = nn.LayerNorm(d_model)
        self.norm_v1 = nn.LayerNorm(d_model)
        self.norm_c1 = nn.LayerNorm(d_model)

        self.ffn_m = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Linear(d_model * 2, d_model))
        self.ffn_v = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Linear(d_model * 2, d_model))
        self.ffn_c = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Linear(d_model * 2, d_model))

        self.norm_m2 = nn.LayerNorm(d_model)
        self.norm_v2 = nn.LayerNorm(d_model)
        self.norm_c2 = nn.LayerNorm(d_model)

    def forward(
        self, h_m: torch.Tensor, h_v: torch.Tensor, h_c: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hm = h_m.unsqueeze(0)
        hv = h_v.unsqueeze(0)
        hc = h_c.unsqueeze(0)

        m_upd, _ = self.v2m(hm, hv, hv, need_weights=False)
        v_from_m, _ = self.m2v(hv, hm, hm, need_weights=False)
        v_from_c, _ = self.c2v(hv, hc, hc, need_weights=False)
        c_upd, _ = self.v2c(hc, hv, hv, need_weights=False)

        hm = self.norm_m1(hm + m_upd)
        hv = self.norm_v1(hv + 0.5 * (v_from_m + v_from_c))
        hc = self.norm_c1(hc + c_upd)

        hm = self.norm_m2(hm + self.ffn_m(hm))
        hv = self.norm_v2(hv + self.ffn_v(hv))
        hc = self.norm_c2(hc + self.ffn_c(hc))
        return hm.squeeze(0), hv.squeeze(0), hc.squeeze(0)


class PreferenceMOActorCritic(nn.Module):
    """Preference-Conditioned Tripartite HGNN Actor + 2D Vector Critic."""

    def __init__(self, d_model: int = 64, n_heads: int = 4, n_layers: int = 2):
        super().__init__()
        self.d_model = d_model
        self.m_enc = nn.Sequential(nn.Linear(MACHINE_FEAT_DIM, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.v_enc = nn.Sequential(nn.Linear(AGV_FEAT_DIM, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.c_enc = nn.Sequential(nn.Linear(CHARGER_FEAT_DIM, d_model), nn.LayerNorm(d_model), nn.GELU())

        self.pref_enc = nn.Sequential(
            nn.Linear(2, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        # FiLM modulation parameters conditioned on preference embedding
        self.film_gamma = nn.Linear(d_model, d_model)
        self.film_beta = nn.Linear(d_model, d_model)

        self.layers = nn.ModuleList([TripartiteAttnLayer(d_model, n_heads) for _ in range(n_layers)])
        self.global_proj = nn.Sequential(
            nn.Linear(d_model * 4, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # Unified actor head for DISP and CHG actions
        self.actor_head = nn.Sequential(
            nn.Linear(d_model * 4 + ACTION_FEAT_DIM, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

        # 2D Vector Critic head: [V_time(s, omega), V_energy(s, omega)]
        self.critic_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 2),
        )

    def forward(self, state: TripartiteGraphState) -> Tuple[torch.Tensor, torch.Tensor]:
        e_w = self.pref_enc(state.preference)  # (d_model,)
        gamma = 1.0 + 0.5 * torch.tanh(self.film_gamma(e_w))
        beta = 0.5 * torch.tanh(self.film_beta(e_w))

        h_m = self.m_enc(state.machine_feats) * gamma + beta
        h_v = self.v_enc(state.agv_feats) * gamma + beta
        h_c = self.c_enc(state.charger_feats) * gamma + beta

        for layer in self.layers:
            h_m, h_v, h_c = layer(h_m, h_v, h_c)

        h_global = self.global_proj(
            torch.cat([h_m.mean(dim=0), h_v.mean(dim=0), h_c.mean(dim=0), e_w], dim=-1)
        )

        k = state.action_feats.size(0)
        is_chg = (state.action_type == 1).unsqueeze(-1)
        h_dst = torch.where(is_chg, h_c[state.action_c_idx], h_m[state.action_m_idx])
        actor_in = torch.cat(
            [
                h_dst,
                h_v[state.action_v_idx],
                h_global.unsqueeze(0).expand(k, -1),
                e_w.unsqueeze(0).expand(k, -1),
                state.action_feats,
            ],
            dim=-1,
        )
        logits = self.actor_head(actor_in).squeeze(-1)
        values_vec = self.critic_head(h_global)  # (2,)
        return logits, values_vec

    def forward_batch(
        self, states: List[TripartiteGraphState], device: torch.device
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """Batched forward across B variable-action-count graphs on GPU (10x faster PPO/BC).

        Assumes all graphs in the batch share (M, V, C) topology sizes (true within any
        workshop layout) while allowing arbitrary per-state action counts K_i.
        """
        B = len(states)
        m_f = torch.stack([s.machine_feats for s in states], dim=0).to(device)    # (B, M, 10)
        v_f = torch.stack([s.agv_feats for s in states], dim=0).to(device)        # (B, V, 9)
        c_f = torch.stack([s.charger_feats for s in states], dim=0).to(device)    # (B, C, 5)
        prefs = torch.stack([s.preference for s in states], dim=0).to(device)     # (B, 2)

        e_w = self.pref_enc(prefs)  # (B, D)
        gamma = (1.0 + 0.5 * torch.tanh(self.film_gamma(e_w))).unsqueeze(1)       # (B, 1, D)
        beta = (0.5 * torch.tanh(self.film_beta(e_w))).unsqueeze(1)               # (B, 1, D)

        hm = self.m_enc(m_f) * gamma + beta  # (B, M, D)
        hv = self.v_enc(v_f) * gamma + beta  # (B, V, D)
        hc = self.c_enc(c_f) * gamma + beta  # (B, C, D)

        for layer in self.layers:
            m_upd, _ = layer.v2m(hm, hv, hv, need_weights=False)
            v_from_m, _ = layer.m2v(hv, hm, hm, need_weights=False)
            v_from_c, _ = layer.c2v(hv, hc, hc, need_weights=False)
            c_upd, _ = layer.v2c(hc, hv, hv, need_weights=False)

            hm = layer.norm_m1(hm + m_upd)
            hv = layer.norm_v1(hv + 0.5 * (v_from_m + v_from_c))
            hc = layer.norm_c1(hc + c_upd)

            hm = layer.norm_m2(hm + layer.ffn_m(hm))
            hv = layer.norm_v2(hv + layer.ffn_v(hv))
            hc = layer.norm_c2(hc + layer.ffn_c(hc))

        h_global = self.global_proj(
            torch.cat([hm.mean(dim=1), hv.mean(dim=1), hc.mean(dim=1), e_w], dim=-1)
        )  # (B, D)
        values_vec = self.critic_head(h_global)  # (B, 2)

        # Concatenate all candidate actions across the batch for a single actor MLP pass
        ks = [s.action_feats.size(0) for s in states]
        b_idx = torch.repeat_interleave(
            torch.arange(B, device=device, dtype=torch.long),
            torch.tensor(ks, device=device, dtype=torch.long),
        )
        all_a_feats = torch.cat([s.action_feats for s in states], dim=0).to(device)
        all_a_type = torch.cat([s.action_type for s in states], dim=0).to(device)
        all_m_idx = torch.cat([s.action_m_idx for s in states], dim=0).to(device)
        all_c_idx = torch.cat([s.action_c_idx for s in states], dim=0).to(device)
        all_v_idx = torch.cat([s.action_v_idx for s in states], dim=0).to(device)

        h_m_sel = hm[b_idx, all_m_idx]
        h_c_sel = hc[b_idx, all_c_idx]
        h_dst = torch.where((all_a_type == 1).unsqueeze(-1), h_c_sel, h_m_sel)
        h_v_sel = hv[b_idx, all_v_idx]
        actor_in = torch.cat([h_dst, h_v_sel, h_global[b_idx], e_w[b_idx], all_a_feats], dim=-1)
        all_logits = self.actor_head(actor_in).squeeze(-1)
        logits_list = list(torch.split(all_logits, ks, dim=0))
        return logits_list, values_vec

    @torch.no_grad()
    def select_action(
        self, state: TripartiteGraphState, greedy: bool = False
    ) -> Tuple[int, float, np.ndarray]:
        logits, val_vec = self(state)
        dist = Categorical(logits=logits)
        if greedy:
            act_idx = int(torch.argmax(logits).item())
            log_prob = float(dist.log_prob(torch.tensor(act_idx, device=logits.device)).item())
        else:
            act_t = dist.sample()
            act_idx = int(act_t.item())
            log_prob = float(dist.log_prob(act_t).item())
        return act_idx, log_prob, val_vec.detach().cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def evaluate_state_value(self, state: TripartiteGraphState) -> np.ndarray:
        _, val_vec = self(state)
        return val_vec.detach().cpu().numpy().astype(np.float32)


def preference_green_teacher(
    env: DFJSPAGVEnv, feasible: List[Tuple], preference: Tuple[float, float]
) -> int:
    """Parameterized multi-objective teacher heuristic for BC warm-start & baseline."""
    w_time, w_eng = float(preference[0]), float(preference[1])
    disp_idx = [i for i, a in enumerate(feasible) if not (len(a) == 3 and a[0] == "CHG")]
    chg_idx = [i for i, a in enumerate(feasible) if (len(a) == 3 and a[0] == "CHG")]

    # Always prioritize charging for AGVs below warning threshold
    urgent_chg = [i for i in chg_idx if env.agvs[feasible[i][1]].soc < env.cfg.battery_warn]
    if urgent_chg:
        return min(
            urgent_chg,
            key=lambda i: env.distance_between(
                env.agvs[feasible[i][1]].pos, env.chargers[feasible[i][2]].pos
            )
            + 8.0 * env.chargers[feasible[i][2]].active_load,
        )
    if not disp_idx:
        return min(
            chg_idx,
            key=lambda i: env.distance_between(
                env.agvs[feasible[i][1]].pos, env.chargers[feasible[i][2]].pos
            )
            + 8.0 * env.chargers[feasible[i][2]].active_load,
        )

    # Precompute machine queue work INCLUDING committed in-transit AGV jobs
    # (prevents fast-machine pileups at pure-time preference omega=(1, 0)!)
    m_work = [
        float(m.remaining_proc + m.breakdown_remaining)
        + sum(float(env.jobs[qj].spec.operations[qo].eligible_machines[m.machine_id]) for qj, qo in m.in_buffer)
        for m in env.machines
    ]
    for agv in env.agvs:
        if agv.mode in ("TO_PICKUP", "TO_DROPOFF") and agv.job_id is not None and agv.op_idx is not None and agv.dst_machine is not None:
            m_work[agv.dst_machine] += float(
                env.jobs[agv.job_id].spec.operations[agv.op_idx].eligible_machines[agv.dst_machine]
            )
    time_scores = []
    eng_scores = []
    for i in disp_idx:
        act = feasible[i]
        _, jid, oidx, mid, aid = act if len(act) == 5 else ("DISP", *act)
        jr = env.jobs[jid]
        m = env.machines[mid]
        agv = env.agvs[aid]
        pt = float(jr.spec.operations[oidx].eligible_machines[mid])
        same_m = jr.current_loc_machine == mid
        d_pick = 0.0 if same_m else float(env.distance_between(agv.pos, jr.current_loc_pos))
        d_drop = 0.0 if same_m else float(env.distance_between(jr.current_loc_pos, m.pos))
        t_est = pt + max(m_work[mid], d_pick + d_drop)
        # Urgency adjustment for high-priority / tight-due-date jobs
        urg_bonus = 0.15 * max(0.0, float(env.tick) + t_est - float(jr.spec.due_date)) * jr.spec.priority
        time_scores.append(t_est - 0.05 * jr.spec.priority + urg_bonus)

        trip_drain = 0.0 if same_m else (d_pick * env.cfg.agv_empty_drain + d_drop * env.cfg.agv_load_drain)
        e_est = pt * m.proc_power + trip_drain * env.cfg.battery_energy_scale
        eng_scores.append(e_est)

    t_arr = np.asarray(time_scores, dtype=np.float64)
    e_arr = np.asarray(eng_scores, dtype=np.float64)
    t_norm = (t_arr - t_arr.min()) / max(1.0, float(t_arr.max() - t_arr.min()))
    e_norm = (e_arr - e_arr.min()) / max(1.0, float(e_arr.max() - e_arr.min()))
    combined = w_time * t_norm + w_eng * e_norm
    return disp_idx[int(np.argmin(combined))]


@dataclass
class MOPPOConfig:
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.015
    max_grad_norm: float = 0.5
    ppo_epochs: int = 4
    minibatch_size: int = 64
    # Reward scaling constants (aligning time and energy potentials cleanly)
    z_time: float = 14.0
    z_eng: float = 90.0
    alpha_tard: float = 0.05
    wait_penalty_coef: float = 0.025
    soc_violation_penalty: float = 0.8


class MOPPOTrainer:
    """Multi-Objective Preference-Conditioned PPO trainer with 2D Vector Critic."""

    def __init__(self, cfg: MOPPOConfig, device: str = "cuda"):
        self.cfg = cfg
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model = PreferenceMOActorCritic(
            d_model=cfg.d_model, n_heads=cfg.n_heads, n_layers=cfg.n_layers
        ).to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=1e-4)

    def compute_step_vector_reward(
        self,
        prev_lbs: Tuple[float, float, float],
        new_lbs: Tuple[float, float, float],
        delta_wait: float,
        delta_soc_viol: float,
        done: bool,
        metrics: Optional[Dict[str, float]] = None,
    ) -> np.ndarray:
        prev_c, prev_wt, prev_e = prev_lbs
        new_c, new_wt, new_e = new_lbs
        delta_time = (new_c - prev_c) + self.cfg.alpha_tard * (new_wt - prev_wt)
        delta_eng = new_e - prev_e

        r_time = -delta_time / self.cfg.z_time - self.cfg.wait_penalty_coef * delta_wait
        r_eng = -delta_eng / self.cfg.z_eng - self.cfg.soc_violation_penalty * delta_soc_viol

        if done and metrics is not None and metrics["completion_rate"] < 1.0:
            pen = 5.0 * (1.0 - metrics["completion_rate"])
            r_time -= pen
            r_eng -= pen

        return np.clip(np.array([r_time, r_eng], dtype=np.float32), -5.0, 5.0)

    def collect_episode(
        self,
        env: DFJSPAGVEnv,
        seed: int,
        preference: Tuple[float, float] = (0.5, 0.5),
        greedy: bool = False,
    ) -> Tuple[List[Dict], Dict[str, float], np.ndarray]:
        env.reset(seed=seed)
        transitions: List[Dict] = []
        ep_reward = np.zeros(2, dtype=np.float64)

        prev_lbs = estimate_time_and_energy_lb(env)
        prev_wait = float(sum(a.total_wait_ticks for a in env.agvs))
        prev_viol = float(sum(a.low_battery_violations for a in env.agvs))

        if not env.get_feasible_actions() and not env.is_done():
            env.step(None)

        while not env.is_done():
            feasible = env.get_feasible_actions()
            if not feasible:
                env.step(None)
                continue

            g_state = extract_tripartite_graph_state(env, feasible, preference=preference)
            act_idx, log_prob, val_vec = self.model.select_action(
                g_state.to(self.device), greedy=greedy
            )
            chosen_action = feasible[act_idx]
            _, done = env.step(chosen_action)

            new_lbs = estimate_time_and_energy_lb(env)
            new_wait = float(sum(a.total_wait_ticks for a in env.agvs))
            new_viol = float(sum(a.low_battery_violations for a in env.agvs))
            metrics = env.get_metrics() if done else None

            r_vec = self.compute_step_vector_reward(
                prev_lbs, new_lbs, new_wait - prev_wait, new_viol - prev_viol, done, metrics
            )
            prev_lbs = new_lbs
            prev_wait = new_wait
            prev_viol = new_viol

            ep_reward += r_vec
            transitions.append(
                {
                    "state": g_state,
                    "action": act_idx,
                    "log_prob": log_prob,
                    "value": val_vec,  # (2,)
                    "reward": r_vec,   # (2,)
                    "preference": np.array(preference, dtype=np.float32),
                    "done": bool(done),
                }
            )

        return transitions, env.get_metrics(), ep_reward

    def bc_warmstart(
        self,
        env: DFJSPAGVEnv,
        num_episodes: int = 12,
        epochs: int = 5,
        lr: float = 1e-3,
        seed_base: int = 60000,
    ) -> float:
        """Preference-conditioned behavioral cloning warm-start across the Pareto simplex."""
        pref_grid = [(1.0, 0.0), (0.75, 0.25), (0.5, 0.5), (0.25, 0.75), (0.0, 1.0)]
        samples: List[Tuple[TripartiteGraphState, int]] = []
        for ep in range(num_episodes):
            pref = pref_grid[ep % len(pref_grid)]
            env.reset(seed=seed_base + ep)
            if not env.get_feasible_actions() and not env.is_done():
                env.step(None)
            while not env.is_done():
                feasible = env.get_feasible_actions()
                if not feasible:
                    env.step(None)
                    continue
                g_state = extract_tripartite_graph_state(env, feasible, preference=pref)
                exp_idx = preference_green_teacher(env, feasible, pref)
                samples.append((g_state, exp_idx))
                env.step(feasible[exp_idx])

        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        self.model.train()
        last_loss = 0.0
        for _ in range(epochs):
            order = np.random.permutation(len(samples))
            total_l = 0.0
            for start in range(0, len(order), 64):
                batch_idx = order[start : start + 64]
                opt.zero_grad()
                mb_states = [samples[int(idx)][0] for idx in batch_idx]
                mb_tgts = [samples[int(idx)][1] for idx in batch_idx]
                logits_list, _ = self.model.forward_batch(mb_states, self.device)
                loss_acc = torch.stack(
                    [
                        F.cross_entropy(
                            lg.unsqueeze(0),
                            torch.tensor([tgt], dtype=torch.long, device=self.device),
                        )
                        for lg, tgt in zip(logits_list, mb_tgts)
                    ]
                ).mean()
                loss_acc.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                total_l += float(loss_acc.item()) * len(batch_idx)
            last_loss = total_l / max(1, len(samples))
        return last_loss

    def update(self, trajectories: List[List[Dict]], progress: float = 0.0) -> Dict[str, float]:
        """Multi-objective PPO-Clip update with vector GAE & preference-scalarized advantages."""
        flat_states: List[TripartiteGraphState] = []
        flat_actions: List[int] = []
        flat_old_lp: List[float] = []
        flat_adv_vec: List[np.ndarray] = []
        flat_ret_vec: List[np.ndarray] = []
        flat_prefs: List[np.ndarray] = []

        for traj in trajectories:
            if not traj:
                continue
            T = len(traj)
            advs = np.zeros((T, 2), dtype=np.float32)
            last_gae = np.zeros(2, dtype=np.float32)
            for t in reversed(range(T)):
                next_val = np.zeros(2, dtype=np.float32) if t == T - 1 else traj[t + 1]["value"]
                mask = 0.0 if traj[t]["done"] else 1.0
                delta = traj[t]["reward"] + self.cfg.gamma * next_val * mask - traj[t]["value"]
                last_gae = delta + self.cfg.gamma * self.cfg.gae_lambda * mask * last_gae
                advs[t] = last_gae
            rets = advs + np.stack([tr["value"] for tr in traj], axis=0)
            for t in range(T):
                flat_states.append(traj[t]["state"])
                flat_actions.append(traj[t]["action"])
                flat_old_lp.append(traj[t]["log_prob"])
                flat_adv_vec.append(advs[t])
                flat_ret_vec.append(rets[t])
                flat_prefs.append(traj[t]["preference"])

        n = len(flat_states)
        if n == 0:
            return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

        adv_arr = np.stack(flat_adv_vec, axis=0)  # (N, 2)
        ret_arr = np.stack(flat_ret_vec, axis=0)  # (N, 2)
        pref_arr = np.stack(flat_prefs, axis=0)   # (N, 2)

        # Normalize per-objective advantages independently, then scalarize with omega
        for d in range(2):
            adv_arr[:, d] = (adv_arr[:, d] - adv_arr[:, d].mean()) / (adv_arr[:, d].std() + 1e-8)
        scalar_adv = (pref_arr * adv_arr).sum(axis=-1)
        scalar_adv = (scalar_adv - scalar_adv.mean()) / (scalar_adv.std() + 1e-8)

        # Linear LR and entropy annealing for crisp Pareto convergence
        cur_lr = self.cfg.lr * max(0.15, 1.0 - 0.85 * progress)
        cur_ent_coef = self.cfg.ent_coef * max(0.25, 1.0 - 0.75 * progress)
        for pg in self.optimizer.param_groups:
            pg["lr"] = cur_lr

        self.model.train()
        p_losses, v_losses, ents = [], [], []
        for _ in range(self.cfg.ppo_epochs):
            order = np.random.permutation(n)
            for start in range(0, n, self.cfg.minibatch_size):
                mb = order[start : start + self.cfg.minibatch_size]
                self.optimizer.zero_grad()
                mb_idx_list = [int(idx) for idx in mb]
                mb_states = [flat_states[i] for i in mb_idx_list]
                logits_list, val_vecs = self.model.forward_batch(mb_states, self.device)

                ret_batch = torch.as_tensor(ret_arr[mb_idx_list], dtype=torch.float32, device=self.device)
                mb_v = F.mse_loss(val_vecs, ret_batch)

                p_terms = []
                e_terms = []
                for lg, i in zip(logits_list, mb_idx_list):
                    dist = Categorical(logits=lg)
                    act_t = torch.tensor(flat_actions[i], dtype=torch.long, device=self.device)
                    new_lp = dist.log_prob(act_t)
                    ratio = torch.exp(new_lp - flat_old_lp[i])
                    adv_t = float(scalar_adv[i])
                    surr1 = ratio * adv_t
                    surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * adv_t
                    p_terms.append(-torch.min(surr1, surr2))
                    e_terms.append(dist.entropy())

                mb_p = torch.stack(p_terms).mean()
                mb_e = torch.stack(e_terms).mean()
                loss = mb_p + self.cfg.vf_coef * mb_v - cur_ent_coef * mb_e
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                self.optimizer.step()

                p_losses.append(float(mb_p.item()))
                v_losses.append(float(mb_v.item()))
                ents.append(float(mb_e.item()))

        return {
            "policy_loss": float(np.mean(p_losses)),
            "value_loss": float(np.mean(v_losses)),
            "entropy": float(np.mean(ents)),
        }

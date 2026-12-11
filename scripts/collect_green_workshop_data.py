"""Collect offline and closed-loop DDG trajectories for MAPF-World training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
import torch

from env.dfjsp_agv_env import DFJSPAGVEnv, EnvConfig
from env.routers import MOVES, MAPFWorldRouter, PIBTRouter
from model.tokenizer import ObservationEncoder
from scheduler.mo_hgnn_ppo import preference_green_teacher
from train.dataset import SCHEMA


def write_arrow_shard(
    path: Path,
    obs_list: List[np.ndarray],
    next_obs_list: List[np.ndarray],
    action_list: List[int],
) -> int:
    """Write transitions in the Arrow IPC format consumed by train/dataset.py."""
    n = len(action_list)
    if n == 0:
        raise ValueError("No transitions collected to write")
    obs_flat = np.asarray(obs_list, dtype=np.int8).reshape(-1)
    next_flat = np.asarray(next_obs_list, dtype=np.int8).reshape(-1)
    act_arr = np.asarray(action_list, dtype=np.int8)

    batch = pa.RecordBatch.from_arrays(
        [
            pa.FixedSizeListArray.from_arrays(pa.array(obs_flat, type=pa.int8()), 256),
            pa.FixedSizeListArray.from_arrays(pa.array(next_flat, type=pa.int8()), 256),
            pa.array(act_arr, type=pa.int8()),
        ],
        schema=SCHEMA,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with pa.OSFile(str(path), "wb") as sink:
        with ipc.new_file(sink, SCHEMA) as writer:
            writer.write_batch(batch)
    return n


def build_green_collection_configs(seed_offset: int, eps_per_spec: int) -> List[EnvConfig]:
    specs = [
        ("green_dualzone", 10, 8, 8, 6, 0.004, 0.008, 0.014),
        ("green_dualzone", 10, 12, 10, 8, 0.004, 0.008, 0.014),
        ("green_micro", 4, 4, 5, 3, 0.003, 0.012, 0.020),
        ("small", 8, 10, 10, 6, 0.003, 0.008, 0.014),
        ("congested", 8, 12, 10, 6, 0.004, 0.008, 0.014),
    ]
    cfgs: List[EnvConfig] = []
    for i in range(eps_per_spec):
        for s_idx, (ltype, nm, nv, ji, jd, bd, de, dl) in enumerate(specs):
            cfgs.append(
                EnvConfig(
                    layout_type=ltype,
                    num_machines=nm,
                    num_agvs=nv,
                    num_initial_jobs=ji,
                    num_dynamic_jobs=jd,
                    ops_per_job_range=(3, 4),
                    proc_time_range=(8, 18),
                    flexibility_range=(2, 4),
                    heterogeneous_speeds=True,
                    urgent_job_prob=0.30,
                    breakdown_prob=bd,
                    enable_green_charging=True,
                    battery_init_range=(0.50, 0.85),
                    battery_elig_charge=0.50,
                    agv_empty_drain=de,
                    agv_load_drain=dl,
                    max_ticks=900,
                    seed=seed_offset + i * 100 + s_idx,
                )
            )
    return cfgs


def collect_split(
    split_name: str,
    seed_offset: int,
    eps_per_spec: int,
    out_path: Path,
    idle_keep_prob: float = 0.08,
) -> int:
    rng = np.random.default_rng(seed_offset + 42)
    prefs = [(1.0, 0.0), (0.5, 0.5), (0.0, 1.0)]
    obs_buf: List[np.ndarray] = []
    next_obs_buf: List[np.ndarray] = []
    act_buf: List[int] = []

    cfgs = build_green_collection_configs(seed_offset, eps_per_spec)
    for idx, cfg in enumerate(cfgs):
        pref = prefs[idx % len(prefs)]
        env = DFJSPAGVEnv(cfg, router=PIBTRouter())
        env.reset(seed=cfg.seed)
        encoder = ObservationEncoder()

        prev_tokens = None
        prev_pos = None
        prev_tgt = None
        prev_modes = None

        while not env.is_done():
            while True:
                feas = env.get_feasible_actions()
                if not feas:
                    break
                a_idx = preference_green_teacher(env, feas, pref)
                env.assign_action(feas[a_idx])

            pogema_obs = env.get_pogema_observations()
            meta = env.get_agv_meta()
            curr_pos = [a.pos for a in env.agvs]
            curr_tgt = [a.pos if a.mode == "CHARGING" else a.target for a in env.agvs]
            curr_modes = [a.mode for a in env.agvs]
            curr_tokens = encoder.encode(pogema_obs, agv_meta=meta)

            if prev_tokens is not None:
                for i in range(len(env.agvs)):
                    if (
                        prev_modes[i] in ("IDLE", "CHARGING")
                        and prev_pos[i] == prev_tgt[i]
                        and rng.random() > idle_keep_prob
                    ):
                        continue
                    dx = curr_pos[i][0] - prev_pos[i][0]
                    dy = curr_pos[i][1] - prev_pos[i][1]
                    act_id = 0
                    for a_i, (mx, my) in enumerate(MOVES):
                        if dx == int(mx) and dy == int(my):
                            act_id = a_i
                            break
                    obs_buf.append(prev_tokens[i])
                    next_obs_buf.append(curr_tokens[i])
                    act_buf.append(act_id)

            prev_tokens = curr_tokens
            prev_pos = curr_pos
            prev_tgt = curr_tgt
            prev_modes = curr_modes
            env.step_physics_one_tick()

        print(
            f"  [{split_name}] ep {idx + 1:2d}/{len(cfgs)} ({cfg.layout_type:14s}, {cfg.num_agvs:2d} AGVs, "
            f"ticks={env.tick:3d}) -> rows={len(act_buf)}",
            flush=True,
        )

    return write_arrow_shard(out_path, obs_buf, next_obs_buf, act_buf)


@torch.no_grad()
def collect_green_ddg(
    checkpoint: str,
    output_dir: Path,
    eps_per_spec: int = 3,
    device: str = "cuda",
) -> int:
    """Collect closed-loop DDG recovery transitions for MAPF-World fine-tuning."""
    router = MAPFWorldRouter(
        checkpoint=checkpoint,
        device=device,
        mode="hybrid",
        use_priority_tokens=True,
        safety_shield="prob_pibt",
    )
    router.policy.sample = False
    expert = PIBTRouter()
    prefs = [(1.0, 0.0), (0.5, 0.5), (0.0, 1.0)]

    obs_buf: List[np.ndarray] = []
    next_obs_buf: List[np.ndarray] = []
    act_buf: List[int] = []
    triggers = {"collision": 0, "stall": 0, "world_error": 0, "charging_conflict": 0}

    cfgs = build_green_collection_configs(seed_offset=25000, eps_per_spec=eps_per_spec)
    for ep_idx, cfg in enumerate(cfgs):
        cfg.max_ticks = 400
        pref = prefs[ep_idx % len(prefs)]
        env = DFJSPAGVEnv(cfg, router=router)
        env.reset(seed=cfg.seed)
        expert.reset(env.layout.grid, seed=cfg.seed)
        shadow_enc = ObservationEncoder()

        while not env.is_done():
            while True:
                feas = env.get_feasible_actions()
                if not feas:
                    break
                env.assign_action(feas[preference_green_teacher(env, feas, pref)])

            pogema_t = env.get_pogema_observations()
            meta_t = env.get_agv_meta()
            pos_t = [a.pos for a in env.agvs]
            tgt_t = [a.pos if a.mode == "CHARGING" else a.target for a in env.agvs]
            modes_t = [a.mode for a in env.agvs]
            prios_t = [
                0.05 if a.mode == "CHARGING" else (
                    2.5 + max(0.0, 1.0 - a.soc) * 2.0 if a.mode == "TO_CHARGE" else (
                        env.jobs[a.job_id].spec.priority + (1.0 if a.loaded else 0.5) if a.job_id is not None else 0.1
                    )
                )
                for a in env.agvs
            ]

            tokens_t = shadow_enc.encode(pogema_t, agv_meta=meta_t)
            idx_t = torch.as_tensor(tokens_t, dtype=torch.long, device=router.policy.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=router.policy.device.type == "cuda"):
                w_logits = router.policy.model(idx_t)
                pred_next_tokens, _ = router.policy.model.sample_dream(w_logits, idx=idx_t, do_sample=False)
            pred_next_np = pred_next_tokens.cpu().numpy()

            expert_acts = expert.act(pos_t, tgt_t, priorities=prios_t)
            for i, m_i in enumerate(modes_t):
                if m_i == "CHARGING":
                    expert_acts[i] = 0

            blocks_before = env.collision_blocks
            ovr_before = env.shield_overrides
            env.step_physics_one_tick()
            had_coll = (env.collision_blocks > blocks_before) or (env.shield_overrides > ovr_before)
            pos_t1 = [a.pos for a in env.agvs]

            pogema_t1 = env.get_pogema_observations()
            meta_t1 = env.get_agv_meta()
            saved_prev = shadow_enc.previous.copy()
            saved_hist = shadow_enc.history.copy()
            tokens_t1_actual = shadow_enc.encode(pogema_t1, agv_meta=meta_t1)

            expert_pos_t1 = [
                (pos_t[i][0] + int(MOVES[expert_acts[i]][0]), pos_t[i][1] + int(MOVES[expert_acts[i]][1]))
                for i in range(len(env.agvs))
            ]
            expert_pogema_t1 = [
                {
                    "global_obstacles": pogema_t[0]["global_obstacles"],
                    "global_xy": (expert_pos_t1[i][0] + 5, expert_pos_t1[i][1] + 5),
                    "global_target_xy": (tgt_t[i][0] + 5, tgt_t[i][1] + 5),
                }
                for i in range(len(env.agvs))
            ]
            shadow_enc.previous = saved_prev.copy()
            shadow_enc.history = saved_hist.copy()
            tokens_t1_expert = shadow_enc.encode(expert_pogema_t1, agv_meta=meta_t1)

            shadow_enc.previous = saved_prev
            shadow_enc.history = saved_hist
            _ = shadow_enc.encode(pogema_t1, agv_meta=meta_t1)

            for i in range(len(env.agvs)):
                if modes_t[i] in ("IDLE", "CHARGING") and pos_t[i] == tgt_t[i]:
                    continue
                stalled = (pos_t1[i] == pos_t[i]) and (pos_t[i] != tgt_t[i])
                valid_mask = tokens_t1_actual[i, 121:251] != 66
                wm_err = (
                    float(np.mean(pred_next_np[i, 121:251][valid_mask] != tokens_t1_actual[i, 121:251][valid_mask]))
                    if np.any(valid_mask)
                    else 0.0
                )
                trig = False
                if stalled:
                    triggers["stall"] += 1
                    trig = True
                elif had_coll:
                    triggers["collision"] += 1
                    trig = True
                elif modes_t[i] == "TO_CHARGE" and wm_err > 0.15:
                    triggers["charging_conflict"] += 1
                    trig = True
                elif wm_err > 0.25:
                    triggers["world_error"] += 1
                    trig = True

                if trig:
                    obs_buf.append(tokens_t[i].copy())
                    next_obs_buf.append(tokens_t1_expert[i].copy())
                    act_buf.append(int(expert_acts[i]))

        print(
            f"  [ddg] ep {ep_idx + 1:2d}/{len(cfgs)} ({cfg.layout_type:14s}, {cfg.num_agvs:2d} AGVs, "
            f"ticks={env.tick:3d}, ovr={env.shield_overrides:3d}) -> ddg_rows={len(act_buf)}",
            flush=True,
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    shard = "green-ddg-000.arrow"
    n_ddg = write_arrow_shard(output_dir / shard, obs_buf, next_obs_buf, act_buf)
    (output_dir / "train.json").write_text(
        json.dumps({"split": "train", "files": [shard]}, indent=2), encoding="utf-8"
    )
    print(f"[DDG Collect] Done: {n_ddg} rows | triggers={triggers} -> {output_dir}", flush=True)
    return n_ddg


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect Green Workshop MAPF-World Offline or DDG Dataset")
    parser.add_argument("--mode", choices=("offline", "ddg"), default="offline")
    parser.add_argument("--output-dir", type=str, default="data/green_workshop")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--train-eps-per-spec", type=int, default=8)
    parser.add_argument("--val-eps-per-spec", type=int, default=2)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "ddg":
        assert args.checkpoint, "--checkpoint required for --mode ddg"
        collect_green_ddg(args.checkpoint, out_dir, eps_per_spec=args.train_eps_per_spec, device=args.device)
        return

    n_train = collect_split("train", 1000, args.train_eps_per_spec, out_dir / "green-train-000.arrow")
    n_val = collect_split("val", 50000, args.val_eps_per_spec, out_dir / "green-val-000.arrow")

    (out_dir / "train.json").write_text(
        json.dumps({"split": "train", "files": ["green-train-000.arrow"]}, indent=2), encoding="utf-8"
    )
    (out_dir / "val.json").write_text(
        json.dumps({"split": "validation", "files": ["green-val-000.arrow"]}, indent=2), encoding="utf-8"
    )
    print(f"Done: {n_train} train rows, {n_val} val rows -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()

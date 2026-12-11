"""Train Preference-Conditioned MO-HGNN-PPO prior policy for WM-Spatial."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from env.dfjsp_agv_env import DFJSPAGVEnv, EnvConfig
from env.routers import MAPFWorldRouter, PIBTRouter
from scheduler.mo_hgnn_ppo import MOPPOConfig, MOPPOTrainer


def make_env_config(layout: str, seed: int = 0) -> EnvConfig:
    if layout == "green_micro":
        return EnvConfig(
            layout_type="green_micro",
            num_machines=4,
            num_agvs=4,
            num_initial_jobs=5,
            num_dynamic_jobs=3,
            ops_per_job_range=(3, 3),
            proc_time_range=(6, 12),
            flexibility_range=(2, 4),
            heterogeneous_speeds=True,
            urgent_job_prob=0.30,
            breakdown_prob=0.004,
            enable_green_charging=True,
            battery_init_range=(0.55, 0.85),
            agv_empty_drain=0.012,
            agv_load_drain=0.020,
            max_ticks=1200,
            seed=seed,
        )
    if layout == "green_dualzone":
        return EnvConfig(
            layout_type="green_dualzone",
            num_machines=10,
            num_agvs=12,
            num_initial_jobs=10,
            num_dynamic_jobs=6,
            ops_per_job_range=(3, 4),
            proc_time_range=(8, 18),
            flexibility_range=(2, 4),
            heterogeneous_speeds=True,
            urgent_job_prob=0.30,
            breakdown_prob=0.004,
            enable_green_charging=True,
            battery_init_range=(0.55, 0.85),
            agv_empty_drain=0.008,
            agv_load_drain=0.014,
            max_ticks=2200,
            seed=seed,
        )
    return EnvConfig(
        layout_type=layout,
        num_machines=8,
        num_agvs=12,
        num_initial_jobs=10,
        num_dynamic_jobs=6,
        ops_per_job_range=(3, 4),
        heterogeneous_speeds=True,
        urgent_job_prob=0.30,
        breakdown_prob=0.004,
        enable_green_charging=True,
        battery_init_range=(0.55, 0.85),
        max_ticks=2000,
        seed=seed,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Preference-Conditioned MO-HGNN-PPO")
    parser.add_argument("--layout", type=str, default="green_dualzone")
    parser.add_argument("--world-ckpt", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--bc-eps", type=int, default=10)
    parser.add_argument("--bc-epochs", type=int, default=5)
    parser.add_argument("--iters", type=int, default=15)
    parser.add_argument("--eps-per-iter", type=int, default=4)
    parser.add_argument("--output", type=str, default="runs/mo_hgnn_ppo/model.pt")
    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    env_cfg = make_env_config(args.layout, seed=0)
    router = MAPFWorldRouter(checkpoint=args.world_ckpt, device=device, mode="hybrid") if args.world_ckpt else PIBTRouter()
    env = DFJSPAGVEnv(env_cfg, router=router)

    ppo_cfg = MOPPOConfig()
    trainer = MOPPOTrainer(ppo_cfg, device=device)

    t0 = time.perf_counter()
    bc_loss = trainer.bc_warmstart(env, num_episodes=args.bc_eps, epochs=args.bc_epochs)
    print(f"[BC Warm-Start] loss={bc_loss:.4f} ({time.perf_counter() - t0:.1f}s)", flush=True)

    pref_pool = [(1.0, 0.0), (0.75, 0.25), (0.5, 0.5), (0.25, 0.75), (0.0, 1.0)]
    t1 = time.perf_counter()
    for it in range(args.iters):
        trajs, ep_cmax, ep_eng = [], [], []
        for e in range(args.eps_per_iter):
            if e < 2:
                pref = pref_pool[(it * 2 + e) % len(pref_pool)]
            else:
                w1 = float(np.random.uniform(0.0, 1.0))
                pref = (w1, 1.0 - w1)
            tr, met, _ = trainer.collect_episode(env, seed=1000 + it * 17 + e, preference=pref)
            trajs.append(tr)
            ep_cmax.append(met["makespan"])
            ep_eng.append(met["total_energy"])
        stats = trainer.update(trajs, progress=(it + 1) / max(1, args.iters))
        if (it + 1) % max(1, args.iters // 5) == 0 or it == 0:
            print(
                f"Iter {it + 1:3d}/{args.iters} | Cmax={np.mean(ep_cmax):5.1f} | "
                f"E_total={np.mean(ep_eng):6.1f} | p_loss={stats['policy_loss']:+.4f} | "
                f"v_loss={stats['value_loss']:.4f}",
                flush=True,
            )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": trainer.model.state_dict(), "ppo_cfg": ppo_cfg.__dict__}, out_path)
    print(f"Saved MO-HGNN-PPO checkpoint ({time.perf_counter() - t1:.1f}s) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

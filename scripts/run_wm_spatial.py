"""Run WM-Spatial online scheduling with MAPF-World + MO-HGNN-PPO + Spatial Macro Lookahead."""

from __future__ import annotations

import argparse
from typing import Tuple

import torch

from env.dfjsp_agv_env import DFJSPAGVEnv
from env.routers import MAPFWorldRouter
from scheduler.mo_hgnn_ppo import MOPPOConfig, PreferenceMOActorCritic
from scheduler.wm_lookahead import LookaheadConfig, WMLookaheadScheduler
from scripts.train_green_mo_ppo import make_env_config


def parse_pref(text: str) -> Tuple[float, float]:
    w1, w2 = (float(x.strip()) for x in text.split(","))
    s = w1 + w2
    return (w1 / s, w2 / s) if s > 0 else (0.5, 0.5)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run WM-Spatial online scheduling")
    parser.add_argument("--world-ckpt", type=str, required=True, help="Path to DDG-tuned MAPF-World checkpoint")
    parser.add_argument("--policy-ckpt", type=str, required=True, help="Path to MO-HGNN-PPO checkpoint")
    parser.add_argument("--layout", type=str, default="green_dualzone")
    parser.add_argument("--seed", type=int, default=5000)
    parser.add_argument("--pref", type=str, default="0.5,0.5", help="Preference weights w1,w2 for (makespan, energy)")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--adaptive-trigger", action="store_true", help="Enable event-triggered lookahead")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    pref = parse_pref(args.pref)

    env_cfg = make_env_config(args.layout, seed=args.seed)
    router = MAPFWorldRouter(
        checkpoint=args.world_ckpt,
        device=device,
        mode="hybrid",
        use_priority_tokens=True,
        safety_shield="prob_pibt",
    )
    env = DFJSPAGVEnv(env_cfg, router=router)

    ckpt = torch.load(args.policy_ckpt, map_location=device, weights_only=False)
    ppo_cfg = MOPPOConfig(**ckpt["ppo_cfg"]) if "ppo_cfg" in ckpt else MOPPOConfig()
    model = PreferenceMOActorCritic(
        d_model=ppo_cfg.d_model,
        n_heads=ppo_cfg.n_heads,
        n_layers=ppo_cfg.n_layers,
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    lookahead_cfg = LookaheadConfig(
        search_depth=1,
        top_k=args.top_k,
        rollout_horizon=args.horizon,
        adaptive_trigger=args.adaptive_trigger,
        use_two_scale_macro=True,
        use_wm_spatial_macro=True,
        use_wm_risk=True,
    )
    scheduler = WMLookaheadScheduler(model, cfg=lookahead_cfg, device=device)
    metrics, diag = scheduler.run_episode(env, seed=args.seed, preference=pref)

    print(
        f"[WM-Spatial] layout={args.layout} seed={args.seed} pref=({pref[0]:.2f},{pref[1]:.2f}) | "
        f"Cmax={metrics['makespan']:.1f} | E_total={metrics['total_energy']:.1f} | "
        f"BMS_viol={metrics['low_battery_violations']} | charges={metrics['num_charges']} | "
        f"completion={metrics['completion_rate']*100:.1f}% | dec_ms={diag.mean_decision_ms:.2f}"
    )


if __name__ == "__main__":
    main()

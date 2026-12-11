# WM-Spatial

Code for **WM-Spatial** (Spatial World-Model-Coupled Lookahead for Green Dynamic FJSP and Multi-AGV Charging Collaborative Scheduling).

## Structure

```text
WM-Spatial/
├── env/
│   ├── dfjsp_agv_env.py          # Green Dynamic FJSP-AGV-C environment
│   ├── layouts.py                # Workshop layouts & heterogeneous machine profiles
│   └── routers.py                # MAPF-World router (Fast/Slow heads + CS-PIBT shield) & PIBT teacher
├── model/
│   ├── tokenizer.py              # Local FOV + priority/SoC observation tokenizer
│   └── world.py                  # Dual-speed MAPF-World architecture
├── train/
│   ├── dataset.py                # Arrow IPC dataset stream
│   ├── main.py                   # Stage-1 & DDG MAPF-World trainer
│   └── configs/
│       ├── green-workshop-stage1.json
│       └── green-workshop-ddg.json
├── scheduler/
│   ├── mo_hgnn_ppo.py            # Tripartite MO-HGNN-PPO with FiLM & battery reachability mask
│   └── wm_lookahead.py           # WM-Spatial coupled macro-rollout lookahead
└── scripts/
    ├── collect_green_workshop_data.py
    ├── train_green_mo_ppo.py
    └── run_wm_spatial.py
```

## Setup

```bash
pip install -r requirements.txt
```

## Pipeline

Run all commands from the repository root (`WM-Spatial/`).

### 1. Collect Offline Workshop Trajectories
```bash
python -m scripts.collect_green_workshop_data --mode offline --output-dir data/green_workshop
```

### 2. Stage-1 MAPF-World Pre-Training
```bash
python -m train.main --config train/configs/green-workshop-stage1.json
```

### 3. Closed-Loop DDG Data Collection & Fine-Tuning
```bash
python -m scripts.collect_green_workshop_data --mode ddg --checkpoint runs/green-workshop-stage1/last.pt --output-dir data/green_workshop_ddg
python -m train.main --config train/configs/green-workshop-ddg.json
```

### 4. Train MO-HGNN-PPO Prior Policy
```bash
python -m scripts.train_green_mo_ppo --layout green_dualzone --world-ckpt runs/green-workshop-ddg/last.pt --output runs/mo_hgnn_ppo/model.pt
```

### 5. Run WM-Spatial Online Scheduling
```bash
python -m scripts.run_wm_spatial --world-ckpt runs/green-workshop-ddg/last.pt --policy-ckpt runs/mo_hgnn_ppo/model.pt --layout green_dualzone --pref 0.5,0.5
```

## License

MIT License (see [LICENSE](LICENSE)).

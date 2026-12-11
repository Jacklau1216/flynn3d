# flynn3d

3D embodied-AI research: agents that navigate a MuJoCo 3D arena with obstacles, trained by imitation (DAgger) from an analytic teacher, and rolled out from saved checkpoints.

## Credits — original paper and code

This repo is based on, and most of its code is copied/adapted from, the original FLYNN work:

- **Paper:** Benquan Wang and Jingdao Chen (2026). *FLYNN: Robust Neural Network for Robot Navigation using Fly Brain Topology.* arXiv:2607.00025. https://arxiv.org/abs/2607.00025
- **Original code:** https://github.com/ben-gitdev/fly-gym — "fly-gym: FLYNN — Robust Neural Network for Robot Navigation using Fly Brain Topology", code accompanying the paper above.

The original code is MIT licensed, Copyright (c) 2026 Benquan Wang. This repo extends that work to 3D (see the `*3d.py` agents, environment, and training scripts).

## What it does

- **Connectome RNN agents** (`agents/connectome_rnn_agent.py`, `agents/connectome_rnn_agent3d.py`) — recurrent policies inspired by connectome / graph structure.
- **Vision agents** (`agents/efficientnet_agent.py`, `agents/mobilenet_agent.py`, plus `3d` variants) — image-based policies.
- **Analytic teacher** (`agents/teacher_analytic_agent.py`, `teacher_analytic_agent3d.py`) — a planner that generates demonstrations for DAgger training.
- **3D environment** (`environment/`) — MuJoCo two-camera arena with random obstacles (`mujoco_3d.py`, `mujoco_model_random_obstacles_3d*.xml`).
- **Training** (`train/`) — DAgger training scripts for the connectome RNN and vision networks, in 2D and 3D.
- **Evaluation / rollout** — `run_connectome_rnn_checkpoint3d.py` and `run_vision_agent_checkpoint3d.py` roll out a trained policy from a saved checkpoint; `main.ipynb` is the main exploration notebook. A `play_vs_connectome_rnn.py` race-the-agent game is also included.

## Tech stack

Python, PyTorch (+CUDA), MuJoCo, Gymnasium, OpenCV, NumPy / SciPy / pandas / scikit-learn, NetworkX, Matplotlib / Seaborn, pygame-ce (for the game).

## Setup

```bash
pip install -r requirements.txt
```

Note: `requirements.txt` pins CUDA 12.x PyTorch wheels (`torch==2.15.0+cu134`). Install the PyTorch variant matching your own CUDA toolkit (see https://pytorch.org/get-started/locally/) if you need GPU support.

## Run

Roll out a trained connectome RNN checkpoint in 3D, e.g.:

```bash
python run_connectome_rnn_checkpoint3d.py --help
```

Training entry points live in `train/` (e.g. `train_connectome_rnn_dagger3d.py`, `train_visionnet_dagger3d.py`).

## Status

Active research, work in progress. No checkpoints are committed — `models/` contains code only. The `results/` plots and `__pycache__/` directories committed in the repo are hygiene items to clean up.

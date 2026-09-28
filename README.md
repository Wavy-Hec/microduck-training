# microduck-training

Training a walking policy for [Pollen Robotics' Microduck](https://github.com/pollen-robotics/microduck), a 25 cm biped, in MuJoCo Warp on my own GPU (RTX 5080, Ubuntu 22.04).

This repo doesn't contain the training code. It wraps Pollen's official training repo, [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl) (mjlab + MuJoCo Warp + PPO), with a setup script, a step-by-step guide and a log for my runs.

| File | What it is |
|---|---|
| [`setup_microduck.sh`](setup_microduck.sh) | Checks the machine, installs everything, runs the smoke test, then starts, resumes, plays and exports training runs |
| [`docs/GUIDE.md`](docs/GUIDE.md) | The full guide: every step, what success looks like, and what to do when it fails |
| [`docs/TRAINING_LOG.md`](docs/TRAINING_LOG.md) | Speed, VRAM and results for each run |

## Quick start (on Ubuntu 22.04)

### 1. Get this repo

```bash
sudo apt install git
git clone https://github.com/Wavy-Hec/microduck-training.git ~/microduck-training
cd ~/microduck-training
```

### 2. Run the steps

```bash
bash setup_microduck.sh check     # read-only: OS, NVIDIA driver, Secure Boot, auto-suspend
bash setup_microduck.sh install   # git/curl/tmux, uv, clones microduck_rl to ~/microduck_rl, ~4 GB sync, GPU check
bash setup_microduck.sh smoke     # 64 envs x 5 iterations: proves the GPU pipeline works
bash setup_microduck.sh train     # 4096 envs x 6000 iterations inside tmux session "duck"
```

If `check` reports no NVIDIA driver, it prints the exact install command for your kernel. The RTX 5080 needs the **open** driver (`nvidia-driver-580-open`). The plain `nvidia-driver-580` package doesn't work on this card. See [step 2 of the guide](docs/GUIDE.md#2-install-the-nvidia-open-driver).

### 3. While it trains, and after

```bash
tmux attach -t duck                               # watch the run (leave again: Ctrl-b, then d)
bash setup_microduck.sh board                     # TensorBoard at http://localhost:6006
bash setup_microduck.sh runs                      # list runs and their checkpoints
bash setup_microduck.sh play   <path/to/model_XXXX.pt>        # browser viewer at http://localhost:8080
bash setup_microduck.sh resume <logs/rsl_rl/velocity/<run>>   # continue a stopped run
bash setup_microduck.sh export <path/to/model_XXXX.pt> walk.onnx
```

Change the run size with environment variables, for example `ENVS=2048 ITERS=4000 RUN_NAME=walk2 bash setup_microduck.sh train`.

## Layout on Ubuntu

```
~/microduck-training/       this repo: script, guide, log
~/microduck_rl/             Pollen's training repo, cloned by `setup_microduck.sh install`
    logs/rsl_rl/velocity/   one folder per run: model_*.pt checkpoints, TensorBoard events
```

Checkpoints (`*.pt`) stay out of git. To keep a policy, export it to ONNX and commit that file.

## Why not train on Windows

mjlab lists its training requirement as "Linux + NVIDIA GPU (Turing or newer) with driver 580+". On native Windows, microduck_rl's lockfile installs a CPU-only PyTorch and training crashes before the first iteration. The fix is still an unmerged pull request, [pollen-robotics/microduck_rl#49](https://github.com/pollen-robotics/microduck_rl/pull/49).

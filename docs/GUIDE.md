# Microduck training guide

Step-by-step: from a fresh Ubuntu 22.04 boot to a trained walking policy for Pollen Robotics' Microduck, running Pollen's official training repo ([pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl)) on an RTX 5080.

Every step lists the commands, what success looks like, and the most likely fix. [`setup_microduck.sh`](../setup_microduck.sh) does all of it for you, one word per step. This file explains what the script does and what to do when it stops.

| | |
|---|---|
| Task | `Mjlab-Velocity-Flat-MicroDuck` |
| Policy rate | 50 Hz |
| Policy I/O | 65 observations → 15 joint targets |
| Pollen's version | commit 5cb94ac, 8 December 2026 |
| Parallel envs | 4096 |
| Gait budget | 4000–6000 iterations |
| Checkpoints | every 250 iterations |

Older policies and guides say 61 observations and 14 joints. In December 2026 the mouth became the 15th joint, with its position, speed, last action and command as the four extra observations.

## Why Ubuntu, not Windows

The simulator underneath, mjlab, lists its training requirement as "Linux + NVIDIA GPU (Turing or newer) with driver 580+". On native Windows the repo's lockfile installs a CPU-only PyTorch, so training crashes with an `IndexError` before the first iteration. The fix for that is an open, unmerged pull request (#49). On Ubuntu the same lockfile pulls PyTorch 2.9.1 built for CUDA 12.8, which includes kernels for the RTX 5080 (compute capability 12.0).

---

## 1. Check the Ubuntu side

Boot into Ubuntu and open a terminal (Ctrl+Alt+T). These commands change nothing. They tell you whether the GPU driver is already in place. `bash setup_microduck.sh check` runs the same checks.

```bash
lsb_release -ds              # Ubuntu 22.04.x
uname -r                     # 6.8.x = HWE kernel, 5.15.x = original kernel
nvidia-smi                   # GPU + driver version, if a driver is loaded
cat /proc/driver/nvidia/version
mokutil --sb-state           # Secure Boot on or off
echo $XDG_SESSION_TYPE       # x11 or wayland
```

- **Expect:** `nvidia-smi` shows **NVIDIA GeForce RTX 5080** with driver **580 or newer**, and the version file says **Open Kernel Module**. If so, skip to step 3.
- **If not:** "command not found", "couldn't communicate with the NVIDIA driver", or a version below 580 means you need step 2.

## 2. Install the NVIDIA open driver

Skip this if step 1 found a working driver. It takes two reboots.

The RTX 5080 is a Blackwell card. NVIDIA supports Blackwell only with its **open** kernel modules, so every package name here ends in `-open`. Ubuntu 22.04 ships version 580 of that driver (NVIDIA's long-term branch), with prebuilt modules signed by Canonical for both 22.04 kernels.

```bash
# 1. bring the system and kernel up to date, then reboot
sudo apt update && sudo apt upgrade
sudo reboot
```

```bash
# 2. see what Ubuntu offers for this GPU (look for lines ending in -open)
sudo ubuntu-drivers list

# 3a. kernel 6.8.x (uname -r): signed modules + driver in ONE command
sudo apt install linux-modules-nvidia-580-open-generic-hwe-22.04 nvidia-driver-580-open

# 3b. kernel 5.15.x instead:
sudo apt install linux-modules-nvidia-580-open-generic nvidia-driver-580-open

sudo reboot
```

Keep the modules package in the same command, or install it first. It stands in for the driver's DKMS dependency, so nothing gets compiled on your machine and Secure Boot needs no extra step. `nvidia-driver-580-open` on its own would pull in a DKMS build instead.

```bash
# 4. after the reboot, confirm the open driver is running
nvidia-smi
cat /proc/driver/nvidia/version     # "NVIDIA UNIX Open Kernel Module ..."
modinfo nvidia | grep license       # "Dual MIT/GPL"
```

> [!WARNING]
> **Never install `nvidia-driver-580` without `-open`.** Ubuntu still lists it for this card, and Ubuntu's own docs show the pattern `ubuntu-drivers install nvidia:580`, which picks that proprietary package. It fails on the RTX 5080 with a kernel message saying the GPU "requires use of the NVIDIA open kernel modules".

- **Expect:** `nvidia-smi` lists the RTX 5080 with a 580.x driver. The desktop now runs on the NVIDIA card.
- **If not:**
  - **Blue "MOK" screen on reboot:** Secure Boot is on and a DKMS build got installed. Choose Enroll MOK, confirm, and type the password you set during the install.
  - **Black screen:** at the GRUB menu press `e`, add `nomodeset` to the line starting with `linux`, press F10, then install the driver and reboot normally.
  - **"Driver/library version mismatch":** reboot.

<details>
<summary>Secure Boot, BitLocker, and why not the PPA</summary>

- Leave Secure Boot as it is. Windows 11 may treat a Secure Boot change as a reason to ask for its BitLocker recovery key, and the signed modules above work with Secure Boot on. `mokutil --sb-state` shows its state from Ubuntu.
- Skip the graphics-drivers PPA and NVIDIA's `.run` installer. The PPA's 22.04 build of 580 is older than Ubuntu's and has no signed modules.
- Skip a system CUDA toolkit. The PyTorch and Warp packages bring their own CUDA runtime and need only the driver.
- `sudo ubuntu-drivers install` with no argument also works if `ubuntu-drivers list` puts an `-open` package first. It may choose 595-open instead of 580-open; both are new enough.

</details>

## 3. Install git, curl, tmux and uv

A fresh 22.04 desktop has neither git nor curl. Training needs git twice: uv uses it to fetch the servo-model package, and the trainer calls it to record a diff of your code in every run. tmux keeps training alive when you close the terminal. uv manages Python: the repo needs Python 3.12 and 22.04 ships 3.10, so uv downloads its own copy.

```bash
sudo apt install git curl tmux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

- **Expect:** open a new terminal, then `uv --version` prints a version.
- **If not:** `uv: command not found` in the same terminal is normal until you open a new one; the installer adds `~/.local/bin` to your PATH.

## 4. Get the code and its dependencies

This downloads about 4 GB and takes 8 GB on disk.

The code is pinned to the version this repo was tested with. `REPO_REF=develop bash setup_microduck.sh install` takes the newest one instead. `uv sync` installs exactly what the lockfile pins: mjlab 1.3.0, MuJoCo 3.10.0, MuJoCo Warp 3.8.1, Warp 1.12.0 and PyTorch 2.9.1 built for CUDA 12.8. Every compiled package in the lock has a Linux wheel that runs on 22.04, so nothing is built from source.

```bash
cd ~
git clone https://github.com/pollen-robotics/microduck_rl
cd microduck_rl
git checkout 5cb94ac
UV_HTTP_TIMEOUT=600 uv sync
```

- **Expect:** a few minutes of downloads, ending with a list of installed packages and a new `.venv` folder.
- **If not:** a timeout on a large wheel means running the same `uv sync` line again; it resumes. Don't `pip install` anything into `.venv`, because `uv run` resets it to the lockfile.

## 5. Confirm PyTorch sees the GPU

Run this, and the steps after it, in `~/microduck_rl`.

```bash
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"
uv run list-envs --keyword MicroDuck
```

- **Expect:** `True NVIDIA GeForce RTX 5080 (12, 0)`, then a task list that includes `Mjlab-Velocity-Flat-MicroDuck`.
- **If not:** `False` means the driver isn't loaded, so go back to step 2. A line starting `[WARN] Failed to load task package` means the MicroDuck package failed to import and all its tasks vanish. The reason is in that warning; it's not a typo in the task name.

## 6. Run the smoke test

This takes about a minute.

This runs 64 simulated ducks for 5 training iterations. The repo's own notes say it catches about 95% of configuration errors, and never to start a long run without it. The trainer puts the simulation on the GPU without falling back, so a clean finish proves PyTorch, Warp and MuJoCo Warp all run on the RTX 5080. `--agent.logger tensorboard` keeps logs local; the default logger is Weights & Biases, which needs an account.

```bash
uv run train Mjlab-Velocity-Flat-MicroDuck --env.scene.num-envs 64 --agent.max_iterations 5 --agent.logger tensorboard
```

- **Expect:** five iteration summaries, then a new folder `logs/rsl_rl/velocity/<date>_<time>_velocity/` holding `model_0.pt` and `model_4.pt`. The first run spends extra time compiling GPU kernels; later runs start faster.
- **If not:**
  - `IndexError: list index out of range` in `select_gpus` means PyTorch has no GPU. Recheck step 5.
  - An `ImportError` mentioning git means git is missing: run `sudo apt install git`.

## 7. Look at the duck (optional)

A zero-action policy loads the robot and scene without any checkpoint, so you can confirm the viewer works before investing hours. The browser viewer is the safer choice: it runs on port 8080 and has sliders for commanding a walking speed, which you'll use in step 11.

```bash
uv run play Mjlab-Velocity-Flat-MicroDuck --agent zero --num-envs 1 --viewer viser
# then open http://localhost:8080 in Firefox
```

- **Expect:** the 25 cm duck standing limp on a flat floor, since its policy outputs zeros.
- **If not:** for the desktop window instead, use `--viewer native`. On a Wayland session MuJoCo 3.10's window can come up borderless and only close with Ctrl+C (mujoco issue #1427). Either log in with "Ubuntu on Xorg" (gear icon on the login screen) or prefix the command with `PYGLFW_LIBRARY_VARIANT=x11`.

## 8. Find the fastest number of ducks

This takes a minute or two per number.

```bash
bash setup_microduck.sh speed                # 2048, 4096 and 8192 ducks
bash setup_microduck.sh speed 3072 6144      # or your own
```

- **Expect:** a table with the time per iteration, the steps per second, the memory and how long 6000 iterations would take. More ducks give more experience per second until the card is full.
- **If not:** a number that doesn't fit in memory is reported and the test ends there. Take the one before it.

Put the winner in front of the training command, for example `ENVS=8192 bash setup_microduck.sh train`. Use the same number for every run you want to compare.

## 9. Start the full training run

Plan for one to four hours, or more.

Run it inside tmux so it survives a closed terminal, a logout or a crashed desktop. Always cap the iterations: the config default is 50,000, which would run until you stop it. The repo budgets 4000–6000 iterations for a walking gait, and each iteration collects 24 steps from every environment.

```bash
# stock Ubuntu never auto-suspends on AC power; this makes sure
gsettings get org.gnome.settings-daemon.plugins.power sleep-inactive-ac-timeout   # want 0
gsettings set org.gnome.settings-daemon.plugins.power sleep-inactive-ac-type 'nothing'

tmux new -s duck
cd ~/microduck_rl
uv run train Mjlab-Velocity-Flat-MicroDuck --env.scene.num-envs 4096 --agent.max_iterations 6000 --agent.run-name walk1 --agent.logger tensorboard
# leave it running: press Ctrl-b, then d.   come back: tmux attach -t duck
```

- **Expect:** a new iteration summary every few seconds, including the time per iteration. Multiply that by 6000 to get your finish time. Checkpoints land every 250 iterations; the last one is `model_5999.pt`.
- **If not:**
  - **CUDA out of memory:** the card also drives your desktop. Stop with Ctrl+C and rerun with `--env.scene.num-envs 2048`.
  - **Continuing a stopped run:** add `--agent.resume True --agent.load-run <run folder name>`. Name the folder explicitly, because the default picks the last folder alphabetically, which may be a smoke test. On resume, `--agent.max_iterations` counts additional iterations. `bash setup_microduck.sh resume logs/rsl_rl/velocity/<run>` does this for you.

The script adds the run to [TRAINING_LOG.md](TRAINING_LOG.md) when it ends. For a run you stopped early, `bash setup_microduck.sh log logs/rsl_rl/velocity/<run>` does it.

## 10. Watch it learn

Open a second terminal.

```bash
cd ~/microduck_rl
uv run tensorboard --logdir logs/rsl_rl/velocity     # open http://localhost:6006

nvidia-smi dmon -o T                                 # GPU power, temperature, load, once per second
```

What healthy looks like, from the repo's own training notes and open issues:

- [ ] Every penalty term under `Episode_Reward/` stays at or below 0. A positive penalty means the reward is being gamed.
- [ ] The main velocity-tracking reward keeps rising, not only the total reward.
- [ ] `Metrics/twist/error_vel_xy` drops below about 0.42–0.43. Runs that flatten out there have usually learned to stand or step in place (issue #46).

## 11. Pick the best checkpoint

The last checkpoint is often not the best: in one community run, iteration 4500 beat 5999. Play a few around the end, for example 3750, 4500, 5250 and 5999.

```bash
ls logs/rsl_rl/velocity/                          # find your walk1 folder
uv run play Mjlab-Velocity-Flat-MicroDuck --checkpoint-file logs/rsl_rl/velocity/<run>/model_4500.pt --num-envs 1 --viewer viser
```

In the viewer at localhost:8080, open the Controls tab, then Commands, then Twist. Tick Enable and drag `lin_vel_x`. The override steers only the environment currently selected. Try a slow speed like 0.1 m/s and a normal one like 0.3 m/s.

> [!NOTE]
> **The playback pushes the duck around.** Play mode shoves it every 0.5 to 1 s, which can nudge a policy into stepping and hide that it can't start by itself. The next step measures that without any shoves.

## 12. Measure slow starts

This is the point of this repo: how many ducks start walking from a standstill, at each speed they are told to walk?

```bash
bash setup_microduck.sh starts logs/rsl_rl/velocity/<run>/model_4500.pt --film race.mp4
```

- **Expect:** a table with seven speeds, how many of 64 ducks started and fell at each, and a film of the race in `~/microduck_rl/race.mp4`.
- **If not:** `--ducks 16` makes it lighter. An error while filming means MuJoCo can't draw without a window; put `MUJOCO_GL=egl` in front.

Pollen's own policies work here too. Download the `.onnx` file from [their page on Hugging Face](https://huggingface.co/pollen-robotics/microduck-policies) and give its path instead.

Then train the changed task and measure it the same way:

```bash
bash setup_microduck.sh train slow-start
```

For a quicker first look, continue the walking run instead of starting over. The comparison is less fair, because that duck has trained longer:

```bash
ITERS=1500 bash setup_microduck.sh resume logs/rsl_rl/velocity/<run> slow-start
```

## 13. Export to ONNX and drive it

The robot runs ONNX, not PyTorch checkpoints. Only `scripts/export.py` bakes the observation normalizer into the file. A hand-converted checkpoint looks fine in the viewer but gets raw observations on the robot. The rehearsal script then runs your ONNX on the CPU with the modelled XL330 servos, and you steer it from the keyboard.

```bash
uv run scripts/export.py Mjlab-Velocity-Flat-MicroDuck --checkpoint-file "$PWD/logs/rsl_rl/velocity/<run>/model_4500.pt" --onnx-file walk.onnx
uv run scripts/infer_policy.py --walking walk.onnx     # steer with the arrow keys, typed in the terminal
```

- **Expect:** `walk.onnx` in the repo folder, with 65 inputs and 15 joint targets. A MuJoCo window opens. Keys go to the terminal, not the 3D window: Up and Down change forward speed, and Left and Right turn or sidestep (the script prints which). It uses the same desktop window as `--viewer native`, so the Wayland note in step 7 applies.
- **If not:** the run folder also holds an auto-saved `.onnx` from every checkpoint save. For anything headed to hardware, use the one from `export.py`. Loading onto a real Microduck (`uv run publish`, then `robotctl` on the robot) only matters once you have one. The first robots shipped in December 2026.

---

## How long a run takes

I haven't found published numbers for an RTX 5080. The README promises "~1-2 h for a usable gait at 4096 envs" without naming a GPU. Community runs of the same task:

| GPU | Run | Wall clock |
|---|---:|---|
| RTX 5090 | 4000 it | 58 min |
| RTX 4090 (in WSL2) | 6000 it | ≈ 4 h 23 min |
| RTX 4060 | 1500 it | ≈ 1.5 h ("wobbly duck") |
| RTX 5080 (mine) | 6000 it | not logged yet; it goes in [TRAINING_LOG.md](TRAINING_LOG.md) |

Whether 4096 environments fit in 16 GB is also unmeasured. A 12 GB RTX 4070 reportedly ran 4096, so it should fit. Check `nvidia-smi` during the first minutes.

## Traps worth knowing before you start

- **Two different ducks.** Open Duck Mini (apirrone's Open_Duck_Playground) is a different, larger robot trained with JAX and MuJoCo Playground. Its guides don't apply here. The blog post that trains a Microduck with Stable-Baselines3 in minutes doesn't match the official repo either.
- **A task name that doesn't exist.** `Mjlab-PoliteBow-Flat-MicroDuck` appears in Pollen's README but isn't registered. Trust `uv run list-envs`.
- **Automatic updates mid-run.** If Ubuntu updates the NVIDIA packages while you train, new GPU programs (including `nvidia-smi`) fail with "Driver/library version mismatch" until you reboot. In the reported case the run already in progress kept going, so let it finish, then reboot.
- **Don't upgrade the lockfile.** The servo-model package notes that mjlab 1.3 breaks with MuJoCo Warp 3.9.1 and later, so skip `uv lock --upgrade`.
- **Clock jumps between OSes.** Windows keeps the hardware clock in local time and Ubuntu in UTC, so one of them shows the wrong time right after you switch until it syncs. Run folder names use Ubuntu's clock.
- **Moving files.** Shut Windows down fully rather than hibernating, or Ubuntu mounts the Windows drives read-only. Turn off Fast Startup in Windows too.

## See a trained duck right now

Pollen's browser simulator runs the official pretrained policies with MuJoCo compiled to WebAssembly: <https://huggingface.co/spaces/pollen-robotics/microduck-simulator>. It shows the gait your training is aiming for, with nothing to install.

## Sources

- [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl): README, repo notes, pyproject.toml, uv.lock and task config (commit 5cb94ac)
- [mujocolab/mjlab](https://github.com/mujocolab/mjlab): installation docs, and the v1.3.0 source of `train.py` and `play.py`
- [NVIDIA 580 driver README](https://download.nvidia.com/XFree86/Linux-x86_64/580.178.04/README/kernel_open.html): open kernel modules required for Blackwell
- [Ubuntu jammy packages](https://packages.ubuntu.com/jammy-updates/nvidia-driver-580-open): nvidia-driver-580-open and signed linux-modules-nvidia-580-open-*
- [Ubuntu NVIDIA driver guide](https://ubuntu.com/server/docs/how-to/graphics/install-nvidia-drivers/): ubuntu-drivers, signed modules and Secure Boot
- [Issue #46](https://github.com/pollen-robotics/microduck_rl/issues/46) (runs converging to standing) and [issue #59](https://github.com/pollen-robotics/microduck_rl/issues/59) (can't start from rest)
- [mujoco issue #1427](https://github.com/google-deepmind/mujoco/issues/1427): native viewer under Wayland
- [CdyDoodle/maxy_duck](https://github.com/CdyDoodle/maxy_duck): community training timings and checkpoint comparison

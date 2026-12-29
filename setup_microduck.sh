#!/usr/bin/env bash
# Microduck training for Ubuntu 22.04 and an NVIDIA RTX 5080.
# Wraps the official repo: https://github.com/pollen-robotics/microduck_rl
#
#   bash setup_microduck.sh check      read-only: OS, kernel, driver, Secure Boot, suspend, disk
#   bash setup_microduck.sh install    git/curl/tmux, uv, clone, uv sync, GPU check, task list
#   bash setup_microduck.sh smoke      64 envs x 5 iterations: proves the GPU pipeline works
#   bash setup_microduck.sh speed      which number of ducks trains fastest on this card
#   bash setup_microduck.sh train [walk|slow-start]    full run in a tmux session named "duck"
#   bash setup_microduck.sh board      TensorBoard on the training logs
#   bash setup_microduck.sh runs       list runs and their checkpoints
#   bash setup_microduck.sh play   PATH/TO/model_XXXX.pt    browser viewer on :8080
#   bash setup_microduck.sh starts PATH/TO/model_XXXX.pt    how many ducks start walking from rest
#   bash setup_microduck.sh resume logs/rsl_rl/velocity/<run> [walk|slow-start]    train a run further
#   bash setup_microduck.sh export PATH/TO/model_XXXX.pt [out.onnx]
#   bash setup_microduck.sh log    logs/rsl_rl/velocity/<run>    add a run to docs/TRAINING_LOG.md
#
# Settings: ENVS=4096 ITERS=6000 RUN_NAME=walk1 VIEWER=viser REPO_DIR=~/microduck_rl
#   REPO_REF=develop       Pollen's newest code instead of the version this was tested with
#   EXTRA="--seed 2"       more options for Pollen's trainer
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_URL="https://github.com/pollen-robotics/microduck_rl"
REPO_DIR="${REPO_DIR:-$HOME/microduck_rl}"
REPO_REF="${REPO_REF:-5cb94ac}"  # 8 December 2026
TASK="Mjlab-Velocity-Flat-MicroDuck"
SLOW_START_TASK="Mjlab-SlowStart-Flat-MicroDuck"
ENVS="${ENVS:-4096}"
ITERS="${ITERS:-6000}"
MIN_DRIVER=580          # mjlab: "Linux + NVIDIA GPU (Turing or newer) with driver 580+"
LOG_ROOT="logs/rsl_rl/velocity"

say()  { printf '\n\033[1;36m== %s\033[0m\n' "$*"; }
ok()   { printf '  \033[32mok  \033[0m %s\n' "$*"; }
warn() { printf '  \033[33mwarn\033[0m %s\n' "$*"; }
bad()  { printf '  \033[31mfail\033[0m %s\n' "$*"; }
die()  { bad "$*"; exit 1; }

ensure_uv_on_path() {
  export PATH="$HOME/.local/bin:$PATH"
  command -v uv >/dev/null || die "uv not found. Run: bash $0 install"
}

in_repo() {
  [ -d "$REPO_DIR/.git" ] || die "$REPO_DIR not found. Run: bash $0 install"
  cd "$REPO_DIR"
}

driver_help() {
  # RTX 50-series (Blackwell) runs only on NVIDIA's OPEN kernel modules. Never pick a package without "-open".
  local k flavor
  k=$(uname -r)
  case "$k" in
    6.8.*)  flavor="generic-hwe-22.04" ;;
    5.15.*) flavor="generic" ;;
    *)      flavor="" ;;
  esac
  echo
  echo "  To install the driver:"
  echo "    1. Update and reboot first:   sudo apt update && sudo apt upgrade   (then reboot)"
  if [ -n "$flavor" ]; then
    echo "    2. Install the open driver with Canonical's signed prebuilt modules, in ONE command"
    echo "       (the modules package stands in for DKMS, so nothing is compiled and Secure Boot just works):"
    echo "         sudo apt install linux-modules-nvidia-580-open-$flavor nvidia-driver-580-open"
  else
    echo "    2. Kernel $k is neither the 22.04 GA (5.15) nor HWE (6.8) kernel. See the guide's driver step."
  fi
  echo "    3. Reboot. (A blue MOK screen only appears if a DKMS build slipped in: choose Enroll MOK.)"
  echo "    4. Run: bash $0 check"
  echo "  Do NOT install nvidia-driver-580 (no '-open'): it does not support the RTX 5080."
}

cmd_check() {
  local problems=0

  say "System"
  echo "  $(lsb_release -ds 2>/dev/null || grep PRETTY_NAME /etc/os-release | cut -d= -f2)"
  echo "  kernel $(uname -r)"
  grep -q 'VERSION_ID="22.04"' /etc/os-release || warn "this script was written for Ubuntu 22.04"
  echo "  free space in \$HOME: $(df -h "$HOME" | awk 'NR==2{print $4}') (first uv sync downloads ~4 GB of wheels)"

  say "Secure Boot"
  if command -v mokutil >/dev/null; then
    echo "  $(mokutil --sb-state 2>&1 | head -1)"
  else
    warn "mokutil not installed; can't read Secure Boot state"
  fi

  say "NVIDIA driver"
  if command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then
    local name drv major
    name=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
    drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
    major=${drv%%.*}
    if [ "$major" -ge "$MIN_DRIVER" ]; then ok "$name, driver $drv"; else bad "$name, driver $drv is older than $MIN_DRIVER"; problems=1; fi
    if grep -qi 'open kernel module' /proc/driver/nvidia/version 2>/dev/null; then
      ok "open kernel modules loaded (required for RTX 50-series)"
    else
      warn "could not confirm open kernel modules: $(head -1 /proc/driver/nvidia/version 2>/dev/null)"
    fi
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader | sed 's/^/  VRAM used by desktop now: /'
  else
    bad "nvidia-smi does not work, so no NVIDIA driver is loaded"
    problems=1
  fi
  if [ "$problems" -ne 0 ]; then
    driver_help
  fi

  say "Desktop session"
  echo "  XDG_SESSION_TYPE=${XDG_SESSION_TYPE:-unset}"
  if [ "${XDG_SESSION_TYPE:-}" = "wayland" ]; then
    warn "Wayland: MuJoCo's native viewer can open a borderless window (mujoco#1427)."
    echo "    Use the browser viewer (the script's default), or pick 'Ubuntu on Xorg' at the login screen."
  fi

  say "Auto-suspend (a suspend mid-run kills training)"
  if command -v gsettings >/dev/null; then
    local t k
    t=$(gsettings get org.gnome.settings-daemon.plugins.power sleep-inactive-ac-timeout 2>/dev/null || true)
    k=$(gsettings get org.gnome.settings-daemon.plugins.power sleep-inactive-ac-type 2>/dev/null || true)
    if [ -z "$t" ]; then
      warn "could not read the setting; make sure the PC does not suspend by itself"
    elif [ "$t" = "0" ] || [ "$k" = "'nothing'" ]; then
      ok "auto-suspend on AC is off (timeout=$t, action=$k)"
    else
      warn "auto-suspend on AC is ON (timeout=${t}s, action=$k). Turn it off with:"
      echo "    gsettings set org.gnome.settings-daemon.plugins.power sleep-inactive-ac-type 'nothing'"
    fi
  fi

  say "Tools"
  local c
  for c in git curl tmux uv; do
    if command -v "$c" >/dev/null || [ -x "$HOME/.local/bin/$c" ]; then ok "$c"; else warn "$c missing (install step adds it)"; fi
  done
  if [ -d "$REPO_DIR/.git" ]; then
    ok "repo at $REPO_DIR ($(git -C "$REPO_DIR" rev-parse --short HEAD))"
  else
    warn "repo not cloned yet"
  fi

  echo
  [ "$problems" -eq 0 ] && echo "Ready for: bash $0 install" || echo "Fix the failures above first."
  return "$problems"
}

cmd_install() {
  say "apt packages"
  local need=()
  for c in git curl tmux; do command -v "$c" >/dev/null || need+=("$c"); done
  if [ "${#need[@]}" -gt 0 ]; then
    sudo apt-get update
    sudo apt-get install -y "${need[@]}"
  fi
  ok "git, curl, tmux"

  say "uv"
  export PATH="$HOME/.local/bin:$PATH"
  if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
  fi
  ok "$(uv --version)"

  say "microduck_rl"
  if [ -d "$REPO_DIR/.git" ]; then
    git -C "$REPO_DIR" fetch origin
  else
    git clone "$REPO_URL" "$REPO_DIR"
  fi
  cd "$REPO_DIR"
  # a branch as it is on GitHub, or else a commit
  git checkout --quiet --detach "$(git rev-parse --verify --quiet "origin/$REPO_REF" || echo "$REPO_REF")"
  ok "version $(git log -1 --format='%h of %ad' --date=short)"

  say "uv sync (first run downloads ~4 GB; uv also fetches its own Python 3.12)"
  UV_HTTP_TIMEOUT=600 uv sync

  say "GPU check"
  uv run python - <<'PY'
import torch
ok = torch.cuda.is_available()
print("  torch", torch.__version__, "| CUDA build", torch.version.cuda, "| GPU visible:", ok)
if not ok:
    raise SystemExit("  torch cannot see the GPU. Check the driver with: nvidia-smi")
print("  device:", torch.cuda.get_device_name(0), "| compute capability:", torch.cuda.get_device_capability(0))
PY

  say "Registered MicroDuck tasks"
  uv run list-envs --keyword MicroDuck || true  # its exit code is the number of tasks it found
  echo
  echo "Next: bash $0 smoke"
}

cmd_smoke() {
  ensure_uv_on_path; in_repo
  say "Smoke test: 64 envs x 5 iterations"
  # shellcheck disable=SC2086  # EXTRA is a list of options
  uv run train "$TASK" --env.scene.num-envs 64 --agent.max_iterations 5 --agent.logger tensorboard ${EXTRA:-}
  echo
  ok "smoke test finished"
  echo "Next: bash $0 speed, or straight to: bash $0 train"
}

cmd_speed() {
  ensure_uv_on_path; in_repo
  say "Speed test"
  uv run python "$HERE/tools/speed_test.py" "$@"
}

# start_run <walk|slow-start> <run name> [more options for the trainer]
start_run() {
  local kind="$1" name="$2" trainer run log
  shift 2
  case "$kind" in
    walk)       trainer="uv run train $TASK" ;;
    slow-start) trainer="uv run python $(printf %q "$HERE/slow_start/train.py") $SLOW_START_TASK" ;;
    *) die "unknown kind of training: $kind (walk or slow-start)" ;;
  esac
  command -v tmux >/dev/null || die "tmux missing. Run: bash $0 install"
  if tmux has-session -t duck 2>/dev/null; then
    die "a tmux session 'duck' already exists. Watch it with: tmux attach -t duck"
  fi
  run="$trainer --env.scene.num-envs $ENVS --agent.max_iterations $ITERS --agent.run-name $name --agent.logger tensorboard $* ${EXTRA:-}"
  log="uv run python $(printf %q "$HERE/tools/log_run.py") \"\$(ls -td $LOG_ROOT/*_$name | head -1)\""
  say "Starting in tmux session 'duck'"
  echo "  $run"
  tmux new-session -d -s duck -c "$REPO_DIR" "$run && $log; echo; echo 'Training exited. Press Enter to close.'; read -r"
  echo
  echo "  Watch it:      tmux attach -t duck      (leave it running: Ctrl-b then d)"
  echo "  GPU load:      nvidia-smi dmon -o T"
  echo "  Curves:        bash $0 board"
  echo "  Checkpoints:   every 250 iterations, and the last one"
  echo "  Out of memory? Stop it (Ctrl-c inside tmux) and run it again with ENVS=2048 in front"
}

cmd_train() {
  ensure_uv_on_path; in_repo
  local kind="${1:-walk}"
  start_run "$kind" "${RUN_NAME:-$([ "$kind" = walk ] && echo walk1 || echo slow1)}"
}

cmd_board() {
  ensure_uv_on_path; in_repo
  say "TensorBoard at http://localhost:6006 (Ctrl-c to stop)"
  uv run tensorboard --logdir "$LOG_ROOT"
}

cmd_runs() {
  in_repo
  say "Runs in $REPO_DIR/$LOG_ROOT, oldest first"
  local run
  for run in "$LOG_ROOT"/*/; do
    compgen -G "${run}model_*.pt" >/dev/null || continue
    echo "  $run"
    echo "      $(cd "$run" && printf '%s\n' model_*.pt | sort -t_ -k2 -n | tail -4 | paste -sd' ')"
  done
}

cmd_play() {
  ensure_uv_on_path; in_repo
  local ck="${1:-}" viewer="${VIEWER:-viser}"
  [ -n "$ck" ] || die "usage: bash $0 play PATH/TO/model_XXXX.pt   (VIEWER=native for the desktop window)"
  ck=$(realpath "$ck")
  say "Playing $ck"
  if [ "$viewer" = "viser" ]; then
    echo "  Open http://localhost:8080 . To command a speed: Controls tab > Commands > Twist > Enable, then lin_vel_x."
  fi
  uv run play "$TASK" --checkpoint-file "$ck" --num-envs 1 --viewer "$viewer"
}

cmd_starts() {
  ensure_uv_on_path; in_repo
  [ -f "${1:-}" ] || die "usage: bash $0 starts PATH/TO/model_XXXX.pt   (or an .onnx; paths start in $REPO_DIR)"
  uv run python "$HERE/slow_start/measure.py" "$@"
}

cmd_resume() {
  ensure_uv_on_path; in_repo
  local dir="${1:-}" kind="${2:-walk}"
  [ -n "$dir" ] && [ -d "$dir" ] || die "usage: bash $0 resume logs/rsl_rl/velocity/<run> [walk|slow-start]   (ITERS = extra iterations)"
  compgen -G "$dir/model_*.pt" >/dev/null || die "no model_*.pt checkpoints in $dir"
  dir=$(basename "$dir")
  # a run folder is <date>_<time>_<name>
  start_run "$kind" "${RUN_NAME:-$(cut -d_ -f3- <<<"$dir")_$kind}" --agent.resume True --agent.load-run "$dir"
}

cmd_log() {
  ensure_uv_on_path; in_repo
  [ -d "${1:-}" ] || die "usage: bash $0 log logs/rsl_rl/velocity/<run>"
  uv run python "$HERE/tools/log_run.py" "$1"
}

cmd_export() {
  ensure_uv_on_path; in_repo
  local ck="${1:-}" out="${2:-walk.onnx}"
  [ -n "$ck" ] || die "usage: bash $0 export PATH/TO/model_XXXX.pt [out.onnx]"
  ck=$(realpath "$ck")
  say "Exporting $ck -> $out"
  uv run scripts/export.py "$TASK" --checkpoint-file "$ck" --onnx-file "$out"
  ok "wrote $REPO_DIR/$out. Rehearse it with the keyboard: uv run scripts/infer_policy.py --walking $out"
}

command="${1:-}"
case "$command" in
  check|install|smoke|speed|train|board|runs|play|starts|resume|export|log) shift; "cmd_$command" "$@" ;;
  *) awk 'NR > 1 { if (!/^#/) exit; sub(/^# ?/, ""); print }' "$0"; exit 1 ;;
esac

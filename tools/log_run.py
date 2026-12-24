"""Adds a finished run to docs/TRAINING_LOG.md, from the files the run left behind.

cd ~/microduck_rl
uv run python ~/microduck-training/tools/log_run.py logs/rsl_rl/velocity/<run>
"""

import re
import subprocess
import sys
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

LOG = Path(__file__).parents[1] / "docs" / "TRAINING_LOG.md"
MARK = "<!-- runs -->"
WARM_UP = 5  # the first iterations are slower


def setting(file, name):
    """One value from a run's saved settings, which are plain `name: value` lines."""
    return re.search(rf"^\s*{name}: (.+)$", file.read_text(), re.MULTILINE)[1]


def main():
    run = Path(sys.argv[1])
    events = EventAccumulator(str(run))
    events.Reload()
    speed_error = events.Scalars("Metrics/twist/error_vel_xy")
    first, last = speed_error[0], speed_error[-1]
    hours = (last.wall_time - first.wall_time) / 3600
    settled = speed_error[min(WARM_UP, len(speed_error) - 2)]
    per_iteration = (last.wall_time - settled.wall_time) / (last.step - settled.step)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()

    row = [
        run.name[:10],
        run.name[20:],
        setting(run / "params" / "env.yaml", "num_envs"),
        f"{first.step} to {last.step}",
        f"{per_iteration:.2f} s",
        f"{hours:.1f} h",
        f"{last.value:.2f} m/s",
        commit,
        "",
    ]
    text = LOG.read_text()
    LOG.write_text(text.replace(MARK, f"| {' | '.join(row)} |\n{MARK}"))
    print(f"added to {LOG}:\n| {' | '.join(row)} |")


if __name__ == "__main__":
    main()

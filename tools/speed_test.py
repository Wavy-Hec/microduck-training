"""Which number of ducks trains fastest on this graphics card?

    cd ~/microduck_rl
    uv run python ~/microduck-training/tools/speed_test.py              # 2048, 4096 and 8192
    uv run python ~/microduck-training/tools/speed_test.py 3072 6144    # or your own

It trains each number for a few iterations and shows the time and memory they took.
"""

import argparse
import re
import subprocess
from statistics import mean

TASK = "Mjlab-Velocity-Flat-MicroDuck"
STEPS_PER_ITERATION = 24
WARM_UP = 5  # the first iterations are slower
MEASURED = 10
FULL_RUN = 6000


def memory_gb():
    """What the card holds right now, the desktop included. 0 without an NVIDIA card."""
    query = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    try:
        return int(subprocess.run(query, capture_output=True, text=True, check=True).stdout.split()[0]) / 1024
    except (OSError, subprocess.CalledProcessError):
        return 0.0


def train(ducks, extra):
    """Seconds per iteration and the most memory seen, or None if the run failed."""
    command = ["uv", "run", "train", TASK, "--env.scene.num-envs", str(ducks)]
    command += ["--agent.max-iterations", str(WARM_UP + MEASURED), "--agent.logger", "tensorboard"]
    command += ["--agent.experiment-name", "speed_test", *extra]
    seconds, memory, lines = [], 0.0, []
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as run:
        for line in run.stdout:
            lines.append(line)
            if found := re.search(r"Iteration time: ([\d.]+)s", line):
                seconds.append(float(found[1]))
                memory = max(memory, memory_gb())
    if run.returncode or len(seconds) <= WARM_UP:
        print("".join(lines[-15:]))
        return None
    return mean(seconds[WARM_UP:]), memory


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("ducks", type=int, nargs="*", default=[2048, 4096, 8192])
    args, extra = parser.parse_known_args()

    rows = []
    for ducks in args.ducks:
        print(f"{ducks} ducks: training {WARM_UP + MEASURED} iterations", flush=True)
        result = train(ducks, extra)
        if result is None:
            print(f"{ducks} ducks did not finish, most likely because the card ran out of memory")
            break
        rows.append((ducks, *result, ducks * STEPS_PER_ITERATION / result[0]))

    print(f"\n| Ducks | Per iteration | Steps per second | Memory | {FULL_RUN} iterations |")
    print("|---:|---:|---:|---:|---:|")
    for ducks, seconds, memory, speed in rows:
        hours, minutes = divmod(round(seconds * FULL_RUN / 60), 60)
        print(f"| {ducks} | {seconds:.2f} s | {speed:,.0f} | {memory:.1f} GB | {hours} h {minutes:02} min |")
    if rows:
        best = max(rows, key=lambda row: row[-1])[0]
        print(f"\nMost steps per second: {best} ducks.  ENVS={best} bash setup_microduck.sh train")


if __name__ == "__main__":
    main()

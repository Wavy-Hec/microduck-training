"""How many ducks start walking from a standstill, at each speed they are told to walk?

    cd ~/microduck_rl
    uv run python ~/microduck-training/slow_start/measure.py logs/rsl_rl/velocity/<run>/model_5999.pt

It takes a checkpoint (.pt) or an exported policy (.onnx), so Pollen's own ducks can be measured
too. Every duck stands still for 2 seconds, is told to walk forward, and gets 6 seconds. It has
started if it does at least half of the asked speed in the last 3 of them.

--film race.mp4 shows one duck for each speed on a start line, the middle one of its group.
"""

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

import mjlab_microduck.tasks  # noqa: F401  adds Pollen's tasks to the list
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

TASK = "Mjlab-Velocity-Flat-MicroDuck"
SPEEDS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]  # m/s, training goes up to 0.4
SIGNS = [f"{speed:.2f} m/s" for speed in SPEEDS]
STAND_S, WALK_S, JUDGED_S = 2.0, 6.0, 3.0
FILMED_S = 4.0  # after the word, the fastest duck is off the track by then
FALLEN_DEG = 60
NEVER = (1e6, 1e6)


def make_env(num_ducks, device, seed):
    """The training world with its random ducks (weight, friction, sensors), but nobody pushes them."""
    cfg = load_env_cfg(TASK)
    cfg.scene.num_envs = num_ducks
    cfg.seed = seed
    cfg.episode_length_s = 1e6
    cfg.terminations = {}
    del cfg.events["push_robot"]
    for command in cfg.commands.values():
        command.resampling_time_range = NEVER
    return ManagerBasedRlEnv(cfg=cfg, device=device)


def load_policy(path, env):
    """A function from what the ducks sense to what their joints should do."""
    if path.suffix == ".onnx":
        sys.path.append(str(Path.cwd() / "scripts"))
        from velstand_bench import OnnxMLP  # Pollen's, it also runs the older policies without a mouth

        network = OnnxMLP(str(path), env.device)
        return lambda obs: network(obs["actor"])
    agent = load_rl_cfg(TASK)
    runner = load_runner_cls(TASK)(RslRlVecEnvWrapper(env), asdict(agent), device=env.device)
    runner.load(str(path), load_cfg={"actor": True}, strict=True, map_location=env.device)
    return runner.get_inference_policy(device=env.device)


def tell(env, forward):
    """Tell every duck how fast to walk forward, and to keep its head, body and mouth at rest."""
    twist = env.command_manager.get_term("twist")
    twist.vel_command_b[:] = 0.0
    twist.vel_command_b[:, 0] = forward
    twist.is_standing_env[:] = forward == 0
    for name in ("head_pose", "body_pose", "mouth"):
        env.command_manager.get_command(name)[:] = 0.0


@torch.inference_mode()
def measure(env, policy, asked):
    """Each duck's forward speed over the judged seconds, whether it fell, and all its poses."""
    robot = env.scene["robot"].data
    stand, walk, judged = (round(s / env.step_dt) for s in (STAND_S, WALK_S, JUDGED_S))
    speed = torch.zeros_like(asked)
    fell = torch.zeros_like(asked, dtype=torch.bool)
    fallen_above = -math.cos(math.radians(FALLEN_DEG))  # gravity along the body, -1 when upright
    poses = []

    env.common_step_counter = 10**9  # as random as at the end of training
    obs, _ = env.reset()
    for step in range(stand + walk):
        tell(env, asked if step >= stand else torch.zeros_like(asked))
        obs = env.step(policy(obs))[0]
        fell |= robot.projected_gravity_b[:, 2] > fallen_above
        poses.append(env.sim.data.qpos.cpu().numpy().copy())
        if step >= stand + walk - judged:
            speed += robot.root_link_lin_vel_b[:, 0] / judged
    return speed, fell, np.stack(poses)


def middle_ducks(env, poses, speed, ducks):
    """The middle duck of each group, from a second before the word until a few seconds after.

    Returns its poses, the frame of the word, and the frames per second.
    """
    middle = [g * ducks + int(v.argsort()[ducks // 2]) for g, v in enumerate(speed.split(ducks))]
    frames = round(0.5 / env.step_dt)  # a second of video, as every other step is shown
    told = round(STAND_S / env.step_dt)
    shown = poses[told - 2 * frames : told + round(FILMED_S * 2 * frames) : 2]
    return shown[:, middle], frames, frames


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("policy", type=Path)
    parser.add_argument("--ducks", type=int, default=64, help="ducks for each speed")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save", type=Path, help="also write the numbers to this .json file")
    parser.add_argument("--film", type=Path, help="also film the test to this .mp4 file")
    args = parser.parse_args()

    env = make_env(len(SPEEDS) * args.ducks, args.device, args.seed)
    asked = torch.tensor(SPEEDS, device=args.device).repeat_interleave(args.ducks)
    speed, fell, poses = measure(env, load_policy(args.policy, env), asked)
    started = ~fell & (speed >= asked / 2)

    print(f"\n{args.policy}: {args.ducks} ducks for each speed\n")
    print("| Told to walk at | Started | Fell | Mean speed |")
    print("|---:|---:|---:|---:|")
    rows = []
    for asked_speed, s, f, v in zip(SPEEDS, *(x.split(args.ducks) for x in (started, fell, speed)), strict=True):
        mean_speed = round(float(v.mean()), 2) + 0.0  # + 0.0 turns -0.0 into 0.0
        rows.append({"asked": asked_speed, "started": int(s.sum()), "fell": int(f.sum()), "speed": mean_speed})
        print(f"| {asked_speed:.2f} m/s | {int(s.sum())} | {int(f.sum())} | {mean_speed:.2f} m/s |")

    if args.save:
        numbers = {"policy": str(args.policy), "ducks": args.ducks, "rows": rows}
        args.save.write_text(json.dumps(numbers, indent=2) + "\n")
    if args.film:
        from race import film

        film(args.film, SIGNS, *middle_ducks(env, poses, speed, args.ducks))
        print(f"\nfilmed to {args.film}")


if __name__ == "__main__":
    main()

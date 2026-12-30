"""How many ducks still have the stick in the beak at the end?

    cd ~/microduck_rl
    uv run python ~/microduck-training/grab/measure.py logs/rsl_rl/grab/<run>/model_3999.pt

Every duck gets one try: beak open, down, close, up, and then it has to stand there with the stick. The sticks lie
in their usual place or a bit off, in any direction. In the training they are at most 7 mm off.

--film grab.webp shows one of the ducks from close up.
"""

import argparse
import json
import math
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

import task

OFF_MM = [0, 5, 10, 15]
RESULTS = {"holds": "Still holds it", "dropped": "Dropped it", "missed": "Never lifted it", "fell": "Fell over"}
LIFTED, IN_BEAK = 0.05, 0.025  # m over the floor, and m from the middle of the beak
FALLEN_DEG = 60


def make_env(num_ducks, device, seed):
    """The training world with its random ducks and sticks, but nobody pushes them, and nobody starts again."""
    cfg = load_env_cfg(task.GRAB)
    cfg.scene.num_envs = num_ducks
    cfg.seed = seed
    cfg.episode_length_s = 1e6
    cfg.terminations = {}
    del cfg.events["push_robot"]
    return ManagerBasedRlEnv(cfg=cfg, device=device)


def load_policy(path, env):
    """A function from what the ducks sense to what their joints should do."""
    runner = load_runner_cls(task.GRAB)(RslRlVecEnvWrapper(env), asdict(load_rl_cfg(task.GRAB)), device=env.device)
    runner.load(str(path), load_cfg={"actor": True}, strict=True, map_location=env.device)
    return runner.get_inference_policy(device=env.device)


def one_try(env, policy, off_mm):
    """For every moment and duck: how high the stick is, how far from the middle of the beak, and all the poses.

    Also whether each duck fell over.
    """
    fallen_above = -math.cos(math.radians(FALLEN_DEG))  # gravity along the body, -1 when upright
    height, off, poses = [], [], []
    fell = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    with torch.inference_mode():
        env.common_step_counter = 10**9  # as random as at the end of training
        obs, _ = env.reset()
        direction = torch.rand(env.num_envs, device=env.device) * 2 * math.pi
        way = torch.stack([torch.cos(direction), torch.sin(direction)], dim=1) * off_mm[:, None] / 1000
        task.lay_stick(env, torch.arange(env.num_envs, device=env.device), way)
        for _ in range(round(task.PERIOD / env.step_dt) - 1):  # one step more, and the beak would open again
            obs = env.step(policy(obs))[0]
            fell |= env.scene["robot"].data.projected_gravity_b[:, 2] > fallen_above
            height.append(env.scene["stick"].data.root_link_pos_w[:, 2] - task.RADIUS)
            off.append(task.way_to_stick(env).norm(dim=1))
            poses.append(env.sim.data.qpos.cpu().clone())
    return torch.stack(height), torch.stack(off), fell, torch.stack(poses).numpy()


def judge(height, off, fell):
    """What became of each duck's stick."""
    held = (height > LIFTED) & (off < IN_BEAK)
    results = []
    for ever, at_the_end, over in zip(held.any(dim=0), held[-1], fell, strict=True):
        results.append("fell" if over else "holds" if at_the_end else "dropped" if ever else "missed")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("policy", type=Path)
    parser.add_argument("--ducks", type=int, default=250, help="ducks for each distance")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save", type=Path, help="also write the numbers to this .json file")
    parser.add_argument("--film", type=Path, help="also film one try, as an .mp4 or an animated .webp")
    args = parser.parse_args()

    env = make_env(len(OFF_MM) * args.ducks, args.device, args.seed)
    off_mm = torch.tensor(OFF_MM, device=args.device, dtype=torch.float).repeat_interleave(args.ducks)
    height, off, fell, poses = one_try(env, load_policy(args.policy, env), off_mm)
    results = judge(height, off, fell)

    print(f"\n{args.policy}: {args.ducks} ducks for each distance\n")
    print("| Stick off by | " + " | ".join(RESULTS.values()) + " |")
    print("|---:|" + "---:|" * len(RESULTS))
    rows = []
    for k, mm in enumerate(OFF_MM):
        count = Counter(results[k * args.ducks : (k + 1) * args.ducks])
        rows.append({"off_mm": mm} | {name: count[name] for name in RESULTS})
        print(f"| {mm} mm | " + " | ".join(str(count[name]) for name in RESULTS) + " |")

    if args.save:
        numbers = {"policy": str(args.policy), "ducks": args.ducks, "rows": rows}
        args.save.write_text(json.dumps(numbers, indent=2) + "\n")
    if args.film:
        from movie import film

        # The middle one of the ducks with the stick in its usual place.
        middle = off[-1, : args.ducks].argsort()[args.ducks // 2].item()
        film(args.film, poses[:, middle], round(1 / env.step_dt))


if __name__ == "__main__":
    main()

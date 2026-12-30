"""Makes the films in the README. They are MP4 files or animated pictures, depending on the name.

    cd ~/microduck_rl
    uv run python ~/microduck-training/slow_start/film.py race BEFORE AFTER --save race.webp
    uv run python ~/microduck-training/slow_start/film.py learn logs/rsl_rl/velocity/<run> --save learning.webp
    uv run python ~/microduck-training/slow_start/film.py walk POLICY --save walk.webp

race    the start test twice, one above the other, with two policies
learn   the same duck at several moments of its training, always told to walk at 0.3 m/s
walk    one duck from close up, told to walk slowly, faster, to turn, and to stop
"""

import argparse
from pathlib import Path

import imageio.v3 as iio
import mujoco
import numpy as np
import torch
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from measure import SIGNS, SPEEDS, load_policy, make_env, measure, middle_ducks, tell
from race import DUCK, draw, make_floor

DUCKS = 16  # in each group, and the film shows the middle one
RACE = [0.05, 0.10, 0.15, 0.20, 0.30]  # m/s, the speeds in the race
WIDE = 0.42  # m, room for ducks that do not walk straight
STAGES = [0, 250, 750, 1500, 5999]  # iterations
WALK = [(1.0, 0.0, 0.0), (3.0, 0.1, 0.0), (3.0, 0.35, 0.0), (3.0, 0.25, 0.8), (1.5, 0.0, 0.0)]  # s, m/s, rad/s
TITLE_PX = 26


def with_title(frames, title):
    """The frames with a line of text at the top left."""
    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), TITLE_PX)
    titled = []
    for frame in frames:
        picture = Image.fromarray(frame)
        ImageDraw.Draw(picture).text((TITLE_PX, TITLE_PX // 2), title, font=font, fill=(236, 236, 240))
        titled.append(np.asarray(picture))
    return np.stack(titled)


def race(policies, device):
    rows = []
    for policy, title in zip(policies, ("Before", "After"), strict=True):
        env = make_env(len(SPEEDS) * DUCKS, device, seed=0)
        asked = torch.tensor(SPEEDS, device=device).repeat_interleave(DUCKS)
        speed, _, poses = measure(env, load_policy(policy, env), asked)
        shown, start, fps = middle_ducks(env, poses, speed, DUCKS)
        lanes = [SPEEDS.index(speed) for speed in RACE]
        frames = draw([SIGNS[k] for k in lanes], shown[:, lanes], start, WIDE)
        rows.append(with_title(frames[:, 60:-70], title))  # without the empty edges
    return np.concatenate(rows, axis=1), fps


def learn(run, device):
    stages, signs = [], []
    for iteration in STAGES:
        env = make_env(DUCKS, device, seed=0)
        asked = torch.full((DUCKS,), 0.3, device=device)
        speed, _, poses = measure(env, load_policy(run / f"model_{iteration}.pt", env), asked)
        shown, start, fps = middle_ducks(env, poses, speed, DUCKS)
        stages.append(shown)
        signs.append(f"round {iteration:,}")
    return draw(signs, np.concatenate(stages, axis=1), start, WIDE)[:, 60:-70], fps


def in_words(forward, turn):
    if not forward:
        return "Stand still"
    return f"Walk at {forward:.2f} m/s" + (" and turn" if turn else "")


@torch.inference_mode()
def walk(policy, device):
    env = make_env(1, device, seed=0)
    policy = load_policy(policy, env)
    env.common_step_counter = 10**9
    obs, _ = env.reset()
    poses, told = [], []
    for seconds, forward, turn in WALK:
        for _ in range(round(seconds / env.step_dt)):
            tell(env, torch.tensor([forward], device=device))
            env.command_manager.get_term("twist").vel_command_b[:, 2] = turn
            env.command_manager.get_term("twist").is_standing_env[:] = forward == 0
            obs = env.step(policy(obs))[0]
            poses.append(env.sim.data.qpos[0].cpu().numpy().copy())
            told.append(in_words(forward, turn))

    scene = make_floor((960, 544), squares=True)
    scene.attach(mujoco.MjSpec.from_file(str(DUCK)), prefix="duck/", frame=scene.worldbody.add_frame())
    model = scene.compile()
    data, renderer = mujoco.MjData(model), mujoco.Renderer(model, 544, 960)
    w, x, y, z = poses[0][3:7]
    heading = np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    camera = mujoco.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = 1.15, heading + 140, -14  # it sees the face
    camera.lookat[:] = [*poses[0][:2], 0.12]
    options = mujoco.MjvOption()
    options.sitegroup[:] = 0
    frames = []
    for pose, text in zip(poses[::2], told[::2], strict=True):
        data.qpos[:] = pose
        mujoco.mj_forward(model, data)
        camera.lookat[:2] += 0.08 * (pose[:2] - camera.lookat[:2])  # it follows softly
        renderer.update_scene(data, camera, options)
        frames.append(with_title(renderer.render()[None], text)[0])
    return np.stack(frames), round(0.5 / env.step_dt)


def save(path, frames, fps):
    if path.suffix == ".mp4":
        iio.imwrite(path, frames, fps=fps)
    else:
        pictures = [Image.fromarray(frame) for frame in frames]
        pictures[0].save(
            path, save_all=True, append_images=pictures[1:], duration=1000 / fps, loop=0, quality=70, method=6
        )
    print(f"{path}: {len(frames) / fps:.1f} s, {path.stat().st_size / 1e6:.1f} MB")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind", choices=("race", "learn", "walk"))
    parser.add_argument("paths", nargs="+", type=Path, help="two policies, a run folder, or one policy")
    parser.add_argument("--save", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if len(args.paths) != (2 if args.kind == "race" else 1):
        parser.error("race needs two policies, and the others need one path")
    if args.kind == "race":
        frames, fps = race(args.paths, args.device)
    else:
        frames, fps = (learn if args.kind == "learn" else walk)(args.paths[0], args.device)
    save(args.save, frames, fps)


if __name__ == "__main__":
    main()

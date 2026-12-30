"""Films one duck with its stick from close up. measure.py --film calls it."""

import sys
from pathlib import Path

import imageio.v3 as iio
import mujoco
import numpy as np
from mjlab_microduck.robot.microduck_constants import get_ground_pick_spec
from PIL import Image

import task

sys.path.append(str(Path(__file__).parents[1] / "slow_start"))
from race import make_floor  # noqa: E402  the same dark world as in the other films

SIZE = (720, 544)  # multiples of 16, as video is stored in blocks


def draw(poses):
    """One picture for each pose. A pose is the duck's and then the stick's, as in the simulation."""
    scene = make_floor(SIZE, squares=True)
    world = scene.worldbody
    scene.attach(get_ground_pick_spec(), prefix="duck/", frame=world.add_frame())
    scene.attach(task.stick(), prefix="stick/", frame=world.add_frame())
    model = scene.compile()
    data, renderer = mujoco.MjData(model), mujoco.Renderer(model, SIZE[1], SIZE[0])

    w, x, y, z = poses[0][3:7]
    heading = np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    camera = mujoco.MjvCamera()
    # from the side, and a bit from the front
    camera.distance, camera.azimuth, camera.elevation = 0.95, heading + 125, -12
    camera.lookat[:] = [*poses[0][:2], 0.12]
    options = mujoco.MjvOption()
    options.sitegroup[:] = 0
    pictures = []
    for pose in poses:
        data.qpos[:] = pose
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera, options)
        pictures.append(renderer.render())
    renderer.close()
    return pictures


def film(path, poses, steps_per_second):
    """Every second step is enough for a film."""
    pictures, fps = draw(poses[::2]), steps_per_second / 2
    if path.suffix == ".mp4":
        iio.imwrite(path, np.stack(pictures), fps=fps)
    else:
        first, *others = [Image.fromarray(picture) for picture in pictures]
        first.save(path, save_all=True, append_images=others, duration=1000 / fps, loop=0, quality=75, method=6)
    print(f"{path}: {len(pictures) / fps:.1f} s, {path.stat().st_size / 1e6:.1f} MB")

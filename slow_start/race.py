"""Draws ducks side by side on a start line, each in its own lane with a sign above it."""

from pathlib import Path

import imageio.v3 as iio
import mjlab_microduck
import mujoco
import numpy as np

DUCK = Path(mjlab_microduck.__file__).parent / "robot" / "microduck" / "robot_walk.xml"
LANE_M = 0.3
TRACK_M = 2.0
SIZE = (1280, 608)  # multiples of 16, as video is stored in blocks
LABELS = 5  # the group of the signs, so that the ducks' own markers stay hidden
BACKGROUND = (0.027, 0.024, 0.047, 1)


def lane(k, signs, width):
    """How far to the side of the track's middle the lane of duck k is, the first on the left."""
    return (k - (len(signs) - 1) / 2) * width


def make_floor(size, squares=False):
    """A dark world with one light, for pictures of this size."""
    track = mujoco.MjSpec()
    track.visual.global_.offwidth, track.visual.global_.offheight = size
    track.visual.global_.fovy = 21
    track.visual.quality.shadowsize = 4096
    track.visual.headlight.ambient = [0.32] * 3
    track.visual.headlight.diffuse = [0.35] * 3
    track.visual.map.zfar = 100
    world = track.worldbody
    track.add_texture(
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
        rgb1=BACKGROUND[:3],
        rgb2=BACKGROUND[:3],
        width=16,
        height=16,
    )
    floor = world.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[9, 9, 1], rgba=[0.075, 0.075, 0.105, 1])
    if squares:  # to see how fast it walks
        track.add_texture(
            name="squares",
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
            rgb1=[0.075, 0.075, 0.105],
            rgb2=[0.11, 0.11, 0.15],
            width=256,
            height=256,
        )
        squared = track.add_material(name="squares", texrepeat=[5, 5], texuniform=True)
        squared.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "squares"
        floor.material, floor.rgba = "squares", [1, 1, 1, 1]
    world.add_light(
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        pos=[1, -1, 3],
        dir=[-0.35, 0.5, -1],
        diffuse=[0.7] * 3,
        specular=[0.15] * 3,
        castshadow=True,
    )
    return track


def make_track(signs, width):
    """The floor with a start line, a line every half meter, and a duck and a sign in each lane."""
    track = make_floor(SIZE)
    world = track.worldbody
    for k in range(round(TRACK_M / 0.5) + 1):
        color = [0.93, 0.62, 0.16, 1] if k == 0 else [0.2, 0.2, 0.27, 1]
        world.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[k * 0.5, 0, 0],
            rgba=color,
            size=[0.004, len(signs) * width / 2, 0.0006],
        )
    for k, sign in enumerate(signs):
        track.attach(mujoco.MjSpec.from_file(str(DUCK)), prefix=f"{k}/", frame=world.add_frame())
        world.add_site(name=sign, group=LABELS, pos=[0, lane(k, signs, width) - 0.08, 0.37], size=[1e-4] * 3)
    return track.compile()


def turned(quat, angle):
    """The orientation after a turn about the vertical axis."""
    turn, out = np.array([np.cos(angle / 2), 0, 0, np.sin(angle / 2)]), np.empty(4)
    mujoco.mju_mulQuat(out, turn, quat)
    return out


def draw(signs, poses, start, width=LANE_M):
    """The pictures of a film. poses[frame][duck] is a duck's qpos, and at frame `start` it is told to walk."""
    model = make_track(signs, width)
    data = mujoco.MjData(model)
    size = model.nq // len(signs)

    w, x, y, z = poses[start, :, 3:7].T
    heading = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    cos, sin = np.cos(heading), np.sin(heading)
    from_start = poses[:, :, :2] - poses[start, :, :2]

    renderer = mujoco.Renderer(model, SIZE[1], SIZE[0], font_scale=mujoco.mjtFontScale.mjFONTSCALE_150)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0.52, 0, 0.06]
    camera.distance, camera.azimuth, camera.elevation = 3.8, 180, -23
    options = mujoco.MjvOption()
    options.label = mujoco.mjtLabel.mjLABEL_SITE
    options.sitegroup[:] = [group == LABELS for group in range(6)]

    frames = []
    for pose, (dx, dy) in zip(poses, from_start.transpose(0, 2, 1), strict=False):
        for k in range(len(signs)):
            qpos = data.qpos[k * size : (k + 1) * size]
            qpos[:] = pose[k]
            # every duck starts on the line in its lane and faces down the track
            qpos[0] = cos[k] * dx[k] + sin[k] * dy[k]
            qpos[1] = cos[k] * dy[k] - sin[k] * dx[k] + lane(k, signs, width)
            qpos[3:7] = turned(pose[k, 3:7], -heading[k])
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera, options)
        frames.append(renderer.render())
    renderer.close()
    return np.stack(frames)


def film(path, signs, poses, start, fps):
    iio.imwrite(path, draw(signs, poses, start), fps=fps)

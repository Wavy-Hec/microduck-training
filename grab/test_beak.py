"""Can the beak hold the stick? The head hangs on a rail here, and nothing is learned.

cd ~/microduck_rl
uv run --with pytest pytest ~/microduck-training/grab
"""

import math
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import task  # noqa: E402


def head_on_a_rail(mass):
    """The duck hangs on a rail and bends its neck, so that the beak points at the floor. The stick is below it."""
    spec = task.duck_with_pads()
    trunk = spec.body("trunk_base")
    for joint in list(trunk.joints):
        spec.delete(joint)
    trunk.add_joint(name="rail", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1])
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    for joint in spec.joints:
        motor = spec.add_actuator(name=joint.name, target=joint.name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        if joint.name == "mouth":
            motor.set_to_motor()
        elif joint.name == "rail":
            motor.set_to_position(kp=2000, kv=80)
        else:
            motor.set_to_position(kp=20, kv=0.3)
    for geom in spec.geoms:
        if not geom.name.endswith("_pad"):
            geom.contype = geom.conaffinity = 0
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.1])
    spec.attach(task.stick(mass), frame=spec.worldbody.add_frame(), prefix="")
    model = spec.compile()
    model.opt.timestep, model.opt.iterations = 0.005, 10  # as in the training
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    return model, mujoco.MjData(model)


def place(model, name):
    return model.jnt_qposadr[model.joint(name).id]


def bend_down(model, data, tip_height):
    """Bend neck and head so that the grip is right below the beak's hinge, and lower the tip to this height.

    Then the upper and the lower tip of the open beak are about equally high.
    """
    neck, head, hinge = place(model, "neck_pitch"), place(model, "head_pitch"), model.joint("mouth").id
    best = 1
    for a in np.linspace(*model.joint("neck_pitch").range, 40):
        for b in np.linspace(*model.joint("head_pitch").range, 40):
            data.qpos[[neck, head]] = a, b
            mujoco.mj_kinematics(model, data)
            ahead, _, up = data.site("grip").xpos - data.xanchor[hinge]
            if up < 0 and abs(ahead) < best:
                best, bend = abs(ahead), (a, b)
    data.qpos[[neck, head]] = bend
    mujoco.mj_kinematics(model, data)
    data.qpos[place(model, "rail")] = tip_height - data.site("mouth_tip").xpos[2]
    mujoco.mj_forward(model, data)


def test_the_stick_fits_into_the_open_beak_and_not_into_the_closed_one():
    model, data = head_on_a_rail(0.01)
    gaps = {}
    for angle in (30, 10, 0):
        data.qpos[place(model, "mouth")] = math.radians(angle)
        bend_down(model, data, 0.005)
        data.qpos[place(model, "stick")] = data.site("grip").xpos[0]
        data.qpos[place(model, "stick") + 2] = data.site("grip").xpos[2]
        mujoco.mj_forward(model, data)
        ids = [model.geom(name).id for name in ("stick", "upper_pad", "lower_pad")]
        gaps[angle] = [mujoco.mj_geomDistance(model, data, ids[0], pad, 0.1, None) for pad in ids[1:]]
    assert gaps[30][0] == pytest.approx(0, abs=0.001)  # it lies against the upper pad
    assert gaps[30][1] > 0.002 and gaps[10][1] < -0.002


def test_only_a_tilted_head_brings_the_grip_down_to_the_stick():
    """With the upper beak straight down, its tip touches the floor first. This is how the duck learns the tilt."""
    model, data = head_on_a_rail(0.01)
    data.qpos[place(model, "mouth")] = math.radians(30)
    bend_down(model, data, 0.0)
    assert data.site("grip").xpos[2] == pytest.approx(task.RADIUS, abs=0.002)
    data.qpos[place(model, "head_pitch")] += math.radians(20)
    mujoco.mj_kinematics(model, data)
    assert data.site("grip").xpos[2] - data.site("mouth_tip").xpos[2] > task.RADIUS + 0.003


@pytest.mark.parametrize("grams, off_mm", [(5, 0), (10, 0), (20, 0), (10, -4), (10, 6)])
def test_the_closed_beak_holds_the_stick_while_the_head_goes_up(grams, off_mm):
    """Also a stick that lies a few millimeters off, away from the feet (-) or towards them (+)."""
    model, data = head_on_a_rail(grams / 1000)
    data.qpos[place(model, "mouth")] = math.radians(30)
    bend_down(model, data, 0.002)
    ahead = data.site("grip").xpos[0] - off_mm / 1000
    data.qpos[place(model, "stick") : place(model, "stick") + 3] = ahead, 0, task.RADIUS
    mujoco.mj_forward(model, data)
    for joint in range(model.njnt):
        name = model.joint(joint).name
        if name not in ("mouth", "stick"):
            data.ctrl[model.actuator(name).id] = data.qpos[model.jnt_qposadr[joint]]
    rail, beak = model.actuator("rail").id, place(model, "mouth")
    low = data.ctrl[rail]
    for step in range(800):  # 4 seconds: open, closed after 0.3, up from 1.0 to 2.5
        seconds = step * model.opt.timestep
        data.ctrl[rail] = low + 0.12 * np.clip((seconds - 1.0) / 1.5, 0, 1)
        goal = math.radians(30 if seconds < 0.3 else -5)
        data.ctrl[model.actuator("mouth").id] = np.clip(5 * (goal - data.qpos[beak]), -0.3, 0.3)  # Nm
        mujoco.mj_step(model, data)
    assert data.qpos[place(model, "stick") + 2] > 0.1

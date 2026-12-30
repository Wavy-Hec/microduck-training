"""The duck picks up a stick: beak open, down, close, up.

Pollen's picking task teaches the movement, but there is nothing to pick up in it. This task adds

  1. a stick, 2 cm thick and 6 cm long, that lies across in front of the feet
  2. the beak's two soft pads. Pollen's model shows them, but nothing can touch them
  3. a command for the beak that fits the movement: open on the way down, closed from the bottom on
  4. two rewards: for having the beak at the stick, and for the height of a stick that is in the beak

The duck senses the same as in Pollen's task, so its training can go on from there. It doesn't see the stick.
"""

import math
import os
from dataclasses import dataclass, replace

import mjlab_microduck.tasks  # noqa: F401  adds Pollen's tasks to the list
import mujoco
import torch
from mjlab.entity import EntityCfg
from mjlab.envs.mdp import dr
from mjlab.managers import EventTermCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls, register_mjlab_task
from mjlab.utils.spec_config import CollisionCfg
from mjlab_microduck import layout
from mjlab_microduck.robot.microduck_constants import get_ground_pick_spec
from mjlab_microduck.tasks.mdp import UniformPoseCommand, UniformPoseCommandCfg, _gp_phase, phase_rise_gate
from mjlab_microduck.tasks.microduck_ground_pick_env_cfg import HOLD_END, RISE_END

PICK = "Mjlab-GroundPick-Flat-MicroDuck"
GRAB = "Mjlab-Grab-Flat-MicroDuck"

PERIOD = 6.0  # s for the whole movement. Pollen's takes 4, but the beak needs time to close at the bottom
CLOSE_AT = 0.385  # the part of the movement after which the beak closes. The way down ends at 0.375
RADIUS, HALF_LENGTH = 0.01, 0.02  # m, the stick is a capsule
GRAMS = (5, 20)
AHEAD, NOISE = 0.063, 0.005  # m from the duck to the stick, and how far off it can lie
HIGH = 0.15  # m, the height at which a held stick earns the full reward

# The pads are boxes where the soft pads are in Pollen's model: 88 x 32 mm, and they touch when the beak is closed.
# The tip of the upper one ends in a lip that points down 2 mm. It keeps the stick from sliding out.
# Of the head, the stick only touches these pads. Bit 4 is for the pads and the stick, bit 1 for everything else.
PAD = [0.044, 0.0015, 0.016]
LIP = [0.044, 0.001, 0.001]
UPPER_PAD, UPPER_LIP = dict(pos=[0, 0.0058, -0.058]), dict(pos=[0, 0.0083, -0.073])
LOWER_PAD = dict(pos=[-0.042, -0.0123, -0.0401], quat=[0, 0.7071, 0, 0.7071])
# Where the middle of a held stick is, in the axes of the head. It is so far inside the beak that the duck can only
# bring it down to a stick on the floor if it tilts its head until both tips of the open beak are equally low. That
# is what it should learn: with the upper beak straight down, it misses a stick that lies only 5 mm off.
GRIP = [0, 0.0173, -0.061]
# With MuJoCo's usual soft contacts, the beak would push right through something this light. And a stick this small
# spins so easily that the physics breaks down when the beak hits it, so it gets the inertia of a longer one.
HARDER = dict(solimp=[0.95, 0.99, 0.001, 0.5, 2], solref=[0.02, 1])
INERTIA = 1e-5  # kg m^2, for 10 g


def duck_with_pads():
    spec = get_ground_pick_spec()
    head, jaw = spec.body("bottom_head_shell"), spec.body("jaw")
    for body in (head, jaw):
        for geom in body.geoms:
            geom.conaffinity = 0  # it still touches the floor, but not the stick
    box = dict(type=mujoco.mjtGeom.mjGEOM_BOX, contype=4, conaffinity=0, mass=0, rgba=[0, 0, 0, 0])
    head.add_geom(name="upper_pad", size=PAD, **box, **UPPER_PAD)
    head.add_geom(name="lip_pad", size=LIP, **box, **UPPER_LIP)
    jaw.add_geom(name="lower_pad", size=PAD, **box, **LOWER_PAD)
    head.add_site(name="grip", pos=GRIP)
    return spec


def stick(mass=0.01):
    spec = mujoco.MjSpec()
    inertia = [INERTIA * mass / 0.01] * 3
    body = spec.worldbody.add_body(name="stick", mass=mass, inertia=inertia, explicitinertial=True)
    body.add_freejoint(name="stick")
    lying_across = [math.sqrt(0.5), math.sqrt(0.5), 0, 0]
    body.add_geom(name="stick", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[RADIUS, HALF_LENGTH, 0],
                  quat=lying_across, contype=1, conaffinity=4, condim=4, priority=1, friction=[0.8, 0.005, 0.0001],
                  rgba=[0.62, 0.42, 0.22, 1], **HARDER)  # fmt: skip
    return spec


def lay_stick(env, env_ids, off=None):
    """Put the stick on the floor in front of the duck, this far off its usual place (m ahead, m to the left).

    Without a number it is a bit off at random, up to NOISE each way.
    """
    robot = env.scene["robot"]
    root = env.sim.data.qpos[env_ids][:, robot.indexing.free_joint_q_adr]
    w, x, y, z = root[:, 3:7].T
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    if off is None:
        off = (torch.rand(len(env_ids), 2, device=env.device) * 2 - 1) * NOISE
    ahead, side = AHEAD + off[:, 0], off[:, 1]
    pose = torch.zeros(len(env_ids), 7, device=env.device)
    pose[:, 0] = root[:, 0] + torch.cos(yaw) * ahead - torch.sin(yaw) * side
    pose[:, 1] = root[:, 1] + torch.sin(yaw) * ahead + torch.cos(yaw) * side
    pose[:, 2] = env.scene.terrain.env_origins[env_ids, 2] + RADIUS
    pose[:, 3], pose[:, 6] = torch.cos(yaw / 2), torch.sin(yaw / 2)
    env.scene["stick"].write_root_link_pose_to_sim(pose, env_ids)
    env.scene["stick"].write_root_link_velocity_to_sim(torch.zeros(len(env_ids), 6, device=env.device), env_ids)


class BeakByPhase(UniformPoseCommand):
    """Pollen's command for the beak, but not random: open, and closed from CLOSE_AT on."""

    def compute(self, dt):
        closed = _gp_phase(self._env, "twist") >= CLOSE_AT
        self._command[:, 0] = torch.where(closed, layout.MOUTH_CLOSED, layout.MOUTH_OPEN) - layout.MOUTH_HOME


@dataclass(kw_only=True)
class BeakByPhaseCfg(UniformPoseCommandCfg):
    def build(self, env):
        return BeakByPhase(self, env)


def grip(env):
    """Where the middle of a held stick would be."""
    robot = env.scene["robot"]
    return robot.data.site_pos_w[:, robot.find_sites("grip")[0][0]]


def way_to_stick(env):
    """From there to the stick, for the critic."""
    return env.scene["stick"].data.root_link_pos_w - grip(env)


def at_stick(env):
    """1 if the beak is where it can close around the stick. It counts on the way down and at the bottom."""
    down = _gp_phase(env, "twist") < HOLD_END
    off = way_to_stick(env).norm(dim=1)
    from_afar, exactly = torch.exp(-((off / 0.04) ** 2)), torch.exp(-((off / 0.01) ** 2))
    return down * (from_afar + exactly) / 2


def lifted(env):
    """How high the stick is, from 0 on the floor to 1 at HIGH. It only counts in the beak and after the bottom."""
    up = phase_rise_gate(_gp_phase(env, "twist"), HOLD_END, RISE_END)
    in_beak = torch.exp(-((way_to_stick(env).norm(dim=1) / 0.02) ** 2))
    height = env.scene["stick"].data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2] - RADIUS
    return up * in_beak * (height / (HIGH - RADIUS)).clamp(0, 1)


def stick_is_lost(env):
    """It flew off, or the physics broke down and its place is not a number."""
    way = env.scene["stick"].data.root_link_pos_w - env.scene["robot"].data.root_link_pos_w
    return ~(way.norm(dim=1) < 0.5)  # no comparison with something that is not a number is ever true


def make_env_cfg(play):
    cfg = load_env_cfg(PICK, play=play)
    duck = cfg.scene.entities["robot"]
    duck.spec_fn = duck_with_pads
    # Pollen's settings switch off every named shape that they don't know, so the pads must be switched on again.
    pads = CollisionCfg(geom_names_expr=(".*_pad",), contype=4, conaffinity=0, disable_other_geoms=False)
    duck.collisions = (*duck.collisions, pads)
    cfg.scene.entities["stick"] = EntityCfg(spec_fn=stick)
    cfg.sim.nconmax = 50  # room for the stick's contacts, as in Pollen's task with the ball
    cfg.events["lay_stick"] = EventTermCfg(func=lay_stick, mode="reset")  # after the duck is in its place
    # This function changes the weight by e to the power of 2x.
    lighter, heavier = (0.5 * math.log(grams / 10) for grams in GRAMS)
    cfg.events["stick_weight"] = EventTermCfg(
        func=dr.pseudo_inertia,
        mode="startup",
        params={"asset_cfg": SceneEntityCfg("stick", body_names=("stick",)), "alpha_range": (lighter, heavier)},
    )
    del cfg.events["sample_mouth_payload"], cfg.rewards["mouth_payload_force"]  # the pretend weight in the beak

    cfg.episode_length_s = cfg.commands["twist"].period = PERIOD
    cfg.commands["twist"].randomize_phase = False  # every try starts standing, with the stick on the floor
    cfg.commands["mouth"] = BeakByPhaseCfg(**vars(cfg.commands["mouth"]))
    cfg.terminations["stick_is_lost"] = TerminationTermCfg(func=stick_is_lost)
    cfg.rewards["at_stick"] = RewardTermCfg(func=at_stick, weight=4.0)
    cfg.rewards["lifted"] = RewardTermCfg(func=lifted, weight=10.0)
    cfg.observations["critic"].terms["stick"] = ObservationTermCfg(func=way_to_stick)
    return cfg


class GrabRunner(load_runner_cls(PICK)):
    """Pollen's trainer. With START_FROM=<checkpoint> it starts with that policy, and only the critic is new."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if os.environ.get("START_FROM"):
            self.load(os.environ["START_FROM"], load_cfg={"actor": True}, map_location=self.device)


register_mjlab_task(
    task_id=GRAB,
    env_cfg=make_env_cfg(play=False),
    play_env_cfg=make_env_cfg(play=True),
    rl_cfg=replace(load_rl_cfg(PICK), experiment_name="grab", run_name="grab"),
    runner_cls=GrabRunner,
)

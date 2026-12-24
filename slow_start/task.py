"""Pollen's walking task, changed so that starting slowly from a standstill is worth it.

Told to walk at 0.15 m/s, a duck that just stands there still earns 80% of the reward for speed,
because that reward forgives an error of about 0.3 m/s. This task adds two things and leaves the
rest of Pollen's task alone:

  1. a reward for slow commands: how much of the asked speed the duck reaches
  2. practice: half of the ducks that were standing still are told to walk slowly next

Set WEIGHT or PRACTICE to 0 to switch one of them off and see which one matters.
"""

import math
from dataclasses import dataclass

import mjlab_microduck.tasks  # noqa: F401  adds Pollen's tasks to the list
import torch
from mjlab.managers import RewardTermCfg
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls, register_mjlab_task
from mjlab_microduck.tasks.mdp import VelocityCommandCommandOnly, VelocityCommandCommandOnlyCfg

WALK = "Mjlab-Velocity-Flat-MicroDuck"
SLOW_START = "Mjlab-SlowStart-Flat-MicroDuck"

SLOW = (0.05, 0.25)  # m/s, the speeds that get the help
WEIGHT = 1.0  # Pollen's reward for speed weighs 2
PRACTICE = 0.5


def share_of_asked_speed(env, command_name):
    """0 for standing still, 1 for the asked speed. Commands that are not slow get nothing."""
    asked = env.command_manager.get_command(command_name)[:, :2]
    asked_speed = asked.norm(dim=1).clamp(min=1e-6)
    velocity = env.scene["robot"].data.root_link_lin_vel_b[:, :2]
    speed_that_way = (velocity * asked).sum(dim=1) / asked_speed
    is_slow = (asked_speed >= SLOW[0]) & (asked_speed <= SLOW[1])
    return is_slow * (speed_that_way / asked_speed).clamp(0.0, 1.0)


class SlowStarts(VelocityCommandCommandOnly):
    """Pollen's random speed commands, with more slow starts among them."""

    def _resample_command(self, env_ids):
        stood_still = self.is_standing_env[env_ids].clone()
        super()._resample_command(env_ids)

        practices = torch.rand(len(env_ids), device=self.device) < PRACTICE
        ids = env_ids[stood_still & practices]
        speed = torch.empty(len(ids), device=self.device).uniform_(*SLOW)
        direction = torch.empty(len(ids), device=self.device).uniform_(-math.pi, math.pi)
        self.vel_command_b[ids, 0] = speed * torch.cos(direction)
        self.vel_command_b[ids, 1] = speed * torch.sin(direction)
        self.vel_command_b[ids, 2] = 0.0
        self.vel_command_w[ids] = self.vel_command_b[ids]
        self.is_standing_env[ids] = False


@dataclass(kw_only=True)
class SlowStartsCfg(VelocityCommandCommandOnlyCfg):
    def build(self, env):
        return SlowStarts(self, env)


def make_env_cfg(play):
    cfg = load_env_cfg(WALK, play=play)
    cfg.commands["twist"] = SlowStartsCfg(**vars(cfg.commands["twist"]))
    cfg.rewards["slow_start"] = RewardTermCfg(
        func=share_of_asked_speed, weight=WEIGHT, params={"command_name": "twist"}
    )
    return cfg


register_mjlab_task(
    task_id=SLOW_START,
    env_cfg=make_env_cfg(play=False),
    play_env_cfg=make_env_cfg(play=True),
    rl_cfg=load_rl_cfg(WALK),
    runner_cls=load_runner_cls(WALK),
)

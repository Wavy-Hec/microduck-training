"""The grabbing task and its test, with eight ducks and without a graphics card.

cd ~/microduck_rl
uv run --with pytest pytest ~/microduck-training/grab
"""

import math
import sys
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

sys.path.insert(0, str(Path(__file__).parent))
import measure  # noqa: E402
import task  # noqa: E402

DUCKS = 8


@pytest.fixture(scope="module")
def env():
    cfg = load_env_cfg(task.GRAB)
    cfg.scene.num_envs, cfg.seed = DUCKS, 1
    return ManagerBasedRlEnv(cfg=cfg, device="cpu")


def set_phase(env, phase):
    """Go to this part of the movement, 0 at its beginning and 1 at its end."""
    twist = env.command_manager.get_term("twist")
    twist._gp_phase[:] = phase
    for name in ("twist", "mouth"):
        env.command_manager.get_term(name).compute(0.0)


def put_stick(env, where):
    stick = env.scene["stick"]
    pose = torch.zeros(env.num_envs, 7)
    pose[:, :3], pose[:, 3] = where, 1
    stick.write_root_link_pose_to_sim(pose)
    env.sim.forward()


def test_the_stick_lies_across_in_front_of_the_feet(env):
    env.reset()
    env.sim.forward()
    robot, stick = env.scene["robot"].data, env.scene["stick"].data
    w, _, _, z = robot.root_link_quat_w.T
    yaw = 2 * torch.atan2(z, w)
    way = stick.root_link_pos_w - robot.root_link_pos_w
    ahead = torch.cos(yaw) * way[:, 0] + torch.sin(yaw) * way[:, 1]
    side = torch.cos(yaw) * way[:, 1] - torch.sin(yaw) * way[:, 0]
    assert (ahead - task.AHEAD).abs().max() <= task.NOISE + 1e-4 and side.abs().max() <= task.NOISE + 1e-4
    assert ahead.std() > 1e-4  # not always the same place
    assert stick.root_link_pos_w[:, 2] == pytest.approx(torch.full((DUCKS,), task.RADIUS), abs=1e-3)
    w, _, _, z = stick.root_link_quat_w.T
    assert torch.cos(2 * torch.atan2(z, w) - yaw).min() > 0.99  # turned like the duck


def test_a_stick_can_also_be_put_a_certain_way_off(env):
    env.reset()
    off = torch.tensor([[0.01, -0.02]]).repeat(DUCKS, 1)  # ahead, and to the left
    task.lay_stick(env, torch.arange(DUCKS), off)
    env.sim.forward()
    way = env.scene["stick"].data.root_link_pos_w - env.scene["robot"].data.root_link_pos_w
    far = math.hypot(task.AHEAD + 0.01, 0.02)
    assert way[:, :2].norm(dim=1) == pytest.approx(torch.full((DUCKS,), far), abs=1e-4)


def test_every_duck_gets_a_stick_of_another_weight(env):
    stick = env.sim.mj_model.body("stick/stick").id
    grams = env.sim.model.body_mass[:, stick] * 1000
    assert grams.min() >= task.GRAMS[0] and grams.max() <= task.GRAMS[1] and grams.std() > 1


def test_the_beak_is_told_to_open_on_the_way_down_and_to_close_at_the_bottom(env):
    env.reset()
    told = {}
    for phase in (0.05, 0.3, task.CLOSE_AT - 0.01, task.CLOSE_AT + 0.01, 0.6, 0.99):
        set_phase(env, phase)
        told[phase] = env.command_manager.get_command("mouth")[:, 0].clone()
    angles = [math.degrees(told[phase].mean()) for phase in sorted(told)]
    assert angles == pytest.approx([30, 30, 30, -5, -5, -5], abs=0.1)


def test_the_duck_senses_the_same_as_in_the_makers_task(env):
    """So the training can go on from the one without a stick. Only the critic, which judges, sees the stick."""
    before = load_env_cfg(task.PICK).observations
    terms = env.observation_manager.active_terms
    assert terms["actor"] == list(before["actor"].terms)
    assert terms["critic"] == [*before["critic"].terms, "stick"]
    assert env.observation_manager.group_obs_dim["actor"] == (65,)


def test_only_a_stick_in_the_beak_and_off_the_floor_counts_as_lifted(env):
    env.reset()
    set_phase(env, 0.9)
    grip = task.grip(env)
    assert grip[:, 2].min() > 0.15  # it stands
    put_stick(env, grip)
    assert task.lifted(env).min() > 0.95
    put_stick(env, grip + torch.tensor([0.0, 0.0, 0.06]))  # in the air, but not in the beak
    assert task.lifted(env).max() < 0.01
    put_stick(env, grip * torch.tensor([1.0, 1.0, 0.0]) + torch.tensor([0.0, 0.0, task.RADIUS]))
    assert task.lifted(env).max() < 0.01


def test_the_beak_is_paid_for_being_at_the_stick_only_on_the_way_down(env):
    env.reset()
    put_stick(env, task.grip(env))
    set_phase(env, 0.4)
    assert task.at_stick(env).min() > 0.95
    put_stick(env, task.grip(env) + torch.tensor([0.0, 0.0, 0.01]))
    assert 0.5 < task.at_stick(env).mean() < 0.75  # a centimeter already costs a third
    put_stick(env, task.grip(env) + torch.tensor([0.0, 0.0, 0.1]))
    assert task.at_stick(env).max() < 0.05
    put_stick(env, task.grip(env))
    set_phase(env, 0.9)
    assert task.at_stick(env).max() == 0


def test_the_beaks_own_motor_holds_the_stick_in_the_training(env):
    """The duck closes its beak around a stick that floats there, and then the stick gets its weight back.

    Nothing keeps its balance here, so this has to be over before it falls.
    """
    env.reset()
    robot, stick = env.scene["robot"], env.scene["stick"]
    mouth = robot.joint_names.index("mouth")
    action, across = torch.zeros(DUCKS, 15), robot.data.root_link_quat_w.clone()
    for step in range(50):  # 1 second: open, closed after 0.3, and nothing carries the stick after 0.5
        action[:, mouth] = 0.5 if step < 15 else -0.09
        if step < 15:
            stick.write_root_link_pose_to_sim(torch.cat([task.grip(env), across], dim=1))
            stick.write_root_link_velocity_to_sim(torch.zeros(DUCKS, 6))
        weight = torch.zeros(DUCKS, 1, 3)
        weight[:, 0, 2] = 0.01 * 9.81 if step < 25 else 0.0
        stick.write_external_wrench_to_sim(weight, torch.zeros(DUCKS, 1, 3))
        env.step(action)
    assert task.way_to_stick(env).norm(dim=1).max() < 0.01
    assert math.degrees(robot.data.joint_pos[:, mouth].min()) > 10  # the stick keeps the beak from closing


def test_a_stick_thrown_into_the_moving_beak_does_not_break_the_physics(env):
    """With its real inertia, such a small stick went out of control after one hit in a hundred."""
    env.reset()
    stick, mouth = env.scene["stick"], env.scene["robot"].joint_names.index("mouth")
    dice, action, fastest = torch.Generator().manual_seed(1), torch.zeros(DUCKS, 15), 0.0
    for step in range(300):
        action[:, mouth] = 0.5 if step % 20 < 10 else -0.3
        if step % 10 == 0:
            where = task.grip(env) + (torch.rand(DUCKS, 3, generator=dice) - 0.5) * 0.05
            turned = torch.nn.functional.normalize(torch.randn(DUCKS, 4, generator=dice), dim=1)
            stick.write_root_link_pose_to_sim(torch.cat([where, turned], dim=1))
            speed = torch.zeros(DUCKS, 6)
            speed[:, :3] = (torch.rand(DUCKS, 3, generator=dice) - 0.5) * 2
            stick.write_root_link_velocity_to_sim(speed)
        env.step(action)
        fastest = max(fastest, stick.data.root_link_vel_w[:, :3].norm(dim=1).max().item())
    assert fastest < 5  # m/s, and False if it is not a number


def test_a_stick_that_flew_off_ends_the_try(env):
    """Now and then the physics breaks down when something this light gets hit. Then its place isn't a number."""
    env.reset()
    assert not task.stick_is_lost(env).any()
    where = env.scene["robot"].data.root_link_pos_w.clone()
    where[0, 0] += 1.0
    where[1] = math.nan
    put_stick(env, where)
    assert task.stick_is_lost(env).tolist() == [True, True] + [False] * (DUCKS - 2)
    assert env.termination_manager.active_terms[-1] == "stick_is_lost"


def test_a_few_steps_run_and_the_movement_takes_one_try(env):
    env.reset()
    for _ in range(5):
        _, reward, _, _, _ = env.step(torch.zeros(DUCKS, 15))
    assert torch.isfinite(reward).all()
    assert env.cfg.episode_length_s == env.cfg.commands["twist"].period == task.PERIOD


def test_the_training_starts_with_the_policy_from_the_makers_task(env, tmp_path, monkeypatch):
    cfg = load_env_cfg(task.PICK)
    cfg.scene.num_envs = 2
    makers = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cpu"))
    before = load_runner_cls(task.PICK)(makers, asdict(load_rl_cfg(task.PICK)), None, "cpu")
    torch.save({**before.alg.save(), "iter": 0, "infos": None}, tmp_path / "model_0.pt")  # as the trainer does it
    monkeypatch.setenv("START_FROM", str(tmp_path / "model_0.pt"))
    after = load_runner_cls(task.GRAB)(RslRlVecEnvWrapper(env), asdict(load_rl_cfg(task.GRAB)), None, "cpu")
    old, new = before.alg.actor.state_dict(), after.alg.actor.state_dict()
    assert old.keys() == new.keys() and all(torch.equal(old[name], new[name]) for name in old)
    inputs = [runner.alg.critic.state_dict()["mlp.0.weight"].shape[1] for runner in (before, after)]
    assert inputs[1] == inputs[0] + 3  # the way to the stick
    assert load_rl_cfg(task.GRAB).experiment_name == "grab"  # in a folder of its own


# The test after the training -------------------------------------------------------------------------


def test_how_a_try_is_judged():
    """One duck holds the stick, one drops it on the way up, one never lifts it, and one falls over with it."""
    height = torch.tensor([[0.0, 0.1, 0.2], [0.0, 0.1, 0.0], [0.0, 0.0, 0.0], [0.0, 0.1, 0.2]]).T
    off = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.2], [0.0, 0.2, 0.2], [0.0, 0.0, 0.0]]).T
    fell = torch.tensor([False, False, False, True])
    assert measure.judge(height, off, fell) == ["holds", "dropped", "missed", "fell"]

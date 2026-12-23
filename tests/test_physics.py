"""Check the simulator against mechanics with known answers."""
import numpy as np
import pytest

from proteus_body.env import BodyEnv, EnvConfig, undamped
from proteus_body.morphology import BodyBatch, MorphologyConfig
from proteus_body.rewards import RewardConfig, compute_reward

G = 9.8
ATTACHED = [(0, 0, 1, 0), (1, 1, 2, 0), (0, 1, 3, 0), (3, 1, 4, 0)]   # segment, end, segment, end


def make(batch=16, physics=undamped, **cfg):
    rng = np.random.default_rng(0)
    return BodyEnv(physics(**cfg), BodyBatch.from_config(MorphologyConfig(), batch, rng), rng)


def advance(env, commands, torque=None):
    for i in range(commands):
        env._integrate(np.zeros((env.B, 4), np.float32) if torque is None else torque[i])


def centre(env, values):
    m = env._segment_masses().astype(float)
    return (m[..., None] * values).sum(axis=1) / m.sum(axis=1)[:, None]


def torques(commands, batch):
    return (np.random.default_rng(1).choice([-1, 1], (commands, batch, 4)) * 22).astype(np.float32)


def gaps(env):
    ends = env.segment_endpoints().astype(float)
    return np.stack([ends[:, a, i] - ends[:, b, j] for a, i, b, j in ATTACHED], axis=1)


def energy(env):
    """Kinetic, gravitational and stored in every spring."""
    cfg, body = env.cfg, env.body
    m, inertia = env._segment_masses().astype(float), env._segment_inertias().astype(float)
    total = .5 * (m * (env.vel.astype(float)**2).sum(axis=-1)).sum(axis=1)
    total += .5 * (inertia * env.omega.astype(float)**2).sum(axis=1)
    total += (m * G * env.pos[..., 1]).sum(axis=1)
    total += .5 * cfg.joint_stiffness * (gaps(env)**2).sum(axis=(1, 2))
    theta = env.theta.astype(float)
    for parent, child, lo, hi in [
            (0, 1, -np.pi/2 - body.hip_limit, -np.pi/2 + body.hip_limit),
            (1, 2, body.knee_limit_lo, body.knee_limit_hi),
            (0, 3, -np.pi/2 - body.hip_limit, -np.pi/2 + body.hip_limit),
            (3, 4, body.knee_limit_lo, body.knee_limit_hi)]:
        angle = theta[:, child] - theta[:, parent]
        over = np.maximum(angle - hi, 0) + np.maximum(lo - angle, 0)
        total += .5 * cfg.joint_limit_stiffness * over**2
    feet = env.segment_endpoints()[:, [2, 4], 1, 1].astype(float)
    return total + .5 * cfg.ground_stiffness * (np.maximum(-feet, 0)**2).sum(axis=1)


def test_a_body_in_the_air_falls_at_g_whatever_its_motors_do():
    env = make(ground_y=-100.)
    before = centre(env, env.pos.astype(float))
    advance(env, 25, torques(25, env.B))
    np.testing.assert_allclose(centre(env, env.vel)[:, 1], -G * .5, rtol=2e-3)
    np.testing.assert_allclose(centre(env, env.pos)[:, 1] - before[:, 1], -G * .125, rtol=5e-3)


def test_the_default_drag_caps_falling_speed_at_half_a_metre_per_second():
    """Kept on purpose: published results before the undamped model used this."""
    env = make(physics=EnvConfig, ground_y=-100.)
    advance(env, 50)
    np.testing.assert_allclose(centre(env, env.vel)[:, 1], -.49, atol=.01)


def test_a_shove_changes_momentum_by_its_impulse_and_the_change_lasts():
    env = make(ground_y=-100.)
    mass = env._segment_masses().sum(axis=1)
    env.shove(5.)
    advance(env, 25, torques(25, env.B))
    np.testing.assert_allclose(centre(env, env.vel)[:, 0] * mass, 5., rtol=2e-3)


def test_a_passive_body_never_gains_energy():
    env = make(64)
    previous = energy(env)
    start = previous.copy()
    for _ in range(60):
        advance(env, 1)
        now = energy(env)
        assert (now <= previous + .02).all()     # J, out of about 60
        previous = now
    assert (previous < start - 1).all()          # and it does lose some on landing


@pytest.mark.parametrize("name", ["passive", "bang_bang"])
def test_joints_hold_together(name):
    env, worst = make(64), 0
    commands = torques(60, 64) if name == "bang_bang" else np.zeros((60, 64, 4), np.float32)
    for command in commands:
        env._integrate(command)
        worst = max(worst, np.linalg.norm(gaps(env), axis=-1).max())
    assert worst < (.07 if name == "bang_bang" else .03)


def test_the_substep_is_small_enough():
    """A quarter of the step moves the torso by millimetres over a second."""
    ends = []
    for split in (1, 4):
        env = make(32, dt=.00125 / split, substeps=16 * split)
        advance(env, 50)
        ends.append(env.pos[:, 0].copy())
    assert np.abs(ends[0] - ends[1]).mean() < .005


def test_a_motor_loses_torque_with_speed_but_can_always_brake():
    """Spin the torso-hip joint in empty space and read the torque it delivers."""
    for rate, pushing, braking in [(0., 22., -22.), (15., 11., -22.), (30., 0., -22.), (45., 0., -22.)]:
        for command, expected in [(22., pushing), (-22., braking)]:
            env = make(1, ground_y=-100., joint_friction=0.)
            env.omega[0, 1] = rate
            moments = np.zeros((1, 5))
            env._apply_joint_forces(np.array([[command, 0, 0, 0]]), np.zeros((1, 5, 2)), moments)
            idle = np.zeros((1, 5))
            env._apply_joint_forces(np.zeros((1, 4)), np.zeros((1, 5, 2)), idle)
            assert (moments - idle)[0, 1] == pytest.approx(expected, abs=1e-4)


def test_paced_reward_pays_for_progress_only_up_to_the_cap():
    env = make(2)
    env.reward_cfg = RewardConfig(max_paid_dx=.02)
    before = env.pos[:, 0, 0].copy()
    env.pos[:, 0, 0] += [.01, .05]
    reward, _ = compute_reward(env, before, np.zeros((2, 4)))
    np.testing.assert_allclose(reward, [4*.01 + .02, 4*.02 + .02], rtol=1e-5)

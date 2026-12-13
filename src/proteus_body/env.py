"""Independent MuJoCo worlds with a batched controller interface (X forward, Z up)."""
from dataclasses import dataclass

import mujoco as mj
import numpy as np

from .morphology import BodyBatch, JOINT_NAMES
from .observations import build_obs
from .rewards import compute_reward


@dataclass
class EnvConfig:
    gravity: float | np.ndarray = 9.8
    dt: float = .0025
    substeps: int = 8
    friction: float | np.ndarray = 1.
    episode_steps: int = 400
    fall_height_frac: float = .35


def make_model(body, i, dt):
    half = body.torso_length[i] / 2
    hip = body.hip_limit[i]
    legs = []
    for j, (side, y, color) in enumerate([
        ("left", half, ".03 .62 .56 1"), ("right", -half, ".98 .4 .15 1")
    ]):
        a, b = body.thigh_length[i, j], body.shin_length[i, j]
        legs.append(f"""
        <body name="{side}_thigh" pos="0 {y} 0">
          <joint name="{side}_hip" range="{-hip} {hip}"/>
          <geom fromto="0 0 0 0 0 {-a}" mass="{body.thigh_mass[i,j]}" rgba="{color}"/>
          <body name="{side}_shin" pos="0 0 {-a}">
            <joint name="{side}_knee" range="{body.knee_limit_lo[i]} {body.knee_limit_hi[i]}"/>
            <geom name="{side}_shin" fromto="0 0 0 0 0 {-b}" mass="{body.shin_mass[i,j]}" rgba="{color}"/>
            <site pos="0 0 {-b}" size=".003"/>
          </body>
        </body>""")
    motors = ''.join(f'<motor joint="{name}"/>' for name in JOINT_NAMES)
    return mj.MjModel.from_xml_string(f"""
    <mujoco>
      <compiler angle="radian"/>
      <option timestep="{dt}" integrator="implicitfast"/>
      <default>
        <joint axis="0 -1 0" damping=".35" armature=".015" limited="true"/>
        <geom type="capsule" size=".03" friction="0 .005 .0001"/>
      </default>
      <worldbody>
        <light pos="0 0 3"/>
        <geom type="plane" size="0 0 .1" rgba=".65 .72 .76 1"/>
        <body name="torso">
          <freejoint/>
          <geom fromto="0 {half} 0 0 {-half} 0" size=".055" mass="{body.torso_mass[i]}" rgba=".1 .2 .32 1"/>
          {''.join(legs)}
        </body>
      </worldbody>
      <actuator>{motors}</actuator>
    </mujoco>""")


class BodyEnv:
    def __init__(self, cfg: EnvConfig, body: BodyBatch, rng: np.random.Generator):
        self.cfg, self.body, self.rng = cfg, body, rng
        self.B = n = body.B
        self.pos = np.zeros((n, 5, 3))
        self.vel = np.zeros_like(self.pos)
        self.theta = np.zeros((n, 5))
        self.omega = np.zeros_like(self.theta)
        self.contact_left = np.zeros(n)
        self.contact_right = np.zeros(n)
        self.last_torque = np.zeros((n, 4), np.float32)
        self.reset()

    def reset(self, rng=None):
        if rng is not None:
            self.rng = rng
        self.done = np.zeros(self.B, bool)
        self.t = np.zeros(self.B, int)
        self.last_torque.fill(0)
        # Recompile geometry after changes to randomized lengths and masses.
        self.models = [make_model(self.body, i, self.cfg.dt) for i in range(self.B)]
        self.data = [mj.MjData(m) for m in self.models]
        heights = (self.body.thigh_length + self.body.shin_length).max(axis=1)
        for i, d in enumerate(self.data):
            d.qpos[2] = heights[i] + .04
            d.qpos[7:] = self.rng.normal(0, .035, 4)
            self._configure(i)
            self._sync(i)
        self.initial_x = self.pos[:, 0, 0].copy()
        return build_obs(self)

    def _configure(self, i):
        m, d = self.models[i], self.data[i]
        m.opt.gravity[2] = -np.broadcast_to(self.cfg.gravity, (self.B,))[i]
        m.geom_friction[0, 0] = np.broadcast_to(self.cfg.friction, (self.B,))[i]
        mass = float(self.body.torso_mass[i])
        if mass != m.body_mass[1]:
            m.body_inertia[1] *= mass / m.body_mass[1]
            m.body_mass[1] = mass
            # Recompute constants in a scratch state to preserve the live pose.
            mj.mj_setConst(m, mj.MjData(m))

    def _sync(self, i):
        m, d = self.models[i], self.data[i]
        mj.mj_forward(m, d)
        self.pos[i] = d.xipos[1:]
        velocity = np.empty(6)
        for k in range(5):
            mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_GEOM, k + 1, velocity, 0)
            self.vel[i, k] = velocity[3:]
        # Preserve the sagittal angle convention of the 16-feature policies.
        axis = d.xmat[1].reshape(3, 3)[:, 0]
        pitch = np.arctan2(axis[2], np.hypot(*axis[:2]))
        for dst, base, joints, offset in (
            (self.theta, pitch, d.qpos[7:], -np.pi / 2),
            (self.omega, -d.qvel[4], d.qvel[6:], 0),
        ):
            left = base + offset + joints[0]
            right = base + offset + joints[2]
            dst[i] = base, left, left + joints[1], right, right + joints[3]
        ground = {c.geom2 for c in d.contact if c.geom1 == 0}
        self.contact_left[i] = 3 in ground
        self.contact_right[i] = 5 in ground

    def step(self, torques):
        cap = self.body.torque_cap
        self.last_torque[:] = np.clip(torques, -cap, cap)
        self.last_torque[self.done] = 0
        prev = self.pos[:, 0, 0].copy()
        for i in np.flatnonzero(~self.done):
            self._configure(i)
            self.data[i].ctrl[:] = self.last_torque[i]
            mj.mj_step(self.models[i], self.data[i], nstep=self.cfg.substeps)
            self._sync(i)
            self.t[i] += 1
        reward, info = compute_reward(self, prev, self.last_torque)
        self.done = self.done | (self.t >= self.cfg.episode_steps) | info["fell"]
        return build_obs(self), reward, self.done.copy(), info

    def segment_endpoints(self):
        """World XYZ endpoints, shape (B, 5, 2, 3)."""
        frames = np.empty((self.B, 5, 2, 3))
        for frame, d in zip(frames, self.data):
            lh, lk, rh, rk = d.xanchor[1:]
            frame[:] = [(lh, rh), (lh, lk), (lk, d.site_xpos[0]),
                        (rh, rk), (rk, d.site_xpos[1])]
        return frames

    def torso_height(self):
        return self.pos[:, 0, 2].copy()

    def dx_from_start(self):
        return self.pos[:, 0, 0] - self.initial_x

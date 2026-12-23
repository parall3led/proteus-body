"""Vectorized 2D articulated-body physics.

Design choice: this is a *soft* constraint simulator, not a full featherstone
articulated-body solver. Each of the 5 segments (torso + 4 limb pieces) is a
rigid body with state (x, y, theta, vx, vy, omega). Joints are enforced each
substep as a strong spring-damper pulling the two attachment points together
and as an angular limit potential near the joint caps. Ground contact is a
vertical spring + Coulomb friction. Semi-implicit Euler.

Why this and not something fancier:
  - It stays stable at reasonable dt without matrix inversions.
  - It vectorizes cleanly across the batch dim with pure numpy array ops.
  - It's easy to reason about when tuning: every force term is one line.
  - PLAN.md explicitly says "stability matters more than realism".

What we give up: the simulated body is a bit soft (joints stretch by ~1cm
under load). That's acceptable here — the point is to train and compare
policies, not to publish a physics engine.

State layout (all arrays have a leading batch dim B):
    pos     (B, 5, 2)   segment center positions (x, y)
    vel     (B, 5, 2)   segment linear velocities
    theta   (B, 5)      segment absolute angles (radians, 0 = +x)
    omega   (B, 5)      segment angular velocities
    done    (B,)        episode termination flag
    t       (B,)        env-local step counter

Segment indices (match morphology.py):
    0 torso,  1 left_thigh,  2 left_shin,  3 right_thigh,  4 right_shin

The joints connect:
    (torso_bottom_left, thigh_top_left)      hip L   —  joints[0] angle = theta[2 or 1] - theta[0]
    (thigh_bottom_left, shin_top_left)       knee L  —  joints[1]
    (torso_bottom_right, thigh_top_right)    hip R   —  joints[2]
    (thigh_bottom_right, shin_top_right)     knee R  —  joints[3]

The torso is modeled as a horizontal rod of length `torso_length` centered on
pos[:, 0]. Legs hang from the two torso endpoints (+/- torso_length/2 along the
torso's local x).
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .morphology import BodyBatch, N_SEGMENTS, N_JOINTS


@dataclass
class Terrain:
    """Ground that is flat up to `start`, then climbs and undulates.

    Each field is a number or a (B,) array. The flat stretch keeps the starting
    pose valid. Bumps rise from the slope line and meet it smoothly.
    """
    slope: float = 0.0          # rise over run; negative is downhill
    bump: float = 0.0           # m, crest to trough
    bump_length: float = 0.35   # m, crest to crest
    start: float = 0.3          # m, just ahead of the front foot


@dataclass
class EnvConfig:
    """Physics + episode knobs."""
    gravity: float = 9.8
    dt: float = 0.0025               # physics substep
    substeps: int = 8               # per env.step() call
    joint_stiffness: float = 3500.0
    joint_damping: float = 25.0
    joint_limit_stiffness: float = 400.0
    ground_y: float = 0.0
    ground_stiffness: float = 6000.0
    ground_damping: float = 35.0
    friction: float = 1.0           # Coulomb coefficient
    velocity_damping: float = 0.05  # fraction of velocity shed per substep; see `undamped`
    joint_friction: float = 0.0     # N m s/rad, resists relative joint motion only
    no_load_speed: float = 0.0      # rad/s where a motor's torque runs out; 0 = no limit
    max_speed: float = 20.0         # safety clamp to keep sim bounded
    max_omega: float = 40.0
    episode_steps: int = 400        # env.step() calls (not substeps)
    fall_height_frac: float = 0.35  # torso below this frac of nominal -> fall
    terrain: Terrain | None = None  # None is level ground at ground_y


def undamped(**changes) -> EnvConfig:
    """Physics without the drag that the default config applies to all motion.

    The default sheds 5% of every velocity each substep. That is stable, but it
    caps falling at 0.49 m/s and absorbs a shove within about 50 ms. Here losses
    come from joint friction, contact and the joint springs, so a body in the air
    falls at g and keeps its momentum. Joints are about four times stiffer, so
    they stretch 2 to 3 cm on landing where the default stiffness gives 8, and
    the substep is halved to keep a stability margin. tests/test_physics.py
    checks all of this.

    Motors lose torque linearly with speed and give none at 30 rad/s. Without
    that limit a joint can deliver its full 22 N m at any speed.
    """
    return EnvConfig(**{"velocity_damping": 0., "joint_friction": .2, "no_load_speed": 30.,
                        "joint_stiffness": 15000., "joint_damping": 50.,
                        "dt": .00125, "substeps": 16, **changes})


# Hip attachment offsets on the torso, expressed as a signed fraction of
# torso_length applied to the torso's local x axis.
HIP_SIDES = np.array([-0.5, +0.5], dtype=np.float32)  # left, right


def _rot(theta: np.ndarray) -> np.ndarray:
    """Build (B, S, 2, 2) rotation matrices from (B, S) angles."""
    c = np.cos(theta)
    s = np.sin(theta)
    # Stack to (B, S, 2, 2).
    r = np.stack([
        np.stack([c, -s], axis=-1),
        np.stack([s,  c], axis=-1),
    ], axis=-2)
    return r


def _endpoints(pos: np.ndarray, theta: np.ndarray, half_len: np.ndarray):
    """Return top (B, S, 2) and bottom (B, S, 2) endpoints for a rod.

    A "rod" here is a limb segment whose local +x axis runs top->bottom. In
    world space top = pos - R @ (half_len, 0), bottom = pos + R @ (half_len, 0).
    For the torso we treat its local +x as the body's left->right axis so
    endpoints are left/right instead of top/bottom; same math.
    """
    c = np.cos(theta)
    s = np.sin(theta)
    # Direction unit vector along local +x in world frame: (c, s)
    dx = c * half_len
    dy = s * half_len
    top = np.stack([pos[..., 0] - dx, pos[..., 1] - dy], axis=-1)
    bot = np.stack([pos[..., 0] + dx, pos[..., 1] + dy], axis=-1)
    return top, bot


class BodyEnv:
    """Vectorized 2D articulated locomotion env.

    Minimal API, mirrors what train.py / evaluate.py need:
        env.reset(rng)                          -> obs (B, obs_dim)
        env.step(torques: (B, 4)) -> obs, reward, done, info
        env.segment_endpoints()[idx]                -> endpoints for drawing
    """

    def __init__(self, cfg: EnvConfig, body: BodyBatch, rng: np.random.Generator):
        self.cfg = cfg
        self.body = body
        self.rng = rng
        self.B = body.B
        self._alloc_state()
        self.reset(rng)

    # ---------- allocation / reset ----------

    def _alloc_state(self):
        B = self.B
        self.pos = np.zeros((B, N_SEGMENTS, 2), dtype=np.float32)
        self.vel = np.zeros((B, N_SEGMENTS, 2), dtype=np.float32)
        self.theta = np.zeros((B, N_SEGMENTS), dtype=np.float32)
        self.omega = np.zeros((B, N_SEGMENTS), dtype=np.float32)
        self.done = np.zeros(B, dtype=bool)
        self.t = np.zeros(B, dtype=np.int32)
        self.initial_x = np.zeros(B, dtype=np.float32)
        self.contact_left = np.zeros(B, dtype=np.float32)
        self.contact_right = np.zeros(B, dtype=np.float32)
        self.last_torque = np.zeros((B, N_JOINTS), dtype=np.float32)

    def _segment_half_lengths(self) -> np.ndarray:
        """Return (B, 5) half-lengths matching segment ordering."""
        half = np.zeros((self.B, N_SEGMENTS), dtype=np.float32)
        half[:, 0] = 0.5 * self.body.torso_length
        half[:, 1] = 0.5 * self.body.thigh_length[:, 0]
        half[:, 2] = 0.5 * self.body.shin_length[:, 0]
        half[:, 3] = 0.5 * self.body.thigh_length[:, 1]
        half[:, 4] = 0.5 * self.body.shin_length[:, 1]
        return half

    def _segment_masses(self) -> np.ndarray:
        m = np.zeros((self.B, N_SEGMENTS), dtype=np.float32)
        m[:, 0] = self.body.torso_mass
        m[:, 1] = self.body.thigh_mass[:, 0]
        m[:, 2] = self.body.shin_mass[:, 0]
        m[:, 3] = self.body.thigh_mass[:, 1]
        m[:, 4] = self.body.shin_mass[:, 1]
        return m

    def _segment_inertias(self) -> np.ndarray:
        I = np.zeros((self.B, N_SEGMENTS), dtype=np.float32)
        I[:, 0] = self.body.torso_inertia
        I[:, 1] = self.body.thigh_inertia[:, 0]
        I[:, 2] = self.body.shin_inertia[:, 0]
        I[:, 3] = self.body.thigh_inertia[:, 1]
        I[:, 4] = self.body.shin_inertia[:, 1]
        return I

    def reset(self, rng: np.random.Generator | None = None) -> np.ndarray:
        if rng is not None:
            self.rng = rng
        B = self.B
        hip_h = self.body.nominal_hip_height()  # (B,)
        # Place torso at (0, hip_h + 0.02). Theta = 0 (horizontal rod).
        self.pos[:] = 0.0
        self.vel[:] = 0.0
        self.theta[:] = 0.0
        self.omega[:] = 0.0

        self.pos[:, 0, 0] = 0.0
        self.pos[:, 0, 1] = hip_h + 0.02

        # Torso rod horizontal. Hip attachment points:
        hx = HIP_SIDES[None, :] * self.body.torso_length[:, None]  # (B, 2)
        # Legs hang nearly straight down. We use physics convention where
        # +y is up; theta is measured from +x. A leg pointing down has
        # theta = -pi/2 (sin(-pi/2) = -1, so adding half_len * sin(theta)
        # to the hip y gives hip_y - half_len). Add a small perturbation so
        # the initial state is not a degenerate equilibrium.
        wobble = (self.rng.standard_normal((B, 4)) * 0.05).astype(np.float32)
        self.theta[:, 1] = -np.pi / 2 + wobble[:, 0]  # L thigh
        self.theta[:, 3] = -np.pi / 2 + wobble[:, 1]  # R thigh
        self.theta[:, 2] = -np.pi / 2 + wobble[:, 2]  # L shin (straight below thigh)
        self.theta[:, 4] = -np.pi / 2 + wobble[:, 3]  # R shin

        # Place thigh centers at torso_bottom + half_thigh along theta direction.
        thigh_half_L = 0.5 * self.body.thigh_length[:, 0]
        thigh_half_R = 0.5 * self.body.thigh_length[:, 1]
        shin_half_L = 0.5 * self.body.shin_length[:, 0]
        shin_half_R = 0.5 * self.body.shin_length[:, 1]

        # Hip points in world space:
        torso_cx = self.pos[:, 0, 0]
        torso_cy = self.pos[:, 0, 1]
        hipL_x = torso_cx + hx[:, 0]    # torso theta = 0, so no rotation needed
        hipL_y = torso_cy
        hipR_x = torso_cx + hx[:, 1]
        hipR_y = torso_cy

        # Thigh center = hip + half_thigh * (cos theta, sin theta)
        tL_cx = hipL_x + thigh_half_L * np.cos(self.theta[:, 1])
        tL_cy = hipL_y + thigh_half_L * np.sin(self.theta[:, 1])
        tR_cx = hipR_x + thigh_half_R * np.cos(self.theta[:, 3])
        tR_cy = hipR_y + thigh_half_R * np.sin(self.theta[:, 3])
        self.pos[:, 1, 0] = tL_cx
        self.pos[:, 1, 1] = tL_cy
        self.pos[:, 3, 0] = tR_cx
        self.pos[:, 3, 1] = tR_cy

        # Knee points = thigh bottom = thigh center + half_thigh * dir
        kneeL_x = tL_cx + thigh_half_L * np.cos(self.theta[:, 1])
        kneeL_y = tL_cy + thigh_half_L * np.sin(self.theta[:, 1])
        kneeR_x = tR_cx + thigh_half_R * np.cos(self.theta[:, 3])
        kneeR_y = tR_cy + thigh_half_R * np.sin(self.theta[:, 3])
        # Shin center = knee + half_shin * dir.
        self.pos[:, 2, 0] = kneeL_x + shin_half_L * np.cos(self.theta[:, 2])
        self.pos[:, 2, 1] = kneeL_y + shin_half_L * np.sin(self.theta[:, 2])
        self.pos[:, 4, 0] = kneeR_x + shin_half_R * np.cos(self.theta[:, 4])
        self.pos[:, 4, 1] = kneeR_y + shin_half_R * np.sin(self.theta[:, 4])

        self.done[:] = False
        self.t[:] = 0
        self.initial_x[:] = self.pos[:, 0, 0]
        self.contact_left[:] = 0.0
        self.contact_right[:] = 0.0
        self.last_torque[:] = 0.0

        from .observations import build_obs
        return build_obs(self)

    # ---------- dynamics ----------

    def _apply_joint_forces(self, torques: np.ndarray, forces: np.ndarray, moments: np.ndarray):
        """Accumulate forces/moments from joint spring-damper + torques + limits.

        Modifies forces (B, S, 2) and moments (B, S) in place.
        torques: (B, 4) joint actuator torque (signed), already clipped.
        """
        cfg = self.cfg
        # Attachment pairs: (parent_seg, parent_local_x_sign, child_seg, child_local_x_sign)
        # Parent local_x_sign = where on the parent's local x axis the joint lives.
        #   torso: hip L at -1 side (local_x = -torso_half), hip R at +1
        #   thigh: knee at +1 side (bottom)
        # Child always attaches at its top (local_x = -1).
        joints = [
            # (parent_idx, parent_side, child_idx, child_side, is_hip, torque_idx, side)
            (0, -1, 1, -1, True,  0, 0),  # L hip: torso left end <-> thigh L top
            (1, +1, 2, -1, False, 1, 0),  # L knee: thigh L bottom <-> shin L top
            (0, +1, 3, -1, True,  2, 1),  # R hip
            (3, +1, 4, -1, False, 3, 1),  # R knee
        ]
        half_lens = self._segment_half_lengths()  # (B, S)

        for (pi, pside, ci, cside, is_hip, ti, leg_side) in joints:
            # World positions of the two attachment points.
            # Parent endpoint on local-x axis at pside * half_len_parent.
            cp = np.cos(self.theta[:, pi]); sp = np.sin(self.theta[:, pi])
            offp_x = pside * half_lens[:, pi] * cp
            offp_y = pside * half_lens[:, pi] * sp
            px = self.pos[:, pi, 0] + offp_x
            py = self.pos[:, pi, 1] + offp_y

            cc = np.cos(self.theta[:, ci]); sc = np.sin(self.theta[:, ci])
            offc_x = cside * half_lens[:, ci] * cc
            offc_y = cside * half_lens[:, ci] * sc
            cx = self.pos[:, ci, 0] + offc_x
            cy = self.pos[:, ci, 1] + offc_y

            # Relative velocity at the attachment points.
            vpx = self.vel[:, pi, 0] + (-offp_y) * self.omega[:, pi]
            vpy = self.vel[:, pi, 1] + ( offp_x) * self.omega[:, pi]
            vcx = self.vel[:, ci, 0] + (-offc_y) * self.omega[:, ci]
            vcy = self.vel[:, ci, 1] + ( offc_x) * self.omega[:, ci]

            # Spring-damper force pulling child toward parent.
            dx = cx - px
            dy = cy - py
            dvx = vcx - vpx
            dvy = vcy - vpy
            fx = -cfg.joint_stiffness * dx - cfg.joint_damping * dvx
            fy = -cfg.joint_stiffness * dy - cfg.joint_damping * dvy
            # On child: +f, on parent: -f
            forces[:, ci, 0] += fx
            forces[:, ci, 1] += fy
            forces[:, pi, 0] -= fx
            forces[:, pi, 1] -= fy
            # Moments from force applied at offset.
            # Moment = r x F, with r = (offc_x, offc_y) on child.
            moments[:, ci] += offc_x * fy - offc_y * fx
            moments[:, pi] -= offp_x * fy - offp_y * fx

            # Joint actuator torque: child receives +tau, parent receives -tau.
            rate = self.omega[:, ci] - self.omega[:, pi]
            tau = torques[:, ti]
            if cfg.no_load_speed:
                # Straight torque-speed line: full torque at rest, none at the
                # no-load speed, and braking up to the stall torque.
                cap, share = self.body.torque_cap[:, ti], rate / cfg.no_load_speed
                tau = np.clip(tau, -cap * np.clip(1 + share, 0, 1), cap * np.clip(1 - share, 0, 1))
            tau = tau - cfg.joint_friction * rate
            moments[:, ci] += tau
            moments[:, pi] -= tau

            # Joint limit potential on the *relative* angle (child - parent).
            rel = self.theta[:, ci] - self.theta[:, pi]
            if is_hip:
                lim = self.body.hip_limit
                # Nominal hip rest rel-angle is -pi/2 (leg points down from a
                # horizontal torso). We penalize outside [-pi/2 - lim, -pi/2 + lim].
                lo = -np.pi / 2 - lim
                hi = -np.pi / 2 + lim
            else:
                # Knee relative angle: the shin relative to the thigh. At rest
                # (straight leg) shin angle == thigh angle, so rel == 0. Knees
                # bend one way (rel >= 0 in our convention).
                lo = self.body.knee_limit_lo
                hi = self.body.knee_limit_hi
            over_hi = np.maximum(rel - hi, 0.0)
            over_lo = np.maximum(lo - rel, 0.0)
            lim_tau = -cfg.joint_limit_stiffness * (over_hi - over_lo)
            moments[:, ci] += lim_tau
            moments[:, pi] -= lim_tau

    def _apply_ground_contact(self, forces: np.ndarray, moments: np.ndarray):
        """Spring + Coulomb friction with the ground on shin bottoms only.

        Ignoring foot contact from thighs/torso keeps this simple. We treat the
        tip of each shin as the "foot".
        """
        cfg = self.cfg
        half_lens = self._segment_half_lengths()
        for ci, cs_name in enumerate([2, 4]):  # left shin, right shin
            seg = cs_name
            # Foot is the "bottom" tip of the shin (local +x side).
            c = np.cos(self.theta[:, seg])
            s = np.sin(self.theta[:, seg])
            ox = half_lens[:, seg] * c
            oy = half_lens[:, seg] * s
            fx_pos = self.pos[:, seg, 0] + ox
            fy_pos = self.pos[:, seg, 1] + oy
            # Velocity at foot point.
            vfx = self.vel[:, seg, 0] + (-oy) * self.omega[:, seg]
            vfy = self.vel[:, seg, 1] + ( ox) * self.omega[:, seg]
            ground, grade = self.ground(fx_pos)
            # Contact frame: normal (-grade, 1), tangent (1, grade), unit length.
            unit = 1 / np.sqrt(1 + grade * grade)
            nx, ny = -grade * unit, unit
            pen = (ground - fy_pos) * unit  # positive -> penetrating
            v_normal = vfx * nx + vfy * ny
            v_slip = vfx * ny - vfy * nx
            in_contact = pen > 0.0
            if ci == 0:
                self.contact_left[:] = in_contact.astype(np.float32)
            else:
                self.contact_right[:] = in_contact.astype(np.float32)
            # Normal force (out of the ground).
            fn = np.where(in_contact,
                          cfg.ground_stiffness * pen - cfg.ground_damping * v_normal,
                          0.0)
            fn = np.maximum(fn, 0.0)
            # Friction force (along the ground), bounded by mu * |fn|, opposes slip.
            max_fric = cfg.friction * fn
            # Use a tanh limiter for smoothness (avoids on/off chatter).
            fric = -np.tanh(v_slip * 3.0) * max_fric
            # Apply to segment.
            push_x = fric * ny + fn * nx
            push_y = fn * ny - fric * nx
            forces[:, seg, 0] += push_x
            forces[:, seg, 1] += push_y
            moments[:, seg] += ox * push_y - oy * push_x

    def ground(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Ground height and grade (dy/dx) under each body's x, shape (B,)."""
        base, land = self.cfg.ground_y, self.cfg.terrain
        if land is None:
            return np.full_like(x, base), np.zeros_like(x)
        start, wave = np.asarray(land.start), 2 * np.pi / np.asarray(land.bump_length)
        along = np.maximum(x - start, 0)
        height = base + land.slope * along + land.bump * (1 - np.cos(wave * along)) / 2
        grade = np.where(x > start, land.slope + land.bump * wave * np.sin(wave * along) / 2, 0)
        return height.astype(np.float32), grade.astype(np.float32)

    def shove(self, impulse) -> None:
        """Hit the torso with a horizontal impulse in N s; positive is forward."""
        self.vel[:, 0, 0] += np.asarray(impulse, np.float32) / self.body.torso_mass

    def step(self, torques: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        """One env step. `torques` is (B, N_JOINTS). Returns (obs, reward, done, info)."""
        cfg = self.cfg
        # Clip torques to each env's actuator cap.
        torques = np.clip(torques, -self.body.torque_cap, self.body.torque_cap).astype(np.float32)
        self.last_torque[:] = torques

        prev_x = self.pos[:, 0, 0].copy()

        self._integrate(torques)

        # Reward + done computed in `rewards.py` to keep env lean.
        from .rewards import compute_reward
        reward, info = compute_reward(self, prev_x, torques)
        self.t += 1
        self.done = self.done | (self.t >= cfg.episode_steps) | info["fell"]

        from .observations import build_obs
        obs = build_obs(self)
        return obs, reward, self.done.copy(), info

    def _integrate(self, torques: np.ndarray) -> None:
        """Advance the state by one command. `fastcore.py` has a compiled twin."""
        cfg = self.cfg
        masses = self._segment_masses()
        inertias = self._segment_inertias()
        gravity = np.asarray(cfg.gravity).reshape(-1, 1)

        for _ in range(cfg.substeps):
            forces = np.zeros_like(self.pos)
            moments = np.zeros_like(self.theta)
            # Gravity on every segment.
            forces[..., 1] -= masses * gravity
            # Joint spring-damper + actuator + limit.
            self._apply_joint_forces(torques, forces, moments)
            # Ground contact on feet.
            self._apply_ground_contact(forces, moments)
            # Air-ish damping to bleed off numerical energy.
            forces -= cfg.velocity_damping * masses[..., None] * self.vel / cfg.dt
            moments -= cfg.velocity_damping * inertias * self.omega / cfg.dt

            # Semi-implicit Euler: v += a dt, x += v dt.
            a_lin = forces / masses[..., None]
            a_ang = moments / inertias
            self.vel += a_lin * cfg.dt
            self.omega += a_ang * cfg.dt
            # Safety clamps keep a diverging env from NaN-propagating.
            np.clip(self.vel, -cfg.max_speed, cfg.max_speed, out=self.vel)
            np.clip(self.omega, -cfg.max_omega, cfg.max_omega, out=self.omega)
            self.pos += self.vel * cfg.dt
            self.theta += self.omega * cfg.dt

    # ---------- introspection for rendering/eval ----------

    def segment_endpoints(self) -> np.ndarray:
        """Return (B, 5, 2, 2) array of [top, bottom] world positions per segment."""
        half = self._segment_half_lengths()  # (B, S)
        c = np.cos(self.theta); s = np.sin(self.theta)
        dx = half * c
        dy = half * s
        top = np.stack([self.pos[..., 0] - dx, self.pos[..., 1] - dy], axis=-1)
        bot = np.stack([self.pos[..., 0] + dx, self.pos[..., 1] + dy], axis=-1)
        return np.stack([top, bot], axis=-2)  # (B, S, 2, 2)

    def torso_height(self) -> np.ndarray:
        """Torso centre above the ground directly below it."""
        return self.pos[:, 0, 1] - self.ground(self.pos[:, 0, 0])[0]

    def dx_from_start(self) -> np.ndarray:
        return self.pos[:, 0, 0] - self.initial_x

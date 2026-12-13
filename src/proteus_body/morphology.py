"""Body parameters and joint graph for a 2D legged body.

A body is a torso plus two legs. Each leg is a two-link chain (hip + knee).
We keep this fully vectorized across a batch dimension B so the physics in
`env.py` can step many bodies in parallel.

The joint graph is fixed (this is PLAN.md step 1 — a single morphology).
Step 5 of the growth path is parameterized joint graphs; the way to add that
later is a second dataclass holding an adjacency list and letting env.py walk
it. For now we assume:

    torso (free body: x, y, theta)
     ├── left_hip  (revolute) ──── left_thigh ──── left_knee (revolute) ──── left_shin
     └── right_hip (revolute) ──── right_thigh ──── right_knee (revolute) ──── right_shin

So there are 4 actuated joints. Each limb segment has a length, a mass, and a
rotational inertia (computed from a thin-rod assumption). Joint limits clamp
the relative angle. Actuator strength is the torque cap.

Everything here is pure data: arrays of shape (B, ...) where B is the batch
size (typically the number of parallel envs). The env module consumes these
arrays directly — no per-env Python objects in the hot loop.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import numpy as np


@dataclass
class MorphologyConfig:
    """Nominal body parameters. Domain randomization multiplies these."""

    torso_length: float = 0.40
    torso_mass: float = 4.0
    thigh_length: float = 0.30
    thigh_mass: float = 1.2
    shin_length: float = 0.30
    shin_mass: float = 0.9
    # Joint limits (radians, relative angle = child - parent).
    hip_limit: float = 1.2          # +/- about 70 deg
    # Knee relative angle = theta[shin] - theta[thigh]. Nominal rest is 0
    # (straight leg). Knees bend backward (positive rel) in our convention;
    # the small negative allowance prevents chatter right at the limit.
    knee_limit_lo: float = -0.1
    knee_limit_hi: float = 2.2
    # Actuator torque cap (N*m).
    actuator_strength: float = 22.0

    # Randomization half-widths (multiplicative). 0.0 means no randomization.
    rand_length: float = 0.0
    rand_mass: float = 0.0
    rand_strength: float = 0.0


# Joint indexing (used consistently by env.py, observations.py, policies.py):
#   0: left  hip
#   1: left  knee
#   2: right hip
#   3: right knee
N_JOINTS = 4
JOINT_NAMES = ("left_hip", "left_knee", "right_hip", "right_knee")

# Segment indexing used for rendering and contact resolution:
#   0: torso
#   1: left_thigh
#   2: left_shin
#   3: right_thigh
#   4: right_shin
N_SEGMENTS = 5
SEGMENT_NAMES = ("torso", "left_thigh", "left_shin", "right_thigh", "right_shin")


@dataclass
class BodyBatch:
    """Vectorized body parameters, one row per env.

    Lengths, masses, inertias, joint limits, and torque caps are all arrays of
    shape (B,). This is what `env.py` reads at each step. The env can mutate
    these arrays mid-episode to implement the adaptation test (PLAN.md growth
    step 3): e.g., halve one shin length for a subset of envs.
    """

    B: int
    torso_length: np.ndarray    # (B,)
    torso_mass: np.ndarray
    torso_inertia: np.ndarray
    thigh_length: np.ndarray    # (B, 2)   left, right
    thigh_mass: np.ndarray
    thigh_inertia: np.ndarray
    shin_length: np.ndarray     # (B, 2)
    shin_mass: np.ndarray
    shin_inertia: np.ndarray
    hip_limit: np.ndarray       # (B,)
    knee_limit_lo: np.ndarray
    knee_limit_hi: np.ndarray
    torque_cap: np.ndarray      # (B, 4) per-joint cap

    @staticmethod
    def _rod_inertia(mass: np.ndarray, length: np.ndarray) -> np.ndarray:
        # Moment of inertia of a thin rod of length L about its center: m L^2 / 12.
        return mass * length * length / 12.0

    @classmethod
    def from_config(
        cls, cfg: MorphologyConfig, batch_size: int, rng: np.random.Generator
    ) -> "BodyBatch":
        B = batch_size
        # Multiplicative randomization factors drawn once per body.
        def jitter(half: float, shape):
            if half <= 0.0:
                return np.ones(shape, dtype=np.float32)
            return rng.uniform(1.0 - half, 1.0 + half, size=shape).astype(np.float32)

        torso_len = np.full(B, cfg.torso_length, dtype=np.float32) * jitter(cfg.rand_length, B)
        torso_mass = np.full(B, cfg.torso_mass, dtype=np.float32) * jitter(cfg.rand_mass, B)
        thigh_len = np.full((B, 2), cfg.thigh_length, dtype=np.float32) * jitter(cfg.rand_length, (B, 2))
        thigh_mass = np.full((B, 2), cfg.thigh_mass, dtype=np.float32) * jitter(cfg.rand_mass, (B, 2))
        shin_len = np.full((B, 2), cfg.shin_length, dtype=np.float32) * jitter(cfg.rand_length, (B, 2))
        shin_mass = np.full((B, 2), cfg.shin_mass, dtype=np.float32) * jitter(cfg.rand_mass, (B, 2))

        torque = np.full((B, N_JOINTS), cfg.actuator_strength, dtype=np.float32) \
            * jitter(cfg.rand_strength, (B, N_JOINTS))

        return cls(
            B=B,
            torso_length=torso_len,
            torso_mass=torso_mass,
            torso_inertia=cls._rod_inertia(torso_mass, torso_len),
            thigh_length=thigh_len,
            thigh_mass=thigh_mass,
            thigh_inertia=cls._rod_inertia(thigh_mass, thigh_len),
            shin_length=shin_len,
            shin_mass=shin_mass,
            shin_inertia=cls._rod_inertia(shin_mass, shin_len),
            hip_limit=np.full(B, cfg.hip_limit, dtype=np.float32),
            knee_limit_lo=np.full(B, cfg.knee_limit_lo, dtype=np.float32),
            knee_limit_hi=np.full(B, cfg.knee_limit_hi, dtype=np.float32),
            torque_cap=torque,
        )

    def leg_total_length(self) -> np.ndarray:
        """Return (B, 2) total leg length (thigh + shin) for each side."""
        return self.thigh_length + self.shin_length

    def nominal_hip_height(self) -> np.ndarray:
        """Return (B,) nominal standing hip height = total leg length."""
        # When legs are straight down this is thigh + shin.
        return self.leg_total_length().mean(axis=1)

    def clone(self) -> "BodyBatch":
        """Return a deep copy — used by the adaptation test to swap bodies."""
        return BodyBatch(
            B=self.B,
            torso_length=self.torso_length.copy(),
            torso_mass=self.torso_mass.copy(),
            torso_inertia=self.torso_inertia.copy(),
            thigh_length=self.thigh_length.copy(),
            thigh_mass=self.thigh_mass.copy(),
            thigh_inertia=self.thigh_inertia.copy(),
            shin_length=self.shin_length.copy(),
            shin_mass=self.shin_mass.copy(),
            shin_inertia=self.shin_inertia.copy(),
            hip_limit=self.hip_limit.copy(),
            knee_limit_lo=self.knee_limit_lo.copy(),
            knee_limit_hi=self.knee_limit_hi.copy(),
            torque_cap=self.torque_cap.copy(),
        )


def describe(body: BodyBatch) -> dict:
    """Summary dict for logging — means over the batch."""
    return {
        "torso_length": float(body.torso_length.mean()),
        "torso_mass": float(body.torso_mass.mean()),
        "thigh_length": float(body.thigh_length.mean()),
        "shin_length": float(body.shin_length.mean()),
        "leg_total": float(body.leg_total_length().mean()),
        "actuator_strength": float(body.torque_cap.mean()),
    }

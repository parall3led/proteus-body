"""Policy interface + a periodic open-loop baseline.

The seam here mirrors the ecosystem repo's `agents.py`: a tiny `BaseAgent`
class that the training loop can call for `act()`, `observe()`, `update()`.
Learning-based agents (added in a follow-up commit) subclass this and
override those three methods.

`PeriodicGaitAgent` is a hand-tuned open-loop gait: four sinusoids phase-
shifted so a canonical "trot" emerges when the actuator cap is reasonable.
It's the required non-RL baseline from PLAN.md and matters for honest
comparison — if a learned policy can't beat a fixed sinusoid, the headline
result should say so.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .morphology import N_JOINTS


class BaseAgent:
    """Minimal agent API consumed by train.py.

    Signature mirrors primordia_ecosystem.agents.BaseAgent on purpose.
    """

    name = "base"

    def act(self, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Return actions (B, N_JOINTS) given observations (B, OBS_DIM)."""
        raise NotImplementedError

    def observe(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
    ) -> None:
        """Called after each env step — only learning agents care."""

    def update(self) -> None:
        """Called periodically to flush buffers / apply gradient updates."""


@dataclass
class PeriodicGaitConfig:
    freq_hz: float = 1.6             # gait cycles per second of sim time
    hip_amp: float = 0.9             # fraction of actuator cap
    knee_amp: float = 0.9
    phase_shift: float = np.pi       # left/right anti-phase
    dt: float = 0.01                 # sim timestep (should match env.cfg.dt)


class PeriodicGaitAgent(BaseAgent):
    """Floor baseline: a hand-tuned open-loop sinusoidal gait.

    Four joints get a sinusoid each; the two legs are 180 degrees out of
    phase so the body alternates leg lifts. Knee signal leads hip by a
    quarter cycle so the foot clears before the leg sweeps forward. There
    is no state feedback — the agent ignores obs entirely.
    """

    name = "periodic"

    def __init__(self, cfg: PeriodicGaitConfig | None = None):
        self.cfg = cfg or PeriodicGaitConfig()
        self._t = 0

    def _phase(self) -> float:
        return 2.0 * np.pi * self.cfg.freq_hz * self._t * self.cfg.dt

    def act(self, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        B = obs.shape[0]
        phase = self._phase()
        # Normalized torques in [-amp, +amp]. The env scales by torque_cap.
        hipL = self.cfg.hip_amp * np.sin(phase)
        kneeL = self.cfg.knee_amp * np.sin(phase + np.pi / 2)
        hipR = self.cfg.hip_amp * np.sin(phase + self.cfg.phase_shift)
        kneeR = self.cfg.knee_amp * np.sin(phase + self.cfg.phase_shift + np.pi / 2)
        row = np.array([hipL, kneeL, hipR, kneeR], dtype=np.float32)
        actions = np.broadcast_to(row, (B, N_JOINTS)).copy()
        return actions

    def observe(self, obs, actions, rewards, dones) -> None:
        self._t += 1

    def update(self) -> None:
        pass

    def reset(self) -> None:
        self._t = 0


def scale_normalized_torques(norm: np.ndarray, body) -> np.ndarray:
    """Convenience: map [-1, 1] actions to physical torques using body caps."""
    return (norm * body.torque_cap).astype(np.float32)

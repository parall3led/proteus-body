"""Policy interface + a periodic open-loop baseline.

The seam here mirrors the ecosystem repo's `agents.py`: a tiny `BaseAgent`
class that the training loop can call for `act()`, `observe()`, `update()`.
Learning-based agents subclass this and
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
    dt: float = 0.02                 # dt * substeps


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
        # Normalized torques in [-amp, +amp]. The driver scales by torque_cap.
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


class REINFORCEAgent(BaseAgent):
    """Linear Gaussian with a fixed tanh transform and truncated reward-to-go."""
    name = "reinforce"

    def __init__(self, deterministic=False):
        from .observations import OBS_DIM
        self.weights = np.zeros((OBS_DIM, 2 * N_JOINTS))
        self.weights[-1, N_JOINTS:] = -2.5  # constant direction acts as bias
        self.baseline = 0.
        self.deterministic = deterministic
        self.buffer = []
        self.reset()

    def reset(self):
        self.active = None

    def act(self, obs, rng):
        x = obs.copy()
        x[:, [5, 7]] += np.pi / 2
        x[:, 2] /= 10
        x[:, 9:13] /= 20
        mu, raw = np.split(x @ self.weights, 2, axis=1)
        if self.deterministic:
            return np.tanh(mu)
        sigma = np.exp(raw.clip(-4, 0))
        noise = rng.standard_normal(mu.shape)
        # Score at fixed sampled action. The squash Jacobian is independent
        # of the parameters, so its log derivative vanishes.
        scale_score = (noise**2 - 1) * ((raw > -4) & (raw < 0))
        self.sample = x, np.hstack((noise / sigma, scale_score))
        return np.tanh(mu + noise * sigma)

    def observe(self, obs, actions, rewards, dones):
        if self.deterministic:
            return
        if self.active is None:
            self.active = np.ones_like(dones)
        self.buffer.append((*self.sample, rewards, self.active, dones))
        self.active = ~dones

    def update(self):
        grad = np.zeros_like(self.weights)
        total = count = future = 0
        for x, score, reward, active, done in reversed(self.buffer):
            future = reward + .99 * future * ~done
            advantage = (future - self.baseline) * active
            grad += x.T @ (score * advantage[:, None])
            total += future[active].sum()
            count += active.sum()
        if count:
            self.baseline = .9 * self.baseline + .1 * total / count
            grad /= count
            self.weights += .015 * grad / max(1., np.linalg.norm(grad))
        self.buffer.clear()


def save_agent(agent, path):
    if isinstance(agent, SearchAgent):
        np.savez(path, policy=agent.name, weights=agent.weights)
        return
    from dataclasses import asdict
    state = (asdict(agent.cfg) if agent.name == "periodic" else
             dict(weights=agent.weights, baseline=agent.baseline))
    np.savez(path, policy=agent.name, **state)


def load_agent(path):
    with np.load(path) as data:
        if data["policy"].item() in ("cem", "map"):
            return SearchAgent(data["weights"], data["policy"].item())
        if data["policy"].item() == "periodic":
            return PeriodicGaitAgent(PeriodicGaitConfig(**{
                k: data[k].item() for k in data.files if k != "policy"}))
        agent = REINFORCEAgent(deterministic=True)
        agent.weights[:] = data["weights"]
        agent.baseline = data["baseline"].item()
        return agent


class SearchAgent(BaseAgent):
    """Mirrored feedback policy for episodic policy search."""
    name = "cem"

    def __init__(self, weights, name="cem"):
        self.name = name
        self.weights = weights
        self.reset()

    def reset(self):
        self.step = 0

    def act(self, obs, rng):
        # One set of coefficients per candidate or one shared by the batch.
        phase = self.step * .02 * 2 * np.pi * 1.7
        self.step += 1
        angles = obs[:, 5:9].reshape(-1, 2, 2).copy()
        angles[:, :, 0] += np.pi / 2
        rates = obs[:, 9:13].reshape(-1, 2, 2)
        features = np.empty((len(obs), 2, 11))
        features[:, :, :4] = obs[:, None, [1, 2, 3, 4]] * [1, .1, 1, .3]
        features[:, :, 4:6] = angles
        features[:, :, 6:8] = rates * .1
        features[:, :, 8] = obs[:, 13:15]
        features[:, :, 9:] = np.array([[1], [-1]]) * [np.sin(phase), np.cos(phase)]
        feedback = features @ self.weights
        return np.tanh(feedback - 1.5 * angles - .09 * rates).reshape(-1, 4)

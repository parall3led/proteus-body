"""What a controller can measure and how its motors respond.

`BodyEnv` hands out the exact state with no delay. A robot has an IMU, joint
encoders and foot switches, and nothing on board reads torso height or speed.
These models sit between the simulator and a controller, so physics, reward and
fall checks still use the true state.

The `ONBOARD` values are round numbers of the size hobby hardware shows. They
are assumptions, not measurements of a particular part.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .morphology import N_JOINTS
from .observations import OBS_DIM

HEIGHT, TILT, GYRO = [0], [1], [2]
BODY_SPEED, ANGLES, RATES, FEET = [3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14]
UNREAD_HEIGHT = .6      # placeholder in metres when height is not measured


@dataclass(frozen=True)
class SensorConfig:
    body_state: bool = True      # torso height and linear velocity
    joint_rates: bool = True
    tilt_noise: float = 0.       # rad, one standard deviation, new every reading
    tilt_bias: float = 0.        # rad, one standard deviation, fixed for a trial
    gyro_noise: float = 0.       # rad/s
    gyro_bias: float = 0.        # rad/s
    encoder_noise: float = 0.    # rad
    encoder_step: float = 0.     # rad, quantization
    contact_error: float = 0.    # chance that a foot switch reads wrong
    delay: int = 0               # commands between measuring and reading
    motor_lag: float = 0.        # s, first-order torque response


IDEAL = SensorConfig()
ONBOARD = SensorConfig(
    body_state=False, joint_rates=False, tilt_noise=.01, tilt_bias=.02,
    gyro_noise=.05, gyro_bias=.02, encoder_noise=.002, encoder_step=2*np.pi/4096,
    contact_error=.02, delay=1, motor_lag=.02)


class Sensors:
    """Turn true observations into readings. One instance covers one rollout.

    noise_row: which noise stream each row uses. Rows that share a number get
    identical errors, which keeps matched trials matched.
    """

    def __init__(self, cfg: SensorConfig, noise_row: np.ndarray, seed):
        self.cfg, self.row = cfg, np.asarray(noise_row)
        self.streams = int(self.row.max()) + 1
        self.rng = np.random.default_rng(seed)
        self.tilt_bias = self._normal(1) * cfg.tilt_bias
        self.gyro_bias = self._normal(1) * cfg.gyro_bias
        self.line = []

    def _normal(self, width):
        return self.rng.standard_normal((self.streams, width))[self.row]

    def errors(self, readings: int) -> np.ndarray:
        """The next `readings` errors as (readings, B, 8), for the compiled rollout.

        Columns: tilt, gyro, four encoders, then 1 where a foot switch is wrong.
        Draws the same random numbers in the same order as `read`.
        """
        cfg, out = self.cfg, np.zeros((readings, len(self.row), 8), np.float32)
        if cfg == IDEAL:
            return out
        for e in out:
            e[:, :1] = self.tilt_bias + cfg.tilt_noise * self._normal(1)
            e[:, 1:2] = self.gyro_bias + cfg.gyro_noise * self._normal(1)
            e[:, 2:6] = cfg.encoder_noise * self._normal(len(ANGLES))
            e[:, 6:] = self.rng.random((self.streams, len(FEET)))[self.row] < cfg.contact_error
        return out

    def read(self, obs: np.ndarray) -> np.ndarray:
        """Take one measurement of the (B, OBS_DIM) truth and return the delayed one."""
        cfg = self.cfg
        if cfg == IDEAL:
            return obs
        assert obs.shape == (len(self.row), OBS_DIM)
        out = obs.astype(np.float64)
        out[:, TILT] += self.tilt_bias + cfg.tilt_noise * self._normal(1)
        out[:, GYRO] += self.gyro_bias + cfg.gyro_noise * self._normal(1)
        out[:, ANGLES] += cfg.encoder_noise * self._normal(len(ANGLES))
        if cfg.encoder_step:
            out[:, ANGLES] = np.round(out[:, ANGLES] / cfg.encoder_step) * cfg.encoder_step
        wrong = self.rng.random((self.streams, len(FEET)))[self.row] < cfg.contact_error
        out[:, FEET] = np.where(wrong, 1 - out[:, FEET], out[:, FEET])
        if not cfg.body_state:
            out[:, HEIGHT], out[:, BODY_SPEED] = UNREAD_HEIGHT, 0.
        if not cfg.joint_rates:
            out[:, RATES] = 0.
        self.line.append(out)
        if len(self.line) > cfg.delay + 1:
            self.line.pop(0)
        return self.line[0]      # the oldest held; the first reading until the line fills


class Motors:
    """First-order lag from commanded to delivered torque, stepped once per command."""

    def __init__(self, cfg: SensorConfig, batch: int, dt: float):
        self.blend = 1. if cfg.motor_lag <= 0 else 1 - np.exp(-dt / cfg.motor_lag)
        self.torque = np.zeros((batch, N_JOINTS), np.float32)

    def drive(self, command: np.ndarray) -> np.ndarray:
        if self.blend == 1.:
            return command
        self.torque += self.blend * (command - self.torque)
        return self.torque

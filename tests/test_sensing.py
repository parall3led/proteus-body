from dataclasses import replace

import numpy as np
import pytest

from proteus_body.memory import Changes, N_PARAMS, Task, initial_params, rollout
from proteus_body.sensing import (ANGLES, BODY_SPEED, FEET, GYRO, HEIGHT, IDEAL, ONBOARD, RATES,
                                  TILT, Motors, SensorConfig, Sensors)


def truth(batch, seed=0):
    obs = np.random.default_rng(seed).uniform(-1, 1, (batch, 16)).astype(np.float32)
    obs[:, FEET] = 1
    return obs


def test_ideal_sensors_and_motors_change_nothing():
    obs = truth(4)
    assert Sensors(IDEAL, np.arange(4), 0).read(obs) is obs
    command = np.ones((4, 4), np.float32)
    assert Motors(IDEAL, 4, .02).drive(command) is command


def test_onboard_readings_do_not_depend_on_unmeasured_state():
    a, b = truth(5), truth(5)
    b[:, HEIGHT + BODY_SPEED + RATES] += 3
    readings = [Sensors(ONBOARD, np.arange(5), 1).read(x) for x in (a, b)]
    np.testing.assert_array_equal(*readings)


def test_delay_returns_the_reading_from_that_many_commands_ago():
    sensors = Sensors(SensorConfig(delay=2), np.arange(3), 0)
    sent = [truth(3, seed) for seed in range(6)]
    got = [sensors.read(x).copy() for x in sent]
    for now, before in enumerate([0, 0, 0, 1, 2, 3]):
        np.testing.assert_array_equal(got[now], sent[before])


def test_noise_has_the_stated_size_and_bias_stays_put():
    n = 4000
    sensors = Sensors(ONBOARD, np.arange(n), 2)
    zero = np.zeros((n, 16), np.float32)
    reads = np.stack([sensors.read(zero).copy() for _ in range(41)])[1:]
    tilt, gyro = reads[..., TILT[0]], reads[..., GYRO[0]]
    assert tilt.mean(axis=0).std() == pytest.approx(ONBOARD.tilt_bias, rel=.05)
    assert tilt.std(axis=0).mean() == pytest.approx(ONBOARD.tilt_noise, rel=.05)
    assert gyro.std(axis=0).mean() == pytest.approx(ONBOARD.gyro_noise, rel=.05)
    assert reads[..., FEET].mean() == pytest.approx(ONBOARD.contact_error, rel=.05)
    steps = reads[..., ANGLES] / ONBOARD.encoder_step
    np.testing.assert_allclose(steps, np.round(steps), atol=1e-6)


def test_rows_on_one_noise_stream_read_the_same():
    obs = np.tile(truth(3), (2, 1))
    out = Sensors(ONBOARD, np.tile(np.arange(3), 2), 3).read(obs)
    np.testing.assert_array_equal(out[:3], out[3:])
    assert (out[0] != out[1]).any()


def test_motor_reaches_63_percent_after_one_time_constant():
    motors = Motors(SensorConfig(motor_lag=.1), 1, .02)
    for _ in range(5):
        out = motors.drive(np.ones((1, 4), np.float32))
    np.testing.assert_allclose(out, 1 - np.exp(-1), rtol=1e-5)


def test_limited_sensing_reaches_the_controller():
    params = initial_params(np.random.default_rng(0))
    params += .1 * np.random.default_rng(1).standard_normal(N_PARAMS)
    changes = Changes.fixed(6, 72, payload=2.)
    ideal, onboard, again = (rollout(params, "memory", changes, 4, task=Task(sensing=s))["reward"]
                             for s in (IDEAL, ONBOARD, ONBOARD))
    assert (ideal != onboard).any()
    np.testing.assert_array_equal(onboard, again)


def test_batched_errors_repeat_the_ones_read_applies():
    zero = np.zeros((5, 16), np.float32)
    cfg = replace(ONBOARD, delay=0, encoder_step=0.)
    batched = Sensors(cfg, np.arange(5), 9).errors(20)
    reader = Sensors(cfg, np.arange(5), 9)
    for errors in batched:
        np.testing.assert_allclose(reader.read(zero)[:, TILT + GYRO + ANGLES + FEET], errors, atol=1e-7)

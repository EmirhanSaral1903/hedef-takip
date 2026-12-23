"""Kamera yön hatası kestirimi."""

import numpy as np
import pytest

from hedef_takip.bias import CameraBias
from hedef_takip.ekf import run_single_target
from hedef_takip.metrics import evaluate, nees
from hedef_takip.motion import cv_noise, cv_transition
from hedef_takip.sensors import default_sensors
from hedef_takip.simulation import multi_target_scenario, simulate, single_target_scenario
from hedef_takip.tracker import Tracker, TrackerConfig

ALL = ("radar", "eo", "ir")
SIGMA = {"eo": np.deg2rad(0.1), "ir": np.deg2rad(0.1)}


def shifted(sim, bias):
    for scan in sim.scans:
        if scan.sensor.name in bias:
            scan.detections = scan.detections + bias[scan.sensor.name]
    return sim


def test_two_stage_filter_equals_joint_filter():
    """İki aşamalı filtre, durum ve kaymayı birlikte tutan 10 boyutlu EKF ile aynı olmalı."""
    rng = np.random.default_rng(1)
    sensors = default_sensors()
    truth = np.array([-300.0, 2000.0, 300.0, 15.0, -10.0, 0.0])
    bias = CameraBias(SIGMA)
    x, P = sensors[0].initial_state(sensors[0].measure(truth, rng), 25.0)
    V = np.zeros((6, 4))
    X, C = np.concatenate([x, np.zeros(4)]), np.zeros((10, 10))
    C[:6, :6], C[6:, 6:] = P, bias.cov
    for k in range(60):
        F, Q = cv_transition(0.2), cv_noise(0.2, 1.0)
        truth, x, P, V = F @ truth, F @ x, F @ P @ F.T + Q, F @ V
        J = np.eye(10)
        J[:6, :6] = F
        X, C = J @ X, J @ C @ J.T
        C[:6, :6] += Q
        sensor = sensors[k % 3]
        z = sensor.measure(truth, rng)

        H = np.hstack([sensor.jacobian(X[:6]), bias.design(sensor)])
        R = sensor.R + sensor.second_order_noise(X[:6], C[:6, :6])
        S = H @ C @ H.T + R
        K = np.linalg.solve(S, H @ C).T
        X = X + K @ sensor.residual(z, sensor.predict(X[:6]) + bias.design(sensor) @ X[6:])
        C = (np.eye(10) - K @ H) @ C @ (np.eye(10) - K @ H).T + K @ R @ K.T

        inn = bias.innovation(x, P, V, sensor)
        x, P, V, _ = bias.correct(x, P, V, inn, sensor.residual(z, inn[0]))
    np.testing.assert_allclose(x, X[:6], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(bias.mean, X[6:], atol=1e-10)
    np.testing.assert_allclose(bias.total_covariance(P, V), C[:6, :6], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(bias.cov, C[6:, 6:], rtol=1e-5, atol=1e-14)


def test_estimation_restores_consistency_under_misalignment():
    values = {False: [], True: []}
    for seed in range(6):
        rng = np.random.default_rng([seed, 7])
        bias = {name: rng.normal(0, SIGMA[name], 2) for name in SIGMA}
        sim = simulate(single_target_scenario(), default_sensors(), 60, np.random.default_rng(seed), clutter=False)
        shifted(sim, bias)
        for on in values:
            _, x, P, truth = run_single_target(sim, ALL, camera_bias_sigma=SIGMA if on else None)
            values[on].append(nees(x, P, truth)[5:].mean())
    assert np.mean(values[False]) > 30
    assert 3 < np.mean(values[True]) < 10


def test_tracker_learns_bias_shared_by_all_targets():
    true = {"eo": np.deg2rad([0.15, -0.1]), "ir": np.deg2rad([-0.1, 0.15])}
    sim = simulate(multi_target_scenario(), default_sensors(), 40, np.random.default_rng(2))
    shifted(sim, true)
    tracker = Tracker(TrackerConfig(camera_bias_sigma=SIGMA))
    evaluate(sim, tracker, ALL)
    for name, value in true.items():
        assert np.linalg.norm(tracker.bias.of(name) - value) < 0.6 * np.linalg.norm(value)
    # İki kamera arasındaki göreli kayma, radara gerek kalmadan çok daha iyi bilinir.
    relative = tracker.bias.of("eo") - tracker.bias.of("ir") - (true["eo"] - true["ir"])
    assert np.linalg.norm(relative) < np.deg2rad(0.01)


def test_bias_estimation_requires_pda():
    with pytest.raises(ValueError):
        Tracker(TrackerConfig(camera_bias_sigma=SIGMA, camera_pda=False))

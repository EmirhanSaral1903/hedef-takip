"""Kamera için olasılık ağırlıklı (PDA) güncelleme ve tespit olasılığı sınırı."""

from collections import deque

import numpy as np
import pytest

from hedef_takip.association import pda_update
from hedef_takip.ekf import predict, update
from hedef_takip.metrics import evaluate
from hedef_takip.sensors import Camera, default_sensors
from hedef_takip.simulation import Scan, multi_target_scenario, simulate
from hedef_takip.tracker import Track, Tracker, TrackerConfig

X = np.array([100.0, 2200.0, 300.0, 10.0, -5.0, 0.0])
P = np.diag([225.0] * 3 + [25.0] * 3)


def make_tracker(config, *states):
    """Verilen durumlarda onaylı izleri olan takipçi."""
    tracker = Tracker(config)
    tracker.time = 0.0
    tracker.tracks = [
        Track(i + 1, x.copy(), P.copy(), 0.0, deque([True] * 3, maxlen=5), confirmed=True, V=np.zeros((6, tracker.bias.size)))
        for i, x in enumerate(states)
    ]
    return tracker


def camera_scan(camera, detections, time=0.0):
    detections = np.asarray(detections, dtype=float).reshape(-1, 2)
    return Scan(time, camera, detections, np.full(len(detections), -1))


def test_equals_plain_update_when_detection_is_certain():
    camera = Camera(pd_max=1.0, false_alarms=0.0)
    z = camera.predict(X) + [0.003, -0.002]
    x, cov, hit = pda_update(X, P, z[None], camera)
    x_ref, cov_ref = update(X, P, z, camera)
    assert hit == pytest.approx(1.0, abs=1e-6)
    np.testing.assert_allclose(x, x_ref, atol=1e-3)
    np.testing.assert_allclose(cov, cov_ref, atol=1e-2)


@pytest.mark.parametrize("offsets", [[], [[0.2, 0.0]]], ids=["tespit yok", "kapı dışında"])
def test_track_unchanged_without_gated_detection(offsets):
    camera = Camera()
    detections = np.array([camera.predict(X) + o for o in offsets]).reshape(-1, 2)
    x, cov, hit = pda_update(X, P, detections, camera)
    assert hit == 0.0
    np.testing.assert_array_equal(x, X)
    np.testing.assert_array_equal(cov, P)


def test_doubtful_detection_moves_less_and_keeps_uncertainty():
    camera = Camera(pd_max=0.1)
    z = camera.predict(X) + [0.015, 0.0]
    x, cov, hit = pda_update(X, P, z[None], camera)
    x_hard, cov_hard = update(X, P, z, camera)
    assert 0.0 < hit < 1.0
    assert np.linalg.norm(x - X) < np.linalg.norm(x_hard - X)
    # Kesin güncelleme yaklaşık 1 m'ye iner; PDA kuşkuyu korumalı.
    assert np.sqrt(cov[0, 0]) > 5 * np.sqrt(cov_hard[0, 0])


def test_conflicting_detections_cancel_out_but_leave_spread():
    camera = Camera()
    center = camera.predict(X)
    x, cov, _ = pda_update(X, P, np.array([center + [0.006, 0], center - [0.006, 0]]), camera)
    np.testing.assert_allclose(x[:3], X[:3], atol=0.5)
    # İki aday yanal eksende yaklaşık ±13 m uzakta; belirsizlik bunu yansıtmalı.
    assert np.sqrt(cov[0, 0]) > 8.0


def test_covariance_stays_symmetric_and_positive():
    camera = Camera()
    rng = np.random.default_rng(0)
    for _ in range(200):
        A = rng.normal(size=(6, 6)) * np.array([20.0] * 3 + [5.0] * 3)[:, None]
        cov0 = A @ A.T + np.eye(6)
        detections = camera.predict(X) + rng.normal(0, 0.01, size=(rng.integers(1, 6), 2))
        _, cov, hit = pda_update(X, cov0, detections, camera)
        assert 0.0 <= hit <= 1.0
        np.testing.assert_array_equal(cov, cov.T)
        assert np.linalg.eigvalsh(cov).min() > 0


def test_pd_cap_matches_a_sensor_with_low_pd():
    z = (Camera().predict(X) + [0.012, 0.004])[None]
    capped = pda_update(X, P, z, Camera(pd_max=0.9), pd_cap=0.1)
    low = pda_update(X, P, z, Camera(pd_max=0.1))
    high = pda_update(X, P, z, Camera(pd_max=0.9))
    assert capped[2] == pytest.approx(low[2], abs=1e-3)
    assert capped[2] < high[2]


def test_tracker_caps_only_eo_by_default():
    assert TrackerConfig().pd_caps == {"eo": 0.1}
    for name, should_differ in (("eo", True), ("ir", False)):
        camera = Camera(name=name)
        scan = camera_scan(camera, camera.predict(X) + [0.015, 0.0])
        default, uncapped = make_tracker(TrackerConfig(), X), make_tracker(TrackerConfig(pd_caps={}), X)
        default.step(scan)
        uncapped.step(scan)
        assert np.allclose(default.tracks[0].x, uncapped.tracks[0].x) != should_differ


def test_camera_pda_false_restores_plain_update():
    camera = Camera()
    z = camera.predict(X) + [0.004, 0.001]
    tracker = make_tracker(TrackerConfig(camera_pda=False, camera_bias_sigma={}), X)
    tracker.step(camera_scan(camera, z))
    np.testing.assert_allclose(tracker.tracks[0].x, update(X, P, z, camera)[0])


def test_detection_assigned_to_one_track_does_not_pull_its_neighbour():
    camera = Camera()
    neighbour = X + np.array([25.0, 0, 0, 0, 0, 0])
    tracker = make_tracker(TrackerConfig(), X, neighbour)
    tracker.step(camera_scan(camera, camera.predict(X)))
    np.testing.assert_array_equal(tracker.tracks[1].x, neighbour)
    np.testing.assert_array_equal(tracker.tracks[1].P, P)


def test_advance_matches_ekf_predict():
    tracker = make_tracker(TrackerConfig(), X, X * 1.1)
    tracker.advance(0.37)
    for track, x0 in zip(tracker.tracks, (X, X * 1.1)):
        x, cov = predict(x0, P, 0.37, tracker.config.process_noise)
        np.testing.assert_allclose(track.x, x)
        np.testing.assert_allclose(track.P, cov)


def test_night_false_alarms_no_longer_break_identities():
    """Gerileme testi: kesin eşleştirmede bu tohum birkaç kimlik değişimi üretiyordu."""
    sim = simulate(multi_target_scenario(), default_sensors(night=True), 70, np.random.default_rng(11))
    old = evaluate(sim, Tracker(TrackerConfig(camera_pda=False, pd_caps={}, camera_bias_sigma={})), ("radar", "eo"))
    new = evaluate(sim, Tracker(TrackerConfig(camera_bias_sigma={})), ("radar", "eo"))
    assert old["id_switches"] >= 2
    assert new["id_switches"] == 0
    assert new["rmse"] < old["rmse"]


def test_defaults_keep_night_identities_better_than_hard_association():
    """Tek koşuda rastlantı olabileceği için birkaç tohumun toplamına bakılır."""
    old = new = 0
    for seed in (0, 11, 28):
        sim = simulate(multi_target_scenario(), default_sensors(night=True), 70, np.random.default_rng(seed))
        hard = TrackerConfig(camera_pda=False, pd_caps={}, camera_bias_sigma={})
        old += evaluate(sim, Tracker(hard), ("radar", "eo"))["id_switches"]
        new += evaluate(sim, Tracker(), ("radar", "eo"))["id_switches"]
    assert old >= 5
    assert new <= old / 3

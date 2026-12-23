"""Rastgele senaryo üreticisi."""

import numpy as np

from hedef_takip.sensors import Radar
from hedef_takip.simulation import random_scenario


def test_same_seed_gives_same_scenario():
    a, b = (random_scenario(np.random.default_rng(5), Radar()) for _ in range(2))
    assert len(a) == len(b)
    for t, u in zip(a, b):
        np.testing.assert_array_equal(t.initial_state, u.initial_state)
        assert (t.start, t.end, t.segments) == (u.start, u.end, u.segments)


def test_targets_respect_count_and_radar_coverage():
    radar = Radar()
    for seed in range(20):
        rng = np.random.default_rng(seed)
        targets = random_scenario(rng, radar, duration=70.0, count=(3, 6))
        assert 3 <= len(targets) <= 6
        assert [t.id for t in targets] == list(range(1, len(targets) + 1))
        for t in targets:
            path = t.trajectory(np.arange(t.start, min(t.end, 70.0), 1.0), rng)[:, :3]
            assert all(radar.in_coverage(p) for p in path)


def test_targets_keep_minimum_distance():
    # Normal yerleşimde açı sınırları yakın hedefleri zaten eler; kuralın kendisini
    # sınamak için açı sınırsız radar, hedeflerin uçtuğu bölgenin ortasına konur.
    radar = Radar(position=np.array([0.0, 2000.0, 300.0]), az_limits=(-np.pi, np.pi), el_limits=(-np.pi / 2, np.pi / 2))
    for seed in range(20):
        rng = np.random.default_rng(seed)
        for t in random_scenario(rng, radar, count=(10, 10)):
            path = t.trajectory(np.arange(t.start, min(t.end, 70.0), 1.0), rng)[:, :3]
            assert np.linalg.norm(path - radar.position, axis=1).min() > 300

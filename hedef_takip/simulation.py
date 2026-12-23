"""Hedef hareketi ve sensör ölçümü simülatörü."""

from dataclasses import dataclass, field

import numpy as np

from .motion import cv_noise, cv_transition


@dataclass
class Scan:
    """Bir sensörün tek taraması / karesi.

    `truth_ids` her tespitin hangi hedeften geldiğini söyler (-1: yanlış alarm).
    Yalnızca değerlendirme ve test içindir; takipçi bunu kullanmaz.
    """

    time: float
    sensor: object
    detections: np.ndarray
    truth_ids: np.ndarray


@dataclass
class Target:
    """Bölüm bölüm sabit dönüş hızı ve ivmeyle hareket eden hedef.

    segments: (süre [s], dönüş hızı [rad/s], dikey ivme [m/s^2]) listesi.
    Bölümler bitince hedef düz uçuşa devam eder. Pozitif dönüş hızı sağa dönüştür.
    process_noise > 0 ise harekete rastgele ivme eklenir.
    """

    id: int
    initial_state: np.ndarray
    start: float = 0.0
    end: float = np.inf
    segments: list = field(default_factory=list)
    process_noise: float = 0.0

    def _advance(self, x, t, dt):
        """Durumu t'den t+dt'ye taşır; bölüm sınırlarında adımı böler."""
        boundary = self.start
        pieces = []
        for duration, turn, climb in self.segments:
            lo, hi = max(t, boundary), min(t + dt, boundary + duration)
            if hi > lo:
                pieces.append((hi - lo, turn, climb))
            boundary += duration
        rest = t + dt - max(t, boundary)
        if rest > 0:
            pieces.append((rest, 0.0, 0.0))
        for h, turn, climb in pieces:
            x = _turn_step(x, h, turn, climb)
        return x

    def trajectory(self, times, rng):
        """Verilen artan zamanlardaki durumlar; hedefin olmadığı anlar NaN."""
        out = np.full((len(times), 6), np.nan)
        x, t = np.array(self.initial_state, dtype=float), self.start
        for i, time in enumerate(times):
            if time < self.start or time > self.end:
                continue
            dt = time - t
            if dt > 0:
                x = self._advance(x, t, dt)
                if self.process_noise > 0:
                    x = x + rng.multivariate_normal(np.zeros(6), cv_noise(dt, self.process_noise))
                t = time
            out[i] = x
        return out


def _turn_step(x, dt, turn, climb):
    """Sabit yatay dönüş + sabit dikey ivme için kapalı çözüm."""
    if abs(turn) < 1e-9:
        y = cv_transition(dt) @ x
    else:
        vx, vy = x[3], x[4]
        s, c = np.sin(turn * dt), np.cos(turn * dt)
        y = x.copy()
        y[0] += (vx * s + vy * (1 - c)) / turn
        y[1] += (vy * s - vx * (1 - c)) / turn
        y[2] += x[5] * dt
        y[3] = vx * c + vy * s
        y[4] = vy * c - vx * s
    y[2] += 0.5 * climb * dt**2
    y[5] += climb * dt
    return y


@dataclass
class Simulation:
    scans: list
    times: np.ndarray  # tarama zamanları, scans ile aynı sırada
    truth: dict  # hedef id -> (len(times), 6) durum dizisi

    def truth_at(self, i):
        """i'inci tarama anında var olan hedefler: {id: durum}."""
        return {k: v[i] for k, v in self.truth.items() if not np.isnan(v[i, 0])}


def simulate(targets, sensors, duration, rng, clutter=True):
    """Tüm sensörlerin taramalarını zaman sırasıyla üretir."""
    schedule = []
    for order, sensor in enumerate(sensors):
        n = int(np.floor((duration - sensor.phase) / sensor.period + 1e-9)) + 1
        schedule += [(sensor.phase + k * sensor.period, order) for k in range(n)]
    schedule.sort()
    times = np.array([t for t, _ in schedule])
    truth = {t.id: t.trajectory(times, rng) for t in targets}

    scans = []
    for i, (time, order) in enumerate(schedule):
        sensor = sensors[order]
        detections, ids = [], []
        for target_id, states in truth.items():
            state = states[i]
            if np.isnan(state[0]) or rng.random() >= sensor.detection_probability(state[:3]):
                continue
            detections.append(sensor.measure(state, rng))
            ids.append(target_id)
        if clutter:
            false = sensor.sample_clutter(rng)
            detections += list(false)
            ids += [-1] * len(false)
        order_ = rng.permutation(len(ids))
        scans.append(
            Scan(
                time,
                sensor,
                np.array(detections).reshape(-1, sensor.dim)[order_],
                np.array(ids, dtype=int)[order_],
            )
        )
    return Simulation(scans, times, truth)


def single_target_scenario():
    """2. aşama: tek hedef, hafif rastgele ivmeli düz uçuş."""
    state = np.array([-400.0, 2500.0, 350.0, 15.0, -12.0, 0.0])
    return [Target(1, state, process_noise=1.0)]


def multi_target_scenario():
    """3. aşama: kesişen, dönen, sonradan giren ve erken çıkan beş hedef."""
    turn = np.deg2rad(6.0)
    return [
        # 1 ve 2 yaklaşık 30. saniyede birbirine çok yakın geçer.
        Target(1, np.array([-600.0, 2200.0, 300.0, 20.0, 0.0, 0.0])),
        Target(2, np.array([600.0, 2260.0, 330.0, -20.0, 0.0, 0.0])),
        # Yaklaşırken iki kez dönen hedef.
        Target(
            3,
            np.array([300.0, 3400.0, 500.0, 0.0, -28.0, 0.0]),
            segments=[(20.0, 0.0, 0.0), (15.0, turn, 0.0), (10.0, 0.0, 0.0), (15.0, -turn, 0.0)],
        ),
        # Sonradan giren hedef.
        Target(4, np.array([-300.0, 1300.0, 200.0, 8.0, 14.0, 1.0]), start=20.0),
        # Erken ayrılan hedef.
        Target(5, np.array([100.0, 1700.0, 150.0, -12.0, 10.0, 2.0]), end=50.0),
    ]


def random_scenario(rng, radar, duration=70.0, count=(3, 10)):
    """Rastgele sayıda, yolda ve hızda hedef; takipçi ayarlarının genellenmesini sınamak için.

    Yolu radar kapsamasından çıkan ya da istasyona 300 m'den fazla yaklaşan adaylar
    yeniden çekilir; kamera görüş alanından çıkmak serbesttir.
    """
    targets = []
    wanted = rng.integers(count[0], count[1] + 1)
    while len(targets) < wanted:
        r, az = rng.uniform(800, 3500), np.deg2rad(rng.uniform(-20, 20))
        speed, heading = rng.uniform(10, 35), rng.uniform(-np.pi, np.pi)
        state = np.array(
            [
                r * np.sin(az),
                r * np.cos(az),
                rng.uniform(150, 600),
                speed * np.sin(heading),
                speed * np.cos(heading),
                rng.uniform(-1, 1),
            ]
        )
        segments = []
        for _ in range(rng.integers(0, 4)):
            segments.append((rng.uniform(5, 20), 0.0, 0.0))
            turn = np.deg2rad(rng.uniform(2, 10)) * rng.choice([-1, 1])
            segments.append((rng.uniform(5, 15), turn, 0.0))
        start = rng.uniform(0, 30) if rng.random() < 0.3 else 0.0
        end = rng.uniform(40, duration) if rng.random() < 0.3 else np.inf
        target = Target(len(targets) + 1, state, start, end, segments)
        path = target.trajectory(np.arange(start, min(end, duration), 1.0), rng)[:, :3]
        if all(radar.in_coverage(p) and np.linalg.norm(p - radar.position) > 300 for p in path):
            targets.append(target)
    return targets

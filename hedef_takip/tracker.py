"""Çoklu hedef takipçisi: eşleştirme + EKF + iz yaşam döngüsü."""

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .association import associate
from .ekf import predict, update


@dataclass
class TrackerConfig:
    process_noise: float = 4.0  # m^2/s^3; manevraya pay bırakır
    sigma_tangential: float = 25.0  # yeni izde bilinmeyen teğetsel hız, m/s
    confirm_hits: int = 3  # son confirm_window radar taramasında
    confirm_window: int = 5
    max_coast: float = 4.5  # hiçbir sensör görmezse iz bu süre sonra silinir, s


@dataclass
class Track:
    id: int
    x: np.ndarray
    P: np.ndarray
    last_hit: float
    history: deque
    confirmed: bool = False
    hits: dict = field(default_factory=dict)  # sensör adı -> güncelleme sayısı


class Tracker:
    """Taramaları zaman sırasıyla `step` ile alır.

    Yeni izi yalnızca radar açar ve onaylar. Kameralar onaylı izleri günceller;
    böylece her karedeki yanlış alarmlar aday izleri besleyemez. Onaylı iz, tek
    bir sensör bile görmeye devam ettiği sürece yaşar.
    """

    def __init__(self, config=None):
        self.config = config or TrackerConfig()
        self.tracks = []
        self.time = None
        self._next_id = 1

    @property
    def confirmed(self):
        return [t for t in self.tracks if t.confirmed]

    def advance(self, time):
        """Tüm izleri verilen zamana öngörür."""
        if self.time is not None:
            dt = time - self.time
            if dt < 0:
                raise ValueError(f"Tarama zamanı geriye gidiyor: {time} < {self.time}")
            if dt > 0:
                for t in self.tracks:
                    t.x, t.P = predict(t.x, t.P, dt, self.config.process_noise)
        self.time = time

    def step(self, scan):
        self.advance(scan.time)
        sensor = scan.sensor
        # Önce onaylı izler seçer; adaylar kalan tespitlerle yetinir.
        free = self._associate_and_update(self.confirmed, scan.detections, sensor)
        if sensor.can_initiate:
            tentative = [t for t in self.tracks if not t.confirmed]
            seen_before = {t.id: sum(t.hits.values()) for t in tentative}
            free = self._associate_and_update(tentative, free, sensor)
            for t in tentative:
                t.history.append(sum(t.hits.values()) > seen_before[t.id])
                t.confirmed = sum(t.history) >= self.config.confirm_hits
            for z in free:
                self._start_track(z, sensor)
        self._prune()

    def _associate_and_update(self, tracks, detections, sensor):
        pairs, free = associate(tracks, detections, sensor)
        for i, j in pairs:
            t = tracks[i]
            t.x, t.P = update(t.x, t.P, detections[j], sensor)
            t.last_hit = self.time
            t.hits[sensor.name] = t.hits.get(sensor.name, 0) + 1
        return detections[free]

    def _start_track(self, z, sensor):
        x, P = sensor.initial_state(z, self.config.sigma_tangential)
        history = deque([True], maxlen=self.config.confirm_window)
        self.tracks.append(Track(self._next_id, x, P, self.time, history, hits={sensor.name: 1}))
        self._next_id += 1

    def _prune(self):
        c = self.config
        allowed_misses = c.confirm_window - c.confirm_hits

        def alive(t):
            if self.time - t.last_hit > c.max_coast:
                return False
            return t.confirmed or len(t.history) - sum(t.history) <= allowed_misses

        self.tracks = [t for t in self.tracks if alive(t)]

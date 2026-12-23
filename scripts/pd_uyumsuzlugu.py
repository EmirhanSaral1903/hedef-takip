"""Takipçi EO'nun tespit olasılığını yanlış bilirse ne olur?

Ölçümler gerçek koşulla (gündüz P_d <= 0.9, gece P_d <= 0.1) üretilir; takipçiye
aynı ölçümler, farklı P_d varsayan bir EO modeliyle verilir. "sınırlı" satırlarında
takipçi hep gündüz sanır ama varsayılan pd_caps ayarını kullanır. Beş hedefli senaryo.
Kullanım (proje kökünden):

    python scripts/pd_uyumsuzlugu.py [--runs 30]
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

# Proje yolunu ve OPENBLAS ayarını bu modül kurar; numpy'dan önce gelmelidir.
from kalibrasyon_duyarliligi import ALL, mean_ci

import numpy as np

from hedef_takip.metrics import evaluate
from hedef_takip.sensors import default_sensors
from hedef_takip.simulation import Simulation, multi_target_scenario, simulate
from hedef_takip.tracker import Tracker, TrackerConfig

SENSOR_SETS = [("radar + EO", ("radar", "eo")), ("üç sensör", ALL)]
# (gerçekte gece mi, takipçi gece mi sanıyor, PDA mı, varsayılan P_d sınırı açık mı)
# Her koşulun ilk satırı karşılaştırma tabanıdır.
CASES = [
    (True, True, True, False),
    (True, False, True, False),
    (True, False, False, False),
    (True, False, True, True),
    (False, False, True, False),
    (False, True, True, False),
    (False, False, True, True),
]
METRICS = ("rmse", "missed_rate", "false_tracks", "id_switches")


def believed(sim, night):
    """Aynı ölçümler, takipçinin varsaydığı sensör modelleriyle."""
    model = {s.name: s for s in default_sensors(night)}
    return Simulation([replace(s, sensor=model[s.sensor.name]) for s in sim.scans], sim.times, sim.truth)


def run(seed):
    sims = {
        night: simulate(multi_target_scenario(), default_sensors(night), 70, np.random.default_rng(seed))
        for night in (True, False)
    }
    out = []
    for _, use in SENSOR_SETS:
        for actual, assumed, pda, capped in CASES:
            config = TrackerConfig(camera_pda=pda, camera_bias_sigma={})
            if not capped:
                config.pd_caps = {}
            r = evaluate(believed(sims[actual], assumed), Tracker(config), use)
            out.append([r[m] for m in METRICS])
    return out


def main():
    parser = argparse.ArgumentParser(description="EO tespit olasılığı uyumsuzluğu")
    parser.add_argument("--runs", type=int, default=30, help="koşu sayısı (en az 2)")
    runs = parser.parse_args().runs
    if runs < 2:
        parser.error("--runs en az 2 olmalı")
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) // 2)) as pool:
        res = np.array(list(pool.map(run, range(runs))))
    res = res.reshape(runs, len(SENSOR_SETS), len(CASES), len(METRICS))

    print(f"{runs} koşu, ortalama ± %95 güven aralığı. RMSE farkı, P_d'yi doğru bilen PDA'ya göre eşlidir.\n")
    print("| Sensörler | Gerçek P_d | Varsayılan P_d | Yöntem | RMSE (m) | Kaçan (%) | Yanlış iz | Kimlik değişimi | RMSE farkı (m) |")
    print("|---|---|---|---|---|---|---|---|---|")
    pd_label = {True: "0.1", False: "0.9"}
    scale = np.array([1, 100, 1, 1])
    for k, (label, _) in enumerate(SENSOR_SETS):
        for c, (actual, assumed, pda, capped) in enumerate(CASES):
            base = next(i for i, case in enumerate(CASES) if case[0] == actual)
            cells = [f"{m:.{d}f} ± {h:.{d}f}" for m, h, d in zip(*mean_ci(res[:, k, c] * scale), (1, 1, 2, 2))]
            diff = ""
            if c != base:
                m, h = mean_ci(res[:, k, c, 0] - res[:, k, base, 0])
                diff = f"{m:+.2f} ± {h:.2f}"
            method = "PDA" if pda else "kesin"
            print(f"| {label} | {pd_label[actual]} | {"sınırlı" if capped else pd_label[assumed]} | {method} | " + " | ".join(cells) + f" | {diff} |")


if __name__ == "__main__":
    main()

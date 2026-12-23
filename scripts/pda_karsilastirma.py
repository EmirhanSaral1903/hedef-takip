"""Kamera güncellemesi: kesin eşleştirme ile olasılık ağırlıklı (PDA) güncellemenin karşılaştırması.

Beş hedefli senaryo, gündüz ve gece. İki yöntem aynı ölçümleri kullanır ve
sensörlerin gerçek tespit olasılığını bilir (pd_caps kapalı).
Kullanım (proje kökünden):

    python scripts/pda_karsilastirma.py [--runs 30]
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor

# Proje yolunu ve OPENBLAS ayarını bu modül kurar; numpy'dan önce gelmelidir.
from kalibrasyon_duyarliligi import ALL, mean_ci

import numpy as np

from hedef_takip.metrics import evaluate
from hedef_takip.sensors import default_sensors
from hedef_takip.simulation import multi_target_scenario, simulate
from hedef_takip.tracker import Tracker, TrackerConfig

SENSOR_SETS = [("radar + EO", ("radar", "eo")), ("radar + IR", ("radar", "ir")), ("üç sensör", ALL)]
METRICS = ("rmse", "missed_rate", "false_tracks", "id_switches")


def run(job):
    night, seed = job
    sim = simulate(multi_target_scenario(), default_sensors(night), 70, np.random.default_rng(seed))
    out = []
    for _, use in SENSOR_SETS:
        for pda in (False, True):
            r = evaluate(sim, Tracker(TrackerConfig(camera_pda=pda, pd_caps={}, camera_bias_sigma={})), use)
            out.append([r[m] for m in METRICS])
    return out


def main():
    parser = argparse.ArgumentParser(description="Kesin eşleştirme ve PDA karşılaştırması")
    parser.add_argument("--runs", type=int, default=30, help="koşu sayısı (en az 2)")
    runs = parser.parse_args().runs
    if runs < 2:
        parser.error("--runs en az 2 olmalı")
    jobs = [(night, seed) for night in (False, True) for seed in range(runs)]
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) // 2)) as pool:
        res = np.array(list(pool.map(run, jobs))).reshape(2, runs, len(SENSOR_SETS), 2, len(METRICS))

    print(f"{runs} koşu, ortalama ± %95 güven aralığı. RMSE farkı eşlidir, eksi: PDA iyileştiriyor.\n")
    print("| Koşul | Sensörler | Yöntem | RMSE (m) | Kaçan (%) | Yanlış iz | Kimlik değişimi | RMSE farkı (m) |")
    print("|---|---|---|---|---|---|---|---|")
    scale = np.array([1, 100, 1, 1])
    for n, condition in enumerate(("gündüz", "gece")):
        for k, (label, _) in enumerate(SENSOR_SETS):
            for p, method in enumerate(("kesin", "PDA")):
                cells = [f"{m:.{d}f} ± {h:.{d}f}" for m, h, d in zip(*mean_ci(res[n, :, k, p] * scale), (1, 1, 2, 2))]
                diff = ""
                if p:
                    m, h = mean_ci(res[n, :, k, 1, 0] - res[n, :, k, 0, 0])
                    diff = f"{m:+.2f} ± {h:.2f}"
                print(f"| {condition} | {label} | {method} | " + " | ".join(cells) + f" | {diff} |")


if __name__ == "__main__":
    main()

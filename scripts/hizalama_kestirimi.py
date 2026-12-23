"""Kamera yön hatasının takip sırasında kestirimi işe yarıyor mu?

Tek hedefte (sabit senaryo) ve rastgele çok hedefli senaryolarda, gündüz, üç
sensörle. "açık s°": kestirim, eksen başına s derecelik ön belirsizlikle açık.
Kullanım (proje kökünden):

    python scripts/hizalama_kestirimi.py [--runs 24]
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor

# Proje yolunu ve OPENBLAS ayarını bu modül kurar; numpy'dan önce gelmelidir.
from kalibrasyon_duyarliligi import ALL, SETTLE, mean_ci, misalign

import numpy as np

from hedef_takip.ekf import run_single_target
from hedef_takip.metrics import evaluate, nees, rmse
from hedef_takip.sensors import default_sensors
from hedef_takip.simulation import random_scenario, simulate, single_target_scenario
from hedef_takip.tracker import Tracker, TrackerConfig

FIRST_SEED = 2000  # önceki denemelerin tohumlarıyla çakışmaz
ERRORS_DEG = (0.0, 0.1, 0.2, 0.5)
MODES = [("kapalı", None), ("açık 0.1°", 0.1), ("açık 0.3°", 0.3)]


def run(job):
    degrees, seed = job
    single = simulate(single_target_scenario(), default_sensors(), 60, np.random.default_rng(seed), clutter=False)
    misalign(single, degrees, seed)
    targets = random_scenario(np.random.default_rng(seed), default_sensors()[0])
    multi = simulate(targets, default_sensors(), 70, np.random.default_rng([seed, 1]))
    true = misalign(multi, degrees, seed)
    rows = []
    for _, sigma in MODES:
        sigmas = {} if sigma is None else {name: np.deg2rad(sigma) for name in true}
        _, x, P, truth = run_single_target(single, ALL, camera_bias_sigma=sigmas)
        tracker = Tracker(TrackerConfig(camera_bias_sigma=sigmas))
        r = evaluate(multi, tracker, ALL)
        left = [np.linalg.norm(b - (tracker.bias.of(n) if sigmas else 0)) for n, b in true.items()]
        rows.append(
            (
                rmse((x - truth)[SETTLE:, :3]),
                nees(x, P, truth)[SETTLE:].mean(),
                r["rmse"],
                r["id_switches"],
                np.rad2deg(np.mean(left)),
            )
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description="Kamera yön hatası kestirimi")
    parser.add_argument("--runs", type=int, default=24, help="durum başına koşu sayısı (en az 2)")
    runs = parser.parse_args().runs
    if runs < 2:
        parser.error("--runs en az 2 olmalı")
    jobs = [(d, FIRST_SEED + k) for d in ERRORS_DEG for k in range(runs)]
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) // 2)) as pool:
        res = np.array(list(pool.map(run, jobs))).reshape(len(ERRORS_DEG), runs, len(MODES), -1)

    print(f"{runs} koşu, ortalama ± %95 güven aralığı. RMSE farkları kapalıya göre eşlidir (eksi: kestirim iyi).\n")
    print("| Hata | Kestirim | Tek RMSE (m) | NEES | Çoklu RMSE (m) | Kimlik değişimi | Kalan kayma (°) | Tek fark (m) | Çoklu fark (m) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for e, degrees in enumerate(ERRORS_DEG):
        for k, (label, _) in enumerate(MODES):
            cells = [f"{m:.{d}f} ± {h:.{d}f}" for m, h, d in zip(*mean_ci(res[e, :, k]), (1, 1, 1, 2, 3))]
            for column in (0, 2):
                m, h = mean_ci(res[e, :, k, column] - res[e, :, 0, column])
                cells.append(f"{m:+.1f} ± {h:.1f}" if k else "")
            print(f"| {degrees:g}° | {label} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()

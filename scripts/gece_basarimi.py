"""Gece koşulunda sensör kümelerinin karşılaştırması.

Gece EO kameranın en yüksek tespit olasılığı 0.9'dan 0.1'e iner, IR etkilenmez.
Kameralar kusursuz hizalıdır, hizalama kestirimi kapalıdır. Her koşuda tüm sensör kümeleri aynı ölçümleri
kullanır; bu yüzden farklar koşu koşu (eşli) alınabilir. Kullanım (proje kökünden):

    python scripts/gece_basarimi.py [--runs 30]
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor

# Proje yolunu ve OPENBLAS ayarını bu modül kurar; numpy'dan önce gelmelidir.
from kalibrasyon_duyarliligi import ALL, SETTLE, mean_ci

import numpy as np

from hedef_takip.ekf import run_single_target
from hedef_takip.metrics import evaluate, nees, rmse
from hedef_takip.sensors import default_sensors
from hedef_takip.simulation import multi_target_scenario, simulate, single_target_scenario
from hedef_takip.tracker import Tracker, TrackerConfig

CASES = [
    ("yalnız radar", ("radar",)),
    ("radar + EO", ("radar", "eo")),
    ("radar + IR", ("radar", "ir")),
    ("üç sensör", ALL),
]


def run(seed):
    sensors = default_sensors(night=True)
    single = simulate(single_target_scenario(), sensors, 60, np.random.default_rng(seed), clutter=False)
    multi = simulate(multi_target_scenario(), sensors, 70, np.random.default_rng(seed))
    rows = []
    for _, use in CASES:
        _, x, P, truth = run_single_target(single, use)
        r = evaluate(multi, Tracker(TrackerConfig(camera_bias_sigma={})), use)
        rows.append(
            (
                rmse((x - truth)[SETTLE:, :3]),
                nees(x, P, truth)[SETTLE:].mean(),
                r["rmse"],
                100 * r["missed_rate"],
                r["false_tracks"],
                r["id_switches"],
            )
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description="Gece koşulunda sensör karşılaştırması")
    parser.add_argument("--runs", type=int, default=30, help="koşu sayısı (en az 2)")
    runs = parser.parse_args().runs
    if runs < 2:
        parser.error("--runs en az 2 olmalı")

    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) // 2)) as pool:
        results = np.array(list(pool.map(run, range(runs))))  # (koşu, sensör kümesi, metrik)

    print(f"Gece, {runs} koşu, ortalama ± %95 güven aralığı.\n")
    print("| Sensörler | Tek hedef RMSE (m) | NEES | Çoklu RMSE (m) | Kaçan (%) | Yanlış iz | Kimlik değişimi |")
    print("|---|---|---|---|---|---|---|")
    for k, (label, _) in enumerate(CASES):
        cells = [f"{m:.{d}f} ± {h:.{d}f}" for m, h, d in zip(*mean_ci(results[:, k]), (1, 1, 1, 1, 2, 2))]
        print(f"| {label} | " + " | ".join(cells) + " |")

    print("\nEşli RMSE farkı (artı: eklenen sensör iyileştiriyor):")
    for name, k in (("IR eklemek (radar + EO eksi üç sensör)", 1), ("EO eklemek (radar + IR eksi üç sensör)", 2)):
        for scenario, column in (("tek hedef", 0), ("çoklu", 2)):
            m, h = mean_ci(results[:, k, column] - results[:, 3, column])
            print(f"  {name}, {scenario}: {m:+.2f} ± {h:.2f} m")


if __name__ == "__main__":
    main()

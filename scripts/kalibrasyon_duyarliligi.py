"""Kamera yön (hizalama) hatasının füzyona etkisi.

Her koşuda her kameraya rastgele yönde, sabit büyüklükte bir açı hatası eklenir;
takipçiye bildirilmez ve kestirim kapalıdır (açık hali: hizalama_kestirimi.py). Sonuçlar ortalama ± %95 güven aralığı olarak verilir.
Kullanım (proje kökünden):

    python scripts/kalibrasyon_duyarliligi.py [--runs 30]

20 mantıksal çekirdekli bir dizüstünde 30 koşu yaklaşık 2 dakika sürer; hızlı deneme için --runs 4.
"""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Her süreç tek iş parçacığı kullansın; paralellik süreç havuzundan gelir.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from scipy.stats import t as student_t

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hedef_takip.ekf import run_single_target
from hedef_takip.metrics import evaluate, nees, rmse
from hedef_takip.sensors import default_sensors
from hedef_takip.simulation import multi_target_scenario, simulate, single_target_scenario
from hedef_takip.tracker import Tracker, TrackerConfig

ALL = ("radar", "eo", "ir")
ERRORS_DEG = (0.0, 0.05, 0.1, 0.2, 0.5)
SETTLE = 5  # filtrenin oturması için atlanan ilk radar taramaları


def misalign(sim, degrees, seed):
    """Kamera tespitlerine kamera başına sabit açı hatası ekler ve hataları döndürür."""
    rng = np.random.default_rng([seed, 99])
    bias = {}
    for name in ("eo", "ir"):
        a = rng.uniform(0, 2 * np.pi)
        bias[name] = np.deg2rad(degrees) * np.array([np.cos(a), np.sin(a)])
    for scan in sim.scans:
        if scan.sensor.name in bias:
            scan.detections = scan.detections + bias[scan.sensor.name]
    return bias


def run(job):
    degrees, use, seed = job
    sim = simulate(single_target_scenario(), default_sensors(), 60, np.random.default_rng(seed), clutter=False)
    misalign(sim, degrees, seed)
    _, x, P, truth = run_single_target(sim, use)
    single = rmse((x - truth)[SETTLE:, :3]), nees(x, P, truth)[SETTLE:].mean()

    sim = simulate(multi_target_scenario(), default_sensors(), 70, np.random.default_rng(seed))
    misalign(sim, degrees, seed)
    r = evaluate(sim, Tracker(TrackerConfig(camera_bias_sigma={})), use)
    return (*single, r["rmse"], r["missed_rate"], r["false_tracks"], r["id_switches"])


def mean_ci(values):
    """Ortalama ve %95 güven aralığının yarı genişliği (Student t), eksen 0 boyunca."""
    n = len(values)
    half = student_t.ppf(0.975, n - 1) * np.std(values, axis=0, ddof=1) / np.sqrt(n)
    return np.mean(values, axis=0), half


def main():
    parser = argparse.ArgumentParser(description="Kamera yön hatasının füzyona etkisi")
    parser.add_argument("--runs", type=int, default=30, help="durum başına koşu sayısı (en az 2)")
    runs = parser.parse_args().runs
    if runs < 2:
        parser.error("--runs en az 2 olmalı")

    cases = [("yalnız radar", 0.0, ("radar",)), ("radar + EO, 0° hata", 0.0, ("radar", "eo"))]
    cases += [(f"üç sensör, {d:g}° hata", d, ALL) for d in ERRORS_DEG]
    jobs = [(d, use, seed) for _, d, use in cases for seed in range(runs)]
    workers = max(1, (os.cpu_count() or 2) - 2)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = np.array(list(pool.map(run, jobs))).reshape(len(cases), runs, -1)

    print(f"{runs} koşu, ortalama ± %95 güven aralığı. Tutarlı filtrede NEES yaklaşık 6 olur.\n")
    print("| Durum | Tek hedef RMSE (m) | NEES | Çoklu RMSE (m) | Kaçan (%) | Yanlış iz | Kimlik değişimi |")
    print("|---|---|---|---|---|---|---|")
    scale = np.array([1, 1, 1, 100, 1, 1])
    digits = (1, 1, 1, 1, 2, 2)
    for (label, _, _), res in zip(cases, results):
        cells = [f"{m:.{d}f} ± {h:.{d}f}" for m, h, d in zip(*mean_ci(res * scale), digits)]
        print(f"| {label} | " + " | ".join(cells) + " |")

    # Aynı tohum aynı simülasyonu verir; koşu koşu fark almak ortak değişkenliği atar.
    print("\nIR'ın katkısı, hatasız durumda eşli RMSE farkı (radar + EO eksi üç sensör, artı: IR iyileştiriyor):")
    for name, column in (("tek hedef", 0), ("çoklu", 2)):
        m, h = mean_ci(results[1, :, column] - results[2, :, column])
        print(f"  {name}: {m:+.2f} ± {h:.2f} m")


if __name__ == "__main__":
    main()

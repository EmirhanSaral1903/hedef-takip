"""Kamera yön (hizalama) hatasının füzyona etkisi.

Her koşuda her kameraya rastgele yönde, sabit büyüklükte bir açı hatası eklenir;
takipçiye bildirilmez. Kullanım (proje kökünden):

    python scripts/kalibrasyon_duyarliligi.py
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hedef_takip.ekf import run_single_target
from hedef_takip.metrics import evaluate, nees, rmse
from hedef_takip.sensors import default_sensors
from hedef_takip.simulation import multi_target_scenario, simulate, single_target_scenario
from hedef_takip.tracker import Tracker

ALL = ("radar", "eo", "ir")
ERRORS_DEG = (0.0, 0.05, 0.1, 0.2, 0.5)
RUNS = 8
SETTLE = 5  # filtrenin oturması için atlanan ilk radar taramaları


def misalign(sim, degrees, seed):
    """Kamera tespitlerine kamera başına sabit açı hatası ekler."""
    rng = np.random.default_rng([seed, 99])
    bias = {}
    for name in ("eo", "ir"):
        a = rng.uniform(0, 2 * np.pi)
        bias[name] = np.deg2rad(degrees) * np.array([np.cos(a), np.sin(a)])
    for scan in sim.scans:
        if scan.sensor.name in bias:
            scan.detections = scan.detections + bias[scan.sensor.name]


def run(job):
    degrees, use, seed = job
    sim = simulate(single_target_scenario(), default_sensors(), 60, np.random.default_rng(seed), clutter=False)
    misalign(sim, degrees, seed)
    _, x, P, truth = run_single_target(sim, use)
    single = rmse((x - truth)[SETTLE:, :3]), nees(x, P, truth)[SETTLE:].mean()

    sim = simulate(multi_target_scenario(), default_sensors(), 70, np.random.default_rng(seed))
    misalign(sim, degrees, seed)
    r = evaluate(sim, Tracker(), use)
    return (*single, r["rmse"], r["missed_rate"], r["false_tracks"], r["id_switches"])


def main():
    cases = [("yalnız radar", 0.0, ("radar",))]
    cases += [(f"füzyon, {d:g}° hata", d, ALL) for d in ERRORS_DEG]
    jobs = [(d, use, seed) for _, d, use in cases for seed in range(RUNS)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = np.array(list(pool.map(run, jobs))).reshape(len(cases), RUNS, -1)

    print(f"{RUNS} koşunun ortalaması. Tutarlı filtrede NEES yaklaşık 6 olur.\n")
    print("| Durum | Tek hedef RMSE (m) | NEES | Çoklu RMSE (m) | Kaçan | Yanlış iz | Kimlik değişimi |")
    print("|---|---|---|---|---|---|---|")
    for (label, _, _), res in zip(cases, results):
        s, n, m, miss, false, ids = res.mean(axis=0)
        print(f"| {label} | {s:.1f} | {n:.1f} | {m:.1f} | %{100 * miss:.1f} | {false:.2f} | {ids:.2f} |")


if __name__ == "__main__":
    main()

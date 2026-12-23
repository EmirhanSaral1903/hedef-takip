"""Takipçinin, ayarları yapılırken hiç kullanılmamış rastgele senaryolarda sınanması.

Her koşuda 3-10 hedefli yeni bir uçuş planı üretilir. "yeni" yöntem TrackerConfig
varsayılanıdır ve hep gündüz sanır; "kesin" ve sınırsız PDA gerçek koşulu bilir.
Kullanım (proje kökünden):

    python scripts/rastgele_senaryolar.py [--runs 40] [--kayma 0.1]

--kayma, kameralara derece cinsinden gizli bir yön hatası ekler.
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor

# Proje yolunu ve OPENBLAS ayarını bu modül kurar; numpy'dan önce gelmelidir.
from kalibrasyon_duyarliligi import ALL, mean_ci, misalign
from pd_uyumsuzlugu import believed

import numpy as np

from hedef_takip.metrics import evaluate
from hedef_takip.sensors import default_sensors
from hedef_takip.simulation import random_scenario, simulate
from hedef_takip.tracker import Tracker, TrackerConfig

FIRST_SEED = 1000  # sabit senaryo denemeleri 0'dan başlar; bunlarla çakışmaz
EO = ("radar", "eo")
OLD, PDA, NEW = "kesin", "PDA, sınırsız", "yeni"
# (gece mi, sensörler, yöntem)
CASES = [(False, ("radar",), NEW)]
CASES += [(False, use, method) for use in (EO, ALL) for method in (OLD, PDA, NEW)]
CASES += [(True, use, method) for use in (EO, ALL) for method in (OLD, NEW)]
METRICS = ("rmse", "gospa", "missed_rate", "false_tracks", "id_switches")


def config(method):
    return TrackerConfig() if method == NEW else TrackerConfig(
        camera_pda=method == PDA, pd_caps={}, camera_bias_sigma={}
    )


def run(job):
    seed, degrees = job
    targets = random_scenario(np.random.default_rng(seed), default_sensors()[0])
    sims = {n: simulate(targets, default_sensors(n), 70, np.random.default_rng([seed, 1])) for n in (False, True)}
    for sim in sims.values():
        misalign(sim, degrees, seed)
    out = []
    for night, use, method in CASES:
        sim = believed(sims[night], False) if method == NEW else sims[night]
        r = evaluate(sim, Tracker(config(method)), use)
        out.append([r[m] for m in METRICS])
    return len(targets), out


def main():
    parser = argparse.ArgumentParser(description="Rastgele senaryolarda genelleme sınaması")
    parser.add_argument("--runs", type=int, default=40, help="senaryo sayısı (en az 2)")
    parser.add_argument("--kayma", type=float, default=0.0, help="kamera yön hatası, derece")
    args = parser.parse_args()
    runs = args.runs
    if runs < 2:
        parser.error("--runs en az 2 olmalı")
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) // 2)) as pool:
        counts, res = zip(*pool.map(run, [(FIRST_SEED + k, args.kayma) for k in range(runs)]))
    counts, res = np.array(counts), np.array(res)

    print(f"{runs} rastgele senaryo, {counts.min()}-{counts.max()} hedef, {args.kayma:g}° kamera kayması, ortalama ± %95 güven aralığı.\n")
    print("| Koşul | Sensörler | Yöntem | RMSE (m) | GOSPA (m) | Kaçan (%) | Yanlış iz | Kimlik değişimi |")
    print("|---|---|---|---|---|---|---|---|")
    scale = np.array([1, 1, 100, 1, 1])
    for c, (night, use, method) in enumerate(CASES):
        cells = [f"{m:.{d}f} ± {h:.{d}f}" for m, h, d in zip(*mean_ci(res[:, c] * scale), (1, 1, 1, 2, 2))]
        print(f"| {'gece' if night else 'gündüz'} | {' + '.join(use)} | {method} | " + " | ".join(cells) + " |")

    print("\nYeni varsayılanın eşli farkı (eksi: yeni daha iyi):")
    crowded = counts > np.median(counts)
    for c, (night, use, method) in enumerate(CASES):
        if method == NEW:
            continue
        new = CASES.index((night, use, NEW))
        diff = res[:, new] - res[:, c]
        text = []
        for name, column in (("RMSE", 0), ("kimlik", 4)):
            m, h = mean_ci(diff[:, column])
            text.append(f"{name} {m:+.2f} ± {h:.2f}")
        few, many = diff[~crowded, 0].mean(), diff[crowded, 0].mean()
        print(
            f"  {'gece' if night else 'gündüz'}, {' + '.join(use)}, {method} yerine: {'; '.join(text)}; "
            f"RMSE az/çok hedefli yarı {few:+.2f}/{many:+.2f}"
        )


if __name__ == "__main__":
    main()

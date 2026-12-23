"""Takip başarımı metrikleri."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def rmse(errors):
    """Satırları hata vektörü olan dizinin karekök ortalama kare hatası."""
    return float(np.sqrt(np.mean(np.sum(np.asarray(errors) ** 2, axis=-1))))


def nees(x, P, truth):
    """Normalize kestirim hatası karesi; tutarlı filtrede ortalaması durum boyutudur (6)."""
    e = truth - x
    return np.einsum("...i,...i->...", e, np.linalg.solve(P, e[..., None])[..., 0])


def gospa(truth, estimates, c=100.0, p=2):
    """GOSPA (alpha=2). Döndürür: (toplam, konum bileşeni, kaçan, yanlış)."""
    n, m = len(truth), len(estimates)
    loc, matched = 0.0, 0
    if n and m:
        d = np.linalg.norm(truth[:, None] - estimates[None], axis=2)
        cost = np.minimum(d, c) ** p
        rows, cols = linear_sum_assignment(cost)
        ok = d[rows, cols] < c
        loc, matched = float(cost[rows, cols][ok].sum()), int(ok.sum())
    missed, false = n - matched, m - matched
    total = (loc + c**p / 2 * (missed + false)) ** (1 / p)
    return total, loc ** (1 / p), missed, false


class IdentityTracker:
    """CLEAR-MOT tarzı kimlik takibi.

    Hedef-iz eşleşmesi, mesafe eşiği aşılana dek korunur; aynı hedef sonra
    başka bir ize bağlanırsa kimlik değişimi sayılır.
    """

    def __init__(self, threshold=100.0):
        self.threshold = threshold
        self.last = {}
        self.current = {}
        self.switches = 0
        self.errors = []

    def step(self, truth, estimates):
        """truth: {hedef id: konum}, estimates: {iz id: konum}."""
        near = lambda a, b: np.linalg.norm(truth[a] - estimates[b]) < self.threshold
        keep = {a: b for a, b in self.current.items() if a in truth and b in estimates and near(a, b)}
        free_t = [a for a in truth if a not in keep]
        free_e = [b for b in estimates if b not in keep.values()]
        if free_t and free_e:
            d = np.array([[np.linalg.norm(truth[a] - estimates[b]) for b in free_e] for a in free_t])
            for i, j in zip(*linear_sum_assignment(np.minimum(d, self.threshold))):
                if d[i, j] < self.threshold:
                    a, b = free_t[i], free_e[j]
                    if self.last.get(a, b) != b:
                        self.switches += 1
                    keep[a] = b
        self.current = keep
        self.last.update(keep)
        self.errors += [truth[a] - estimates[b] for a, b in keep.items()]


def evaluate(sim, tracker, use):
    """Takipçiyi `use` sensörleriyle koşturur, her radar taraması anında ölçer.

    Değerlendirme anları tüm sensör kümeleri için aynıdır, sonuçlar karşılaştırılabilir.
    """
    identity = IdentityTracker()
    rows, history = [], []
    for i, scan in enumerate(sim.scans):
        if scan.sensor.name in use:
            tracker.step(scan)
        if scan.sensor.name != "radar":
            continue
        tracker.advance(scan.time)
        truth = {k: s[:3] for k, s in sim.truth_at(i).items()}
        est = {t.id: t.x[:3].copy() for t in tracker.confirmed}
        identity.step(truth, est)
        g = gospa(np.array(list(truth.values())).reshape(-1, 3), np.array(list(est.values())).reshape(-1, 3))
        rows.append((scan.time, *g, len(truth)))
        history += [(scan.time, k, *p) for k, p in est.items()]
    r = np.array(rows)
    return {
        "gospa": float(r[:, 1].mean()),
        "rmse": rmse(identity.errors) if identity.errors else float("nan"),
        "missed_rate": float(r[:, 3].sum() / r[:, 5].sum()),
        "false_tracks": float(r[:, 4].mean()),
        "id_switches": identity.switches,
        "gospa_series": r[:, [0, 1]],
        "history": np.array(history).reshape(-1, 5),
    }

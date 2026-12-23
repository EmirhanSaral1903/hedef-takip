"""Ölçüm-iz eşleştirmesi: olabilirlik oranı maliyetli küresel en yakın komşu."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2

from .ekf import innovation

GATE_PROBABILITY = 0.997
_FORBIDDEN = 1e9


def associate(tracks, detections, sensor):
    """Döndürür: (eşleşmeler [(iz, tespit)], eşleşmeyen tespit indeksleri).

    Maliyet, "bu tespit bu izden geldi" ile "bu tespit yanlış alarm"
    hipotezlerinin -2 log olabilirlik oranıdır. ln|S| terimi, belirsizliği
    büyük bir izin her tespiti kapmasını önler. Her izin ayrıca "bu taramada
    görülmedi" seçeneği vardır; Macar algoritması toplamı en aza indirir.
    """
    n, m = len(tracks), len(detections)
    if n == 0 or m == 0:
        return [], list(range(m))
    gate = chi2.ppf(GATE_PROBABILITY, sensor.dim)
    density = max(sensor.clutter_density, 1e-12)
    cost = np.full((n, m + n), _FORBIDDEN)
    for i, track in enumerate(tracks):
        z_hat, _, _, S = innovation(track.x, track.P, sensor)
        Y = sensor.residual(detections, z_hat)
        d2 = np.einsum("ij,ij->i", Y, np.linalg.solve(S, Y.T).T)
        # Taban değer, kapsama sınırındaki izlerin tespit alabilmesi içindir.
        pd = max(sensor.detection_probability(track.x[:3]), 0.05)
        _, logdet = np.linalg.slogdet(2 * np.pi * S)
        score = d2 + logdet - 2 * np.log(pd / density)
        cost[i, :m] = np.where(d2 <= gate, score, _FORBIDDEN)
        cost[i, m + i] = -2 * np.log(1 - pd * GATE_PROBABILITY)
    rows, cols = linear_sum_assignment(cost)
    pairs = [(int(r), int(c)) for r, c in zip(rows, cols) if c < m]
    used = {c for _, c in pairs}
    return pairs, [j for j in range(m) if j not in used]

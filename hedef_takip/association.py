"""Ölçüm-iz eşleştirmesi: küresel en yakın komşu (GNN) ve olasılık ağırlıklı güncelleme (PDA)."""

from functools import lru_cache

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2

from .ekf import innovation

GATE_PROBABILITY = 0.997
_FORBIDDEN = 1e9
_MIN_PD = 0.05  # kapsama sınırındaki izler de tespit alabilsin
_MIN_DENSITY = 1e-12


@lru_cache
def _gate(dim):
    """Kapı eşiği; chi2.ppf yavaş olduğu için saklanır."""
    return chi2.ppf(GATE_PROBABILITY, dim)


def _assumed_pd(sensor, position, cap):
    return max(min(sensor.detection_probability(position), cap), _MIN_PD)


def _gated_distances(z_hat, S, detections, sensor):
    """Döndürür: (yenilikler, d^2, kapı içinde mi, ln|2πS|)."""
    Y = sensor.residual(detections, z_hat)
    d2 = np.einsum("ij,ij->i", Y, np.linalg.solve(S, Y.T).T)
    inside = d2 <= _gate(sensor.dim)
    return Y, d2, inside, np.linalg.slogdet(2 * np.pi * S)[1]


def _expected(track, sensor):
    z_hat, _, _, S = innovation(track.x, track.P, sensor)
    return z_hat, S


def associate(tracks, detections, sensor, pd_cap=1.0, expected=_expected):
    """Döndürür: (eşleşmeler [(iz, tespit)], eşleşmeyen tespit indeksleri).

    Maliyet, "bu tespit bu izden geldi" ile "bu tespit yanlış alarm"
    hipotezlerinin -2 log olabilirlik oranıdır. ln|S| terimi, belirsizliği
    büyük bir izin her tespiti kapmasını önler. Her izin ayrıca "bu taramada
    görülmedi" seçeneği vardır; Macar algoritması toplamı en aza indirir.
    expected(iz, sensör) -> (beklenen ölçüm, S); kamera kayması kestirilirken değişir.
    """
    n, m = len(tracks), len(detections)
    if n == 0 or m == 0:
        return [], list(range(m))
    density = max(sensor.clutter_density, _MIN_DENSITY)
    cost = np.full((n, m + n), _FORBIDDEN)
    for i, track in enumerate(tracks):
        _, d2, inside, logdet = _gated_distances(*expected(track, sensor), detections, sensor)
        pd = _assumed_pd(sensor, track.x[:3], pd_cap)
        score = d2 + logdet - 2 * np.log(pd / density)
        cost[i, :m] = np.where(inside, score, _FORBIDDEN)
        cost[i, m + i] = -2 * np.log(1 - pd * GATE_PROBABILITY)
    rows, cols = linear_sum_assignment(cost)
    pairs = [(int(r), int(c)) for r, c in zip(rows, cols) if c < m]
    used = {c for _, c in pairs}
    return pairs, [j for j in range(m) if j not in used]


def pda_weights(z_hat, S, position, detections, sensor, pd_cap=1.0):
    """Döndürür: (ağırlıklı yenilik, bir tespitin gerçek olma olasılığı, yayılım) ya da None."""
    if len(detections) == 0:
        return None
    Y, d2, inside, logdet = _gated_distances(z_hat, S, detections, sensor)
    if not inside.any():
        return None
    Y, d2 = Y[inside], d2[inside]
    pd = _assumed_pd(sensor, position, pd_cap)
    density = max(sensor.clutter_density, _MIN_DENSITY)
    likelihood = pd / density * np.exp(-0.5 * (d2 + logdet))
    beta = likelihood / (likelihood.sum() + 1 - pd * GATE_PROBABILITY)
    y = beta @ Y
    return y, float(beta.sum()), (Y.T * beta) @ Y - np.outer(y, y)


def pda_update(x, P, detections, sensor, pd_cap=1.0):
    """Kapıdaki tespitleri doğru olma olasılıklarıyla ağırlıklandıran güncelleme.

    Kesin eşleştirmede tek bir yanlış alarm, kameranın açı hassasiyeti yüzünden izi
    yanlış yere kilitleyebilir. Burada "hepsi yanlış alarm" hipotezi de hesaba
    katılır ve hipotezler arasındaki anlaşmazlık kovaryansa eklenir; şüpheli bir
    tespit izi daha az kaydırır ve belirsizliği yapay biçimde küçültmez.

    Döndürür: (x, P, en az bir tespitin gerçek olma olasılığı).
    """
    z_hat, H, R, S = innovation(x, P, sensor)
    weights = pda_weights(z_hat, S, x[:3], detections, sensor, pd_cap)
    if weights is None:
        return x, P, 0.0
    y, hit, spread = weights

    K = np.linalg.solve(S, H @ P).T
    A = np.eye(6) - K @ H
    P_updated = A @ P @ A.T + K @ R @ K.T
    P = (1 - hit) * P + hit * P_updated + K @ spread @ K.T
    return x + K @ y, (P + P.T) / 2, hit

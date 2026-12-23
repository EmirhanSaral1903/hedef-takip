"""Genişletilmiş Kalman filtresi ve tek hedefli füzyon döngüsü."""

import numpy as np

from .bias import CameraBias
from .motion import cv_noise, cv_transition


def predict(x, P, dt, q):
    F = cv_transition(dt)
    return F @ x, F @ P @ F.T + cv_noise(dt, q)


def innovation(x, P, sensor):
    """Beklenen ölçüm, Jacobian, etkin R ve yenilik kovaryansı S."""
    H = sensor.jacobian(x)
    R = sensor.R + sensor.second_order_noise(x, P)
    S = H @ P @ H.T + R
    return sensor.predict(x), H, R, (S + S.T) / 2


def update(x, P, z, sensor):
    z_hat, H, R, S = innovation(x, P, sensor)
    K = np.linalg.solve(S, H @ P).T
    x = x + K @ sensor.residual(z, z_hat)
    # Joseph biçimi: hassas kamera açılarıyla bile P simetrik ve pozitif kalır.
    A = np.eye(6) - K @ H
    P = A @ P @ A.T + K @ R @ K.T
    return x, (P + P.T) / 2


def run_single_target(sim, use, target_id=1, q=1.0, sigma_tangential=25.0, camera_bias_sigma=None):
    """Eşleştirmesi bilinen tek hedef için ölçüm seviyesinde füzyon.

    İz, `use` ne olursa olsun ilk radar tespitiyle başlatılır; çünkü kamera tek
    başına menzil veremez. Sonrasında yalnızca `use` içindeki sensörler kullanılır.
    camera_bias_sigma verilirse kameraların yön hatası da kestirilir (bkz. bias.py).
    Döndürür: (zamanlar, durumlar, kovaryanslar, gerçek durumlar), 1 Hz radar anlarında.
    """
    bias = CameraBias(camera_bias_sigma or {})
    V = np.zeros((6, bias.size))
    x = P = t = None
    out = []
    for i, scan in enumerate(sim.scans):
        sensor = scan.sensor
        own = scan.detections[scan.truth_ids == target_id]
        if x is None:
            if not (sensor.can_initiate and len(own)):
                continue
            x, P = sensor.initial_state(own[0], sigma_tangential)
            t = scan.time
        else:
            V = cv_transition(scan.time - t) @ V
            x, P = predict(x, P, scan.time - t, q)
            t = scan.time
            if sensor.name in use and len(own):
                inn = bias.innovation(x, P, V, sensor)
                x, P, V, _ = bias.correct(x, P, V, inn, sensor.residual(own[0], inn[0]))
        if sensor.name == "radar":
            out.append((t, x, bias.total_covariance(P, V), sim.truth[target_id][i]))
    return tuple(np.array(c) for c in zip(*out))

"""Sabit hız (CV) hareket modeli."""

import numpy as np


def cv_transition(dt):
    F = np.eye(6)
    F[:3, 3:] = dt * np.eye(3)
    return F


def cv_noise(dt, q):
    """Sürekli beyaz gürültü ivmesi; q spektral yoğunluk [m^2/s^3]."""
    a, b, c = q * dt**3 / 3, q * dt**2 / 2, q * dt
    Q = np.diag([a, a, a, c, c, c])
    i = np.arange(3)
    Q[i, i + 3] = Q[i + 3, i] = b
    return Q

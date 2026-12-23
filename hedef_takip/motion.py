"""Sabit hız (CV) hareket modeli."""

import numpy as np


def cv_transition(dt):
    F = np.eye(6)
    F[:3, 3:] = dt * np.eye(3)
    return F


def cv_noise(dt, q):
    """Sürekli beyaz gürültü ivmesi; q spektral yoğunluk [m^2/s^3]."""
    I = np.eye(3)
    return q * np.block([[dt**3 / 3 * I, dt**2 / 2 * I], [dt**2 / 2 * I, dt * I]])

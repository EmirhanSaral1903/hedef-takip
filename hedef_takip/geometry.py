"""Koordinat dönüşümleri.

Ortak çerçeve ENU'dur (x: doğu, y: kuzey, z: yukarı, metre).
Azimut kuzeyden doğuya doğru, elevasyon ufuktan yukarı doğru ölçülür (radyan).
"""

import numpy as np


def wrap_angle(a):
    """Açıyı [-pi, pi) aralığına indirger."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def unit_vector(az, el):
    """Azimut/elevasyon yönündeki ENU birim vektörü."""
    ce = np.cos(el)
    return np.array([np.sin(az) * ce, np.cos(az) * ce, np.sin(el)])


def enu_to_spherical(d):
    """Göreli ENU konumu -> (menzil, azimut, elevasyon)."""
    x, y, z = d
    return np.array([np.sqrt(x * x + y * y + z * z), np.arctan2(x, y), np.arctan2(z, np.hypot(x, y))])


def spherical_jacobian(d):
    """(menzil, azimut, elevasyon) için d(ENU)'ya göre 3x3 Jacobian."""
    x, y, z = d
    rho2 = x * x + y * y
    rho = np.sqrt(rho2)
    r2 = rho2 + z * z
    r = np.sqrt(r2)
    return np.array(
        [
            [x / r, y / r, z / r],
            [y / rho2, -x / rho2, 0.0],
            [-x * z / (r2 * rho), -y * z / (r2 * rho), rho / r2],
        ]
    )


def camera_rotation(az, el):
    """ENU -> kamera dönüşü (kamera: x sağ, y aşağı, z ileri; yalpa yok)."""
    forward = unit_vector(az, el)
    right = np.array([np.cos(az), -np.sin(az), 0.0])
    down = np.cross(forward, right)
    return np.vstack([right, down, forward])

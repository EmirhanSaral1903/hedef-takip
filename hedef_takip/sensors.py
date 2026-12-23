"""Sensör modelleri.

Her sensör aynı arayüzü sunar; takipçi hangi sensörle çalıştığını bilmek zorunda değildir:

    predict(x)             -> beklenen ölçüm h(x)
    jacobian(x)            -> H = dh/dx
    residual(z, z_hat)     -> açı sarmalı düzeltilmiş fark
    detection_probability  -> verilen konum için P_d
    clutter_density        -> birim ölçüm hacmine düşen yanlış alarm sayısı

Durum vektörü: [x, y, z, vx, vy, vz].
"""

from dataclasses import dataclass, field

import numpy as np

from .geometry import (
    camera_rotation,
    enu_to_spherical,
    spherical_jacobian,
    unit_vector,
    wrap_angle,
)


@dataclass
class Radar:
    """Menzil, azimut, elevasyon ve radyal hız ölçen radar."""

    name: str = "radar"
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    period: float = 1.0
    phase: float = 0.0
    sigma_r: float = 10.0
    sigma_az: float = np.deg2rad(1.0)
    sigma_el: float = np.deg2rad(1.0)
    sigma_rdot: float = 0.5
    pd: float = 0.9
    false_alarms: float = 5.0  # tarama başına ortalama
    r_limits: tuple = (100.0, 5000.0)
    az_limits: tuple = (-np.pi / 3, np.pi / 3)
    el_limits: tuple = (0.0, np.deg2rad(30.0))
    rdot_limits: tuple = (-50.0, 50.0)

    can_initiate = True
    dim = 4

    @property
    def R(self):
        return np.diag([self.sigma_r, self.sigma_az, self.sigma_el, self.sigma_rdot]) ** 2

    def predict(self, x):
        d = x[:3] - self.position
        r, az, el = enu_to_spherical(d)
        return np.array([r, az, el, d @ x[3:] / r])

    def jacobian(self, x):
        d = x[:3] - self.position
        v = x[3:]
        r = np.linalg.norm(d)
        u = d / r
        H = np.zeros((4, 6))
        H[:3, :3] = spherical_jacobian(d)
        H[3, :3] = (v - (u @ v) * u) / r
        H[3, 3:] = u
        return H

    def second_order_noise(self, x, P):
        """Radyal hızın ihmal edilen ikinci mertebe belirsizliği.

        rdot = u·v çarpımında hem yön (u) hem teğetsel hız belirsizdir. İz yeni
        açıldığında bu terim radarın kendi hız gürültüsüyle aynı mertebededir;
        yok sayılırsa filtre kendine olduğundan fazla güvenir.
        """
        d = x[:3] - self.position
        r = np.linalg.norm(d)
        u = d / r
        T = np.eye(3) - np.outer(u, u)
        Ppv = P[:3, 3:]
        A = T @ P[:3, :3] @ T @ P[3:, 3:]
        B = T @ Ppv @ T @ Ppv
        extra = np.zeros((4, 4))
        extra[3, 3] = max(np.trace(A) + np.trace(B), 0.0) / r**2
        return extra

    def residual(self, z, z_hat):
        y = z - z_hat
        y[..., 1:3] = wrap_angle(y[..., 1:3])
        return y

    def in_coverage(self, position):
        r, az, el = enu_to_spherical(position - self.position)
        return bool(
            self.r_limits[0] <= r <= self.r_limits[1]
            and self.az_limits[0] <= az <= self.az_limits[1]
            and self.el_limits[0] <= el <= self.el_limits[1]
        )

    def detection_probability(self, position):
        return self.pd if self.in_coverage(position) else 0.0

    @property
    def clutter_density(self):
        spans = [b - a for a, b in (self.r_limits, self.az_limits, self.el_limits, self.rdot_limits)]
        return self.false_alarms / np.prod(spans)

    def measure(self, state, rng):
        z = rng.multivariate_normal(self.predict(state), self.R)
        z[1] = wrap_angle(z[1])
        return z

    def sample_clutter(self, rng):
        n = rng.poisson(self.false_alarms)
        limits = np.array([self.r_limits, self.az_limits, self.el_limits, self.rdot_limits])
        return rng.uniform(limits[:, 0], limits[:, 1], size=(n, 4))

    def initial_state(self, z, sigma_tangential):
        """Tek ölçümden durum ve kovaryans.

        Radar yalnızca radyal hızı ölçer; teğetsel hız sıfır kabul edilip
        sigma_tangential kadar belirsiz bırakılır.
        """
        r, az, el, rdot = z
        u = unit_vector(az, el)
        J_inv = np.linalg.inv(spherical_jacobian(r * u))
        x = np.concatenate([self.position + r * u, rdot * u])
        P = np.zeros((6, 6))
        P[:3, :3] = J_inv @ self.R[:3, :3] @ J_inv.T
        radial = np.outer(u, u)
        # Yön hatası, bilinmeyen teğetsel hızın bir kısmını radyal eksene taşır.
        var_radial = self.sigma_rdot**2 + sigma_tangential**2 * (self.sigma_az**2 + self.sigma_el**2)
        P[3:, 3:] = var_radial * radial + sigma_tangential**2 * (np.eye(3) - radial)
        return x, P


@dataclass
class Camera:
    """İğne deliği modelli EO veya IR kamera.

    Dedektör piksel üretir; `measure` ve `sample_clutter` pikseli hemen
    azimut/elevasyona çevirir, takipçi yalnızca açı görür. Kalibrasyon
    (konum, bakış yönü, odak uzaklığı) kusursuz varsayılır.
    """

    name: str = "eo"
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    period: float = 0.1
    phase: float = 0.0
    boresight_az: float = 0.0
    boresight_el: float = np.deg2rad(8.0)
    width: int = 3840
    height: int = 2160
    hfov: float = np.deg2rad(40.0)
    sigma_px: float = 2.0
    pd_max: float = 0.9
    false_alarms: float = 2.0  # kare başına ortalama
    target_size: float = 3.0  # m, tespit olasılığı için nominal hedef boyu
    min_pixels: float = 3.0  # P_d'nin yarıya düştüğü görüntü boyu

    can_initiate = False  # tek kamera menzil ölçemez, iz başlatamaz
    dim = 2

    def __post_init__(self):
        self.focal = self.width / 2 / np.tan(self.hfov / 2)
        self.rotation = camera_rotation(self.boresight_az, self.boresight_el)

    @property
    def R(self):
        # Kenarlara doğru piksel başına açı küçülür; merkez değeri temkinli sınırdır.
        return np.eye(2) * (self.sigma_px / self.focal) ** 2

    def project(self, position):
        """ENU konumu -> piksel (u, v). Hedef kameranın arkasındaysa None."""
        c = self.rotation @ (position - self.position)
        if c[2] <= 0:
            return None
        return np.array(
            [self.focal * c[0] / c[2] + self.width / 2, self.focal * c[1] / c[2] + self.height / 2]
        )

    def pixel_to_angles(self, pixel):
        """Piksel (u, v) -> (azimut, elevasyon)."""
        ray = np.array(
            [(pixel[0] - self.width / 2) / self.focal, (pixel[1] - self.height / 2) / self.focal, 1.0]
        )
        return enu_to_spherical(self.rotation.T @ ray)[1:]

    def predict(self, x):
        return enu_to_spherical(x[:3] - self.position)[1:]

    def jacobian(self, x):
        H = np.zeros((2, 6))
        H[:, :3] = spherical_jacobian(x[:3] - self.position)[1:]
        return H

    def second_order_noise(self, x, P):
        return np.zeros((2, 2))

    def residual(self, z, z_hat):
        return wrap_angle(z - z_hat)

    def in_coverage(self, position):
        px = self.project(position)
        return px is not None and bool(0 <= px[0] < self.width and 0 <= px[1] < self.height)

    def detection_probability(self, position):
        if not self.in_coverage(position):
            return 0.0
        pixels = self.focal * self.target_size / np.linalg.norm(position - self.position)
        return self.pd_max / (1 + np.exp(-(pixels - self.min_pixels) / 0.5))

    @property
    def clutter_density(self):
        # Görüş alanının yaklaşık açısal alanı (rad^2).
        return self.false_alarms / (self.width * self.height / self.focal**2)

    def measure(self, state, rng):
        return self.pixel_to_angles(self.project(state[:3]) + rng.normal(0, self.sigma_px, 2))

    def sample_clutter(self, rng):
        n = rng.poisson(self.false_alarms)
        pixels = rng.uniform([0, 0], [self.width, self.height], size=(n, 2))
        return np.array([self.pixel_to_angles(p) for p in pixels]).reshape(n, 2)


def default_sensors(night=False):
    """Yan yana kurulu radar, EO ve IR kameradan oluşan sabit istasyon.

    Gece EO kameranın tespit olasılığı düşer, IR etkilenmez.
    """
    radar = Radar()
    eo = Camera(name="eo", position=np.array([5.0, 0.0, 3.0]), phase=0.03, pd_max=0.1 if night else 0.9)
    ir = Camera(
        name="ir",
        position=np.array([-5.0, 0.0, 3.0]),
        phase=0.07,
        width=1280,
        height=1024,
        hfov=np.deg2rad(30.0),
        sigma_px=1.5,
        pd_max=0.9,
        false_alarms=1.0,
        min_pixels=2.0,
    )
    return [radar, eo, ir]

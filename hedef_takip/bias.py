"""Kameraların sabit yön hatasının (hizalama kayması) takip sırasında kestirimi.

İki aşamalı (Friedland) filtre: kayma b bilinseydi izler birbirinden bağımsız
olurdu. Bu yüzden her iz, kayma biliniyormuş gibi koşullu bir kovaryans P ve
kaymaya duyarlılık V = dx/db taşır; kaymanın kendisi (ortalama ve kovaryans) tüm
izlerce paylaşılır. İzin toplam kovaryansı P + V B V^T'dir. Sonuç, tüm izleri ve
kaymayı tek durum vektöründe tutan birleşik filtreyle aynıdır, ama çok daha ucuzdur.

Mutlak yönü yalnızca radarın kaba açıları verir: N radar tespitinden sonra
kaymanın belirsizliği kabaca sigma_radar / sqrt(N) altına inemez.
"""

import numpy as np


class CameraBias:
    """sigmas: {kamera adı: kaymanın önsel standart sapması [rad, eksen başına]}."""

    def __init__(self, sigmas):
        self.slot = {name: 2 * i for i, name in enumerate(sigmas)}
        self.mean = np.zeros(2 * len(sigmas))
        self.cov = np.diag(np.repeat([s**2 for s in sigmas.values()], 2)).reshape(self.size, self.size)

    @property
    def size(self):
        return len(self.mean)

    def of(self, name):
        """Kameranın kestirilen (azimut, elevasyon) kayması."""
        i = self.slot[name]
        return self.mean[i : i + 2]

    def design(self, sensor):
        """dz/db: ölçümün kaymaya doğrudan bağımlılığı."""
        G = np.zeros((sensor.dim, self.size))
        if sensor.name in self.slot:
            i = self.slot[sensor.name]
            G[:, i : i + 2] = np.eye(2)
        return G

    def total_covariance(self, P, V):
        return P + V @ self.cov @ V.T

    def innovation(self, x, P, V, sensor):
        """Döndürür: (beklenen ölçüm, H, R, koşullu S, T = HV + G, toplam S)."""
        H = sensor.jacobian(x)
        R = sensor.R + sensor.second_order_noise(x, self.total_covariance(P, V))
        G = self.design(sensor)
        T = H @ V + G
        S_cond = H @ P @ H.T + R
        S = S_cond + T @ self.cov @ T.T
        return sensor.predict(x) + G @ self.mean, H, R, (S_cond + S_cond.T) / 2, T, (S + S.T) / 2

    def correct(self, x, P, V, innovation, y, hit=1.0, spread=0.0, learn=True):
        """İzi ve (learn ise) ortak kaymayı günceller.

        y: ağırlıklı yenilik, hit: tespitin gerçek olma olasılığı, spread: PDA
        yayılım matrisi. Döndürür: (x, P, V, db); çağıran, db'yi diğer izlere
        x += V @ db ile yansıtmalıdır (bu ize yansıtılmıştır).
        """
        _, H, R, S_cond, T, S = innovation
        K = np.linalg.solve(S_cond, H @ P).T
        A = np.eye(6) - K @ H
        P_updated = A @ P @ A.T + K @ R @ K.T
        P = (1 - hit) * P + hit * P_updated
        if np.ndim(spread):
            P = P + K @ spread @ K.T
        V = V - hit * K @ T
        x = x + K @ y

        db = np.zeros(self.size)
        if learn and self.size:
            Kb = np.linalg.solve(S, T @ self.cov).T
            db = Kb @ y
            self.mean = self.mean + db
            Ab = np.eye(self.size) - Kb @ T
            cov = Ab @ self.cov @ Ab.T + Kb @ S_cond @ Kb.T
            self.cov = (cov + cov.T) / 2
            x = x + V @ db
        return x, (P + P.T) / 2, V, db

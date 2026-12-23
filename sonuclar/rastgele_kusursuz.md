Komut: `python scripts/rastgele_senaryolar.py --runs 40`

40 rastgele senaryo, 3-10 hedef, 0° kamera kayması, ortalama ± %95 güven aralığı.

| Koşul | Sensörler | Yöntem | RMSE (m) | GOSPA (m) | Kaçan (%) | Yanlış iz | Kimlik değişimi |
|---|---|---|---|---|---|---|---|
| gündüz | radar | yeni | 34.1 ± 1.4 | 87.9 ± 5.2 | 4.8 ± 0.5 | 0.16 ± 0.04 | 0.15 ± 0.12 |
| gündüz | radar + eo | kesin | 15.9 ± 1.6 | 48.9 ± 7.0 | 4.4 ± 0.6 | 0.24 ± 0.15 | 0.50 ± 0.49 |
| gündüz | radar + eo | PDA, sınırsız | 15.9 ± 1.6 | 47.2 ± 6.4 | 4.2 ± 0.4 | 0.21 ± 0.13 | 0.40 ± 0.52 |
| gündüz | radar + eo | yeni | 15.9 ± 1.5 | 46.9 ± 5.6 | 4.1 ± 0.3 | 0.18 ± 0.10 | 0.17 ± 0.18 |
| gündüz | radar + eo + ir | kesin | 15.8 ± 1.6 | 46.4 ± 4.6 | 4.2 ± 0.3 | 0.18 ± 0.05 | 0.35 ± 0.27 |
| gündüz | radar + eo + ir | PDA, sınırsız | 15.4 ± 1.5 | 45.3 ± 4.2 | 4.1 ± 0.3 | 0.17 ± 0.04 | 0.25 ± 0.19 |
| gündüz | radar + eo + ir | yeni | 15.5 ± 1.5 | 46.1 ± 4.6 | 4.1 ± 0.2 | 0.17 ± 0.06 | 0.20 ± 0.17 |
| gece | radar + eo | kesin | 21.7 ± 1.5 | 64.1 ± 6.6 | 5.4 ± 0.6 | 0.30 ± 0.12 | 1.00 ± 0.52 |
| gece | radar + eo | yeni | 18.8 ± 1.3 | 53.9 ± 4.7 | 4.2 ± 0.3 | 0.20 ± 0.07 | 0.33 ± 0.20 |
| gece | radar + eo + ir | kesin | 17.7 ± 1.7 | 53.5 ± 6.3 | 4.7 ± 0.6 | 0.25 ± 0.09 | 0.55 ± 0.30 |
| gece | radar + eo + ir | yeni | 17.0 ± 1.5 | 50.9 ± 5.7 | 4.1 ± 0.3 | 0.23 ± 0.08 | 0.35 ± 0.19 |

Yeni varsayılanın eşli farkı (eksi: yeni daha iyi):
  gündüz, radar + eo, kesin yerine: RMSE +0.03 ± 0.92; kimlik -0.33 ± 0.35; RMSE az/çok hedefli yarı -0.52/+1.30
  gündüz, radar + eo, PDA, sınırsız yerine: RMSE +0.03 ± 0.22; kimlik -0.23 ± 0.36; RMSE az/çok hedefli yarı -0.01/+0.12
  gündüz, radar + eo + ir, kesin yerine: RMSE -0.27 ± 0.38; kimlik -0.15 ± 0.21; RMSE az/çok hedefli yarı -0.44/+0.13
  gündüz, radar + eo + ir, PDA, sınırsız yerine: RMSE +0.13 ± 0.05; kimlik -0.05 ± 0.07; RMSE az/çok hedefli yarı +0.14/+0.11
  gece, radar + eo, kesin yerine: RMSE -2.83 ± 1.10; kimlik -0.68 ± 0.45; RMSE az/çok hedefli yarı -2.85/-2.77
  gece, radar + eo + ir, kesin yerine: RMSE -0.70 ± 0.59; kimlik -0.20 ± 0.19; RMSE az/çok hedefli yarı -0.98/-0.03

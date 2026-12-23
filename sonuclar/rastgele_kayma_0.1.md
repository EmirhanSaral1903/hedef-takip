Komut: `python scripts/rastgele_senaryolar.py --runs 40 --kayma 0.1`

40 rastgele senaryo, 3-10 hedef, 0.1° kamera kayması, ortalama ± %95 güven aralığı.

| Koşul | Sensörler | Yöntem | RMSE (m) | GOSPA (m) | Kaçan (%) | Yanlış iz | Kimlik değişimi |
|---|---|---|---|---|---|---|---|
| gündüz | radar | yeni | 34.1 ± 1.4 | 87.9 ± 5.2 | 4.8 ± 0.5 | 0.16 ± 0.04 | 0.15 ± 0.12 |
| gündüz | radar + eo | kesin | 16.5 ± 1.5 | 50.9 ± 6.8 | 4.5 ± 0.6 | 0.24 ± 0.15 | 0.47 ± 0.49 |
| gündüz | radar + eo | PDA, sınırsız | 16.4 ± 1.6 | 49.2 ± 6.2 | 4.2 ± 0.4 | 0.21 ± 0.13 | 0.40 ± 0.52 |
| gündüz | radar + eo | yeni | 16.0 ± 1.5 | 47.4 ± 5.6 | 4.1 ± 0.3 | 0.18 ± 0.10 | 0.17 ± 0.18 |
| gündüz | radar + eo + ir | kesin | 16.4 ± 1.5 | 49.9 ± 5.0 | 4.3 ± 0.3 | 0.19 ± 0.07 | 0.33 ± 0.23 |
| gündüz | radar + eo + ir | PDA, sınırsız | 16.0 ± 1.4 | 48.6 ± 4.6 | 4.2 ± 0.3 | 0.18 ± 0.06 | 0.25 ± 0.19 |
| gündüz | radar + eo + ir | yeni | 15.6 ± 1.5 | 46.4 ± 4.5 | 4.1 ± 0.2 | 0.17 ± 0.06 | 0.17 ± 0.14 |
| gece | radar + eo | kesin | 22.4 ± 1.3 | 66.2 ± 5.8 | 5.6 ± 0.7 | 0.29 ± 0.08 | 1.15 ± 0.57 |
| gece | radar + eo | yeni | 19.1 ± 1.4 | 54.3 ± 4.7 | 4.2 ± 0.3 | 0.20 ± 0.07 | 0.33 ± 0.20 |
| gece | radar + eo + ir | kesin | 18.8 ± 1.7 | 58.1 ± 6.7 | 5.1 ± 0.7 | 0.30 ± 0.12 | 0.78 ± 0.40 |
| gece | radar + eo + ir | yeni | 17.1 ± 1.5 | 50.9 ± 5.7 | 4.1 ± 0.3 | 0.22 ± 0.08 | 0.30 ± 0.18 |

Yeni varsayılanın eşli farkı (eksi: yeni daha iyi):
  gündüz, radar + eo, kesin yerine: RMSE -0.41 ± 0.91; kimlik -0.30 ± 0.35; RMSE az/çok hedefli yarı -0.93/+0.82
  gündüz, radar + eo, PDA, sınırsız yerine: RMSE -0.40 ± 0.26; kimlik -0.23 ± 0.36; RMSE az/çok hedefli yarı -0.41/-0.37
  gündüz, radar + eo + ir, kesin yerine: RMSE -0.78 ± 0.41; kimlik -0.15 ± 0.14; RMSE az/çok hedefli yarı -1.06/-0.11
  gündüz, radar + eo + ir, PDA, sınırsız yerine: RMSE -0.38 ± 0.25; kimlik -0.07 ± 0.09; RMSE az/çok hedefli yarı -0.51/-0.10
  gece, radar + eo, kesin yerine: RMSE -3.24 ± 0.96; kimlik -0.82 ± 0.48; RMSE az/çok hedefli yarı -2.94/-3.94
  gece, radar + eo + ir, kesin yerine: RMSE -1.70 ± 0.80; kimlik -0.47 ± 0.28; RMSE az/çok hedefli yarı -1.93/-1.19

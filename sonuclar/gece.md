Komut: `python scripts/gece_basarimi.py --runs 30`

Gece, 30 koşu, ortalama ± %95 güven aralığı.

| Sensörler | Tek hedef RMSE (m) | NEES | Çoklu RMSE (m) | Kaçan (%) | Yanlış iz | Kimlik değişimi |
|---|---|---|---|---|---|---|
| yalnız radar | 28.8 ± 2.2 | 6.0 ± 0.6 | 30.8 ± 0.8 | 3.8 ± 0.2 | 0.06 ± 0.00 | 0.03 ± 0.07 |
| radar + EO | 5.4 ± 1.4 | 5.8 ± 0.3 | 9.8 ± 1.3 | 3.8 ± 0.2 | 0.07 ± 0.01 | 0.00 ± 0.00 |
| radar + IR | 4.5 ± 1.5 | 5.9 ± 0.3 | 7.0 ± 0.4 | 3.7 ± 0.2 | 0.06 ± 0.01 | 0.00 ± 0.00 |
| üç sensör | 4.4 ± 1.4 | 5.9 ± 0.3 | 5.8 ± 0.5 | 3.7 ± 0.2 | 0.07 ± 0.01 | 0.00 ± 0.00 |

Eşli RMSE farkı (artı: eklenen sensör iyileştiriyor):
  IR eklemek (radar + EO eksi üç sensör), tek hedef: +1.06 ± 0.46 m
  IR eklemek (radar + EO eksi üç sensör), çoklu: +3.97 ± 1.32 m
  EO eklemek (radar + IR eksi üç sensör), tek hedef: +0.14 ± 0.20 m
  EO eklemek (radar + IR eksi üç sensör), çoklu: +1.20 ± 0.39 m

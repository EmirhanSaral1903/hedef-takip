Komut: `python scripts/kalibrasyon_duyarliligi.py --runs 30`

30 koşu, ortalama ± %95 güven aralığı. Tutarlı filtrede NEES yaklaşık 6 olur.

| Durum | Tek hedef RMSE (m) | NEES | Çoklu RMSE (m) | Kaçan (%) | Yanlış iz | Kimlik değişimi |
|---|---|---|---|---|---|---|
| yalnız radar | 28.8 ± 2.0 | 6.0 ± 0.6 | 30.3 ± 0.8 | 3.8 ± 0.2 | 0.06 ± 0.00 | 0.00 ± 0.00 |
| radar + EO, 0° hata | 4.6 ± 1.6 | 6.0 ± 0.3 | 5.8 ± 0.4 | 3.7 ± 0.2 | 0.06 ± 0.01 | 0.00 ± 0.00 |
| üç sensör, 0° hata | 4.6 ± 1.6 | 6.0 ± 0.3 | 5.8 ± 0.5 | 3.7 ± 0.1 | 0.08 ± 0.02 | 0.03 ± 0.07 |
| üç sensör, 0.05° hata | 7.8 ± 3.1 | 32.3 ± 4.1 | 6.7 ± 0.6 | 3.7 ± 0.1 | 0.08 ± 0.02 | 0.03 ± 0.07 |
| üç sensör, 0.1° hata | 12.2 ± 5.1 | 110.0 ± 16.2 | 7.4 ± 0.5 | 3.7 ± 0.2 | 0.08 ± 0.02 | 0.00 ± 0.00 |
| üç sensör, 0.2° hata | 21.6 ± 9.6 | 420.1 ± 65.2 | 10.0 ± 0.3 | 3.8 ± 0.3 | 0.09 ± 0.03 | 0.03 ± 0.07 |
| üç sensör, 0.5° hata | 52.1 ± 24.1 | 2590.4 ± 407.8 | 20.5 ± 0.1 | 3.7 ± 0.2 | 0.09 ± 0.02 | 0.03 ± 0.07 |

IR'ın katkısı, hatasız durumda eşli RMSE farkı (radar + EO eksi üç sensör, artı: IR iyileştiriyor):
  tek hedef: -0.03 ± 0.16 m
  çoklu: -0.08 ± 0.19 m

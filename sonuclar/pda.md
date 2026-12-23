Komut: `python scripts/pda_karsilastirma.py --runs 30`

30 koşu, ortalama ± %95 güven aralığı. RMSE farkı eşlidir, eksi: PDA iyileştiriyor.

| Koşul | Sensörler | Yöntem | RMSE (m) | Kaçan (%) | Yanlış iz | Kimlik değişimi | RMSE farkı (m) |
|---|---|---|---|---|---|---|---|
| gündüz | radar + EO | kesin | 6.1 ± 0.6 | 3.7 ± 0.2 | 0.06 ± 0.01 | 0.03 ± 0.07 |  |
| gündüz | radar + EO | PDA | 6.1 ± 0.6 | 3.9 ± 0.5 | 0.07 ± 0.02 | 0.00 ± 0.00 | -0.03 ± 0.24 |
| gündüz | radar + IR | kesin | 7.1 ± 0.4 | 3.7 ± 0.2 | 0.07 ± 0.01 | 0.00 ± 0.00 |  |
| gündüz | radar + IR | PDA | 6.9 ± 0.4 | 3.7 ± 0.2 | 0.06 ± 0.01 | 0.00 ± 0.00 | -0.11 ± 0.23 |
| gündüz | üç sensör | kesin | 6.2 ± 0.7 | 3.7 ± 0.2 | 0.07 ± 0.01 | 0.03 ± 0.07 |  |
| gündüz | üç sensör | PDA | 6.0 ± 0.5 | 3.7 ± 0.2 | 0.07 ± 0.01 | 0.03 ± 0.07 | -0.19 ± 0.28 |
| gece | radar + EO | kesin | 15.0 ± 2.1 | 5.1 ± 0.8 | 0.16 ± 0.05 | 0.63 ± 0.39 |  |
| gece | radar + EO | PDA | 9.8 ± 1.3 | 3.8 ± 0.2 | 0.07 ± 0.01 | 0.00 ± 0.00 | -5.25 ± 1.67 |
| gece | radar + IR | kesin | 7.5 ± 0.7 | 3.8 ± 0.3 | 0.07 ± 0.01 | 0.07 ± 0.09 |  |
| gece | radar + IR | PDA | 7.0 ± 0.4 | 3.7 ± 0.2 | 0.06 ± 0.01 | 0.00 ± 0.00 | -0.45 ± 0.47 |
| gece | üç sensör | kesin | 6.6 ± 0.8 | 4.0 ± 0.5 | 0.09 ± 0.03 | 0.17 ± 0.20 |  |
| gece | üç sensör | PDA | 5.8 ± 0.5 | 3.7 ± 0.2 | 0.07 ± 0.01 | 0.00 ± 0.00 | -0.78 ± 0.56 |

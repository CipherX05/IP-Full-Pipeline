# V1 VAE: 1000 samples compared with the 1580 TRAIN peptides (computational candidates)

## 15 random samples (of 1000; length, net charge)

| sequence | length | net_charge |
|---|---|---|
| KWLFKKAKQKVKNFL | 15 | 6 |
| RFRRPIRRPPIRPPWYPP | 18 | 6 |
| FLPAVISFFPKIGQPGEEAISQL | 23 | -1 |
| LGKLGKLAKKIIPA | 14 | 4 |
| GFGCNGPWNEDDLRCHCRSIKRYRGGYCKKGGFACKET | 38 | 4 |
| FLPILAGLAAKFLPKIFCAIAKKC | 24 | 4 |
| GIWQGRRRMRIHGLDKLMIQLCKKLFFP | 28 | 6 |
| KRILKLLLKLG | 11 | 4 |
| PFPNPRPQGRPNH | 13 | 2 |
| GRALRCYCCGWQGRM | 15 | 3 |
| MLLLRRLVLRIKRLLR | 16 | 6 |
| RFQRKIRRKIIRNRK | 15 | 9 |
| LNVPFPYAKVTFLGVYVYK | 19 | 2 |
| TASRPIASQPFSLLPGQSRKPCPKRGRVNKVK | 32 | 8 |
| GLLGSLKNLGKAAGNVVAKL | 20 | 3 |

## Memorisation, uniqueness, validity (A: raw prior draws)

| drawn | valid (len, canonical) | valid fraction | too short | too long | exact TRAIN copies | copy fraction of valid | unique valid | unique fraction of valid | unique valid not in TRAIN |
|---|---|---|---|---|---|---|---|---|---|
| 1000 | 987 | 0.9870 | 4 | 9 | 0 | 0.0000 | 987 | 1.0000 | 987 |

Generator output (B): 1000 of 1000 sequences in 1 round(s) (0.2 s); drawn 2008, invalid length 26, exact copies of TRAIN 2, duplicates 0. Rules check: {'n': 1000, 'unique': True, 'none_in_train': True, 'canonical': True, 'length_ok': True}

## Nearest-TRAIN identity (our identity; 1.0 = identical)

| set | n | min | q25 | median | mean | q75 | max | fraction_ge_0.8 | fraction_ge_0.9 |
|---|---|---|---|---|---|---|---|---|---|
| VAE samples | 1000 | 0.133 | 0.250 | 0.333 | 0.367 | 0.440 | 0.958 | 0.021 | 0.005 |
| context: held-out 10% of TRAIN vs the other 90% | 158 | 0.125 | 0.322 | 0.667 | 0.629 | 0.908 | 0.973 | 0.430 | 0.285 |

Reference points for the identity numbers (not VAE output): random peptides with TRAIN's lengths and pooled composition, and the VAE samples with their residues shuffled:

| set | n | min | q25 | median | mean | q75 | max | fraction_ge_0.8 |
|---|---|---|---|---|---|---|---|---|
| iid residues, TRAIN lengths and composition | 1000 | 0.121 | 0.200 | 0.250 | 0.249 | 0.286 | 0.600 | 0.000 |
| VAE samples, residues shuffled within each sequence | 1000 | 0.111 | 0.227 | 0.273 | 0.291 | 0.333 | 0.714 | 0.000 |

Perturbed-decode mode (loop 2+), 100 random TRAIN peptides as stand-in winners: identity of the decoded sequence to its own source vs to another source:

| z | own source, median | own source, mean | other source, mean | own >= 0.5 | identical to source | own higher than other | composition cosine, own | composition cosine, other |
|---|---|---|---|---|---|---|---|---|
| mu + sigma 0 | 0.035 | 0.130 | 0.027 | 0.060 | 0.000 | 0.450 | 0.725 | 0.502 |
| mu + sigma 0.5 | 0.000 | 0.095 | 0.022 | 0.060 | 0.000 | 0.350 | 0.682 | 0.485 |
| mu + sigma 1 | 0.000 | 0.067 | 0.023 | 0.040 | 0.000 | 0.320 | 0.616 | 0.466 |
| prior (no source) | 0.000 | 0.017 | 0.021 | 0.000 | 0.000 | 0.140 | 0.474 | 0.460 |

## Length

| set | n | min | q25 | median | mean | sd | q75 | max |
|---|---|---|---|---|---|---|---|---|
| VAE samples | 1000 | 5.000 | 14.000 | 18.000 | 20.315 | 8.731 | 25.000 | 50.000 |
| TRAIN | 1580 | 5.000 | 15.000 | 20.000 | 21.394 | 9.474 | 26.000 | 50.000 |
KS statistic (samples vs TRAIN): 0.076

## Amino-acid composition (pooled frequencies)

Total variation distance 0.0360; largest differences (samples - TRAIN): L +0.0173, K -0.0106, C -0.0096, A -0.0049, P +0.0047

| aa | samples | TRAIN | difference |
|---|---|---|---|
| A | 0.0667 | 0.0717 | -0.0049 |
| C | 0.0393 | 0.0489 | -0.0096 |
| D | 0.0168 | 0.0186 | -0.0018 |
| E | 0.0165 | 0.0160 | 0.0005 |
| F | 0.0506 | 0.0509 | -0.0003 |
| G | 0.0874 | 0.0869 | 0.0005 |
| H | 0.0175 | 0.0198 | -0.0023 |
| I | 0.0646 | 0.0603 | 0.0043 |
| K | 0.1179 | 0.1285 | -0.0106 |
| L | 0.1150 | 0.0977 | 0.0173 |
| M | 0.0094 | 0.0102 | -0.0009 |
| N | 0.0291 | 0.0307 | -0.0016 |
| P | 0.0614 | 0.0567 | 0.0047 |
| Q | 0.0249 | 0.0237 | 0.0011 |
| R | 0.0996 | 0.0954 | 0.0042 |
| S | 0.0465 | 0.0444 | 0.0021 |
| T | 0.0314 | 0.0311 | 0.0003 |
| V | 0.0644 | 0.0636 | 0.0008 |
| W | 0.0238 | 0.0254 | -0.0016 |
| Y | 0.0172 | 0.0195 | -0.0023 |

## Net charge (K + R - D - E)

| set | n | min | q25 | median | mean | sd | q75 | max | fraction >= 1 |
|---|---|---|---|---|---|---|---|---|---|
| VAE samples | 1000 | -7.000 | 2.000 | 3.000 | 3.743 | 2.674 | 5.000 | 14.000 | 0.911 |
| TRAIN | 1580 | -5.000 | 2.000 | 4.000 | 4.049 | 2.734 | 6.000 | 15.000 | 0.918 |
KS statistic: 0.069

## Posterior collapse check (final model)

| KL per sequence (nats) | active units | token acc, posterior mean | token acc, random prior z | gap | indicators triggered |
|---|---|---|---|---|---|
| 3.685 | 30/32 | 0.555 | 0.321 | 0.234 | none |

Final-model training history (one row per listed epoch; rec/KL in nats per sequence, token accuracy with z = posterior mean):

| epoch | beta | train_rec | train_kl | train_token_acc | train_active_units |
|---|---|---|---|---|---|
| 1 | 0.050 | 62.117 | 6.345 | 0.169 | 32 |
| 2 | 0.100 | 58.583 | 8.121 | 0.210 | 32 |
| 5 | 0.250 | 55.050 | 5.671 | 0.253 | 32 |
| 10 | 0.500 | 51.989 | 4.798 | 0.291 | 32 |
| 15 | 0.750 | 49.917 | 3.500 | 0.322 | 32 |
| 20 | 1.000 | 48.882 | 2.682 | 0.336 | 32 |
| 25 | 1.000 | 47.540 | 2.731 | 0.358 | 32 |
| 30 | 1.000 | 46.057 | 2.762 | 0.387 | 32 |
| 40 | 1.000 | 43.245 | 3.090 | 0.425 | 31 |
| 50 | 1.000 | 41.037 | 3.242 | 0.459 | 32 |
| 60 | 1.000 | 39.145 | 3.385 | 0.485 | 29 |
| 70 | 1.000 | 37.542 | 3.632 | 0.508 | 31 |
| 80 | 1.000 | 36.286 | 3.483 | 0.523 | 29 |
| 90 | 1.000 | 34.972 | 3.778 | 0.539 | 29 |
| 98 | 1.000 | 34.175 | 3.685 | 0.555 | 30 |

Epoch-search history (training on 90%, held-out 10%):

| epoch | beta | train_rec | train_kl | train_token_acc | val_rec | val_kl | val_loss | val_token_acc | val_active_units |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.050 | 62.728 | 6.205 | 0.159 | 62.773 | 6.241 | 69.014 | 0.162 | 32 |
| 5 | 0.250 | 55.307 | 5.693 | 0.248 | 56.310 | 5.253 | 61.563 | 0.230 | 32 |
| 10 | 0.500 | 52.564 | 4.481 | 0.284 | 53.897 | 4.234 | 58.131 | 0.264 | 32 |
| 20 | 1.000 | 49.900 | 2.265 | 0.324 | 51.688 | 2.143 | 53.831 | 0.296 | 32 |
| 30 | 1.000 | 47.038 | 2.519 | 0.371 | 49.814 | 2.418 | 52.232 | 0.331 | 32 |
| 40 | 1.000 | 44.184 | 2.492 | 0.415 | 47.969 | 2.374 | 50.343 | 0.361 | 31 |
| 50 | 1.000 | 41.877 | 2.845 | 0.444 | 46.716 | 2.709 | 49.425 | 0.390 | 31 |
| 60 | 1.000 | 39.933 | 2.912 | 0.476 | 45.728 | 2.767 | 48.495 | 0.396 | 30 |
| 70 | 1.000 | 38.357 | 3.057 | 0.493 | 45.212 | 2.897 | 48.109 | 0.407 | 29 |
| 80 | 1.000 | 36.888 | 3.246 | 0.513 | 44.641 | 3.068 | 47.708 | 0.413 | 28 |
| 90 | 1.000 | 35.629 | 3.378 | 0.530 | 44.294 | 3.186 | 47.480 | 0.417 | 28 |
| 100 | 1.000 | 34.498 | 3.524 | 0.545 | 43.970 | 3.306 | 47.275 | 0.426 | 28 |

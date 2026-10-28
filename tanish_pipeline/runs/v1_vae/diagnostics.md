# V1 VAE: 1000 samples compared with the 1580 TRAIN peptides (computational candidates)

## 15 random samples (of 1000; length, net charge)

| sequence | length | net_charge |
|---|---|---|
| GLLDTIKKAGNAAANVLNGILDKLKC | 26 | 2 |
| RSRPIYRRPPIRPPQPRPRP | 20 | 7 |
| KWIGTTAILAQRKAAVWFW | 19 | 3 |
| FWPVVIKAVKVLTG | 14 | 2 |
| SSWISILNLNNKLVCLITRGRCTSKM | 26 | 4 |
| RVKCLPYRRKRKFK | 14 | 8 |
| LKDWLKKLLGALNFLLKKIATKK | 23 | 6 |
| LKDLLSSLSGALKGLALAGLDLSSKHVC | 28 | 1 |
| RTRPRPRPRPWPRWPPRF | 18 | 7 |
| RIKRIIPQRRPRPFYR | 16 | 7 |
| GESKIYNPITKQEKDVLDDTILNTLNCKNK | 30 | 0 |
| GFGCNGPWCNATTCNEYCTSYKESK | 25 | 0 |
| LARKLLLLLSAWK | 13 | 3 |
| KKWSLVKWIGAWLCKINRC | 19 | 5 |
| RWWPIYRRRKRKFFV | 15 | 7 |

## Memorisation, uniqueness, validity (A: raw prior draws)

| drawn | valid (len, canonical) | valid fraction | too short | too long | exact TRAIN copies | copy fraction of valid | unique valid | unique fraction of valid | unique valid not in TRAIN |
|---|---|---|---|---|---|---|---|---|---|
| 1000 | 980 | 0.9800 | 3 | 17 | 0 | 0.0000 | 980 | 1.0000 | 980 |

Generator output (B): 1000 of 1000 sequences in 1 round(s) (0.2 s); drawn 2008, invalid length 50, exact copies of TRAIN 1, duplicates 1. Rules check: {'n': 1000, 'unique': True, 'none_in_train': True, 'canonical': True, 'length_ok': True}

## Nearest-TRAIN identity (our identity; 1.0 = identical)

| set | n | min | q25 | median | mean | q75 | max | fraction_ge_0.8 | fraction_ge_0.9 |
|---|---|---|---|---|---|---|---|---|---|
| VAE samples | 1000 | 0.120 | 0.258 | 0.333 | 0.350 | 0.417 | 0.950 | 0.002 | 0.002 |
| context: held-out 10% of TRAIN vs the other 90% | 158 | 0.125 | 0.322 | 0.667 | 0.629 | 0.908 | 0.973 | 0.430 | 0.285 |

Reference points for the identity numbers (not VAE output): random peptides with TRAIN's lengths and pooled composition, and the VAE samples with their residues shuffled:

| set | n | min | q25 | median | mean | q75 | max | fraction_ge_0.8 |
|---|---|---|---|---|---|---|---|---|
| iid residues, TRAIN lengths and composition | 1000 | 0.121 | 0.200 | 0.250 | 0.249 | 0.286 | 0.600 | 0.000 |
| VAE samples, residues shuffled within each sequence | 1000 | 0.119 | 0.222 | 0.280 | 0.294 | 0.350 | 0.700 | 0.000 |

Perturbed-decode mode (loop 2+), 100 random TRAIN peptides as stand-in winners: identity of the decoded sequence to its own source vs to another source:

| z | own source, median | own source, mean | other source, mean | own >= 0.5 | identical to source | own higher than other | composition cosine, own | composition cosine, other |
|---|---|---|---|---|---|---|---|---|
| mu + sigma 0 | 0.000 | 0.039 | 0.022 | 0.000 | 0.000 | 0.240 | 0.600 | 0.481 |
| mu + sigma 0.5 | 0.000 | 0.054 | 0.017 | 0.000 | 0.000 | 0.340 | 0.588 | 0.456 |
| mu + sigma 1 | 0.000 | 0.040 | 0.025 | 0.010 | 0.000 | 0.260 | 0.545 | 0.449 |
| prior (no source) | 0.000 | 0.019 | 0.027 | 0.000 | 0.000 | 0.180 | 0.444 | 0.478 |

## Length

| set | n | min | q25 | median | mean | sd | q75 | max |
|---|---|---|---|---|---|---|---|---|
| VAE samples | 1000 | 5.000 | 15.000 | 19.000 | 20.796 | 8.543 | 25.000 | 50.000 |
| TRAIN | 1580 | 5.000 | 15.000 | 20.000 | 21.394 | 9.474 | 26.000 | 50.000 |
KS statistic (samples vs TRAIN): 0.060

## Amino-acid composition (pooled frequencies)

Total variation distance 0.0343; largest differences (samples - TRAIN): R +0.0170, C -0.0097, A -0.0069, P +0.0046, G -0.0043

| aa | samples | TRAIN | difference |
|---|---|---|---|
| A | 0.0648 | 0.0717 | -0.0069 |
| C | 0.0391 | 0.0489 | -0.0097 |
| D | 0.0168 | 0.0186 | -0.0018 |
| E | 0.0172 | 0.0160 | 0.0012 |
| F | 0.0510 | 0.0509 | 0.0001 |
| G | 0.0826 | 0.0869 | -0.0043 |
| H | 0.0169 | 0.0198 | -0.0029 |
| I | 0.0614 | 0.0603 | 0.0011 |
| K | 0.1258 | 0.1285 | -0.0027 |
| L | 0.0990 | 0.0977 | 0.0013 |
| M | 0.0121 | 0.0102 | 0.0019 |
| N | 0.0286 | 0.0307 | -0.0022 |
| P | 0.0614 | 0.0567 | 0.0046 |
| Q | 0.0264 | 0.0237 | 0.0027 |
| R | 0.1124 | 0.0954 | 0.0170 |
| S | 0.0444 | 0.0444 | 0.0001 |
| T | 0.0300 | 0.0311 | -0.0011 |
| V | 0.0608 | 0.0636 | -0.0027 |
| W | 0.0290 | 0.0254 | 0.0036 |
| Y | 0.0202 | 0.0195 | 0.0007 |

## Net charge (K + R - D - E)

| set | n | min | q25 | median | mean | sd | q75 | max | fraction >= 1 |
|---|---|---|---|---|---|---|---|---|---|
| VAE samples | 1000 | -4.000 | 2.000 | 4.000 | 4.245 | 2.730 | 6.000 | 15.000 | 0.933 |
| TRAIN | 1580 | -5.000 | 2.000 | 4.000 | 4.049 | 2.734 | 6.000 | 15.000 | 0.918 |
KS statistic: 0.049

## Posterior collapse check (final model)

| KL per sequence (nats) | active units | token acc, posterior mean | token acc, random prior z | gap | indicators triggered |
|---|---|---|---|---|---|
| 1.827 | 32/32 | 0.553 | 0.457 | 0.096 | none |

Final-model training history (one row per listed epoch; rec/KL in nats per sequence, token accuracy with z = posterior mean):

| epoch | beta | train_rec | train_kl | train_token_acc | train_active_units |
|---|---|---|---|---|---|
| 1 | 0.050 | 61.819 | 5.199 | 0.183 | 32 |
| 2 | 0.100 | 58.326 | 7.078 | 0.215 | 32 |
| 5 | 0.250 | 53.642 | 6.402 | 0.272 | 32 |
| 10 | 0.500 | 49.449 | 4.988 | 0.331 | 32 |
| 15 | 0.750 | 46.890 | 3.731 | 0.371 | 32 |
| 20 | 1.000 | 45.094 | 2.592 | 0.405 | 32 |
| 25 | 1.000 | 42.872 | 2.349 | 0.441 | 32 |
| 30 | 1.000 | 40.782 | 2.209 | 0.470 | 32 |
| 40 | 1.000 | 36.673 | 1.983 | 0.527 | 32 |
| 46 | 1.000 | 34.643 | 1.827 | 0.553 | 32 |

Epoch-search history (training on 90%, held-out 10%):

| epoch | beta | train_rec | train_kl | train_token_acc | val_rec | val_kl | val_loss | val_token_acc | val_active_units |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.050 | 62.166 | 6.040 | 0.179 | 62.478 | 5.917 | 68.395 | 0.175 | 32 |
| 5 | 0.250 | 54.253 | 5.937 | 0.263 | 55.358 | 5.507 | 60.865 | 0.249 | 32 |
| 10 | 0.500 | 50.253 | 4.738 | 0.321 | 51.880 | 4.554 | 56.435 | 0.298 | 32 |
| 20 | 1.000 | 46.066 | 2.366 | 0.388 | 49.477 | 2.224 | 51.701 | 0.338 | 32 |
| 30 | 1.000 | 41.501 | 1.946 | 0.462 | 47.562 | 1.828 | 49.390 | 0.385 | 32 |
| 40 | 1.000 | 37.519 | 1.727 | 0.519 | 46.842 | 1.627 | 48.470 | 0.405 | 30 |
| 50 | 1.000 | 33.932 | 1.608 | 0.566 | 46.822 | 1.488 | 48.310 | 0.416 | 28 |
| 60 | 1.000 | 31.081 | 1.473 | 0.601 | 47.504 | 1.345 | 48.849 | 0.415 | 24 |
| 70 | 1.000 | 28.573 | 1.425 | 0.638 | 48.371 | 1.321 | 49.691 | 0.426 | 22 |
| 80 | 1.000 | 26.548 | 1.298 | 0.662 | 49.904 | 1.212 | 51.117 | 0.423 | 19 |
| 90 | 1.000 | 24.705 | 1.305 | 0.689 | 51.219 | 1.220 | 52.440 | 0.426 | 17 |
| 100 | 1.000 | 23.293 | 1.224 | 0.705 | 52.645 | 1.167 | 53.812 | 0.425 | 13 |

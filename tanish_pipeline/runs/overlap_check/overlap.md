Counts only. n_exact = sequences found in the reference CSV; n_ge = nearest reference identity >= threshold (exact matches included). The reference CSVs are the authors' WHOLE data sets (train + their test split), so counts are upper bounds for the released models' training sets.

| set | n | bert_ec: exact / >= 0.8 | bert_sa: exact / >= 0.8 | mbc_ec: exact / >= 0.8 | any: exact / >= 0.8 |
|---|--:|--:|--:|--:|--:|
| TRAIN | 1580 | 748 / 942 | 481 / 724 | 723 / 918 | 816 / 994 |
| TEST | 395 | 179 / 219 | 120 / 161 | 179 / 219 | 200 / 234 |
| V1 | 1000 | 1 / 19 | 1 / 18 | 1 / 19 | 1 / 22 |
| V2 | 1000 | 3 / 460 | 1 / 338 | 3 / 451 | 3 / 479 |
| random | 1000 | 0 / 459 | 0 / 325 | 0 / 450 | 0 / 478 |

Reference files:
- bert_ec: 4042 rows, 4042 unique sequences, 491417 bytes, sha1 76b2a1db3bbfc0607735dff458a0e280c995571a
- bert_sa: 3275 rows, 3231 unique sequences, 397532 bytes, sha1 db83474031ee0e1f2f60a9b17bd1c6d74b01378d
- mbc_ec: 3929 rows, 3929 unique sequences, 230723 bytes, sha1 560b88f9253eda931968e052bdbb2a8666939b77

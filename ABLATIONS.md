# Search ablations

Each row subtracts the reference AUC from the candidate AUC. Paired percentile intervals use 1,000 bootstrap draws of works with replacement, seed 42. These exploratory intervals condition on fitted weights and do not correct for adaptive selection or multiple comparisons.

|Reference|Candidate|Δ ROC-AUC|95% interval|
|---|---|---:|---:|
|word|word-prev|+0.0346|[+0.0281, +0.0416]|
|word|char|-0.0058|[-0.0143, +0.0031]|
|full-0-42-w1|random-0-42-w1|-0.0854|[-0.0952, -0.0757]|
|full-0-42-w1|frozen-0-42-w1|-0.0759|[-0.0892, -0.0650]|
|full-0-42-w1|lora-0-42-w1|-0.0423|[-0.0530, -0.0338]|
|full-0-42-w1|full-1-42-w1|+0.0147|[+0.0017, +0.0251]|
|full-0-42-w1|full-3-42-w1|-0.0146|[-0.0305, +0.0005]|
|full-1-42-w1|masked-1-42-w1|+0.0080|[+0.0009, +0.0163]|
|full-1-42-w1|full-1-42-w8|+0.0088|[+0.0004, +0.0188]|
|masked-1-42-w1|masked-1-42-w8|-0.0464|[-0.0560, -0.0365]|
|masked-1-42-w1|full-1-42-w8|+0.0008|[-0.0048, +0.0064]|
|full-1-42-w8|masked-1-42-w8|-0.0472|[-0.0569, -0.0382]|

## Retained GPU fits

One epoch on one T4 per row. Time covers training only. Peak memory is PyTorch allocated memory.

|Model|Trainable parameters|Seconds|Peak GiB|Skipped updates|
|---|---:|---:|---:|---:|
|frozen-0-42-w1|769|83.38|0.781|0|
|full-0-42-w1|149,015,041|321.62|4.649|0|
|full-1-42-w1|149,015,041|440.88|5.692|0|
|full-1-42-w8|149,015,041|442.94|5.692|0|
|full-3-42-w1|149,015,041|673.3|6.782|0|
|lora-0-42-w1|541,441|209.33|3.149|0|
|masked-1-42-w1|149,015,041|442.79|5.592|0|
|masked-1-42-w8|149,015,041|438.99|5.592|0|
|random-0-42-w1|149,015,041|313.57|4.649|0|

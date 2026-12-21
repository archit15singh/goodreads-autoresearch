# Confirmation selection

The reference is the first row. Only the two finalists compete. Use the higher mean ROC-AUC, breaking gaps up to 0.002 by the lower median of the three T4 batch-one p50 measurements. SD is the sample standard deviation.

|Recipe (seed 42 ID)|42|17|73|Mean AUC|SD|Median ms|Targets met|
|---|---:|---:|---:|---:|---:|---:|---|
|full-0-42-w1|0.78871|0.79261|0.79084|0.79072|0.00195|24.968|No|
|full-1-42-w8|0.80153|0.80492|0.79573|0.80073|0.00465|25.859|No|
|masked-1-42-w1|0.81579|0.81837|0.80987|0.81467|0.00436|25.711|No|

## Individual runs

80,019 sentences from 1,562 works, including 3,119 marked sentences. Intervals use 1,000 paired work resamples. Differences use the seed 42 reference throughout. Every run retains its own search cutoff.

|Run|AUC|95% interval|95% interval for Δ|AP|Recall|FPR|p50 ms|p95 ms|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|full-0-42-w1|0.7887|[0.7710, 0.8061]|[+0.0000, +0.0000]|0.1719|0.3014|0.0542|25.051|28.029|
|full-1-42-w8|0.8015|[0.7749, 0.8271]|[-0.0030, +0.0241]|0.1739|0.3277|0.0544|25.859|27.473|
|masked-1-42-w1|0.8158|[0.7985, 0.8349]|[+0.0200, +0.0340]|0.1789|0.3315|0.0543|26.147|27.971|
|full-0-17-w1|0.7926|[0.7744, 0.8106]|[-0.0017, +0.0096]|0.1713|0.3065|0.0542|24.947|25.978|
|full-0-73-w1|0.7908|[0.7730, 0.8073]|[-0.0057, +0.0127]|0.1606|0.3126|0.0538|24.968|26.713|
|full-1-17-w8|0.8049|[0.7860, 0.8249]|[+0.0071, +0.0245]|0.1645|0.3177|0.0531|26.952|28.788|
|full-1-73-w8|0.7957|[0.7780, 0.8147]|[-0.0020, +0.0155]|0.1742|0.3373|0.0535|25.544|26.964|
|masked-1-17-w1|0.8184|[0.8003, 0.8363]|[+0.0198, +0.0387]|0.1873|0.3382|0.0548|25.521|28.259|
|masked-1-73-w1|0.8099|[0.7910, 0.8306]|[+0.0126, +0.0291]|0.1831|0.3536|0.0552|25.711|27.246|

## Sealed test decision

Neither finalist qualified. The selected model is exploratory.
- full-0-42-w1 with frozen logit cutoff -2.296875
- masked-1-42-w1 with frozen logit cutoff -1.8095703125

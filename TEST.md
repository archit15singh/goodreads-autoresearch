# Sealed test on unseen works

**ModernBERT with one preceding sentence and 25% training-time context masking caught 750 of 2,178 marked spoilers.** At the locked cutoff it missed 1,428 and falsely flagged 3,885 unmarked sentences. Only 16.2% of its flags corresponded to marked spoilers. It falls well short of the 90% recall and 0.95 ROC-AUC targets.

[Selection was committed before evaluation](CONFIRMATION.md). Both classifiers used the pretrained base encoder, one epoch, seed 42 and unweighted binary cross-entropy. A single test run scored both on the same 80,015 sentences from 1,545 works. Prevalence was 2.72%. No threshold or model changed after evaluation.

|Metric|Sentence only|Masked context|
|---|---:|---:|
|ROC-AUC|0.7752|0.7999|
|95% interval|[0.7495, 0.7981]|[0.7682, 0.8251]|
|Average precision|0.1418|0.1387|
|Frozen logit cutoff|−2.296875|−1.8095703125|
|Recall|31.86%|34.44%|
|False positive rate|5.29%|4.99%|
|False positives per 1,000 negatives|52.91|49.91|
|True positives / false negatives|694 / 1,484|750 / 1,428|
|True negatives / false positives|73,719 / 4,118|73,952 / 3,885|
|Reviews with any miss among reviews with marked spoilers|77.64%|78.39%|
|AUC excluding reviewers seen during training|0.7682|0.7892|
|AUC excluding explicit warning words|0.7753|0.8004|
|T4 p50 / p95 per sentence, ms|25.94 / 28.67|26.29 / 28.31|
|Checkpoint bytes|596,118,581|596,118,865|

The paired AUC gain was **+0.0247** with a 95% percentile interval of **[+0.0156, +0.0326]** across 1,000 work-level bootstrap draws. This compares the complete recipes. Both the context window and training mask differ. The selected checkpoint caught 56 more marked sentences and flagged 233 fewer negatives, yet average precision fell by 0.0031 and the fraction of reviews with any miss increased. A reader who wants to avoid every spoiler should not rely on this filter.

## Scope and checks

- The test includes 31,387 sentences by training reviewers and 248 containing the warning pattern. The two sensitivity rows exclude each group separately. The split blocks direct work overlap across editions. It cannot rule out pretrained knowledge, paraphrases or inconsistent annotations.
- Both GPU workers checked reloaded scores on a development subset. The scorer checked the manifest, compared frozen thresholds to the original search records and verified pooled AUC with an independent rank calculation. The confirmation and test locks agreed on the selected checkpoint hash. Latencies include tokenization after 10 warmups and cover 100 single examples per model.
- The search used 12 distinct fits plus two diagnostic baselines. A duplicate submission of the initial encoder pair consumed additional time and contributed no independent evidence. Six more fits measured seed variation. All 15 retained neural training traces contained 1,563 finite losses each. The budget stopped search before decoder or quantized trials. LoRA here used the encoder and mixed precision.
- The score archives remain private on Kaggle. After the browser failed to deliver the holdout archives locally, analysis ran on the worker. Regenerating the confirmation report there matched the committed report byte for byte. Test results below can be reproduced from the locked private export. Further tuning requires a new untouched test sample.

```sh
PAIR_INFERENCE=1 python3 holdout.py test .private/test.zip full-0-42-w1 masked-1-42-w1
python3 analyze_holdout.py .private/test.zip
```

Only the second command is needed for a saved export with the original private split and development predictions.

|Private artifact|SHA-256|
|---|---|
|Selected checkpoint|383764e9fed7cfee133be609b77d46af1b6e38ea682d774295314106cc919324|
|Confirmation archive|0ee58e8e60495bf8f2a90c99f6db88e0f3cf1a5a8f521eef26b871838f1d6988|
|Test archive|215d4ef5e9c88b2626a9a81bc64877d9cd8b27c40353930be694c8f7e64304cb|

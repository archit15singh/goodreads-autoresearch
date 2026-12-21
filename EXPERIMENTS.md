# Experiment log

## A · Can lexical cues flag a spoiler?

Fit logistic regression on train-only word unigrams/bigrams and character n-grams. Compare against constant and sentence-index controls. Both diagnostics are excluded from the search-trial count. A third fit adds one preceding sentence to the word model. All fits use the original class distribution.

The best lexical result is 0.7333 AUC with one preceding sentence, up 0.0346 from the target alone. It misses nearly four of five marked sentences at the chosen threshold. Sentence position alone scores 0.6911, so future models must be checked for dependence on review structure. Removing explicit warning words from the evaluation slice barely changes the ranking.

The source had 1,378,033 reviews and one unmapped edition. The metadata stream yielded 2,360,131 edition mappings. Decompressed metadata SHA-256 was 508fd389ad0bc53411e6bf8d189f6f8b4a7064c9d9ccfa7f42b30a09e1626d58. Validation includes 31,429 sentences by reviewers also in train. The unseen-reviewer AUC check uses the remainder.

## B and C · Predeclared GPU comparisons

Hypothesis 1. Updating the ModernBERT encoder will beat a frozen encoder by adapting to plot-specific language. Keep the input sentence, classifier initialization, data order and number of updates fixed. Set the head learning rate to 0.001 and the trainable backbone rate to 0.00002.

Hypothesis 2. One or three preceding sentences will improve recall for isolated plot details. Keep the target first and separate history with a separator. Compare against the full-tuning target-only parent. Batch 32, one pass, seed 42, 256 tokens, binary cross-entropy. Collect the first 100 updates for throughput estimates.

The 95% paired bootstrap interval for adding a sentence to word TF-IDF is +0.0281 to +0.0416 ROC-AUC (1,000 draws over works, seed 42). Among 57,830 validation sentences with three available predecessors, this model scores 0.7098 AUC. History length and sentence position are related, so an improvement with context alone does not demonstrate plot understanding.

## D · Is pretraining doing the work?

Run two matched target-only comparisons against the full encoder. First replace the pretrained backbone with random weights while keeping the classifier initialization. Then freeze the pretrained backbone and add rank-8 updates with scale 2 to each combined QKV projection. Use the same optimizer settings as B. Predict that pretraining helps at one epoch and that LoRA reduces memory at some cost to AUC. These comparisons do not estimate the best possible learning rate for each training method.

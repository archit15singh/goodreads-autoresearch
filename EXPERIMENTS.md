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

## Encoder results and next hypotheses

Kaggle ran PyTorch 2.11.0+cu130 and Transformers 5.20.2 on two T4s, one model per GPU. The frozen/full pair was submitted twice in the editor. Both executions count toward elapsed compute. The retained scores count once, with no replication claim. The retained full-1 fit used 440.88 seconds and 5.692 GiB peak allocated. The private score importer reproduced the four AUCs and cutoffs on the local split.

The best encoder so far uses one preceding sentence. Its AUC gain over the sentence-only encoder was 0.0147, paired 95% bootstrap interval [+0.0017, +0.0251]. Three preceding sentences decreased AUC by 0.0146, interval [−0.0305, +0.0005]. These are exploratory comparisons on search data. Thresholds are chosen separately at ≤5% FPR.

For 106 marked sentences without available history, recall fell from 31.1% to 9.4% with the one-sentence model. For the other 2,514 marked sentences it rose from 30.5% to 33.2%. The fraction of spoiler-containing reviews with at least one miss rose from 77.8% to 81.5%.

- Trial 10, parent full-1-42-w1. Mask the preceding context on a fixed random 25% of training examples only. Test whether recall recovers for isolated sentences while preserving overall AUC.
- Trial 11, same parent. Increase the positive loss weight from 1 to 8, leaving all context intact. Test whether the rare class receives a better ranking. Refit the cutoff on search for each model.

The target-only pretrained full model scored 0.7857 versus 0.7003 with a random backbone. Rank-8 LoRA scored 0.7434 with 541,441 trainable parameters, 3.149 GiB peak allocation and 209.33 seconds of training. Both controls completed 1,563 steps with zero skipped updates. Neither displaced the one-sentence model.

The remaining trials prioritize the observed context failure over switching model families. The first cycle counts three lexical fits, four encoder comparisons, two matched controls and two adaptive changes. A change after the core context trials must improve AUC by 0.002 while losing at most one point of recall, or reduce memory or latency by 20% within 0.002 AUC and the same recall tolerance. Stop after four consecutive misses. If no model meets the operating targets, the two highest search AUCs advance as exploratory finalists along with the sentence-only pretrained reference. The confirmation seeds are fixed at 42, 17 and 73. No additional hyperparameter tuning follows confirmation.

## Adaptive results and final search trial

Independent score verification on the local split found 0.8084 AUC for masked history and 0.8092 for weight 8. Both improve over the common parent (0.8004). Masking recovered 23 of 106 isolated marked sentences, weighting recovered 18 and the parent recovered 10. The difference between weighting and masking is smaller than the 0.002 promotion margin.

Trial 12 completes the two-by-two comparison. Add weight 8 to masked-1-42-w1 and compare against both single-change parents. The hypothesis is that training without history on some examples and paying a larger penalty for missed positives have complementary benefits. Stop search after this trial regardless of outcome. The other GPU starts seed 17 for the fixed reference. Do not select configurations by replication scores. The original seed-42 reference and finalists retain their own search thresholds.

## Search closed after 12 fits

The combined model scored 0.7620 AUC, below both parents. Reject it. Freeze full-1-42-w8 and masked-1-42-w1 for exploratory confirmation alongside full-0-42-w1. Their initial AUC difference of 0.0008 is too small for a superiority claim. No recipe reached both quality targets. Select by mean confirmation AUC across seeds under the fallback rule in PLAN.md, using lower median latency within 0.002. Deploy only the seed-42 member at its original threshold.

The 12-fit cap was reached before Qwen, Gemma or pruning trials. No conclusions about those models follow from this experiment. Extra seeds are replications and excluded from the search leaderboard.

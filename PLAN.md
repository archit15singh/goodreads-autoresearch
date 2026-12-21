# Can a small model hide spoilers in books it has never seen?

**Decision brief · 22 December 2026 · Planning only**

The selected task is sentence-level Goodreads spoiler detection. The proposed experiment asks how much context, pretraining and adaptation help when a reader wants to keep the harmless parts of a review visible. A positive means a reviewer marked the sentence as containing a spoiler. Unmarked spoilers and differences between readers limit the labels.

## 1. Freeze the experiment before training

- Use the [UCSD Goodreads files](https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/) including goodreads_reviews_spoiler.json.gz and edition-to-work metadata. The [authors](https://github.com/MengtingWan/goodreads) specify academic use only and prohibit redistribution and commercial use. Confirm the intended research fits those terms before execution. Keep Kaggle private, retrieve data from source, and exclude review text from logs and shared artifacts. Review dataset and base-model terms before any release of weights. Cite Wan et al. (2019).
- Record file hashes, schema, missing values, class prevalence and how the corpus was sampled. Verify the meaning of sentence labels. Exclude review-level flags, markup, reviewer and book IDs, ratings and later sentences from model input. Strip explicit spoiler tags before tokenization. Audit residual warning phrases and report an evaluation slice without them.
- Assign whole works across editions by stable seeded hash to 70% train, 10% search validation, 10% confirmation and 10% final test. Exclude unmapped editions and report coverage. Keep reviews intact. Remove duplicate reviews and quarantine cross-split exact or near-duplicate passages using a fixed rule before fitting. Record exclusions, group overlap and label counts. Report reviewer overlap and a reviewer-disjoint sensitivity slice. Fit transforms on train only.
- Preserve natural class balance outside training. Start with a fixed sample of whole training reviews covering roughly 50,000 target sentences. Freeze evaluation manifests with at least 1,000 positives and 200 works per evaluation split where available. Expand by whole works or disclose uncertainty if sparse. Never select test cases by model performance.
- Primary metric is pooled ROC-AUC from continuous spoiler scores. Also report average precision with prevalence, recall at a frozen threshold, false positives per 1,000 negative sentences and fraction of spoiler-containing reviews with at least one missed spoiler. Choose the threshold on search validation to maximize recall subject to FPR ≤5%. Freeze it before confirmation. Aim for ≥90% recall and ≥0.95 ROC-AUC. Report misses honestly. These are proposed targets, independent of the published score.
- [SpoilerNet, ACL 2019](https://aclanthology.org/P19-1248.pdf) reported 0.919 pooled AUC with 20% random test reviews and 10,000 validation reviews. For a secondary comparison after model selection, run the frozen recipe on that split design with a recorded seed. Label it a protocol approximation unless the original partition, features and training procedure are reproduced. Keep this track isolated from the main search.

**Exit evidence** — versioned split manifest, audit counts, tests that fail on leakage, locked evaluation code and a test-access log. The old AG News experiment establishes Kaggle feasibility only. Its argmax predictions cannot recover score-based ROC curves.

## 2. Establish a reference and run matched comparisons

Run local CPU baselines first. On Kaggle profile one T4 per trial with 100 batches before budgeting full runs. Use one small Python training entry point, one independent scorer, a JSONL trial log and a thin notebook. Pin package versions and model revisions. Verify actual dtypes, quantized layers, memory and trainable counts. Prior T4 runs showed automatic precision changes.

| Order | Comparison | Question and control |
|---|---|---|
| A | Constant prior, position only, word and character TF-IDF logistic regression | How far do prevalence, review structure and vocabulary get us? Keep position separate as a diagnostic. |
| B | Pretrained ModernBERT-base with frozen encoder, then full tuning | Does updating the backbone help? Use the same classification head, sentence inputs and examples. Check T4 compatibility first. |
| C | Target sentence alone vs previous sentence plus target vs up to three preceding sentences plus target | Does context help? Keep the target visible, delimit it, trim oldest context first and hold the 256-token budget constant. |
| D | Pretrained vs random initialization, then rank 8 LoRA vs full tuning | Use the same compatible encoder, training budget and head. Interpret random initialization as a short-budget control. |
| E | Qwen3.5 2B LoRA vs the best encoder | Compare complete recipes on the same examples. Score both possible labels continuously. Check label order, prompt template and a shuffled-label control before search. |
| F | Same-model LoRA vs 4-bit QLoRA on Gemma 4 E2B if both fit | Hold checkpoint origin, adapter targets, rank, seed, prompt, batch and updates fixed. A mismatch or out-of-memory result is a feasibility finding. |

Default neural reference uses binary cross-entropy, AdamW, effective batch 32, one pass, seed 42. Set learning rate by training regime before comparisons and explicitly record deviations. Use the same examples, ordering and update count in each matched pair. Compare model families as recipes. For precision tests verify the quantized model derives from the same base revision. No conclusions about quantization from comparing different families.

## 3. Run the adaptive loop

1. Start with the strongest eligible validation reference. Review training and search-validation errors grouped by length, position, genre where available, and warning language. Record one hypothesis, its expected effect, the parent run and the single variable to change before launching.
2. Choose the next trial by error pattern and measured cost. Candidates include class weighting vs focal loss, learning rate, LoRA ranks 4/8/16, context length, and nested data fractions 10/25/50/100%. For data efficiency report both unique examples and steps. Separate fixed-step and fixed-epoch comparisons. Defer pruning, distillation and optimizer sweeps until a measured bottleneck justifies them.
3. Persist run ID, config, environment, hashes, seed, losses, checkpoint, anonymized example keys, continuous scores, runtime, peak allocated VRAM, adapter and total model sizes, and failures. Recompute metrics independently and reload each finalist checkpoint to reproduce scores within tolerance. Resume by completed run ID. A failed trial cannot replace its parent.
4. Provisional promotion requires ≥0.002 validation AUC gain without losing more than 1 percentage point of recall at the FPR constraint, or ≥20% lower measured latency or memory within 0.002 AUC and the same recall tolerance. Keep the cost-quality frontier. Measure latency at batch one after warm-up on the same device, reporting median and p95 including tokenization.
5. Proposed first budget is 12 search trials or 6 T4 GPU-hours, whichever comes first, plus 2 GPU-hours reserved for confirmation and final evaluation. Count both GPUs while allocated. Recheck quota and forecast costs from the pilot. Prioritize A–C, then D–F as capacity allows. Reserve the forecast confirmation cost before spending on optional runs. If the reserve is insufficient, reduce the shortlist before opening confirmation and disclose skipped trials. Stop search on target attainment including recall and FPR, four consecutive non-improving trials after the core comparisons, or budget exhaustion. Save progress and shut down idle sessions.

## 4. Confirm, test once and report

Freeze two finalists and their reference. Reuse existing seed 42 and repeat with seeds 17 and 73. On confirmation, report mean, spread and paired 95% bootstrap intervals resampling works. Pick the highest mean AUC meeting the operating targets, preferring lower latency within 0.002. If none qualifies, report the highest-AUC model as exploratory. Deploy the predeclared seed 42 checkpoint and its search-validation threshold. Use the other seeds to assess stability. Report the seed 42 confirmation metrics separately. Require that checkpoint to meet the operating targets as well.

Score the selected model and predeclared reference together in a single sealed test evaluation. Report AUC and its work-clustered interval, average precision, frozen-threshold confusion counts, recall, FPR, latency, size and paired differences. Distinguish a point estimate above 0.95 from a lower confidence bound above 0.95. Never iterate on the test result. Further work after unblinding needs a new untouched evaluation sample.

**Deliverables** — reproducible code and pinned environment, private checkpoints and score records, ranked validation table, ablation deltas with uncertainty, held-out report, negative results and a local click-to-reveal demo using original example text. Release decisions remain separate.

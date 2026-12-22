# Can MiniLM catch more spoilers on unseen works?

**Adding one previous sentence and emphasizing the current sentence caught 128 extra spoilers at the same false-positive count.** The classifier still missed 1,816 of 2,547 marked sentences. No model met both the 0.95 ROC-AUC and 90% recall goals at 5% FPR or less.

## One sealed test on 1,276 books

The [selection record](SELECTION.md) froze the four classifiers after three-seed confirmation. The test contains 80,028 sentences from held-out works, with 3.18% marked. Cutoffs are fixed independently on search. Rows are sorted by test ROC-AUC.

|Study|ROC-AUC|Average precision|Recall|FPR|TP|FP|Paired Δ AUC, 95% interval|
|---|---:|---:|---:|---:|---:|---:|---|
|[Target-weighted context](https://github.com/archit15singh/spoiler-context/blob/main/RESULTS.md)|0.7906|0.1408|28.70%|4.78%|731|3,700|+0.0298 [+0.0224, +0.0367]|
|Full sentence-only reference|0.7608|0.1141|23.67%|4.78%|603|3,700|Reference|
|[Six blocks, frozen embeddings](https://github.com/archit15singh/spoiler-adapters/blob/main/RESULTS.md)|0.7606|0.1133|23.79%|4.85%|606|3,755|−0.0002 [−0.0010, +0.0006]|
|[Mild focal loss](https://github.com/archit15singh/spoiler-losses/blob/main/RESULTS.md)|0.7592|0.1121|23.01%|4.83%|586|3,740|−0.0016 [−0.0027, −0.0006]|

The leading model's 95% ROC-AUC interval was [0.7726, 0.8080]. It missed at least one marked sentence in 87.75% of reviews containing a marked spoiler. These labels reflect reviewer annotations. The estimates use a paired bootstrap with 1,000 draws of whole works, conditional on the fitted models. No adjustment for multiple comparisons was applied.

## What changed over the loops

- **Context.** The previous sentence improved search AUC. Longer histories and dropout did not clear the improvement margin. Focus had the highest search score and then won on each confirmation seed. The small isolated-sentence slice deserves caution. Prefix caught only 7 of 45 marked sentences without history, versus 13 for the reference.
- **Losses.** Weighted loss, focal variants, label smoothing and two ranking objectives all trailed ordinary binary cross-entropy on search. Hard-negative ranking performed worst. This conclusion is limited to the chosen settings.
- **Adaptation.** Updating all six blocks without updating input embeddings reduced trainable parameters from 22,565,761 to 10,647,169, with little change in discrimination. Four-bit NF4 LoRA scored 0.7555 on search versus 0.7577 for conventional rank-eight LoRA, using 886 versus 769 MiB of peak allocated memory. These figures include training and scoring. They do not predict the cost of quantizing a larger model.

## Reproduction and scope

The [agent program](program.md) adapts Karpathy's code-editing loop to matched training examples and epochs. The agent proposed successive changes after reading development results. Each candidate started from the same base model. Multiple independent ideas ran together. Rejected variants stay available in the study histories. Search used 27 unique seed-42 recipes, with one common baseline, seven context variants, seven losses and twelve adaptation variants. Eight additional seed runs gave 35 fits total. Every search trace had 782 finite losses and zero skipped updates.

The work split excludes 7,256 works from the earlier primary experiment and the entire candidate pool from its secondary study, with overlap between exclusion sets. This leaves 6,689 eligible works. New splits retain disjoint works and filter overlaps as described in [fresh.py](fresh.py). The sample differs from the previous ModernBERT study. Its score cannot establish which encoder is better on identical examples.

Use the [setup guide](README.md) and the following source revisions. Run confirmation and test with the ordered arguments `context-focus losses-gentle adapters-last6`.

|Component|Revision at final evaluation|
|---|---|
|Shared runner|2fdbd0e56eba70cece994512c430fdd49e48abb3|
|Context|654fac7395ad33691cce465dbf13023482c92c87|
|Losses|587fd2a86e36a8e1e977a4ee520b4d068d7b82ae|
|Adapters|187fdb2e2037443b052041c0ddb3cea01b6c7cca|

Test lock SHA-256 was `e886a6a1d6066dd227b89b79e5c1aa6dc4c9c615e7647ec56b016dd053990cfe`. A browser download failed, so the reports were reconstructed from the displayed aggregate metrics. One rounding difference in focal average precision was resolved against the worker output. All three published Markdown files match the SHA-256 digests of their full-precision Kaggle renders. Raw text, model states and individual scores stay private. Further model selection requires fresh evaluation data.

The two T4s were allocated for approximately 33 minutes including preparation and output upload, or about 1.1 T4-hours. The private saved version showed all 35 model state files, the test lock and aggregate report. Kaggle confirmed session shutdown.

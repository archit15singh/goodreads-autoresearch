# Goodreads spoiler detection

**Follow-up study** · [27 MiniLM ablations across three repositories](cycle2/OUTCOMES.md) · [Research protocol](cycle2/program.md)

## First cycle with ModernBERT

**The best confirmed recipe caught 34.44% of marked spoilers at a 4.99% false positive rate.** On 1,545 held-out works it reached 0.7999 ROC-AUC (95% interval 0.7682–0.8251). It missed the goals of 0.95 ROC-AUC and 90% recall. This is an academic research result. It is unreliable as a reader protection tool.

[Ranked search results](RESULTS.md) · [Ablations and cost](ABLATIONS.md) · [Three-seed confirmation](CONFIRMATION.md) · [Sealed test](TEST.md)

The selected ModernBERT-base classifier reads one preceding sentence. During training, it drops that context on 25% of examples. Weighting positives eightfold narrowly led search, but masking alone won on confirmation. Combining them hurt performance. The 12-fit limit left quantization untested.

See the [experiment plan](PLAN.md). The primary evaluation groups all editions of a work. The published 0.919 AUC used a random review split, so it is a separate reference.

## Data and attribution

Obtain the [Goodreads files](https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/) directly from UCSD for academic use only. Follow the [authors' terms](https://github.com/MengtingWan/goodreads). Do not redistribute data. Keep extracts, predictions and model checkpoints private.

- Mengting Wan and Julian McAuley, *Item Recommendation on Monotonic Behavior Chains*, RecSys 2018.
- Mengting Wan, Rishabh Misra, Ndapa Nakashole and Julian McAuley, [Fine-Grained Spoiler Detection from Large-Scale Review Corpora](https://aclanthology.org/P19-1248/), ACL 2019.

## Reproduce the audit and baselines

Use a private directory and a Python 3.13 virtual environment. The metadata download is streamed. The review archive stays in the ignored private directory. All commands below run from the repository root.

```sh
python3 -m pip install -r requirements-analysis.txt
python3 -m unittest
bash prepare.sh
python3 baseline.py
```

A seeded hash assigns each work to train, search, confirmation or test. Within each split, take reviews in hash order through the first complete review crossing the sentence budget. Remove empty strings, any exact normalized sentence seen in an earlier split, and any sentence sharing a contiguous ten-word sequence with an earlier split. Reset context after removal. This rule can discard common phrases and miss paraphrases. The audit reports retained counts, including rows by returning reviewers.

Models see text only, except the separate position diagnostic. Evaluate average precision and ROC-AUC from continuous scores. Freeze the highest-recall cutoff at or below 5% search false positives. A null cutoff means no score qualifies. Keep confirmation and test scores sealed during search.

[Search leaderboard and split fingerprints](RESULTS.md) · [Paired differences and cost](ABLATIONS.md) · [Hypotheses and observations](EXPERIMENTS.md)

## Encoder experiments

Use a private CUDA environment with PyTorch, Transformers and the baseline dependencies. Run the preparation in temporary storage. Verify the four hashes printed by preparation against RESULTS.md. Each command uses one GPU.

```sh
python3 encoder.py --frozen
python3 encoder.py
python3 encoder.py --depth 1
python3 encoder.py --depth 3
python3 encoder.py --mode random
python3 encoder.py --mode lora
python3 encoder.py --depth 1 --mode masked
python3 encoder.py --depth 1 --weight 8
python3 encoder.py --depth 1 --mode masked --weight 8
python3 summarize.py
python3 export_scores.py .private/scores.zip
```

Keep this ZIP private. It contains per-sentence scores in manifest order for independent scoring. The encoder uses FP16 autocast and records skipped scaler updates. The printed time covers training, including dynamic padding, and excludes model loading, tokenization and evaluation. The checkpoint check uses a 64-example sample and permits small floating-point differences from batching.

To verify a private export on a second machine with identical splits, use
`python3 import_scores.py .private/scores.zip` followed by `python3 summarize.py`.
The importer checks alignment, recomputes the cutoff and AUC, and refuses to replace different scores for the same run.

## Holdout protocol

Freeze and record the ordered model IDs before evaluating confirmation. Pass the reference first. The worker locks split digest, model IDs and SHA-256 hashes of checkpoints and development predictions before any holdout inference. Keep the lock and private scores across attempts. On retry only missing runs execute. The test stage accepts exactly two distinct seed-42 models. This is a procedural guard on the current private workspace, not an access-control boundary.

Use `python3 holdout.py confirm /kaggle/working/confirm.zip MODEL_IDS...` on the private worker and `python3 analyze_holdout.py .private/confirm.zip` on the machine with matching development exports. Use the test stage only after confirmation selection. Reported latency measures single-sentence inference including tokenization after ten warmups on the first 100 subsequent examples. Bootstrap draws share work multiplicities across models. Intervals describe uncertainty over sampled books, conditional on the fitted models.

## Replication

Run `python3 shortlist.py /kaggle/working/repeats.zip FIRST SECOND` with the two locked seed-42 search IDs. It also repeats the target-only reference if needed. The script trains seeds 17 and 73 on separate GPUs, reuses completed checkpoints and never accesses confirmation or test labels. Each seed fixes its own cutoff on the search split. Run the private importer on the export before scoring the holdouts.

## Secondary study and demo

After locking the primary test, run `python3 review_split.py WINNER_ID .private/secondary.json` on the private worker. This applies the chosen recipe to a separate seed-42 random permutation of reviews, assigning 20% to test, reserving 10,000 for threshold selection and using the rest as the training pool. Use the same approximate sentence budgets as the primary track. The implementation samples whole reviews within each pool, then filters overlapping passages. This is a split-design comparison only.

Run `python3 demo.py WINNER_ID preview.html` with the trained checkpoint and development cutoff on the CUDA worker. Open the resulting static file locally. It uses newly written fictional sentences. The offline page displays fixed model predictions and uncalibrated logits. It does not send text to a server.

Set `PAIR_INFERENCE=1` on a two-T4 worker to distribute the already locked model list over two independent processes. Each model receives the full evaluation split. Leave it unset for sequential execution.

After importing all development runs on the analysis machine, run `python3 summarize.py` then `python3 ablations.py` to reproduce the ranking and paired intervals. Run IDs give the tuning method, number of preceding sentences, seed and positive loss weight. The position and prior rows are diagnostics outside the 12 search fits.

The GPU package versions are in [requirements-gpu.txt](requirements-gpu.txt). Use the matching PyTorch CUDA 13.0 wheel index for torch. Keep the local analysis environment separate. The pretrained weights are answerdotai/ModernBERT-base at the revision in encoder.py.

[Confirmation results and sealed test decision](CONFIRMATION.md) follow from running `python3 confirmation.py` after analyzing the nine-run confirmation export. The two shortlisted IDs in order are full-1-42-w8 and masked-1-42-w1. The confirmation command uses the ordered IDs printed by shortlist.py.

The fictional review contains a plot twist in sentence three. The selected model missed it. The local preview labels the manual cover separately from model flags and shows every score.

## Karpathy autoresearch reference

The [official autoresearch repository](https://github.com/karpathy/autoresearch/tree/228791fb499afffb54b46200aca536f79142f117) is pinned as a Git submodule in `autoresearch/`. To populate it in an existing checkout, run this from the Goodreads repository root.

```sh
git submodule update --init --recursive
```

For a new checkout, use `git clone --recurse-submodules https://github.com/archit15singh/goodreads-autoresearch.git`. The Goodreads scripts run independently of the submodule.

Upstream, an agent follows [program.md](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/program.md). It establishes a baseline, edits and commits `train.py`, trains for 300 seconds after warmup, then logs validation bits per byte, peak memory and the outcome in `results.tsv`. It keeps improvements and rolls back unsuccessful changes on its experiment branch. Upstream `prepare.py` fixes the data pipeline, evaluation and time budget.

For Goodreads, the analogous decision uses higher search ROC-AUC subject to recall and cost constraints. The [first cycle](EXPERIMENTS.md) used its own training scripts and explicit trial limits. Keep the two projects' data preparation and scoring separate. Any future Goodreads tuning needs a fresh untouched test sample.

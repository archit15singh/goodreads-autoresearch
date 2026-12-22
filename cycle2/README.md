# Fresh-work MiniLM experiments

Read [the protocol](program.md) before running. Use sibling checkouts of goodreads-autoresearch, spoiler-context, spoiler-losses and spoiler-adapters. All commands run from the goodreads-autoresearch root. Retain only aggregate reports in public Git. Follow the [dataset terms and attribution](../README.md#data-and-attribution).

Use Python 3.13 with the parent GPU requirements on Kaggle. The encoder is sentence-transformers/all-MiniLM-L6-v2, pinned in run.py. The first run downloads its weights. The trainable state dictionary is relative to those exact base weights. Only the local tests and data preparation support CPU.

```sh
bash prepare.sh
python cycle2/fresh.py
python cycle2/test_cycle.py
python cycle2/run.py context solo 42
python cycle2/run.py losses focal 42
```

Use one process per GPU. Run each study's IDS from train.py. The local directory .private/cycle2 holds manifests, validation logits, losses, learned tensors and locks. Use a fresh directory for independent replications. Run names are immutable. For the shortlist repeat the four recipes with seeds 17 and 73, then run the command below on a two-GPU worker. Supply one challenger per study as track-variant without seed.

```sh
python cycle2/held.py confirm "$CONTEXT" "$LOSS" "$ADAPTER"
```

Only after freezing the decision, substitute test for confirm once with identical arguments. The evaluator checks reloaded scores against all search outputs. It commits the participant list, file digests and thresholds to a local lock before inference. Retry only incomplete evaluations with that lock intact. The 95% bootstrap intervals resample whole works. Each paired difference uses the seed-42 reference.

## Reproduce the aggregate reports

For NF4 install bitsandbytes==0.49.2 alongside the GPU environment. The reference is shared across repositories. A wave contains independent trials trained from the same base weights. After training, run the following commands.

```sh
python cycle2/ledger.py
python cycle2/results.py
```

The ledger checks all 782 loss values for each seed-42 search trial and recalculates thresholds from saved logits. Run the second command after the joint test to write Markdown reports inside .private/cycle2. The author annotations are incomplete, so detecting marked spoilers is a proxy for protecting readers.

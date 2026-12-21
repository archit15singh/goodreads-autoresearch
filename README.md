# Goodreads spoiler detection

Can a model flag a spoiler in a book it has never seen? This academic experiment compares sentence classifiers and context windows with whole books held out. The targets are ROC-AUC ≥0.95 and recall ≥90% at ≤5% false positives. These are goals, not measured results.

See the [experiment plan](PLAN.md). The primary evaluation groups all editions of a work. The published 0.919 AUC used a random review split, so it is a separate reference.

## Data and attribution

Obtain the [Goodreads files](https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/) directly from UCSD for academic use only. Follow the [authors' terms](https://github.com/MengtingWan/goodreads). Do not redistribute data. Keep extracts, predictions and model checkpoints private.

- Mengting Wan and Julian McAuley, *Item Recommendation on Monotonic Behavior Chains*, RecSys 2018.
- Mengting Wan, Rishabh Misra, Ndapa Nakashole and Julian McAuley, [Fine-Grained Spoiler Detection from Large-Scale Review Corpora](https://aclanthology.org/P19-1248/), ACL 2019.

"""Predefined paired comparisons on search only. Run after summarize.py."""
import json
from pathlib import Path

import numpy as np

from evaluate import ROOT, read
from uncertainty import paired_intervals


def main():
    rows = read("search")
    groups = [r["work"] for r in rows]
    y = [r["y"] for r in rows]
    comparisons = {
        "word": ["word-prev", "char"],
        "full-0-42-w1": ["random-0-42-w1", "frozen-0-42-w1", "lora-0-42-w1",
                         "full-1-42-w1", "full-3-42-w1"],
        "full-1-42-w1": ["masked-1-42-w1", "full-1-42-w8"],
        "masked-1-42-w1": ["masked-1-42-w8", "full-1-42-w8"],
        "full-1-42-w8": ["masked-1-42-w8"],
    }
    lines = ["# Search ablations", "",
             "Each row subtracts the reference AUC from the candidate AUC. "
             "Paired percentile intervals use 1,000 bootstrap draws of works with replacement, "
             "seed 42. These exploratory intervals condition on fitted weights and do not "
             "correct for adaptive selection or multiple comparisons.", "",
             "|Reference|Candidate|Δ ROC-AUC|95% interval|", "|---|---|---:|---:|"]
    info = {}
    for ref, candidates in comparisons.items():
        scores = {}
        for name in [ref, *candidates]:
            info[name] = json.loads((ROOT / (name + ".json")).read_text())
            scores[name] = np.load(ROOT / (name + ".npz"))["scores"]
        intervals = paired_intervals(groups, y, scores)
        for name in candidates:
            lo, hi = intervals[name]["delta_ci"]
            diff = info[name]["auc"] - info[ref]["auc"]
            lines.append(f"|{ref}|{name}|{diff:+.4f}|[{lo:+.4f}, {hi:+.4f}]|")
    lines.extend(["", "## Retained GPU fits", "",
                  "One epoch on one T4 per row. Time covers training only. "
                  "Peak memory is PyTorch allocated memory.", "",
                  "|Model|Trainable parameters|Seconds|Peak GiB|Skipped updates|",
                  "|---|---:|---:|---:|---:|"])
    for name, m in sorted(info.items()):
        if "trainable" in m:
            lines.append(f"|{name}|{m['trainable']:,}|{m['fit_seconds']}|"
                         f"{m['peak_gib']}|{m['skipped']}|")
    Path("ABLATIONS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

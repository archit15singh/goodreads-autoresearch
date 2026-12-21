"""Apply the frozen first-cycle selection rule to aggregate confirmation metrics."""
import json
from pathlib import Path
from statistics import mean, median, stdev

from prepare import ROOT
from shortlist import REFERENCE, replications

FINALISTS = ["full-1-42-w8", "masked-1-42-w1"]


def select(metrics):
    names = [REFERENCE, *FINALISTS]
    if list(metrics) != names + [name for name, _ in replications(FINALISTS)]:
        raise ValueError("expected the nine locked models in manifest order")
    summary = {}
    for name in names:
        runs = [metrics[name.replace("-42-", f"-{seed}-")] for seed in (42, 17, 73)]
        aucs = [m["auc"] for m in runs]
        eligible = mean(aucs) >= .95 and mean(m["recall"] for m in runs) >= .9
        eligible &= mean(m["fpr"] for m in runs) <= .05
        eligible &= aucs[0] >= .95 and runs[0]["recall"] >= .9 and runs[0]["fpr"] <= .05
        summary[name] = (aucs, mean(aucs), stdev(aucs), median(m["p50"] for m in runs), eligible)
    pool = [n for n in FINALISTS if summary[n][-1]] or FINALISTS
    best = max(summary[n][1] for n in pool)
    winner = min((n for n in pool if best - summary[n][1] <= .002), key=lambda n: summary[n][3])
    return winner, summary


def main():
    metrics = json.loads((ROOT / "confirm-metrics.json").read_text())
    winner, summary = select(metrics)
    lines = ["# Confirmation selection", "",
             "The reference is the first row. Only the two finalists compete. "
             "Use the higher mean ROC-AUC, breaking gaps up to 0.002 by the lower "
             "median of the three T4 batch-one p50 measurements. SD is the sample standard deviation.",
             "", "|Recipe (seed 42 ID)|42|17|73|Mean AUC|SD|Median ms|Targets met|",
             "|---|---:|---:|---:|---:|---:|---:|---|"]
    for name, (aucs, avg, sd, latency, eligible) in summary.items():
        values = "|".join(f"{v:.5f}" for v in [*aucs, avg, sd])
        lines.append(f"|{name}|{values}|{latency:.3f}|{'Yes' if eligible else 'No'}|")
    lines.extend(["", "## Individual runs", "",
                  "80,019 sentences from 1,562 works, including 3,119 marked sentences. "
                  "Intervals use 1,000 paired work resamples. Differences use the seed 42 "
                  "reference throughout. Every run retains its own search cutoff.", "",
                  "|Run|AUC|95% interval|95% interval for Δ|AP|Recall|FPR|p50 ms|p95 ms|",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for name, m in metrics.items():
        lo, hi = m["ci"]
        a, b = m["delta_ci"]
        lines.append(f"|{name}|{m['auc']:.4f}|[{lo:.4f}, {hi:.4f}]|[{a:+.4f}, {b:+.4f}]|"
                     f"{m['ap']:.4f}|{m['recall']:.4f}|{m['fpr']:.4f}|{m['p50']:.3f}|{m['p95']:.3f}|")
    lines.extend(["", "## Sealed test decision", ""])
    if not summary[winner][-1]:
        lines.append("Neither finalist qualified. The selected model is exploratory.")
    for name in (REFERENCE, winner):
        cut = json.loads((ROOT / (name + ".json")).read_text())["cut"]
        lines.append(f"- {name} with frozen logit cutoff {cut}")
    Path("CONFIRMATION.md").write_text("\n".join(lines) + "\n")
    print(winner)


if __name__ == "__main__":
    main()

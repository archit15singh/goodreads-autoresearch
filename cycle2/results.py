"""Render per-repository aggregate reports from full-precision private records."""
import json
import statistics
from pathlib import Path

BASE = 'context-solo'


def render(track, records, confirm, test):
    reference = records[BASE]
    ids = sorted([n for n in records if n==BASE or n.startswith(track+'-')],
                 key=lambda n:-records[n]['auc'])
    selected = next(n for n in ids if n!=BASE)
    assert selected+'-42' in test
    lines = ['# Results','', '## Ranked search runs','',
             'One epoch on 50,007 training sentences. Score 40,030 search sentences '
             '(1,097 marked). The reference is the full sentence-only encoder. '
             'Seconds cover training. Memory is peak PyTorch allocation on one T4. '
             'All rows use seed 42.','',
             '|Variant|AUC|Δ vs reference|AP|Recall|FPR|Seconds|MiB|Trainable|Skipped|',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name in ids:
        m = records[name]
        lines.append(f"|{name}|{m['auc']:.4f}|{m['auc']-reference['auc']:+.4f}|"
                     f"{m['ap']:.4f}|{m['recall']:.4f}|{m['fpr']:.4f}|{m['seconds']:.2f}|"
                     f"{m['peak_mib']}|{m['trainable']:,}|{m['skipped']}|")
    lines += ['', '## Confirmation on 50,005 sentences','',
              'The highest search AUC among the study variants determines the challenger. '
              'Only its seed-42 checkpoint and the shared reference proceed to test in this study.',
              '', '|Variant|AUC 42|AUC 17|AUC 73|Mean|Sample SD|',
              '|---|---:|---:|---:|---:|---:|']
    for name in [BASE,selected]:
        aucs = [confirm[f'{name}-{seed}']['auc'] for seed in [42,17,73]]
        lines.append('|'+name+'|'+'|'.join(f'{x:.4f}' for x in
                     [*aucs,statistics.mean(aucs),statistics.stdev(aucs)])+'|')
    lines += ['', '## Joint sealed test','',
              '80,028 sentences across 1,276 works, with 2,547 marked spoilers. '
              'Every cutoff was chosen on search. Paired percentile intervals use '
              '1,000 bootstrap samples of works. Miss rate is the fraction of reviews '
              'with marked spoilers where at least one was missed.','',
              '|Variant|ROC-AUC|95% interval|AP|Cutoff|Recall|FPR|Review miss rate|',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name in [BASE,selected]:
        m = test[name+'-42']
        lo,hi = m['ci']
        lines.append(f"|{name}|{m['auc']:.4f}|[{lo:.4f}, {hi:.4f}]|{m['ap']:.4f}|"
                     f"{m['cut']:.6f}|{m['recall']:.4f}|{m['fpr']:.4f}|{m['missed_reviews']:.4f}|")
    lo,hi = m['delta_ci']
    diff = m['auc']-test[BASE+'-42']['auc']
    lines += ['',f'Paired ROC-AUC difference {diff:+.4f}, 95% interval [{lo:+.4f}, {hi:+.4f}].',
              '', 'The studies share a reference and splits. They are correlated comparisons. '
              'The intervals describe sampling uncertainty over works for fixed checkpoints. '
              'They do not cover seed variation or multiple testing.']
    return '\n'.join(lines)+'\n'


if __name__ == '__main__':
    root = Path('.private/cycle2')
    records = {p.stem[:-3]:json.loads(p.read_text()) for p in root.glob('*-42.json')}
    confirm,test = [json.loads((root/(p+'-report.json')).read_text()) for p in ['confirm','test']]
    for track in ['context','losses','adapters']:
        (root/(track+'.md')).write_text(render(track,records,confirm,test))

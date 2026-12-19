"""Compute paired generator comparisons from saved per-question predictions.

Run from the package root. Requires NumPy and SciPy only; candidate generation
and model scoring are not performed. Protocol hashes bind the input records and
the reference result table. The output reports accuracy estimates, paired
differences and pointwise 95% confidence intervals.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import binomtest


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def wilson(successes, total):
    z = 1.959963984540054
    rate = successes / total
    denominator = 1 + z*z / total
    center = (rate + z*z / (2*total)) / denominator
    radius = z*math.sqrt(rate*(1-rate)/total + z*z/(4*total*total)) / denominator
    return center-radius, center+radius


def analyze(root):
    protocol = json.loads((root/'protocol.json').read_text())
    path = root/'generator_outcomes.csv'
    if digest(path) != protocol['outcomes_sha256']:
        raise ValueError('Prediction input hash differs from the supplied protocol')
    models = protocol['models']
    rules = protocol['strategies']
    if len(models) != 13 or rules != ['naive', 'weighted']:
        raise ValueError('Expected 13 PRMs and two selection rules')
    if protocol['questions'] != 500 or protocol['candidate_budget'] != 256:
        raise ValueError('Expected full MATH500 at N=256')
    with path.open(newline='') as stream:
        records = list(csv.DictReader(stream))
    if len(records) != 26000:
        raise ValueError('Expected 26,000 model/strategy/generator/question outcomes')
    outcomes, subjects, references = {}, {}, {}
    for row in records:
        qid = row['question_id']
        key = row['prm'], row['strategy'], row['generator'], qid
        if key in outcomes:
            raise ValueError('Duplicate paired outcome')
        reference = ''.join(str(row['reference']).split('####')[-1].split())
        correctness = int(row['prediction'].strip('\\boxed{}') in reference)
        if correctness != int(row['correct']):
            raise ValueError('Stored correctness does not match prediction/reference')
        if qid in subjects and subjects[qid] != row['subject']:
            raise ValueError('Subject labels differ across paired outcomes')
        if qid in references and references[qid] != reference:
            raise ValueError('Reference answers differ across paired outcomes')
        subjects[qid], references[qid] = row['subject'], reference
        outcomes[key] = correctness
    ids = sorted(subjects)
    expected = {(model, rule, generator, qid) for model in models for rule in rules
                for generator in ('1B', '3B') for qid in ids}
    if len(ids) != 500 or set(outcomes) != expected:
        raise ValueError('Incomplete or unexpected paired coverage')
    if dict(Counter(subjects.values())) != protocol['subject_counts']:
        raise ValueError('Subject counts differ from the full benchmark')
    strata = defaultdict(list)
    for index, qid in enumerate(ids):
        strata[subjects[qid]].append(index)
    rng = np.random.default_rng(protocol['bootstrap_seed'])
    draws = np.concatenate([
        rng.choice(indices, size=(protocol['bootstrap_repetitions'], len(indices)),
                   replace=True)
        for _, indices in sorted(strata.items())
    ], axis=1)
    summary = []
    for model in models:
        for rule in rules:
            a = np.array([outcomes[model, rule, '1B', qid] for qid in ids])
            b = np.array([outcomes[model, rule, '3B', qid] for qid in ids])
            difference = b-a
            low, high = np.quantile(difference[draws].mean(axis=1), [.025, .975])
            wins = int((difference == 1).sum())
            losses = int((difference == -1).sum())
            a_low, a_high = wilson(int(a.sum()), len(a))
            b_low, b_high = wilson(int(b.sum()), len(b))
            summary.append(dict(
                prm=model, strategy=rule, questions=500, n=256,
                accuracy_1b=float(a.mean()), accuracy_1b_ci95_low=a_low,
                accuracy_1b_ci95_high=a_high, accuracy_3b=float(b.mean()),
                accuracy_3b_ci95_low=b_low, accuracy_3b_ci95_high=b_high,
                difference_pp=100*float(difference.mean()),
                ci95_low_pp=100*float(low), ci95_high_pp=100*float(high),
                wins_3b=wins, wins_1b=losses,
                mcnemar_exact_p=float(binomtest(wins, wins+losses, .5).pvalue)
                if wins+losses else 1.))
    temporary = root/'generator_comparisons.replay.tmp'
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    reproduced = digest(temporary)
    if reproduced != protocol['reference_comparisons_sha256']:
        raise ValueError('Replayed table differs from the supplied reference result')
    temporary.replace(root/'generator_comparisons.csv')
    report = dict(status='passed', questions=500, prms=13, comparisons=26,
                  prediction_correctness_checks=len(records),
                  subject_stratified_paired_bootstrap=True,
                  bootstrap_repetitions=protocol['bootstrap_repetitions'],
                  pools_held_fixed=True, mcnemar='two-sided exact',
                  reference_table_byte_identical=True,
                  outcomes_sha256=digest(path), comparisons_sha256=reproduced,
                  code_sha256=digest(Path(__file__)))
    (root/'replay_validation.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path,
                        default=Path('experiments/runs/generator_comparison'))
    analyze(parser.parse_args().root)

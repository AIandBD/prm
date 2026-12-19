#!/usr/bin/env python3
"""Replay the main MATH500 mechanism estimands from compact question records.

This is a summary replay, not new scoring or a calibration refit. Aggregation
accuracy/ranking means, paired contrasts, permutation-control contrasts, and
cross-fit Brier/selection statistics are covered. Global calibration ECE and
fitted mappings require the original candidate-level inputs and are not claimed
by this replay. Supplied reference tables use the same answer-matching rule
and explicitly scoped candidate pools as these compact inputs.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from paired_revision_stats import MATCHED_GROUPS, row_key
from summarize_revision import dump_csv, interval


KEYS = ['generator', 'benchmark', 'prm', 'domain', 'n', 'aggregate', 'strategy', 'evaluator']
GENERATOR = 'Llama-3.2-3B-Instruct'
AGGREGATES = ['last', 'min', 'max', 'product', 'mean', 'geometric_mean']
BASELINES = ['majority_correct', 'group_mean_correct', 'token_normalized_correct',
             'permutation_mean_correct', 'length_permutation_mean_correct']
OUTPUTS = {
    'replay_archive_aggregation_main.csv': 'archive_aggregation_summary.csv',
    'replay_weighted_controls_main.csv': 'weighted_control_summary.csv',
    'replay_paired_mechanisms_main.csv': 'paired_comparisons.csv',
    'replay_crossfit_estimands.csv': 'crossfit_calibration_summary.csv',
}


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def keep_domain(prm, domain):
    return domain == ('pure_probability' if prm == 'PURE_PRM_7B' else 'native')


def keep_outcome(row):
    return (row['generator'] == GENERATOR and row['benchmark'] == 'math500'
            and int(row['n']) == 256 and keep_domain(row['prm'], row['domain'])
            and ((row['strategy'] == 'naive' and row['aggregate'] in AGGREGATES)
                 or (row['strategy'] == 'weighted' and row['aggregate'] in ['last', 'mean', 'geometric_mean'])
                 or (row['strategy'] == 'majority' and row['aggregate'] == 'last')))


def prepare(root):
    source = root/'analysis/Llama-3.2-3B-Instruct_math500_outcomes.jsonl'
    weighted = root/'analysis/Llama-3.2-3B-Instruct_math500_weighted_controls.csv'
    calibration = root/'crossfit_calibration_questions.jsonl'
    metadata = root/'analysis/Llama-3.2-3B-Instruct_math500_metadata.json'
    saved = json.loads(metadata.read_text())
    if saved['status'] != 'completed' or saved['unmatched_question_model_rows']:
        raise ValueError('Compact extraction requires complete aligned source records')
    target = root/'mechanism_outcomes.jsonl.gz'
    fields = [*KEYS, 'question_id', 'correct', 'auc', 'ordered_candidates_match_root']
    count = 0
    with target.open('wb') as raw, gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as output:
        for line in source.open():
            row = json.loads(line)
            if keep_outcome(row):
                if not row['ordered_candidates_match_root']:
                    raise ValueError('Unaligned candidate record')
                output.write((json.dumps({k: row[k] for k in fields}, separators=(',', ':'))+'\n').encode())
                count += 1
    controls = [r for r in csv.DictReader(weighted.open())
                if keep_domain(r['prm'], r['domain']) and r['ordered_candidates_match_root'] == 'True']
    dump_csv(root/'mechanism_weighted_questions.csv', controls)
    names = [target.name, 'mechanism_weighted_questions.csv', calibration.name]
    result = {
        'status': 'completed', 'scope': '3B MATH500; 500 questions; N256; 13 PRMs; legacy and strict',
        'outcome_rows': count, 'weighted_question_rows': len(controls),
        'inputs': [{'file': name, 'sha256': sha(root/name)} for name in names],
        'original_sources': [{'file': str(p.relative_to(root)), 'sha256': sha(p)}
                             for p in [source, weighted, calibration, metadata]],
        'coverage': {
            'aggregation': 'Six naive aggregation accuracies and mean question AUROC; not the original marginal bootstrap intervals',
            'paired': 'Within-model strategies/aggregates and the three released base/size groups; paired bootstrap and exact McNemar',
            'weighted': 'Five retained permutation/frequency/length controls; paired question bootstrap',
            'crossfit': 'All 52 Brier and selected-answer estimands from held-out per-question results; no refit, global ECE or fit coefficients',
        },
    }
    (root/'mechanism_replay_inputs.json').write_text(json.dumps(result, indent=2)+'\n')


def replay(root):
    saved = json.loads((root/'mechanism_replay_inputs.json').read_text())
    for item in saved['inputs']:
        if sha(root/item['file']) != item['sha256']:
            raise ValueError('Replay input identity changed: '+item['file'])
    index = defaultdict(dict)
    with gzip.open(root/'mechanism_outcomes.jsonl.gz', 'rt') as source:
        for line in source:
            row = json.loads(line)
            if not keep_outcome(row) or not row['ordered_candidates_match_root'] or row['correct'] not in [0, 1]:
                raise ValueError('Replay record violates scope or alignment')
            if row['question_id'] in index[row_key(row)]:
                raise ValueError('Duplicate question in outcome group')
            index[row_key(row)][row['question_id']] = row
    question_sets = {tuple(sorted(group)) for group in index.values()}
    if len(question_sets) != 1 or len(next(iter(question_sets))) != 500:
        raise ValueError('All comparisons require the same 500 questions')
    aggregation = []
    for key, group in sorted(index.items()):
        if key[6] != 'naive':
            continue
        rows = list(group.values())
        auc = [r['auc'] for r in rows if r['auc'] is not None]
        aggregation.append(dict(zip(KEYS, key), questions=len(rows),
                                accuracy=float(np.mean([r['correct'] for r in rows])),
                                mean_question_auc=float(np.mean(auc)) if auc else None))
    dump_csv(root/'replay_archive_aggregation_main.csv', aggregation)

    paired = []
    def compare(a, b, label, controlled_group='inference_control'):
        if set(index[a]) != set(index[b]):
            raise ValueError('Paired question sets differ')
        questions = sorted(index[a])
        x = np.array([index[a][q]['correct'] for q in questions])
        y = np.array([index[b][q]['correct'] for q in questions])
        mean, low, high = interval(x-y)
        discordant = int(np.sum(x != y)); wins = int(np.sum((x == 1) & (y == 0)))
        paired.append(dict(generator=a[0], benchmark=a[1], comparison=label, controlled_group=controlled_group,
                           prm_a=a[2], prm_b=b[2], aggregate_a=a[5], aggregate_b=b[5], strategy_a=a[6], strategy_b=b[6],
                           domain_a=a[3], domain_b=b[3], n=a[4], evaluator=a[7], paired_questions=len(questions),
                           accuracy_a=float(x.mean()), accuracy_b=float(y.mean()), difference=mean,
                           ci95_low=low, ci95_high=high, discordant_questions=discordant, wins_a=wins,
                           mcnemar_exact_p=float(binomtest(wins, discordant, .5).pvalue) if discordant else 1.))
    models = sorted({(k[2], k[3]) for k in index})
    if len(models) != 13:
        raise ValueError('Expected all 13 released checkpoints')
    for evaluator in ['legacy', 'strict']:
        def key(prm, domain, aggregate, strategy):
            return (GENERATOR, 'math500', prm, domain, 256, aggregate, strategy, evaluator)
        for prm, domain in models:
            baseline = key(prm, domain, 'last', 'majority')
            for strategy in ['weighted', 'naive']:
                compare(key(prm, domain, 'last', strategy), baseline, strategy+'_minus_majority')
            for aggregate in ['min', 'max', 'mean', 'product', 'geometric_mean']:
                compare(key(prm, domain, aggregate, 'naive'), key(prm, domain, 'last', 'naive'), aggregate+'_minus_last_naive')
        for group, names in MATCHED_GROUPS.items():
            for i, a in enumerate(names):
                for b in names[i+1:]:
                    for strategy in ['naive', 'weighted']:
                        for aggregate in ['last', 'mean', 'geometric_mean']:
                            compare(key(a, 'native', aggregate, strategy), key(b, 'native', aggregate, strategy), 'matched_released_pair', group)
    dump_csv(root/'replay_paired_mechanisms_main.csv', paired)

    grouped = defaultdict(list)
    control_keys = ['generator', 'benchmark', 'prm', 'domain', 'evaluator']
    for row in csv.DictReader((root/'mechanism_weighted_questions.csv').open()):
        if row['ordered_candidates_match_root'] != 'True' or int(row['n']) != 256:
            raise ValueError('Control identity differs')
        grouped[tuple(row[k] for k in control_keys)].append(row)
    controls = []
    for key_, rows in sorted(grouped.items()):
        if len(rows) != 500 or len({r['question_id'] for r in rows}) != 500:
            raise ValueError('Incomplete control group')
        for baseline in BASELINES:
            mean, low, high = interval([float(r['raw_correct'])-float(r[baseline]) for r in rows])
            controls.append(dict(zip(control_keys, key_), comparison='raw_minus_'+baseline,
                                 questions=len(rows), difference=mean, ci95_low=low, ci95_high=high))
    dump_csv(root/'replay_weighted_controls_main.csv', controls)

    crossfit = defaultdict(list)
    cal_keys = ['prm', 'domain', 'evaluator', 'method']
    for row in map(json.loads, (root/'crossfit_calibration_questions.jsonl').open()):
        crossfit[tuple(row[k] for k in cal_keys)].append(row)
    calibration = []
    for key_, rows in sorted(crossfit.items()):
        if len(rows) != 500 or len({r['question_id'] for r in rows}) != 500 or {r['heldout_fold'] for r in rows} != set(range(5)):
            raise ValueError('Incomplete question-disjoint calibration group')
        before = np.array([r['raw_brier'] for r in rows]); after = np.array([r['crossfit_brier'] for r in rows])
        raw = np.array([r['raw_weighted_correct'] for r in rows]); cal = np.array([r['calibrated_weighted_correct'] for r in rows])
        diff, low, high = interval(cal-raw); bdiff, blo, bhi = interval(after-before)
        calibration.append(dict(generator=GENERATOR, benchmark='math500', **dict(zip(cal_keys, key_)),
                                questions=len(rows), n=256, raw_brier=float(before.mean()), crossfit_brier=float(after.mean()),
                                brier_difference=bdiff, brier_difference_ci95_low=blo, brier_difference_ci95_high=bhi,
                                raw_weighted_accuracy=float(raw.mean()), crossfit_weighted_accuracy=float(cal.mean()),
                                majority_accuracy=float(np.mean([r['majority_correct'] for r in rows])),
                                weighted_accuracy_difference=diff, weighted_difference_ci95_low=low, weighted_difference_ci95_high=high))
    dump_csv(root/'replay_crossfit_estimands.csv', calibration)
    return {name: len(list(csv.DictReader((root/name).open()))) for name in OUTPUTS}


def verify_reference(root):
    checks = []
    for output, original in OUTPUTS.items():
        new = list(csv.DictReader((root/output).open())); old = list(csv.DictReader((root/original).open()))
        identity = [k for k in new[0] if k in KEYS+['comparison', 'controlled_group', 'prm_a', 'prm_b',
                    'domain_a', 'domain_b', 'aggregate_a', 'aggregate_b', 'strategy_a', 'strategy_b', 'method']]
        index = {tuple(row[k] for k in identity): row for row in old}
        if len(index) != len(old):
            raise ValueError('Reference keys are not unique: '+original)
        for row in new:
            ref = index[tuple(row[k] for k in identity)]
            for field, value in row.items():
                if value == ref[field]:
                    continue
                try:
                    equal = math.isclose(float(value), float(ref[field]), abs_tol=1e-12, rel_tol=1e-12)
                except (ValueError, TypeError):
                    equal = False
                if not equal:
                    raise ValueError(f'{output}: {identity}: {field}: {value} != {ref[field]}')
        checks.append({'file': output, 'original': original, 'rows': len(new), 'fields': list(new[0]), 'status': 'equal_within_1e-12'})
    report = {'status': 'passed', 'checks': checks,
              'scope': json.loads((root/'mechanism_replay_inputs.json').read_text())['coverage']}
    (root/'mechanism_reference_verification.json').write_text(json.dumps(report, indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--prepare', action='store_true', help='Extract compact inputs from the retained full archive once')
    parser.add_argument('--verify-reference', action='store_true', help='Check replayed estimands against the supplied reference tables')
    args = parser.parse_args()
    if args.prepare:
        prepare(args.root)
    counts = replay(args.root)
    if args.verify_reference:
        verify_reference(args.root)
    print(json.dumps({'status': 'passed', 'tables': counts}), flush=True)


if __name__ == '__main__':
    main()

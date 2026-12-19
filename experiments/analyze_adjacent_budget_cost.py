"""Pair adjacent-budget accuracy gains with retained homogeneous GPU timings.

This analysis reads frozen outcomes and timings; it runs no model inference and
does not alter any earlier result file or manuscript text.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from analyze_multiseed import paired_hierarchical
from revision_run import atomic_json, sha256
from summarize_revision import dump_csv, interval

BUDGETS = (16, 32, 64, 128, 256)
GENERATOR = 'Llama-3.2-3B-Instruct'


def analyze(source: Path, output: Path):
    frozen = source / 'cost100_analysis_inputs.json.gz'
    manifest = json.loads((source / 'cost100_inputs.json').read_text())
    if sha256(frozen) != manifest['input_sha256']:
        raise ValueError('Frozen cost/accuracy inputs changed')
    with gzip.open(frozen, 'rt') as handle:
        data = json.load(handle)
    ids = sorted(data['accuracy_questions'])
    if len(ids) != 100 or len(set(ids)) != 100 or len(data['generation_seeds']) != 3:
        raise ValueError('Expected the frozen 100-question, three-run sample')
    order = {question: i for i, question in enumerate(data['accuracy_questions'])}
    reorder = [order[question] for question in ids]
    accuracy = {}
    for row in data['accuracy']:
        # Select the unchanged answer indicator used in the manuscript. Retain
        # the original internal field name; do not compare evaluators here.
        if row['indicator'] != 'legacy':
            continue
        values = np.asarray(row['correct'], dtype=float)[reorder]
        if values.shape != (100, 3) or not np.isin(values, [0, 1]).all():
            raise ValueError('Outcome shape or binary-label contract failed')
        key = (row['prm'], row['n'], row['strategy'])
        if key in accuracy:
            raise ValueError('Duplicate accuracy cell')
        accuracy[key] = values
    timing = {}
    models = []
    for stage in data['stages']:
        by_question = defaultdict(list)
        for row in stage['records']:
            if row['physical_gpu'] not in [1, 2, 3] or row['seconds'] <= 0:
                raise ValueError('Unexpected retained timing record')
            by_question[row['n'], row['question_id']].append(row['seconds'])
        for n in BUDGETS:
            if any(len(by_question[n, question]) != 3 for question in ids):
                raise ValueError('Incomplete three-repeat timing cell')
            timing[stage['prm'], n] = np.array([
                np.mean(by_question[n, question]) for question in ids
            ])
        if stage['stage'] == 'scoring':
            models.append(stage['prm'])
    aggregation = data['aggregation_means']

    def total_time(model, n, rule):
        values = timing[GENERATOR, n] + aggregation[f'{n}:{rule}']
        if model != 'generator_only':
            values = values + timing[model, n]
        return values

    levels, adjacent = [], []
    for model in ['generator_only'] + sorted(models):
        for rule in (['majority'] if model == 'generator_only' else ['naive', 'weighted']):
            for n in BUDGETS:
                values = accuracy[model, n, rule]
                cost = total_time(model, n, rule)
                levels.append({
                    'prm': model, 'strategy': rule, 'n': n, 'questions': 100,
                    'generation_runs': 3, 'accuracy': float(values.mean()),
                    'mean_gpu_seconds_per_question': float(cost.mean()),
                })
            for lower, upper in zip(BUDGETS[:-1], BUDGETS[1:]):
                before, after = accuracy[model, lower, rule], accuracy[model, upper, rule]
                gain, gain_low, gain_high = paired_hierarchical(after - before)
                time_before, time_after = total_time(model, lower, rule), total_time(model, upper, rule)
                cost, cost_low, cost_high = interval(time_after - time_before, seed=26110824, repetitions=2000)
                adjacent.append({
                    'prm': model, 'strategy': rule, 'n_from': lower, 'n_to': upper,
                    'questions': 100, 'generation_runs': 3,
                    'accuracy_from': float(before.mean()), 'accuracy_to': float(after.mean()),
                    'accuracy_gain_pp': 100 * gain,
                    'accuracy_ci95_low_pp': 100 * gain_low,
                    'accuracy_ci95_high_pp': 100 * gain_high,
                    'mean_seconds_from': float(time_before.mean()),
                    'mean_seconds_to': float(time_after.mean()),
                    'cost_increment_gpu_seconds': cost,
                    'cost_ci95_low': cost_low, 'cost_ci95_high': cost_high,
                    'time_ratio': float(time_after.mean() / time_before.mean()),
                })
            rows = [row for row in adjacent if row['prm'] == model and row['strategy'] == rule]
            if not np.isclose(sum(row['accuracy_gain_pp'] for row in rows),
                              100 * (accuracy[model, 256, rule] - accuracy[model, 16, rule]).mean()):
                raise ValueError('Adjacent accuracy differences do not telescope')
            if not np.isclose(sum(row['cost_increment_gpu_seconds'] for row in rows),
                              (total_time(model, 256, rule) - total_time(model, 16, rule)).mean()):
                raise ValueError('Adjacent time differences do not telescope')
    with (source / 'cost100_marginal_cost_accuracy.csv').open() as handle:
        reference = [row for row in csv.DictReader(handle) if row['evaluator'] == 'legacy']
    for row in reference:
        model, rule = row['prm'], row['strategy']
        gain = paired_hierarchical(accuracy[model, 256, rule] - accuracy[model, 64, rule])
        cost = interval(total_time(model, 256, rule) - total_time(model, 64, rule), seed=26110824, repetitions=2000)
        old = [float(row[name]) for name in ['accuracy_delta_256_minus_64', 'accuracy_ci95_low', 'accuracy_ci95_high', 'cost_delta_256_minus_64', 'cost_ci95_low', 'cost_ci95_high']]
        if not np.allclose((*gain, *cost), old, rtol=0, atol=1e-12):
            raise ValueError('Existing 64-to-256 estimates changed')
    output.mkdir(parents=True, exist_ok=True)
    dump_csv(output / 'budget_cost_levels.csv', levels)
    dump_csv(output / 'adjacent_budget_cost.csv', adjacent)
    atomic_json(output / 'analysis.json', {
        'status': 'completed', 'questions': 100, 'generation_runs': 3,
        'timing_repeats_per_stage_problem_budget': 3,
        'budgets': BUDGETS, 'adjacent_rows': len(adjacent), 'level_rows': len(levels),
        'source': str(source), 'source_sha256': sha256(frozen),
        'source_marginal_sha256': sha256(source / 'cost100_marginal_cost_accuracy.csv'),
        'code_sha256': sha256(Path(__file__)),
        'preserved_reference_comparisons': len(reference),
        'accuracy_resampling': '2000 paired problem/run bootstrap draws, common indices across comparisons',
        'time_resampling': '2000 paired question bootstrap draws on three-repeat per-question means',
        'interval_scope': 'Pointwise 95% intervals; confidence endpoints are not summed across increments',
        'cost_scope': 'Warm generation plus scoring plus cached aggregation, one RTX5880Ada per request; loading and answer extraction excluded',
        'new_generation_training_or_gpu_inference': False,
        'files': {name: sha256(output / name) for name in ['budget_cost_levels.csv', 'adjacent_budget_cost.csv']},
    })
    print(json.dumps({'rows': len(adjacent), 'levels': len(levels), 'preserved_64_to_256_rows': len(reference)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('experiments/runs/cost'))
    parser.add_argument('--output', type=Path, default=Path('experiments/runs/budget_cost'))
    args = parser.parse_args()
    analyze(args.source, args.output)

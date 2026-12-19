#!/usr/bin/env python3
"""Summarize measured timing and select budgets without inspecting accuracy."""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from analyze_multiseed import paired_hierarchical
from revision_analysis import selected_index
from revision_run import atomic_json, sha256
from summarize_revision import dump_csv, interval


def timing_summary(records, stage, prm):
    grouped = defaultdict(list)
    for row in records:
        grouped[row['n']].append(row)
    summaries = []
    for n, rows in sorted(grouped.items()):
        question = defaultdict(list)
        for row in rows:
            question[row['question_id']].append(row['seconds'])
        qmeans = {q: float(np.mean(v)) for q, v in question.items()}
        mean,low,high=interval([qmeans[q] for q in sorted(qmeans)])
        summaries.append({'stage': stage, 'prm': prm, 'n': n, 'questions': len(question),
                          'timing_repeats': min(len(v) for v in question.values()),
                          'mean_gpu_seconds_per_question': mean,
                          'mean_gpu_seconds_ci95_low':low,'mean_gpu_seconds_ci95_high':high,
                          'median_gpu_seconds_per_question': float(np.median(list(qmeans.values()))),
                          'mean_within_question_repeat_sd':float(np.mean([np.std(v,ddof=1) for v in question.values()])),
                          'question_timing_means': json.dumps(qmeans),
                          'peak_allocated_bytes': max(r['peak_allocated_bytes'] for r in rows),
                          'peak_reserved_bytes': max(r['peak_reserved_bytes'] for r in rows),
                          'sampled_peak_device_used_bytes':max(r.get('sampled_peak_device_used_bytes',0) for r in rows),
                          'mean_logical_input_tokens_per_question':float(np.mean([r.get('logical_input_tokens',r.get('prm_input_tokens',r.get('input_tokens',0))) for r in rows])),
                          'mean_output_tokens_per_question':float(np.mean([r.get('output_tokens',0) for r in rows])) if stage=='generation' else None,
                          'memory_scope':'allocator peaks plus sampled total device memory including model/cache'})
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--remeasure-aggregation', action='store_true',
                        help='Run a new cached CPU-selection benchmark; otherwise retain its measured records.')
    args = parser.parse_args()
    root = args.root
    timing = []
    generation = root/'generation_cost.json'
    gdata = json.loads(generation.read_text()) if generation.exists() else {}
    if gdata.get('status') == 'completed':
        timing += timing_summary(gdata['records'], 'generation', 'Llama-3.2-3B-Instruct')
    scoring = {}
    for path in sorted(root.glob('cost_*.json')):
        data = json.loads(path.read_text())
        if data.get('status') != 'completed' or 'records' not in data:
            continue
        if gdata.get('status') == 'completed' and data['input_sha256'] != gdata['question_input_sha256']:
            raise ValueError('Generation and scorer timing questions differ')
        scoring[data['prm']] = data
        timing += timing_summary(data['records'], 'scoring', data['prm'])

    desired = {r['question_id'] for r in map(json.loads, (root/'cost_math100_questions.jsonl').open())}
    if len(desired)!=100:
        raise ValueError('Matched resource accuracy requires the frozen 100-question subset')
    outcomes = {}
    source = root/'multiseed_outcomes.jsonl'
    if source.exists():
        for row in map(json.loads, source.open()):
            if row['question_id'] in desired and row['aggregate'] == 'last' and row['strategy'] in ['majority', 'naive', 'weighted']:
                outcomes[row['prm'], row['evaluator'], row['n'], row['strategy'], row['seed'], row['question_id']] = row['correct']

    # Aggregation is measured with precomputed answer groups so parsing and
    # symbolic canonicalization are kept separate from selection latency.
    grouping_path = root/'aggregation_inputs.jsonl'
    if grouping_path.exists():
        grouping = [json.loads(line) for line in grouping_path.open()]
    else:
        generation_metadata = json.loads((root/'multiseed_26110301.metadata.json').read_text())
        grouping = []
        for row in map(json.loads, (root/'multiseed_26110301.jsonl').open()):
            if row['question_id'] not in desired:
                continue
            saved = json.loads((root/'multiseed_answer_cache/26110301'/(row['question_id'].replace(':', '_')+'.json')).read_text())
            grouping.append({'question_id': row['question_id'], 'group_ids': saved['group_ids'],
                             'group_first_indices': saved['group_first_indices'],
                             'candidate_hashes': saved['candidate_hashes'],
                             'generation_output_sha256': generation_metadata['output_sha256']})
        grouping_path.write_text(''.join(json.dumps(row)+'\n' for row in grouping))
    if len(grouping) != 100 or {row['question_id'] for row in grouping} != desired:
        raise ValueError('Aggregation input identities differ from the frozen MATH100 subset')
    if any(len(row['group_ids']) != 256 or len(row['candidate_hashes']) != 256 for row in grouping):
        raise ValueError('Cached aggregation inputs must retain all256candidate identities')
    aggregation_path = root/'aggregation_timing.csv'
    if aggregation_path.exists() and not args.remeasure_aggregation:
        aggregates = list(csv.DictReader(aggregation_path.open()))
        for row in aggregates:
            row['n'] = int(row['n']); row['repeats'] = int(row['repeats']); row['seconds'] = float(row['seconds'])
        expected = {(qid,n,strategy) for qid in desired for n in (16,32,64,128,256)
                    for strategy in ('majority','naive','weighted')}
        observed = {(row['question_id'],row['n'],row['strategy']) for row in aggregates}
        if (len(aggregates) != len(expected) or observed != expected or
                any(row['repeats'] != 100 or row['seconds'] <= 0 for row in aggregates)):
            raise ValueError('Retained cached-aggregation timing matrix is incomplete')
    else:
        aggregates = []
        for row in grouping:
            groups = np.asarray(row['group_ids']); first = np.asarray(row['group_first_indices'])
            for n in (16, 32, 64, 128, 256):
                for strategy in ['majority','naive','weighted']:
                    weights=np.ones(n)
                    start=time.perf_counter()
                    for _ in range(100):
                        selected_index(weights, groups[:n], first, strategy)
                    seconds = (time.perf_counter()-start)/100
                    aggregates.append({'question_id': row['question_id'], 'n': n, 'strategy':strategy,'seconds': seconds,
                                       'stage': 'cached_answer_group_aggregation', 'repeats': 100,
                                       'scope':'selection computation on cached answer groups; extraction excluded'})
    dump_csv(root/'aggregation_timing.csv', aggregates)
    dump_csv(root/'cost_timing_summary.csv', timing)

    gmeans = {r['n']: r['mean_gpu_seconds_per_question'] for r in timing if r['stage'] == 'generation'}
    calibration_cost={}
    for row in aggregates:
        calibration_cost.setdefault((row['n'],row['strategy']),[]).append(row['seconds'])
    amean={key:float(np.mean(values)) for key,values in calibration_cost.items()}
    comparisons = []
    for prm, data in scoring.items():
        smeans = {r['n']: r['mean_gpu_seconds_per_question'] for r in timing if r['stage'] == 'scoring' and r['prm'] == prm}
        for majority_n in (32, 64, 128, 256):
            if majority_n not in gmeans:
                continue
            for evaluator in ['legacy', 'strict']:
                for strategy in ['naive', 'weighted']:
                    # Conservatively keep the GPU allocation during measured
                    # cached aggregation as well as generation/scoring.
                    budget = gmeans[majority_n]+amean[majority_n,'majority']
                    choices = [n for n in smeans if n < majority_n and n in gmeans
                               and gmeans[n]+smeans[n]+amean[n,strategy] <= budget]
                    if not choices:
                        continue
                    # The largest feasible discrete N is selected from timing
                    # alone, before inspecting any selected-answer accuracy.
                    n = max(choices)
                    seeds = [s for s in (26110301, 26110302, 26110303)
                             if all((prm, evaluator, n, strategy, s, q) in outcomes and
                                    ('generator_only', evaluator, majority_n, 'majority', s, q) in outcomes for q in desired)]
                    if not seeds:
                        continue
                    questions = sorted(desired)
                    left = np.asarray([[outcomes[prm, evaluator, n, strategy, s, q] for s in seeds] for q in questions])
                    right = np.asarray([[outcomes['generator_only', evaluator, majority_n, 'majority', s, q] for s in seeds] for q in questions])
                    d, lo, hi = paired_hierarchical(left-right)
                    profile={ (r['stage'],r['prm'],r['n']):json.loads(r['question_timing_means']) for r in timing}
                    gq=profile['generation','Llama-3.2-3B-Instruct',n]
                    sq=profile['scoring',prm,n]
                    bq=profile['generation','Llama-3.2-3B-Instruct',majority_n]
                    if set(gq)!=set(sq) or set(gq)!=set(bq):
                        raise ValueError('Matched resource timings must use the same question identities')
                    tq=sorted(gq)
                    cost=np.asarray([gq[q]+sq[q]+amean[n,strategy] for q in tq])
                    baseline=np.asarray([bq[q]+amean[majority_n,'majority'] for q in tq])
                    qdraw=np.random.default_rng(261103).integers(0,len(tq),(2000,len(tq)))
                    fraction=cost[qdraw].mean(1)/baseline[qdraw].mean(1)
                    fraction_low,fraction_high=np.quantile(fraction,[.025,.975])
                    comparisons.append({'prm': prm, 'evaluator': evaluator, 'strategy': strategy,
                                        'prm_n': n, 'majority_n': majority_n, 'accuracy_questions': len(questions),
                                        'generation_seeds': len(seeds), 'prm_accuracy': float(left.mean()),
                                        'majority_accuracy': float(right.mean()), 'accuracy_difference': d,
                                        'ci95_low': lo, 'ci95_high': hi,
                                        'budget_gpu_seconds_per_question': budget,
                                        'prm_gpu_seconds_per_question': gmeans[n]+smeans[n]+amean[n,strategy],
                                        'generation_gpu_seconds_per_question':gmeans[n],
                                        'scoring_gpu_seconds_per_question':smeans[n],
                                        'cached_aggregation_seconds_per_question':amean[n,strategy],
                                        'resource_fraction': (gmeans[n]+smeans[n]+amean[n,strategy])/budget,
                                        'resource_fraction_ci95_low':float(fraction_low),
                                        'resource_fraction_ci95_high':float(fraction_high),
                                        'budget_rule': 'largest smaller N feasible under measured mean one-GPU seconds; timing-only selection',
                                        'timing_scope': 'ten frozen questions with three repeats; accuracy on fixed MATH100 subset containing those ten timing questions',
                                        'status': 'complete_three_seed' if len(seeds) == 3 else 'partial_no_stability_claim'})
    dump_csv(root/'matched_gpu_budget_comparisons.csv', comparisons)
    atomic_json(root/'cost_analysis_metadata.json', {'status': 'completed_current_available_evidence',
        'completed_generation_timing': gdata.get('status') == 'completed', 'completed_scoring_models': list(scoring),
        'timing_rows': len(timing), 'matched_budget_rows': len(comparisons), 'code_sha256': sha256(Path(__file__)),
        'accuracy_questions':len(desired),'timing_repeats':3,'timing_questions':10,
        'aggregation_input_sha256': sha256(grouping_path),
        'aggregation_timing_sha256': sha256(aggregation_path),
        'aggregation_timing_policy': 'retained measured100repeat matrix; --remeasure-aggregation explicitly creates new measurements',
        'limit': 'Measured subset mean costs, with per-question timings supplied; warm resident models and cached answer groups; model loading and answer extraction excluded; no accuracy-dependent N optimization'})
    print(json.dumps({'timing_rows': len(timing), 'matched_budget_rows': len(comparisons)}), flush=True)


if __name__ == '__main__':
    main()

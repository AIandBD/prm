"""Replay fixed-pool and repeated-pool comparisons from saved binary outcomes.

No candidate generation, scoring, training, or manuscript editing is performed.
The preparation step verifies the source artifacts and writes compact inputs;
the default analysis can be replayed with only those inputs, NumPy and SciPy.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest


GROUPS = {
    'Llama-3.1-8B-Instruct': (
        'Llama_PRM800K', 'Llama3.1-8B-PRM-Deepseek-Data',
        'Llama3.1-8B-PRM-Mistral-Data'),
    'Llemma-7B_process_supervision': (
        'llemma_7b_prm_prm800k', 'llemma_7b_prm_metamath'),
    'Qwen2.5-Math-7B-Instruct': (
        'Skywork-o1-Open-PRM-Qwen-2.5-7B',
        'Qwen2.5-Math-7B-PRM800K', 'math-psa', 'Qwen2.5-Math-PRM-7B'),
}
PAIRS = [(group, a, b) for group, names in GROUPS.items()
         for a, b in combinations(names, 2)]
OFFICIAL_PAIR = ('Skywork-o1-Open-PRM-Qwen-2.5-7B',
                 'Qwen2.5-Math-7B-PRM800K_official')
BENCHMARKS = ('math500', 'aime90')
STRATEGIES = ('naive', 'weighted')
REPETITIONS = 2000


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired_interval(values):
    values = np.asarray(values, dtype=float)
    # Same protocol as the existing matched-release intervals.
    draws = np.random.default_rng(261103).integers(
        0, len(values), (REPETITIONS, len(values)))
    return np.quantile(values[draws].mean(axis=1), [.025, .975])


def crossed_interval(values):
    """Resample questions and the shared seed axis, never question-seed cells."""
    rng = np.random.default_rng(26110303)
    questions, seeds = values.shape
    estimates = np.empty(REPETITIONS)
    for i in range(REPETITIONS):
        q = rng.integers(0, questions, questions)
        s = rng.integers(0, seeds, seeds)
        estimates[i] = values[q[:, None], s[None, :]].mean()
    return np.quantile(estimates, [.025, .975])


def clustered_randomization_p(differences):
    """Exact model-label swaps at the question level, keeping all pools together.

    Integer sums across seeds permit exact convolution of the sign distribution.
    The test conditions on the saved pools. It assumes exchangeability of the
    two model labels under the null and does not count seeds as new questions.
    """
    totals = np.asarray(differences, dtype=int).sum(axis=1)
    weights = np.abs(totals[totals != 0])
    if not len(weights):
        return 1.0
    probabilities = np.array([1.0])
    radius = 0
    for weight in weights:
        updated = np.zeros(len(probabilities) + 2 * weight)
        updated[:len(probabilities)] += probabilities / 2
        updated[2 * weight:] += probabilities / 2
        probabilities = updated
        radius += weight
    assert np.isclose(probabilities.sum(), 1.0)
    support = np.arange(-radius, radius + 1)
    return min(1.0, float(probabilities[np.abs(support) >= abs(totals.sum())].sum()))


def prepare(root, output):
    models = {name for names in GROUPS.values() for name in names}
    records = []
    sources = []
    for benchmark in ('math500', 'aime2023', 'aime2024', 'aime2025'):
        path = root / 'analysis' / f'Llama-3.2-3B-Instruct_{benchmark}_outcomes.jsonl'
        metadata = path.with_name(path.name.replace('_outcomes.jsonl', '_metadata.json'))
        meta = json.loads(metadata.read_text())
        assert meta['status'] == 'completed'
        for line in path.open():
            if ('"n": 256' not in line or '"aggregate": "last"' not in line
                    or '"evaluator": "legacy"' not in line):
                continue
            row = json.loads(line)
            if (row['prm'] not in models or row['domain'] != 'native'
                    or row['strategy'] not in STRATEGIES):
                continue
            assert row['ordered_candidates_match_root'] and row['correct'] in (0, 1)
            records.append(dict(benchmark='math500' if benchmark == 'math500' else 'aime90',
                prm=row['prm'], strategy=row['strategy'], question_id=row['question_id'],
                correct=row['correct']))
        sources.append(dict(file=path.relative_to(root).as_posix(), sha256=digest(path),
                            metadata_sha256=digest(metadata)))
    records.sort(key=lambda r: (r['benchmark'], r['prm'], r['strategy'], r['question_id']))
    write_csv(output / 'fixed_pool_outcomes.csv', records)

    path = root / 'multiseed_outcomes.jsonl'
    metadata = json.loads((root / 'multiseed_analysis_metadata.json').read_text())
    assert digest(path) == metadata['outcomes_sha256']
    records = []
    for line in path.open():
        if ('"n": 256' not in line or '"aggregate": "last"' not in line
                or '"evaluator": "legacy"' not in line):
            continue
        row = json.loads(line)
        if (row['prm'] not in OFFICIAL_PAIR or row['domain'] != 'native'
                or row['strategy'] not in STRATEGIES):
            continue
        assert row['correct'] in (0, 1)
        records.append(dict(benchmark='math500' if row['benchmark'] == 'math200_stratified'
                            else 'aime90', prm=row['prm'], strategy=row['strategy'],
                            question_id=row['question_id'], seed=row['seed'],
                            correct=row['correct']))
    records.sort(key=lambda r: (r['benchmark'], r['prm'], r['strategy'], r['question_id'], r['seed']))
    write_csv(output / 'official_pool_outcomes.csv', records)

    input_checks = []
    for seed in (26110301, 26110302, 26110303):
        qpath = root / f'scores_{seed}_QwenPRM800K_official.metadata.json'
        spath = root / (f'scores_{seed}_Skywork7B_cached.metadata.json' if seed == 26110301
                        else f'scores_{seed}_Skywork7B.metadata.json')
        generation = json.loads((root / f'multiseed_{seed}.metadata.json').read_text())
        qwen, skywork = json.loads(qpath.read_text()), json.loads(spath.read_text())
        assert qwen['status'] == skywork['status'] == 'completed'
        assert qwen['input_sha256'] == skywork['input_sha256'] == generation['output_sha256']
        assert qwen['questions_completed'] == skywork['questions_completed'] == 290
        input_checks.append(dict(seed=seed, candidate_pool_sha256=generation['output_sha256'],
            qwen_score_sha256=qwen['output_sha256'], skywork_score_sha256=skywork['output_sha256'],
            aligned_questions=290))
    # Preserve the established five-pair results for explicit numerical checks.
    previous = [r for r in csv.DictReader((root/'paired_comparisons.csv').open())
        if r['comparison'] == 'matched_released_pair'
        and r['generator'] == 'Llama-3.2-3B-Instruct'
        and r['benchmark'] in BENCHMARKS and r['evaluator'] == 'legacy'
        and r['n'] == '256' and r['aggregate_a'] == r['aggregate_b'] == 'last'
        and r['strategy_a'] == r['strategy_b'] and r['strategy_a'] in STRATEGIES]
    assert len(previous) == 20
    write_csv(output / 'previous_fixed_comparisons.csv', previous)
    manifest = dict(status='prepared_from_completed_outcomes',
        original_fixed_pool_sources=sources, repeated_pool_source_sha256=digest(path),
        paired_pool_identity_checks=input_checks, base_groups=GROUPS,
        scoring='Fixed pools: documented original adapters; repeated Qwen pools: official binary process head.',
        selection='Llama 3B generator, N=256, last-step aggregation, manuscript answer rule.',
        inputs={name: digest(output/name) for name in (
            'fixed_pool_outcomes.csv', 'official_pool_outcomes.csv', 'previous_fixed_comparisons.csv')})
    (output / 'input_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')


def analyze(output):
    manifest = json.loads((output/'input_manifest.json').read_text())
    for name, expected in manifest['inputs'].items():
        assert digest(output/name) == expected, name
    fixed = defaultdict(dict)
    for row in csv.DictReader((output/'fixed_pool_outcomes.csv').open()):
        key = (row['benchmark'], row['prm'], row['strategy'])
        assert row['question_id'] not in fixed[key]
        fixed[key][row['question_id']] = int(row['correct'])
    results = []
    for benchmark in BENCHMARKS:
        for group, a, b in PAIRS:
            for strategy in STRATEGIES:
                left, right = fixed[benchmark,a,strategy], fixed[benchmark,b,strategy]
                assert set(left) == set(right)
                ids = sorted(left)
                assert len(ids) == (500 if benchmark == 'math500' else 90)
                x = np.array([left[q] for q in ids]); y = np.array([right[q] for q in ids])
                difference = x-y
                low, high = paired_interval(difference)
                wins = int(np.sum(difference == 1)); losses = int(np.sum(difference == -1))
                p = float(binomtest(wins, wins+losses, .5).pvalue) if wins+losses else 1.
                results.append(dict(benchmark=benchmark, group=group, prm_a=a, prm_b=b,
                    strategy=strategy, questions=len(ids), n=256, accuracy_a=float(x.mean()),
                    accuracy_b=float(y.mean()), difference_pp=100*float(difference.mean()),
                    ci95_low_pp=100*low, ci95_high_pp=100*high, wins_a=wins, wins_b=losses,
                    mcnemar_exact_p=p))
    bykey = {(r['benchmark'], r['prm_a'], r['prm_b'], r['strategy']): r for r in results}
    checks = 0
    for old in csv.DictReader((output/'previous_fixed_comparisons.csv').open()):
        new = bykey[old['benchmark'],old['prm_a'],old['prm_b'],old['strategy_a']]
        for name in ('accuracy_a', 'accuracy_b', 'mcnemar_exact_p'):
            assert np.isclose(new[name], float(old[name]), atol=1e-12, rtol=0)
        for new_name, old_name in [('difference_pp','difference'),
                ('ci95_low_pp','ci95_low'), ('ci95_high_pp','ci95_high')]:
            assert np.isclose(new[new_name], 100*float(old[old_name]), atol=1e-12, rtol=0)
        checks += 1
    write_csv(output/'fixed_pool_comparisons.csv', results)

    repeated = defaultdict(dict)
    for row in csv.DictReader((output/'official_pool_outcomes.csv').open()):
        key = (row['benchmark'], row['prm'], row['strategy'])
        identity = row['question_id'], int(row['seed'])
        assert identity not in repeated[key]
        repeated[key][identity] = int(row['correct'])
    official = []
    for benchmark in BENCHMARKS:
        for strategy in STRATEGIES:
            a, b = OFFICIAL_PAIR
            left, right = repeated[benchmark,a,strategy], repeated[benchmark,b,strategy]
            assert set(left) == set(right)
            ids = sorted({q for q,s in left}); seeds = sorted({s for q,s in left})
            assert len(ids) == (200 if benchmark == 'math500' else 90)
            assert len(seeds) == 3 and len(left) == len(ids)*3
            x = np.array([[left[q,s] for s in seeds] for q in ids])
            y = np.array([[right[q,s] for s in seeds] for q in ids])
            difference = x-y
            low, high = crossed_interval(difference)
            official.append(dict(benchmark=benchmark,prm_a=a,prm_b=b,strategy=strategy,
                questions=len(ids),seeds=3,n=256,accuracy_a=float(x.mean()),accuracy_b=float(y.mean()),
                difference_pp=100*float(difference.mean()),ci95_low_pp=100*low,ci95_high_pp=100*high,
                paired_question_randomization_p=clustered_randomization_p(difference)))
    write_csv(output/'official_pool_comparisons.csv',official)
    report = dict(status='completed', fixed_model_pairs=len(PAIRS),fixed_comparisons=len(results),
        official_comparisons=len(official), unchanged_prior_fixed_comparisons=checks,
        new_gpu_inference_or_training=False,bootstrap_repetitions=REPETITIONS,
        fixed_test='Two-sided exact McNemar; unadjusted per-comparison diagnostic.',
        official_test='Exact paired model-label randomization at question level, all seed outcomes swapped together; unadjusted per-comparison diagnostic, conditional on saved pools.',
        official_ci='Pointwise crossed question/seed bootstrap; the shared seed axis is resampled jointly.',
        fixed_ci='Pointwise paired question bootstrap, sorted question identities; original protocol retained.',
        inputs=manifest['inputs'],code_sha256=digest(Path(__file__)),
        outputs={name:digest(output/name) for name in ('fixed_pool_comparisons.csv','official_pool_comparisons.csv')})
    (output/'analysis.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(fixed=results,official=official,checks=checks),indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-from', type=Path)
    parser.add_argument('--output', type=Path, default=Path('experiments/runs/matched_supervision'))
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if args.prepare_from:
        prepare(args.prepare_from,args.output)
    analyze(args.output)

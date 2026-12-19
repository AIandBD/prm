#!/usr/bin/env python3
"""Additional direct human-step diagnostics from already-scored chains."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score

from revision_run import atomic_json, sha256
from summarize_revision import dump_csv, interval


def ece(x, y):
    bins = np.minimum(9, (x*10).astype(int))
    return float(np.abs(np.bincount(bins, weights=x-y, minlength=10)).sum()/len(x))


def predict_first(row, threshold):
    return next((i for i, score in enumerate(row['scores']) if score < threshold), -1)


def verification_threshold(scores, labels):
    """Maximize error F1 on development steps, respecting tied scores."""
    order = np.argsort(scores, kind='stable')
    ordered = scores[order]
    invalid = 1-labels[order]
    ends = np.flatnonzero(np.r_[ordered[1:] != ordered[:-1], True])
    tp = np.r_[0, np.cumsum(invalid)[ends]]
    fp = np.r_[0, (ends+1)-np.cumsum(invalid)[ends]]
    thresholds = np.r_[float(ordered[0]), np.nextafter(ordered[ends].astype(float), np.inf)]
    values = np.divide(2*tp, invalid.sum()+tp+fp,
                       out=np.zeros(len(tp), dtype=float), where=(invalid.sum()+tp+fp)>0)
    # The first maximum is the lowest threshold, hence the fewest flagged
    # steps, when multiple thresholds give the same development F1.
    index = int(np.argmax(values))
    return float(thresholds[index]), float(values[index])


def verification_intervals(grouped, threshold):
    """Problem-clustered intervals for test micro F1 and balanced accuracy."""
    counts = []
    for question in sorted(grouped):
        rows = grouped[question]
        scores = np.asarray([s for row in rows for s in row['scores'][:len(row['step_labels'])]])
        invalid = np.asarray([y < 0 for row in rows for y in row['step_labels']])
        predicted = scores < threshold
        counts.append([np.sum(predicted & invalid), np.sum(predicted & ~invalid),
                       np.sum(~predicted & invalid), np.sum(~predicted & ~invalid)])
    counts = np.asarray(counts)
    rng = np.random.default_rng(261103)
    draws = rng.integers(0, len(counts), (2000, len(counts)))
    tp, fp, fn, tn = counts[draws].sum(1).T
    f1 = np.divide(2*tp, 2*tp+fp+fn, out=np.zeros(len(tp), dtype=float), where=(2*tp+fp+fn)>0)
    balanced = .5*(tp/(tp+fn)+tn/(tn+fp))
    return np.quantile(f1, [.025, .975]), np.quantile(balanced, [.025, .975])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    args = p.parse_args()
    root = args.root
    excluded = {''.join(x['question'].split()) for x in
                json.loads((root/'prm800k_training_overlap.json').read_text()).get('confirmed_duplicate_questions', [])}
    dev_test = {}
    rows_out = []
    correctness_baselines = []
    calibration_bins = []
    for path in sorted(root.glob('process_*.jsonl')):
        if 'pilot' in path.stem or path.stem.startswith('process_control_'):
            continue
        meta = path.with_suffix('.metadata.json')
        if not meta.exists() or json.loads(meta.read_text()).get('status') != 'completed':
            continue
        rows = [r for r in map(json.loads, path.open()) if ''.join(r['question'].split()) not in excluded]
        prm = rows[0]['prm']
        if prm == 'PURE_PRM_7B':
            rows = [dict(r, scores=[(float(s)+1)/2 for s in r['scores']]) for r in rows]
        dev = [r for r in rows if r['split'] == 'development']
        test = [r for r in rows if r['split'] == 'test']
        grouped = defaultdict(list)
        for row in test:
            grouped[row['question']].append(row)
        def objective(t):
            byq = defaultdict(list)
            for row in dev:
                byq[row['question']].append(predict_first(row, t) == row['first_error'])
            return float(np.mean([np.mean(v) for v in byq.values()]))
        threshold = float(max(np.linspace(.05, .95, 19), key=objective))
        x = np.asarray([s for r in test for s in r['scores'][:len(r['step_labels'])]])
        labels = np.asarray([y for r in test for y in r['step_labels']])
        y = (labels >= 0).astype(int)
        dx = np.asarray([s for r in dev for s in r['scores'][:len(r['step_labels'])]])
        dy = np.asarray([int(y >= 0) for r in dev for y in r['step_labels']])
        if np.any((x < 0) | (x > 1)):
            raise ValueError('Process probability range invalid')
        step_threshold, development_error_f1 = verification_threshold(dx, dy)
        f1_ci, balanced_ci = verification_intervals(grouped, step_threshold)
        invalid_predicted = x < step_threshold
        invalid = 1-y
        tp = int(np.sum(invalid_predicted & (invalid == 1)))
        fp = int(np.sum(invalid_predicted & (invalid == 0)))
        transform = lambda scores: np.log(np.clip(scores, 1e-6, 1-1e-6)/(1-np.clip(scores, 1e-6, 1-1e-6))).reshape(-1, 1)
        fitted = LogisticRegression(C=1., max_iter=500, tol=1e-8).fit(transform(dx), dy)
        cx = fitted.predict_proba(transform(x))[:, 1]
        differences = []
        for q, rs in grouped.items():
            qx = np.asarray([s for r in rs for s in r['scores'][:len(r['step_labels'])]])
            qy = np.asarray([int(y >= 0) for r in rs for y in r['step_labels']])
            qp = fitted.predict_proba(transform(qx))[:, 1]
            differences.append(float(np.mean((qp-qy)**2)-np.mean((qx-qy)**2)))
        bd, lo, hi = interval(differences)
        known = labels != 0
        metrics = {
            'prm': prm, 'test_questions': len(grouped), 'test_steps': len(y), 'threshold': threshold,
            'threshold_objective': 'development question-macro exact first-error localization; not step classification F1',
            'step_accuracy': float(np.mean((x >= threshold) == y)),
            'step_balanced_accuracy': float(balanced_accuracy_score(y, x >= threshold)),
            'error_f1': float(f1_score(1-y, x < threshold)),
            'valid_f1': float(f1_score(y, x >= threshold)),
            'verification_threshold': step_threshold,
            'verification_threshold_objective': 'maximum error F1 over unique development scores; ties grouped; lowest threshold at tied maximum',
            'verification_development_error_f1': development_error_f1,
            'verification_error_f1': float(f1_score(invalid, invalid_predicted)),
            'verification_error_f1_ci95_low': float(f1_ci[0]),
            'verification_error_f1_ci95_high': float(f1_ci[1]),
            'verification_balanced_accuracy': float(balanced_accuracy_score(y, ~invalid_predicted)),
            'verification_balanced_accuracy_ci95_low': float(balanced_ci[0]),
            'verification_balanced_accuracy_ci95_high': float(balanced_ci[1]),
            'verification_error_precision': tp/(tp+fp) if tp+fp else 0.,
            'verification_error_recall': tp/invalid.sum(),
            'always_valid_accuracy': float(y.mean()),
            'always_valid_brier': float(1-y.mean()),
            'development_prevalence_brier': float(np.mean((float(dy.mean())-y)**2)),
            'raw_brier': float(np.mean((x-y)**2)), 'raw_ece': ece(x, y),
            'development_platt_brier': float(np.mean((cx-y)**2)), 'development_platt_ece': ece(cx, y),
            'question_macro_brier_change': bd, 'brier_change_ci95_low': lo, 'brier_change_ci95_high': hi,
            'platt_slope': float(fitted.coef_[0, 0]), 'platt_intercept': float(fitted.intercept_[0]),
            'neutral_zero_labeled_steps': int((labels == 0).sum()),
            'exclusion_of_neutral_zero_step_auc': float(roc_auc_score(y[known], x[known])),
            'exclusion_of_neutral_zero_error_auprc': float(average_precision_score(1-y[known], -x[known])),
            'calibration_protocol': 'fit on development questions only; test labels never fit; probabilities at explicitly human-labeled prefix steps',
        }
        rows_out.append(metrics)
        for method, probabilities in [('raw', x), ('development_platt', cx)]:
            bin_ids = np.minimum(9, (probabilities*10).astype(int))
            for bin_index in range(10):
                selected = bin_ids == bin_index
                calibration_bins.append({'prm': prm, 'method': method, 'bin': bin_index,
                    'bin_low': bin_index/10, 'bin_high': (bin_index+1)/10,
                    'test_steps': int(selected.sum()),
                    'mean_valid_probability': float(probabilities[selected].mean()) if selected.any() else None,
                    'observed_valid_fraction': float(y[selected].mean()) if selected.any() else None,
                    'score_sum': float(probabilities[selected].sum()), 'valid_labels': int(y[selected].sum()),
                    'scope': 'explicit human-label prefix; calibration fitted on development questions only'})
        # Threshold-free first-error ranking among the explicitly annotated
        # prefix. No labels are assigned to the later generated continuation.
        wrong=[r for r in test if r['first_error']>=0]
        grouped_wrong=defaultdict(list)
        for r in wrong:
            values=np.asarray(r['scores'][:len(r['step_labels'])])
            error=r['first_error'];below=int(np.sum(values<values[error]));tied=int(np.sum(values==values[error]))
            grouped_wrong[r['question']].append({
                'top1':float(error==int(np.argmin(values))),
                'tie_adjusted_top1':1./tied if below==0 else 0.,
                'reciprocal_rank':float(np.mean([1./k for k in range(below+1,below+tied+1)])),
                'random_top1':1./len(values),
                'error_at_first_step':float(error==0),
                'error_at_last_labeled_step':float(error==len(values)-1)})
        for key in ['top1','tie_adjusted_top1','reciprocal_rank','random_top1','error_at_first_step','error_at_last_labeled_step']:
            v=[np.mean([x[key] for x in rs]) for rs in grouped_wrong.values()]
            mean,low,high=interval(v)
            metrics['annotated_prefix_error_rank_'+key]=mean
            metrics['annotated_prefix_error_rank_'+key+'_ci95_low']=low
            metrics['annotated_prefix_error_rank_'+key+'_ci95_high']=high
        metrics['annotated_prefix_error_rank_questions']=len(grouped_wrong)
        metrics['annotated_prefix_error_rank_chains']=len(wrong)
        ranked_differences=[np.mean([x['tie_adjusted_top1']-x['random_top1'] for x in rs]) for rs in grouped_wrong.values()]
        d,low,high=interval(ranked_differences)
        metrics['error_rank_top1_minus_random']=d
        metrics['error_rank_top1_minus_random_ci95_low']=low
        metrics['error_rank_top1_minus_random_ci95_high']=high
        metrics['annotated_prefix_error_rank_scope']='relative rank of first error against preceding labeled valid steps; label coverage ends at first error'
        full_rank=defaultdict(list)
        for r in wrong:
            values=np.asarray(r['scores']);error=r['first_error']
            below=int(np.sum(values<values[error]));tied=int(np.sum(values==values[error]))
            full_rank[r['question']].append({'top1':float(error==int(np.argmin(values))),
                'tie_adjusted_top1':1./tied if below==0 else 0.,
                'reciprocal_rank':float(np.mean([1./k for k in range(below+1,below+tied+1)])),
                'random_top1':1./len(values),'always_first_step':float(error==0),'always_last_step':float(error==len(values)-1)})
        for key in ['top1','tie_adjusted_top1','reciprocal_rank','random_top1','always_first_step','always_last_step']:
            mean,low,high=interval([np.mean([x[key] for x in rs]) for rs in full_rank.values()])
            metrics['full_chain_first_error_rank_'+key]=mean
            metrics['full_chain_first_error_rank_'+key+'_ci95_low']=low
            metrics['full_chain_first_error_rank_'+key+'_ci95_high']=high
        d,low,high=interval([np.mean([x['tie_adjusted_top1']-x['random_top1'] for x in rs]) for rs in full_rank.values()])
        metrics['full_chain_first_error_top1_minus_random']=d
        metrics['full_chain_first_error_top1_minus_random_ci95_low']=low
        metrics['full_chain_first_error_top1_minus_random_ci95_high']=high
        metrics['full_chain_first_error_rank_scope']='known first error index versus minimum score in full chain; later steps remain unlabeled for binary verification'
        qs = sorted(grouped)
        localization = {q: float(np.mean([predict_first(r, threshold) == r['first_error'] for r in grouped[q]])) for q in qs}
        dev_test[prm] = {'localization': localization, 'rows': grouped}
        for baseline in ['always_all_correct', 'always_error_at_first_step']:
            values = [localization[q]-np.mean([r['first_error'] == (-1 if baseline == 'always_all_correct' else 0) for r in grouped[q]]) for q in qs]
            d, low, high = interval(values)
            correctness_baselines.append({'prm': prm, 'comparison': 'exact_first_error_minus_'+baseline, 'questions': len(qs),
                                          'difference': d, 'ci95_low': low, 'ci95_high': high})
        print('direct process diagnostics '+prm, flush=True)
    dump_csv(root/'direct_process_diagnostics.csv', rows_out)
    dump_csv(root/'process_localization_baseline_comparisons.csv', correctness_baselines)
    dump_csv(root/'process_reliability_bins.csv', calibration_bins)

    # Descriptive relation of direct-process quality to candidate selection.
    summary = root/'process_summary.csv'
    ranking = root/'candidate_ranking_summary.csv'
    relation = []
    if summary.exists() and ranking.exists():
        import csv
        ps = {r['prm']: r for r in csv.DictReader(summary.open()) if not r['prm'].startswith('control_')}
        groups = defaultdict(list)
        for row in csv.DictReader(ranking.open()):
            if row['generator'] != 'Llama-3.2-3B-Instruct' or row['aggregate'] != 'last' or row['n'] != '256' or row['evaluator'] != 'legacy' or row['domain'] not in ['native', 'pure_probability']:
                continue
            # Archived Qwen scores come from an LM-vocabulary +/- adapter,
            # whereas direct human-step evaluation uses the released binary
            # process head. Correlating these two different heads would not
            # isolate how one process scorer transfers to answer selection.
            if row['prm'].startswith('Qwen2.5-Math-'):
                continue
            if row['domain'] != ('pure_probability' if row['prm']=='PURE_PRM_7B' else 'native'):
                continue
            if row['prm'] not in ps or not row['mean_question_auc']:
                continue
            groups[row['benchmark']].append(row)
        for benchmark, rs in groups.items():
            process_auc = [float(ps[r['prm']]['labeled_step_auc']) for r in rs]
            outcome_auc = [float(r['mean_question_auc']) for r in rs]
            if len(rs) >= 4:
                rho, _ = spearmanr(process_auc, outcome_auc)
                tau, _ = kendalltau(process_auc, outcome_auc)
                relation.append({'generator': 'Llama-3.2-3B-Instruct', 'benchmark': benchmark,
                                 'prms': len(rs), 'models': json.dumps([r['prm'] for r in rs]),
                                 'process_auc_vs_outcome_auc_spearman': float(rho),
                                 'process_auc_vs_outcome_auc_kendall': float(tau),
                                 'scope': 'descriptive across released checkpoints with the same reward-head semantics; released human-step inputs and historical candidate inputs retained; historical Qwen LM-head adapters excluded',
                                 'excluded_interfaces': 'Qwen2.5-Math-PRM-7B and Qwen2.5-Math-7B-PRM800K historical LM head versus official process head'})
    dump_csv(root/'process_outcome_relation.csv', relation)
    atomic_json(root/'process_diagnostics_metadata.json', {'status': 'completed_current_available_evidence',
        'models': len(rows_out), 'relations': len(relation), 'code_sha256': sha256(Path(__file__)),
        'label_rule': '-1 invalid; 0,+1 valid; exclusion of0 is sensitivity only',
        'calibration_rule': 'development/test problem-disjoint; no new inference',
        'verification_threshold_rule': 'maximize error F1 on development steps only; ties grouped',
        'verification_interval_rule': '2000 problem-clustered test bootstrap draws at fixed development threshold'})


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Combine verified per-question artifacts without rerunning generation/scoring."""
from __future__ import annotations
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score,roc_auc_score,confusion_matrix

BASE=Path(__file__).resolve().parent
ROOT=BASE/'runs/main'


def dump_csv(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def interval(values,seed=261103,repetitions=2000):
    values=np.asarray(values,dtype=float)
    rng=np.random.default_rng(seed)
    draws=rng.integers(0,len(values),(repetitions,len(values)))
    means=values[draws].mean(axis=1)
    return float(values.mean()),float(np.quantile(means,.025)),float(np.quantile(means,.975))


def artifact_ready(path):
    meta=path.with_suffix('.metadata.json')
    return meta.exists() and json.loads(meta.read_text()).get('status')=='completed'


def process_summary():
    result=[]
    for path in ROOT.glob('process_*.jsonl'):
        # The released-model table has one row per checkpoint. Matched control
        # checkpoints, including older BF16 sensitivity outputs, are analyzed
        # separately at the declared common inference precision.
        if 'pilot' in path.name or path.stem.startswith('process_control_') or not artifact_ready(path):continue
        rows=[json.loads(line) for line in path.open()]
        score_transform='native probability'
        if rows and rows[0]['prm']=='PURE_PRM_7B':
            # PURE stores p(valid)-p(invalid); the two-class probabilities
            # sum to one. Preserve raw artifacts and transform for calibration
            # and threshold development on the common probability scale.
            rows=[dict(r,scores=[(float(s)+1.)/2. for s in r['scores']]) for r in rows]
            score_transform='p(valid)=(native signed reward+1)/2'
        if any(not 0.<=float(s)<=1. for row in rows for s in row['scores']):
            raise ValueError('Process calibration requires validated probabilities: '+path.name)
        overlap_path=ROOT/'prm800k_training_overlap.json'
        excluded=set()
        if overlap_path.exists():
            excluded={''.join(r['question'].split()) for r in json.loads(overlap_path.read_text()).get('confirmed_duplicate_questions',[])}
        all_chains=len(rows)
        rows=[r for r in rows if ''.join(r['question'].split()) not in excluded]
        dev=[r for r in rows if r['split']=='development'];test=[r for r in rows if r['split']=='test']
        thresholds=np.linspace(0.05,0.95,19)
        def predicted(scores,t):return next((i for i,x in enumerate(scores) if x<t),-1)
        def localization(rows,t):return np.mean([predicted(row['scores'],t)==row['first_error'] for row in rows]) if rows else np.nan
        def macro_localization(rows,t):
            grouped=defaultdict(list)
            for row in rows:grouped[row['question']].append(predicted(row['scores'],t)==row['first_error'])
            return float(np.mean([np.mean(v) for v in grouped.values()]))
        threshold=float(max(thresholds,key=lambda t:macro_localization(dev,t)))
        by_question=defaultdict(list)
        scores=[];labels=[]
        for row in test:
            by_question[row['question']].append(row)
            for score,label in zip(row['scores'],row['step_labels']):scores.append(score);labels.append(int(label>=0))
        scores=np.asarray(scores);labels=np.asarray(labels)
        npos=labels.sum();nneg=len(labels)-npos
        ranks=rankdata(scores)
        auc=float((ranks[labels.astype(bool)].sum()-npos*(npos+1)/2)/(npos*nneg)) if npos and nneg else None
        accuracy=[np.mean([predicted(row['scores'],threshold)==row['first_error'] for row in question_rows]) for question_rows in by_question.values()]
        mean,low,high=interval(accuracy)
        ece_bins=np.minimum(9,(scores*10).astype(int))
        ece=sum(abs(scores[ece_bins==b].mean()-labels[ece_bins==b].mean())*np.mean(ece_bins==b) for b in range(10) if np.any(ece_bins==b)) if np.all((scores>=0)&(scores<=1)) else None
        bad=[r for r in test if r['first_error']>=0];good=[r for r in test if r['first_error']==-1]
        summaries=[]
        ordered_questions=sorted(by_question)
        question_arrays={q:(np.asarray([s for row in by_question[q] for s in row['scores'][:len(row['step_labels'])]]),
                           np.asarray([int(v>=0) for row in by_question[q] for v in row['step_labels']])) for q in ordered_questions}
        rng=np.random.default_rng(261103)
        for _ in range(1000):
            draw=rng.integers(0,len(ordered_questions),len(ordered_questions))
            selected=[question_arrays[ordered_questions[i]] for i in draw]
            xs=np.concatenate([v[0] for v in selected]);ys=np.concatenate([v[1] for v in selected])
            bins=np.minimum(9,(np.clip(xs,0,1)*10).astype(int))
            summaries.append([roc_auc_score(ys,xs),average_precision_score(ys,xs),average_precision_score(1-ys,-xs),
                float(np.mean((xs-ys)**2)),float(np.abs(np.bincount(bins,weights=xs-ys,minlength=10)).sum()/len(xs))])
        cis=np.quantile(summaries,[.025,.975],axis=0)
        metrics={'labeled_step_auc':auc,'labeled_step_auprc_valid':float(average_precision_score(labels,scores)),
            'labeled_step_auprc_error':float(average_precision_score(1-labels,-scores)),
            'labeled_step_brier':float(np.mean((scores-labels)**2)),'labeled_step_ece':ece}
        for i,key in enumerate(list(metrics)):metrics[key+'_ci95_low']=float(cis[0,i]);metrics[key+'_ci95_high']=float(cis[1,i])
        details={'prm':rows[0]['prm'],'source':'PRM800K phase2_test','test_questions':len(by_question),'test_chains':len(test),'development_questions':len({r['question'] for r in dev}),'development_chains':len(dev),'labeled_steps':len(scores),'public_training_overlap_excluded_chains':all_chains-len(rows),'threshold':threshold,'threshold_objective':'development question-macro exact localization,19 fixed thresholds .05-.95','macro_question_localization':mean,'localization_ci95_low':low,'localization_ci95_high':high,'chain_localization_accuracy':float(localization(test,threshold)),'incorrect_chain_exact_first_error':float(localization(bad,threshold)),'correct_chain_recognition':float(localization(good,threshold)),'valid_step_fraction':float(labels.mean()),'error_step_fraction':float(1-labels.mean()),'incorrect_chains':len(bad),'all_correct_chains':len(good),'status':'completed','score_transform':score_transform,'calibration_scope':'human-labeled prefix including first error; subsequent unlabelled steps excluded',**metrics}
        details['step_confusion_TN_FP_FN_TP']=json.dumps(confusion_matrix(labels,scores>=threshold,labels=[0,1]).ravel().tolist())
        result.append(details)
    dump_csv(ROOT/'process_summary.csv',result)
    return result


def archive_summary():
    analysis=ROOT/'analysis'
    result=[];controls=[];calibration=[]
    pooled=defaultdict(list);weighted=defaultdict(list);diagnostics=defaultdict(list)
    for path in analysis.glob('*_summary.csv'):
        metadata=path.with_name(path.name.replace('_summary.csv','_metadata.json'))
        if not metadata.exists() or json.loads(metadata.read_text()).get('status')!='completed':continue
        rows=list(csv.DictReader(path.open()))
        result.extend(rows)
    for path in analysis.glob('*_outcomes.jsonl'):
        metadata=path.with_name(path.name.replace('_outcomes.jsonl','_metadata.json'))
        if not metadata.exists() or json.loads(metadata.read_text()).get('status')!='completed':continue
        if '_aime' in path.stem:
            for line in path.open():
                r=json.loads(line)
                key=(r['generator'],r['prm'],r['domain'],r['n'],r['aggregate'],r['strategy'],r['evaluator'])
                pooled[key].append(r)
    for key,rows in pooled.items():
        values=[r['correct'] for r in rows]
        mean,low,high=interval(values)
        by_year=defaultdict(list)
        for r in rows:by_year[r['benchmark']].append(r['correct'])
        leave_one=[np.mean([r['correct'] for r in rows if r['benchmark']!=year]) for year in by_year]
        result.append(dict(zip(['generator','prm','domain','n','aggregate','strategy','evaluator'],key),benchmark='aime90',questions=len(rows),accuracy=mean,ci95_low=low,ci95_high=high,leave_one_year_low=min(leave_one),leave_one_year_high=max(leave_one),mean_question_auc=float(np.mean([r['auc'] for r in rows if r['auc'] is not None])) if any(r['auc'] is not None for r in rows) else None))
    for path in analysis.glob('*_weighted_controls.csv'):
        metadata=path.with_name(path.name.replace('_weighted_controls.csv','_metadata.json'))
        if not metadata.exists() or json.loads(metadata.read_text()).get('status')!='completed':continue
        for r in csv.DictReader(path.open()):
            if r.get('ordered_candidates_match_root')=='False':continue
            key=(r['generator'],r['benchmark'],r['prm'],r['domain'],r['evaluator'])
            weighted[key].append(r)
    for key,rows in weighted.items():
        for baseline in ['majority_correct','group_mean_correct','token_normalized_correct','permutation_mean_correct','length_permutation_mean_correct']:
            values=[float(r['raw_correct'])-float(r[baseline]) for r in rows]
            mean,low,high=interval(values)
            controls.append(dict(zip(['generator','benchmark','prm','domain','evaluator'],key),comparison='raw_minus_'+baseline,questions=len(rows),difference=mean,ci95_low=low,ci95_high=high))
    for path in analysis.glob('*_calibration_questions.jsonl'):
        metadata=path.with_name(path.name.replace('_calibration_questions.jsonl','_metadata.json'))
        if not metadata.exists() or json.loads(metadata.read_text()).get('status')!='completed':continue
        for line in path.open():
            r=json.loads(line);key=(r['generator'],r['benchmark'],r['prm'],r['domain'],r['evaluator']);diagnostics[key].append(r)
    for key,rows in diagnostics.items():
        count=np.sum([r['bins_count'] for r in rows],axis=0);score=np.sum([r['bins_score_sum'] for r in rows],axis=0);correct=np.sum([r['bins_correct_sum'] for r in rows],axis=0)
        ece=float(np.abs(score-correct).sum()/count.sum())
        mean,low,high=interval([r['brier'] for r in rows])
        calibration.append(dict(zip(['generator','benchmark','prm','domain','evaluator'],key),questions=len(rows),candidates=int(count.sum()),brier=mean,brier_ci95_low=low,brier_ci95_high=high,ece=ece))
    dump_csv(ROOT/'archive_aggregation_summary.csv',result)
    dump_csv(ROOT/'weighted_control_summary.csv',controls)
    dump_csv(ROOT/'outcome_calibration_summary.csv',calibration)
    return len(result),len(controls),len(calibration)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--process-only',action='store_true');args=parser.parse_args()
    process=process_summary()
    archive=None if args.process_only else archive_summary()
    print(json.dumps({'completed_process_models':len(process),'archive_summary_rows':archive},ensure_ascii=False),flush=True)


if __name__=='__main__':main()

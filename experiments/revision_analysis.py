#!/usr/bin/env python3
"""One CPU pass for archive identity, baselines, aggregates, calibration and controls.

Answers are extracted/canonicalized once per question, then reused by all PRMs,
all N, all aggregates, length strata, permutations and paired statistics.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import os
import re
import signal
import sys
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'search_local/src'))
from archive_io import iter_records
from sal.utils.qwen_math_parser import extract_answer,strip_string,math_equal
from sal.utils.math import memoized_canonical_form

BUDGETS=(1,2,4,8,16,32,64,128,256)
AGGREGATES=('last','min','max','product','mean','geometric_mean')


def stable_id(benchmark,problem):
    return benchmark+':'+hashlib.sha256(problem.encode()).hexdigest()[:20]


def normalized_identity(text):
    return '\n'.join(line.rstrip() for line in text.splitlines() if line.strip()).strip()


def reference_text(reference):
    return ''.join(str(reference).split('####')[-1].split())


def legacy_correct(prediction,reference):
    # Preserve the historical strip(characters) wrapper behavior explicitly.
    return int(('\\boxed{'+prediction+'}').strip('\\boxed{()}') in reference_text(reference))


def strict_correct(prediction,reference,benchmark):
    if not prediction:return 0
    ref=strip_string(str(reference).split('####')[-1])
    pred=strip_string(prediction)
    if benchmark.startswith('aime'):
        def integer(value):
            value=value.replace('^{\\circ}','').replace('^\\circ','').replace('°','')
            if not re.fullmatch(r'[+-]?\d+',value):return None
            # Exact signed-integer equality does not require constructing a
            # Python integer, including for arbitrarily long extracted text.
            digits=''.join(str(unicodedata.decimal(char)) for char in value.lstrip('+-'))
            digits=digits.lstrip('0') or '0'
            return ('-' if value.startswith('-') and digits!='0' else '')+digits
        a,b=integer(pred),integer(ref)
        return int(a is not None and b is not None and a==b)
    if pred==ref:return 1
    try:
        signal.setitimer(signal.ITIMER_REAL,0.4)
        return int(math_equal(pred,ref,include_percentage=False,is_close=False,timeout=False))
    except (Exception,TimeoutError):return 0
    finally:signal.setitimer(signal.ITIMER_REAL,0)


def timeout_handler(signum,frame):raise TimeoutError('symbolic equivalence budget')


def question_answers(row,benchmark,cache_path):
    raw=row['completions']
    hashes=[hashlib.sha256(normalized_identity(text).encode()).hexdigest() for text in raw]
    if cache_path.exists():
        saved=json.loads(cache_path.read_text())
        if saved['candidate_hashes']==hashes and saved['reference']==row['answer']:
            labels=[legacy_correct(answer,row['answer']) for answer in saved['answers']]
            if saved['legacy_labels']!=labels:
                saved['legacy_labels']=labels
                saved['label_disagreements']=sum(a!=b for a,b in zip(labels,saved['strict_labels']))
                cache_path.write_text(json.dumps(saved,ensure_ascii=False)+'\n')
            return saved
        raise ValueError('Answer cache candidate/reference mismatch')
    answers=[extract_answer(text,'math') for text in raw]
    # Memoization is at unique extracted answer, not at every PRM/strategy/N.
    unique=list(dict.fromkeys(answers))
    canonical={answer:memoized_canonical_form(answer,timeout_seconds=1) for answer in unique}
    strict={answer:strict_correct(answer,row['answer'],benchmark) for answer in unique}
    groups={value:i for i,value in enumerate(dict.fromkeys(canonical[answer] for answer in answers))}
    group_ids=[groups[canonical[answer]] for answer in answers]
    first_indices=[group_ids.index(i) for i in range(len(groups))]
    result={'question_id':stable_id(benchmark,row.get('problem',row.get('question'))),'reference':row['answer'],
            'candidate_hashes':hashes,'answers':answers,'group_ids':group_ids,'group_first_indices':first_indices,
            'legacy_labels':[legacy_correct(answer,row['answer']) for answer in answers],
            'strict_labels':[strict[answer] for answer in answers],
            'empty_answers':sum(not answer for answer in answers),
            'label_disagreements':sum(legacy_correct(answer,row['answer'])!=strict[answer] for answer in answers)}
    cache_path.write_text(json.dumps(result,ensure_ascii=False)+'\n')
    return result


def auc(labels,scores):
    npos=int(np.sum(labels));nneg=len(labels)-npos
    if not npos or not nneg:return None
    ranks=rankdata(scores,method='average')
    return float((ranks[labels.astype(bool)].sum()-npos*(npos+1)/2)/(npos*nneg))


def auprc(labels,scores):
    if not np.any(labels) or np.all(labels):return None
    return float(average_precision_score(labels,scores))


def aggregate_scores(steps,domain):
    arrays=[np.asarray(x,dtype=np.float64) for x in steps]
    if domain=='pure_probability':arrays=[(x+1)/2 for x in arrays]
    if any(not len(x) or not np.all(np.isfinite(x)) for x in arrays):raise ValueError('Invalid step arrays')
    logs=np.array([np.log(np.clip(x,1e-300,1)).sum() if np.all(x>=0) else np.nan for x in arrays])
    count=np.array([len(x) for x in arrays])
    return {'last':np.array([x[-1] for x in arrays]),'min':np.array([x.min() for x in arrays]),
            'max':np.array([x.max() for x in arrays]),'mean':np.array([x.mean() for x in arrays]),
            'product':logs,'geometric_mean':np.exp(logs/count)},count


def selected_index(scores,groups,first_indices,strategy):
    if strategy=='naive':return int(np.argmax(scores))
    n=len(scores);ngroups=int(groups.max())+1
    if strategy=='majority':weights=np.ones(n)
    else:weights=scores
    sums=np.bincount(groups,weights=weights,minlength=ngroups)
    present=np.bincount(groups,minlength=ngroups)>0
    sums[~present]=-np.inf
    winning=int(np.argmax(sums))
    return int(first_indices[winning])


def weighted_product_indices(log_scores,groups,first_indices):
    # Per-question positive rescaling leaves weighted argmax unchanged and
    # avoids underflow for long step products.
    weights=np.exp(log_scores-np.max(log_scores))
    return selected_index(weights,groups,first_indices,'weighted')


def csv_write(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def summarize(outcome_path,summary_path,bootstrap=1000):
    grouped=defaultdict(list)
    with outcome_path.open() as handle:
        for line in handle:
            row=json.loads(line)
            key=(row['generator'],row['benchmark'],row['prm'],row['domain'],row['n'],row['aggregate'],row['strategy'],row['evaluator'])
            grouped[key].append(row)
    rng=np.random.default_rng(261103)
    summaries=[]
    for key,rows in grouped.items():
        values=np.array([r['correct'] for r in rows],dtype=float)
        draws=rng.integers(0,len(rows),size=(bootstrap,len(rows)))
        means=values[draws].mean(axis=1)
        summaries.append(dict(zip(['generator','benchmark','prm','domain','n','aggregate','strategy','evaluator'],key),
            questions=len(rows),accuracy=float(values.mean()),ci95_low=float(np.quantile(means,.025)),ci95_high=float(np.quantile(means,.975)),
            mean_question_auc=float(np.mean([r['auc'] for r in rows if r.get('auc') is not None])) if any(r.get('auc') is not None for r in rows) else None))
    csv_write(summary_path,summaries)


def analyze_setting(directory,output,permutations,limit,overlay_path=None):
    generator=directory.parent.name;benchmark=directory.name
    root_rows=list(iter_records(directory/'completions.jsonl'))
    if limit:root_rows=root_rows[:limit]
    prm_files=sorted(directory.glob('*/best_of_n_completions.jsonl'))
    if not prm_files:return
    cache=output/'answer_cache'/generator/benchmark;cache.mkdir(parents=True,exist_ok=True)
    answers=[]
    for index,row in enumerate(root_rows):
        answers.append(question_answers(row,benchmark,cache/f'{index}.json'))
        if index%50==0:print(f'answers cached {generator}/{benchmark} {index}/{len(root_rows)}',flush=True)
    outfile=output/f'{generator}_{benchmark}_outcomes.jsonl'
    metadata_path=output/f'{generator}_{benchmark}_metadata.json'
    metadata={'status':'running','generator':generator,'benchmark':benchmark,'questions':len(root_rows),
        'prms':[p.parent.name for p in prm_files],'permutations':permutations,'paired_overlays':str(overlay_path) if overlay_path else None,
        'evaluator':'legacy substring convention and separately strict equivalence; original outputs unchanged'}
    metadata_path.write_text(json.dumps(metadata,indent=2)+'\n')
    overlays={}
    if overlay_path and overlay_path.exists():
        overlays={(r['prm'],r['question_index'],r['candidate_index']):r for r in map(json.loads,overlay_path.open())}
    diagnostics=[];alignment=[];controls=[]
    rng=np.random.default_rng(261103)
    with outfile.open('w') as out:
        for path in prm_files:
            prm=path.parent.name
            score_rows=list(iter_records(path))
            if limit:score_rows=score_rows[:limit]
            if len(score_rows)!=len(root_rows):raise ValueError(f'Question counts differ: {path}')
            for index,(root,row,cached) in enumerate(zip(root_rows,score_rows,answers)):
                if row['answer']!=root['answer'] or normalized_identity(row.get('problem',row.get('question')))!=normalized_identity(root.get('problem',root.get('question'))):
                    raise ValueError(f'Question identity differs: {path}:{index}')
                hashes=[hashlib.sha256(normalized_identity(text).encode()).hexdigest() for text in row['completions']]
                corrected=[]
                if benchmark=='math500' and generator=='Llama-3.2-3B-Instruct':
                    row=dict(row,completions=list(row['completions']),scores=list(row['scores']),completion_tokens=list(row['completion_tokens']))
                    for candidate_index,(a,b) in enumerate(zip(hashes,cached['candidate_hashes'])):
                        if a==b:continue
                        correction=overlays.get((prm,index,candidate_index))
                        if correction is None:continue
                        if correction['score_archive_hash']!=a or correction['root_hash']!=b:
                            raise ValueError('Overlay candidate identity mismatch')
                        row['completions'][candidate_index]=root['completions'][candidate_index]
                        row['scores'][candidate_index]=correction['scores']
                        row['completion_tokens'][candidate_index]=root['completion_tokens'][candidate_index]
                        hashes[candidate_index]=b;corrected.append(candidate_index)
                ordered_equal=hashes==cached['candidate_hashes']
                if not ordered_equal:
                    # Keep original files intact and evaluate this checkpoint's
                    # actual candidate archive. Paired comparisons must filter
                    # to rows with matching ordered identities, or use a later
                    # explicitly rescored overlay for mismatched candidates.
                    extra_cache=cache/prm
                    extra_cache.mkdir(exist_ok=True)
                    cached=question_answers(row,benchmark,extra_cache/f'{index}.json')
                raw_equal=row['completions']==root['completions']
                alignment.append({'generator':generator,'benchmark':benchmark,'prm':prm,'question_id':cached['question_id'],'raw_equal':raw_equal,'normalized_order_equal':ordered_equal,'rescored_candidates':corrected})
                domains=['native','pure_probability'] if prm=='PURE_PRM_7B' else ['native']
                group_ids=np.asarray(cached['group_ids']);first=np.asarray(cached['group_first_indices'])
                labels_by={'legacy':np.asarray(cached['legacy_labels']),'strict':np.asarray(cached['strict_labels'])}
                for domain in domains:
                    aggregates,steps=aggregate_scores(row['scores'],domain)
                    for n in BUDGETS:
                        if n>len(group_ids):continue
                        groups=group_ids[:n]
                        for evaluator,labels_all in labels_by.items():
                            labels=labels_all[:n]
                            for aggregate,values_all in aggregates.items():
                                values=values_all[:n]
                                if not np.all(np.isfinite(values)):continue
                                score_auc=auc(labels,values)
                                score_auprc=auprc(labels,values)
                                for strategy in ['naive','weighted']+(['majority','first','oracle'] if aggregate=='last' else []):
                                    if strategy=='first':chosen=0;correct=int(labels[0])
                                    elif strategy=='oracle':chosen=None;correct=int(labels.any())
                                    else:
                                        chosen=weighted_product_indices(values,groups,first) if strategy=='weighted' and aggregate=='product' else selected_index(values,groups,first,strategy)
                                        correct=int(labels[chosen])
                                    out.write(json.dumps({'generator':generator,'benchmark':benchmark,'prm':prm,'domain':domain,'question_id':cached['question_id'],'n':n,'aggregate':aggregate,'strategy':strategy,'evaluator':evaluator,'correct':correct,'selected_candidate':chosen,'auc':score_auc,'auprc':score_auprc,'oracle':int(labels.any()),'candidate_correct_fraction':float(labels.mean()),'mean_step_count':float(steps[:n].mean()),'mean_generated_tokens':float(np.mean(row['completion_tokens'][:n])),'subject':root.get('subject'),'level':root.get('level'),'ordered_candidates_match_root':ordered_equal,'rescored_candidates':corrected})+'\n')
                    values=aggregates['last']
                    if np.all((values>=0)&(values<=1)):
                        for evaluator,labels in labels_by.items():
                            bins=np.minimum(9,(values*10).astype(int))
                            counts=np.bincount(bins,minlength=10)
                            sums=np.bincount(bins,weights=values,minlength=10)
                            correct_sums=np.bincount(bins,weights=labels,minlength=10)
                            diagnostics.append({'generator':generator,'benchmark':benchmark,'prm':prm,'domain':domain,'question_id':cached['question_id'],'evaluator':evaluator,'n':len(labels),'brier':float(np.mean((values-labels)**2)),'bins_count':counts.tolist(),'bins_score_sum':sums.tolist(),'bins_correct_sum':correct_sums.tolist(),'empty_answers':cached['empty_answers'],'label_disagreements':cached['label_disagreements'],'ordered_candidates_match_root':ordered_equal})
                    if permutations and domain!='native' or permutations and prm!='PURE_PRM_7B':
                        # Full-pool shared-control study; smaller-N comparisons
                        # already use the same cached answers/score arrays above.
                        n=len(values);groups=group_ids
                        lengths=np.asarray(row['completion_tokens'])
                        length_bins=np.searchsorted(np.quantile(lengths,[.25,.5,.75]),lengths)
                        for evaluator,labels in labels_by.items():
                            original=selected_index(values,groups,first,'weighted')
                            majority=selected_index(values,groups,first,'majority')
                            sums=np.bincount(groups,weights=values)
                            counts=np.bincount(groups)
                            group_mean=sums/np.maximum(1,counts)
                            group_mean[counts==0]=-np.inf
                            normalized=values/np.maximum(1,lengths)
                            shuffled=[];length_shuffled=[]
                            for replicate in range(permutations):
                                shuffled_values=values[rng.permutation(n)]
                                shuffled.append(int(labels[selected_index(shuffled_values,groups,first,'weighted')]))
                                controlled=values.copy()
                                for b in range(4):
                                    indices=np.flatnonzero(length_bins==b)
                                    controlled[indices]=values[rng.permutation(indices)]
                                length_shuffled.append(int(labels[selected_index(controlled,groups,first,'weighted')]))
                            controls.append({'generator':generator,'benchmark':benchmark,'prm':prm,'domain':domain,'question_id':cached['question_id'],'evaluator':evaluator,'n':n,'raw_correct':int(labels[original]),'majority_correct':int(labels[majority]),'group_mean_correct':int(labels[first[np.argmax(group_mean)]]),'token_normalized_correct':int(labels[selected_index(normalized,groups,first,'weighted')]),'permutation_mean_correct':float(np.mean(shuffled)),'length_permutation_mean_correct':float(np.mean(length_shuffled)),'permutations':permutations,'ordered_candidates_match_root':ordered_equal})
            out.flush()
            print(f'completed {generator}/{benchmark}/{prm} {len(score_rows)} questions',flush=True)
    csv_write(output/f'{generator}_{benchmark}_alignment.csv',alignment)
    csv_write(output/f'{generator}_{benchmark}_weighted_controls.csv',controls)
    path=output/f'{generator}_{benchmark}_calibration_questions.jsonl'
    path.write_text(''.join(json.dumps(row)+'\n' for row in diagnostics))
    summarize(outfile,output/f'{generator}_{benchmark}_summary.csv')
    metadata.update(status='completed',alignment_rows=len(alignment),unmatched_question_model_rows=sum(not r['normalized_order_equal'] for r in alignment),rescored_candidate_count=sum(len(r['rescored_candidates']) for r in alignment))
    metadata_path.write_text(json.dumps(metadata,indent=2)+'\n')
    return len(root_rows),len(prm_files)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--setting',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--permutations',type=int,default=200)
    parser.add_argument('--limit',type=int)
    parser.add_argument('--overlays',type=Path)
    args=parser.parse_args()
    signal.signal(signal.SIGALRM,timeout_handler)
    args.output.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter()
    result=analyze_setting(args.setting,args.output,args.permutations,args.limit,args.overlays)
    print(json.dumps({'status':'completed','setting':str(args.setting),'counts':result,'seconds':time.perf_counter()-started}),flush=True)


if __name__=='__main__':main()

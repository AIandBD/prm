"""Within-question length-conditional aggregation on retained, aligned PRM scores.

Preparation reads original archives once. Replay needs only the compact numeric
inputs, preserving every candidate's original index and the accepted evaluators.
"""
from __future__ import annotations
import argparse
import csv
import gzip
import hashlib
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

AGGREGATES=['last','min','max','product','mean','geometric_mean']
CONTRASTS=[('min','last'),('mean','last'),('geometric_mean','product'),('max','last'),('product','last'),('geometric_mean','last')]
SCHEMES=['full_pool','token_ratio_1p25','exact_step_count']


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def dump(path,data):path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')


def csv_write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def prepare_model(args):
    directory,source,output,model=args
    from archive_io import iter_records
    from revision_analysis import normalized_identity,stable_id,aggregate_scores
    cache=source/'analysis/answer_cache/Llama-3.2-3B-Instruct/math500'
    overlays={(r['question_index'],r['candidate_index']):r for r in map(json.loads,(source/'candidate_score_overlays.jsonl').open()) if r['prm']==model}
    scores=[];steps=[];ids=[];corrections=0
    path=directory/model/'best_of_n_completions.jsonl'
    for i,row in enumerate(iter_records(path)):
        c=json.loads((cache/f'{i}.json').read_text());qid=stable_id('math500',row['problem'])
        if qid!=c['question_id'] or row['answer']!=c['reference']:raise ValueError('Question mismatch')
        hashes=[hashlib.sha256(normalized_identity(t).encode()).hexdigest() for t in row['completions']]
        ss=list(row['scores'])
        for j,(actual,expected) in enumerate(zip(hashes,c['candidate_hashes'])):
            if actual==expected:continue
            fix=overlays.get((i,j))
            if not fix or fix['root_hash']!=expected or fix['score_archive_hash']!=actual:raise ValueError('Unaligned candidate')
            hashes[j]=expected;ss[j]=fix['scores'];corrections+=1
        if hashes!=c['candidate_hashes'] or len(ss)!=256:raise ValueError('Incomplete candidates')
        aggregates,count=aggregate_scores(ss,'pure_probability' if model=='PURE_PRM_7B' else 'native')
        values=np.stack([aggregates[a] for a in AGGREGATES],axis=1)
        if not np.all(np.isfinite(values)):raise ValueError('Nonfinite aggregate')
        scores.append(values);steps.append(count);ids.append(qid)
    if len(ids)!=500 or len(set(ids))!=500:raise ValueError('Incomplete question set')
    target=output/(model+'.npz');np.savez_compressed(target,scores=np.stack(scores),steps=np.stack(steps),question_ids=np.array(ids))
    return {'prm':model,'file':target.name,'sha256':sha(target),'archive':str(path),'archive_sha256':sha(path),'rescored_overlays_applied':corrections,'questions':500,'candidates':128000}


def prepare(directory,source,output,workers):
    from archive_io import iter_records
    from revision_analysis import stable_id
    output.mkdir(parents=True,exist_ok=True);ids=[];tokens=[];groups=[];labels=[];cache_digests=[]
    for i,row in enumerate(iter_records(directory/'completions.jsonl')):
        p=source/'analysis/answer_cache/Llama-3.2-3B-Instruct/math500'/f'{i}.json';c=json.loads(p.read_text())
        if stable_id('math500',row['problem'])!=c['question_id'] or len(row['completion_tokens'])!=256:raise ValueError('Root question')
        ids.append(c['question_id']);tokens.append(row['completion_tokens']);groups.append(c['group_ids']);labels.append([c['legacy_labels'],c['strict_labels']]);cache_digests.append({'file':p.name,'sha256':sha(p)})
    if len(ids)!=500:raise ValueError('Root count')
    np.savez_compressed(output/'shared.npz',question_ids=np.array(ids),tokens=np.array(tokens),groups=np.array(groups),labels=np.array(labels,dtype=np.int8))
    models=sorted(p.parent.name for p in directory.glob('*/best_of_n_completions.jsonl'))
    if len(models)!=13:raise ValueError('Expected all13 PRMs')
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records=[]
        for r in pool.map(prepare_model,[(directory,source,output,m) for m in models]):
            records.append(r);print('prepared',r['prm'],flush=True)
    # Preserve the independent original per-question outcomes as an identity check.
    reference={}
    with gzip.open(source/'mechanism_outcomes.jsonl.gz','rt') as f:
        for line in f:
            r=json.loads(line)
            if r['strategy']=='naive' or (r['strategy']=='weighted' and r['aggregate'] in ['last','mean','geometric_mean']):
                reference.setdefault(r['prm'],{}).setdefault(r['question_id'],{}).setdefault(r['evaluator'],{}).setdefault(r['strategy'],{})[r['aggregate']]=r['correct']
    with gzip.open(output/'full_pool_reference.json.gz','wt') as f:json.dump(reference,f,separators=(',',':'))
    dump(output/'input_manifest.json',{'status':'completed','shared_sha256':sha(output/'shared.npz'),
      'reference_sha256':sha(output/'full_pool_reference.json.gz'),'cache_digests':cache_digests,
      'root_archive_sha256':sha(directory/'completions.jsonl'),'overlay_sha256':sha(source/'candidate_score_overlays.jsonl'),
      'models':records})


def bins(values,scheme,minimum):
    if scheme=='full_pool':return [np.arange(len(values))]
    labels=np.floor(np.log(np.maximum(values,1))/np.log(1.25)).astype(int) if scheme=='token_ratio_1p25' else values
    result=[np.flatnonzero(labels==v) for v in np.unique(labels)]
    result=[r for r in result if len(r)>=minimum]
    for indices in result:
        if scheme=='exact_step_count' and len(np.unique(values[indices]))!=1:raise ValueError('Step bin')
        if scheme=='token_ratio_1p25' and values[indices].max()/max(1,values[indices].min())>1.25+1e-12:raise ValueError('Token bin width')
    return result


def select(scores,group_ids,aggregate,strategy):
    if strategy=='naive':return int(np.argmax(scores))
    weights=np.exp(scores-scores.max()) if aggregate=='product' else scores
    # Reindex by first surviving candidate so ties preserve original-order semantics.
    mapping={};inverse=[];first=[]
    for i,g in enumerate(group_ids):
        if int(g) not in mapping:mapping[int(g)]=len(mapping);first.append(i)
        inverse.append(mapping[int(g)])
    totals=np.bincount(inverse,weights=weights,minlength=len(first))
    return first[int(np.argmax(totals))]


def auc(labels,scores):
    positive=int(labels.sum());negative=len(labels)-positive
    if not positive or not negative:return None
    return float((rankdata(scores)[labels.astype(bool)].sum()-positive*(positive+1)/2)/(positive*negative))


def interval(values,draws):
    values=np.asarray(values,dtype=float);valid=np.isfinite(values)
    if not valid.any():return (None,None,None)
    # Reuse the same problem draws across aggregates, including sparse AUC eligibility.
    total=np.where(valid,values,0)[draws].sum(1);den=valid[draws].sum(1)
    valid_draw=den>0;averages=total[valid_draw]/den[valid_draw]
    lo,hi=np.quantile(averages,[.025,.975]);return float(values[valid].mean()),float(lo),float(hi)


def analyze_model(args):
    output,protocol,record=args;began=time.monotonic()
    source=output/'length_inputs';model=record['prm'];shared=np.load(source/'shared.npz',allow_pickle=False)
    own=np.load(source/record['file'],allow_pickle=False)
    if sha(source/record['file'])!=record['sha256'] or not np.array_equal(own['question_ids'],shared['question_ids']):raise ValueError('Numeric identity')
    ids=own['question_ids'];values=own['scores'];steps=own['steps'];token=shared['tokens'];groups=shared['groups'];labels=shared['labels']
    with gzip.open(source/'full_pool_reference.json.gz','rt') as f:reference=json.load(f)[model]
    arrays=np.full((3,2,2,6,500),np.nan);aucs=np.full((3,2,6,500),np.nan)
    oracle=np.full((3,2,500),np.nan);coverage=[];detail=[];reference_checks=0
    for si,scheme in enumerate(SCHEMES):
        for q,qid in enumerate(ids):
            length=token[q] if scheme!='exact_step_count' else steps[q]
            groups_indices=bins(length,scheme,protocol['min_candidates_per_group'])
            coverage.append({'prm':model,'scheme':scheme,'question_id':str(qid),'eligible_groups':len(groups_indices),
              'retained_candidates':sum(len(ix) for ix in groups_indices),'group_sizes':json.dumps([len(ix) for ix in groups_indices]),
              'max_within_group_token_ratio':max((float(token[q,ix].max()/max(1,token[q,ix].min())) for ix in groups_indices),default=None),
              'max_within_group_step_range':max((int(steps[q,ix].max()-steps[q,ix].min()) for ix in groups_indices),default=None)})
            if not groups_indices:continue
            selected=np.zeros((len(groups_indices),2,6),dtype=int)
            for b,ix in enumerate(groups_indices):
                for strategy_idx,strategy in enumerate(['naive','weighted']):
                    for ai,a in enumerate(AGGREGATES):selected[b,strategy_idx,ai]=ix[select(values[q,ix,ai],groups[q,ix],a,strategy)]
            for ei,indicator in enumerate(['legacy','strict']):
                y=labels[q,ei];oracle[si,ei,q]=np.mean([y[ix].any() for ix in groups_indices])
                for ai,a in enumerate(AGGREGATES):
                    eligible=[auc(y[ix],values[q,ix,ai]) for ix in groups_indices]
                    valid=[v for v in eligible if v is not None]
                    if valid:aucs[si,ei,ai,q]=float(np.mean(valid))
                    for sti,strategy in enumerate(['naive','weighted']):
                        arr=y[selected[:,sti,ai]];arrays[si,ei,sti,ai,q]=float(arr.mean())
                        if scheme=='full_pool' and (strategy=='naive' or a in ['last','mean','geometric_mean']):
                            if int(arr[0])!=reference[str(qid)][indicator][strategy][a]:raise ValueError('Original full-pool result changed')
                            reference_checks+=1
                        detail.append({'prm':model,'scheme':scheme,'indicator':indicator,'strategy':strategy,'aggregate':a,
                          'question_id':str(qid),'group_mean_correct':float(arr.mean()),'groups':len(arr),
                          'group_mean_oracle':float(oracle[si,ei,q]),'eligible_auc_groups':len(valid),
                          'group_mean_auc':float(np.mean(valid)) if valid else None})
    draws=np.random.default_rng(protocol['seed']).integers(0,500,(2000,500))
    summaries=[];contrasts=[];cover=[]
    for si,scheme in enumerate(SCHEMES):
        c=[r for r in coverage if r['scheme']==scheme];retained=sum(r['retained_candidates'] for r in c)
        cover.append({'prm':model,'scheme':scheme,'questions':sum(r['eligible_groups']>0 for r in c),
          'eligible_groups':sum(r['eligible_groups'] for r in c),'retained_candidates':retained,'retained_candidate_fraction':retained/128000,
          'median_group_size':float(np.median([n for r in c for n in json.loads(r['group_sizes'])])),
          'max_within_group_token_ratio':max(r['max_within_group_token_ratio'] or 0 for r in c),
          'max_within_group_step_range':max(r['max_within_group_step_range'] or 0 for r in c)})
        for ei,indicator in enumerate(['legacy','strict']):
            for sti,strategy in enumerate(['naive','weighted']):
                for ai,a in enumerate(AGGREGATES):
                    vals=arrays[si,ei,sti,ai];mean,lo,hi=interval(vals,draws)
                    amean,alo,ahi=interval(aucs[si,ei,ai],draws)
                    summaries.append({'prm':model,'scheme':scheme,'indicator':indicator,'strategy':strategy,'aggregate':a,
                      'questions':int(np.isfinite(vals).sum()),'accuracy':mean,'ci95_low':lo,'ci95_high':hi,
                      'group_macro_oracle':float(np.nanmean(oracle[si,ei])),
                      'auc_eligible_questions':int(np.isfinite(aucs[si,ei,ai]).sum()),'mean_question_group_auc':amean,'auc_ci95_low':alo,'auc_ci95_high':ahi})
                for a,b in CONTRASTS:
                    va=arrays[si,ei,sti,AGGREGATES.index(a)];vb=arrays[si,ei,sti,AGGREGATES.index(b)]
                    difference,lo,hi=interval(va-vb,draws)
                    contrasts.append({'prm':model,'scheme':scheme,'indicator':indicator,'strategy':strategy,'comparison':a+'_minus_'+b,
                       'analysis_role':'specified_main' if (a,b) in CONTRASTS[:3] else 'exploratory',
                       'questions':int(np.isfinite(va-vb).sum()),'difference':difference,'ci95_low':lo,'ci95_high':hi})
    target=output/'length_outcomes';target.mkdir(exist_ok=True)
    with gzip.open(target/(model+'.jsonl.gz'),'wt') as f:
        for row in detail:f.write(json.dumps(row,separators=(',',':'))+'\n')
    return {'summary':summaries,'contrasts':contrasts,'coverage':cover,'reference_checks':reference_checks,
            'prm':model,'seconds':time.monotonic()-began}


def replay(output,workers):
    begin=time.monotonic();protocol=json.loads((output/'protocol.json').read_text())['length_aggregation'];source=output/'length_inputs'
    manifest=json.loads((source/'input_manifest.json').read_text())
    if sha(source/'shared.npz')!=manifest['shared_sha256'] or sha(source/'full_pool_reference.json.gz')!=manifest['reference_sha256']:raise ValueError('Shared input changed')
    results=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(analyze_model,[(output,protocol,r) for r in manifest['models']]):
            results.append(result);print('analyzed',result['prm'],flush=True)
    for key,name in [('summary','length_aggregation_summary.csv'),('contrasts','length_aggregation_contrasts.csv'),('coverage','length_group_coverage.csv')]:
        csv_write(output/name,[r for result in results for r in result[key]])
    dump(output/'length_aggregation_metadata.json',{'status':'completed','PRMs':len(results),'questions':500,
      'reference_question_decisions_verified':sum(r['reference_checks'] for r in results),'code_sha256':sha(Path(__file__)),
      'protocol_sha256':sha(output/'protocol.json'),'seconds':time.monotonic()-begin,
      'summary_rows':sum(len(r['summary']) for r in results),'contrast_rows':sum(len(r['contrasts']) for r in results),
      'interpretation':'Conditional equal-weight question means, averaging qualifying groups inside each question. Pointwise paired bootstrap intervals. No causal length effect, no full-pool replacement, original historical Qwen scoring interfaces retained.'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--source',type=Path);p.add_argument('--archive',type=Path);p.add_argument('--workers',type=int,default=4);p.add_argument('--prepare-only',action='store_true');a=p.parse_args()
    if bool(a.source)!=bool(a.archive):raise ValueError('Preparation needs both sources')
    if a.source:prepare(a.archive,a.source,a.output/'length_inputs',a.workers)
    if not a.prepare_only:replay(a.output,a.workers)

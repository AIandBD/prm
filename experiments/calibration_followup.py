"""Refit retained cross-validation and transfer frozen MATH calibrators to AIME."""
from __future__ import annotations
import argparse
import csv
import gzip
import hashlib
import importlib.metadata
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Preserve the original BLAS reduction configuration for strict refit replay.
# This is set before NumPy loads; changing live threadpools is not required.
if __name__=='__main__':
    os.environ['OPENBLAS_NUM_THREADS']='64'
    os.environ['OMP_NUM_THREADS']='1'
    os.environ['MKL_NUM_THREADS']='1'

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from archive_io import iter_records
from crossfit_calibration import ece, fold
from revision_analysis import normalized_identity, selected_index, stable_id
from revision_run import atomic_json, sha256
from summarize_revision import dump_csv, interval

BENCHMARKS = ['math500', 'aime2023', 'aime2024', 'aime2025']
GENERATOR = 'Llama-3.2-3B-Instruct'


def digest_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def prepare(output, source, archive):
    cache_root = source/'analysis/answer_cache'/GENERATOR
    question_ids=[]; benchmarks=[]; folds=[]; canonical=[]; text_hashes=[]; normalized=[]; inputs=[]
    groups=[]; first=[]; labels=[]; candidate_hashes=[]
    for benchmark, expected in zip(BENCHMARKS, [500, 30, 30, 30], strict=True):
        path=archive/GENERATOR/benchmark/'completions.jsonl'
        rows=list(iter_records(path)); assert len(rows)==expected
        inputs.append({'path':str(path),'sha256':sha256(path)})
        for index,row in enumerate(rows):
            problem=row.get('problem',row.get('question'))
            if not isinstance(problem,str):raise ValueError('Missing question text')
            cache_path=cache_root/benchmark/f'{index}.json'
            cache=json.loads(cache_path.read_text())
            hashes=[digest_text(normalized_identity(t)) for t in row['completions']]
            assert len(hashes)==256 and hashes==cache['candidate_hashes']
            assert cache['question_id']==stable_id(benchmark,problem) and row['answer']==cache['reference']
            question_ids.append(cache['question_id']);benchmarks.append(benchmark);folds.append(fold(problem))
            text_hashes.append(digest_text(problem));normalized.append(digest_text(''.join(problem.split())))
            canonical.append(cache);candidate_hashes.append(digest_text(json.dumps(hashes)))
            groups.append(cache['group_ids']);first.append(cache['group_first_indices']+[-1]*(256-len(cache['group_first_indices'])))
            labels.append([cache['legacy_labels'],cache['strict_labels']])
            inputs.append({'path':str(cache_path),'sha256':sha256(cache_path)})
    overlay_path=source/'candidate_score_overlays.jsonl'
    overlays={(d['prm'],d['question_index'],d['candidate_index']):d for d in map(json.loads,overlay_path.open())}
    inputs.append({'path':str(overlay_path),'sha256':sha256(overlay_path)})
    names=sorted(p.parent.name for p in (archive/GENERATOR/'math500').glob('*/best_of_n_completions.jsonl'))
    assert len(names)==13 and len(set(question_ids))==590
    all_scores=[];corrected=[]
    for prm in names:
        scores=[];offset=0
        for benchmark,expected in zip(BENCHMARKS,[500,30,30,30],strict=True):
            path=archive/GENERATOR/benchmark/prm/'best_of_n_completions.jsonl'
            inputs.append({'path':str(path),'sha256':sha256(path)})
            count=0
            for index,row in enumerate(iter_records(path)):
                problem=row.get('problem',row.get('question'))
                cache=canonical[offset+index]; assert digest_text(problem)==text_hashes[offset+index]
                assert row['answer']==cache['reference'] and len(row['scores'])==len(row['completions'])==256
                hashes=[digest_text(normalized_identity(t)) for t in row['completions']]
                steps=list(row['scores'])
                for j,(a,b) in enumerate(zip(hashes,cache['candidate_hashes'],strict=True)):
                    if a==b:continue
                    correction=overlays.get((prm,index,j)) if benchmark=='math500' else None
                    if not correction or correction['root_hash']!=b or correction['score_archive_hash']!=a:
                        raise ValueError(f'Unaligned candidate {benchmark}/{prm}/{index}/{j}')
                    steps[j]=correction['scores'];hashes[j]=b
                    corrected.append({'benchmark':benchmark,'prm':prm,'question_index':index,'candidate_index':j})
                assert hashes==cache['candidate_hashes'] and all(len(s)>0 for s in steps)
                x=np.array([s[-1] for s in steps],dtype=np.float64)
                if prm=='PURE_PRM_7B':x=(x+1)/2
                if not np.isfinite(x).all() or np.any((x<0)|(x>1)):raise ValueError('Invalid probability scores')
                scores.append(x);count+=1
            assert count==expected;offset+=expected
        all_scores.append(scores);print(f'Prepared {prm}: 590 aligned questions',flush=True)
    overlap=np.isin(np.asarray(normalized[:500]),np.asarray(normalized[500:]))
    np.savez_compressed(output/'calibration_inputs.npz',models=np.array(names),scores=np.array(all_scores),
        question_ids=np.array(question_ids),benchmarks=np.array(benchmarks),folds=np.array(folds),
        groups=np.array(groups,dtype=np.int16),first=np.array(first,dtype=np.int16),labels=np.array(labels,dtype=np.int8),
        problem_sha256=np.array(text_hashes),normalized_problem_sha256=np.array(normalized),
        candidate_order_sha256=np.array(candidate_hashes),source_transfer_include=~overlap)
    shutil.copy2(source/'crossfit_calibration_summary.csv',output/'reference_crossfit_summary.csv')
    with (source/'crossfit_calibration_questions.jsonl').open('rb') as src, gzip.open(output/'reference_crossfit_questions.jsonl.gz','wb') as dst:
        shutil.copyfileobj(src,dst)
    atomic_json(output/'input_manifest.json',{'status':'completed','inputs':inputs,'corrected_candidates':corrected,
        'models':names,'questions':590,'source_questions':500,'target_questions':90,'candidate_budget':256,
        'transfer_source_excluded_overlaps':np.flatnonzero(overlap).tolist(),
        'overlap_scope':'Exact question text after whitespace normalization; preserve numerals and signs',
        'head_policy':'Historical LM-head candidate adapters for both Qwen checkpoints on both datasets; no official-head mixing',
        'files':{n:sha256(output/n) for n in ['calibration_inputs.npz','reference_crossfit_summary.csv','reference_crossfit_questions.jsonl.gz','protocol.json']}})


def fit_mapping(x,y,method):
    if len(np.unique(y))!=2:raise ValueError('Calibration training requires both classes')
    if method=='platt_logit':
        transform=lambda values:np.log(np.clip(values,1e-6,1-1e-6)/(1-np.clip(values,1e-6,1-1e-6))).reshape(-1,1)
        model=LogisticRegression(C=1.,solver='lbfgs',max_iter=500,tol=1e-8).fit(transform(x),y)
        if model.n_iter_[0]>=500:raise ValueError('Unconverged calibration fit')
        predict=lambda values:model.predict_proba(transform(values))[:,1]
        detail={'slope':float(model.coef_[0,0]),'intercept':float(model.intercept_[0])}
    else:
        model=IsotonicRegression(y_min=0,y_max=1,out_of_bounds='clip',increasing=True).fit(x,y)
        predict=model.predict
        detail={'knots':len(model.X_thresholds_),'x_thresholds':model.X_thresholds_.tolist(),'y_thresholds':model.y_thresholds_.tolist()}
    return predict,detail


def decisions(raw,cal,ys,groups,first):
    before=[];after=[];a=[];b=[];majority=[];indices=[]
    for x,z,y,g,fi in zip(raw,cal,ys,groups,first,strict=True):
        fi=fi[fi>=0]
        iraw=selected_index(x,g,fi,'weighted');ical=selected_index(z,g,fi,'weighted');imaj=selected_index(x,g,fi,'majority')
        before.append(float(np.mean((x-y)**2)));after.append(float(np.mean((z-y)**2)))
        a.append(int(y[iraw]));b.append(int(y[ical]));majority.append(int(y[imaj]));indices.append([iraw,ical,imaj])
    return np.array(before),np.array(after),np.array(a),np.array(b),np.array(majority),indices


def transfer_rows(prm,domain,evaluator,method,qids,benchmarks,raw,cal,ys,groups,first,ntrain):
    before,after,a,b,majority,indices=decisions(raw,cal,ys,groups,first)
    summary=[];details=[]
    for benchmark in ['aime90','aime2023','aime2024','aime2025']:
        ix=np.arange(len(qids)) if benchmark=='aime90' else np.flatnonzero(benchmarks==benchmark)
        row={'generator':GENERATOR,'prm':prm,'domain':domain,'evaluator':evaluator,'method':method,
            'fit_benchmark':'math500','fit_questions':ntrain,'benchmark':benchmark,'questions':len(ix),'n':256,
            'raw_brier':float(before[ix].mean()),'calibrated_brier':float(after[ix].mean()),
            'raw_ece':ece(raw[ix].ravel(),ys[ix].ravel()),'calibrated_ece':ece(cal[ix].ravel(),ys[ix].ravel()),
            'raw_weighted_accuracy':float(a[ix].mean()),'calibrated_weighted_accuracy':float(b[ix].mean()),'majority_accuracy':float(majority[ix].mean())}
        for label,values in [('brier_difference',after-before),('weighted_difference',b-a),('calibrated_minus_majority',b-majority),('raw_minus_majority',a-majority)]:
            mean,lo,hi=interval(values[ix],seed=26110901);row.update({label:mean,label+'_ci95_low':lo,label+'_ci95_high':hi})
        # Resample question-level bin residual sums to retain all256 candidates together.
        bins_raw=np.minimum(9,(np.clip(raw[ix],0,1)*10).astype(int));bins_cal=np.minimum(9,(np.clip(cal[ix],0,1)*10).astype(int))
        br=np.array([np.bincount(bins,weights=x-y,minlength=10) for bins,x,y in zip(bins_raw,raw[ix],ys[ix])])
        bc=np.array([np.bincount(bins,weights=x-y,minlength=10) for bins,x,y in zip(bins_cal,cal[ix],ys[ix])])
        draws=np.random.default_rng(26110901).integers(0,len(ix),(2000,len(ix)))
        e=(np.abs(bc[draws].sum(1)).sum(1)-np.abs(br[draws].sum(1)).sum(1))/(len(ix)*256)
        lo,hi=np.quantile(e,[.025,.975]);row.update(ece_difference=row['calibrated_ece']-row['raw_ece'],ece_difference_ci95_low=float(lo),ece_difference_ci95_high=float(hi))
        summary.append(row)
    for i,q in enumerate(qids):
        details.append({'prm':prm,'evaluator':evaluator,'method':method,'question_id':str(q),'benchmark':str(benchmarks[i]),
           'raw_brier':float(before[i]),'calibrated_brier':float(after[i]),'raw_weighted_correct':int(a[i]),'calibrated_weighted_correct':int(b[i]),
           'majority_correct':int(majority[i]),'raw_selected':indices[i][0],'calibrated_selected':indices[i][1],'majority_selected':indices[i][2]})
    return summary,details


def analyze_model(args):
    path,model_index=args
    with np.load(path,allow_pickle=False) as d:
        prm=str(d['models'][model_index]);score=d['scores'][model_index];ys=d['labels'];groups=d['groups'];first=d['first']
        folds=d['folds'];qids=d['question_ids'];benchmarks=d['benchmarks'];include=d['source_transfer_include']
    raw=score[:500];domain='pure_probability' if prm=='PURE_PRM_7B' else 'native'
    summaries=[];questions=[];fits_out=[];transfer=[];target_questions=[]
    for ei,evaluator in enumerate(['legacy','strict']):
        y=ys[:500,ei]
        for method in ['platt_logit','isotonic']:
            calibrated=np.empty_like(raw);fits=[]
            for heldout in range(5):
                train=folds[:500]!=heldout;test=~train
                predict,detail=fit_mapping(raw[train].ravel(),y[train].ravel(),method)
                # Match original per-question prediction shapes and row order.
                for i in np.flatnonzero(test):calibrated[i]=predict(raw[i])
                base={'fold':heldout,'train_questions':int(train.sum()),'test_questions':int(test.sum())}
                fits.append({**base,**{k:v for k,v in detail.items() if k not in ['x_thresholds','y_thresholds']}})
                fits_out.append({'scope':'math500_crossfit','prm':prm,'evaluator':evaluator,'method':method,**base,**detail})
            before,after,a,b,maj,_=decisions(raw,calibrated,y,groups[:500],first[:500])
            diff,lo,hi=interval(b-a);bd,bl,bh=interval(after-before)
            summaries.append({'generator':GENERATOR,'benchmark':'math500','prm':prm,'domain':domain,'evaluator':evaluator,'method':method,
                'questions':500,'n':256,'fold_rule':'sha256(problem) mod5; question disjoint','raw_brier':float(before.mean()),'crossfit_brier':float(after.mean()),
                'brier_difference':bd,'brier_difference_ci95_low':bl,'brier_difference_ci95_high':bh,
                'raw_ece':ece(raw.ravel(),y.ravel()),'crossfit_ece':ece(calibrated.ravel(),y.ravel()),'raw_weighted_accuracy':float(a.mean()),
                'crossfit_weighted_accuracy':float(b.mean()),'majority_accuracy':float(maj.mean()),'weighted_accuracy_difference':diff,
                'weighted_difference_ci95_low':lo,'weighted_difference_ci95_high':hi,'fold_fits':json.dumps(fits)})
            for i,q in enumerate(qids[:500]):
                questions.append({'prm':prm,'domain':domain,'evaluator':evaluator,'method':method,'question_id':str(q),'heldout_fold':int(folds[i]),
                    'raw_brier':float(before[i]),'crossfit_brier':float(after[i]),'raw_weighted_correct':int(a[i]),'calibrated_weighted_correct':int(b[i]),
                    'majority_correct':int(maj[i]),'raw_ece':ece(raw[i],y[i]),'crossfit_ece':ece(calibrated[i],y[i])})
            # Target labels are not passed to the fit; only source-only rows enter.
            predict,detail=fit_mapping(raw[include].ravel(),y[include].ravel(),method)
            target=np.array([predict(x) for x in score[500:]])
            fits_out.append({'scope':'math_to_aime','prm':prm,'evaluator':evaluator,'method':method,'train_questions':int(include.sum()),'test_questions':90,**detail})
            s,q=transfer_rows(prm,domain,evaluator,method,qids[500:],benchmarks[500:],score[500:],target,ys[500:,ei],groups[500:],first[500:],int(include.sum()))
            transfer+=s;target_questions+=q
    return {'prm':prm,'crossfit':summaries,'crossfit_questions':questions,'fits':fits_out,'transfer':transfer,'transfer_questions':target_questions}


def compare_reference(output):
    reference=list(csv.DictReader((output/'reference_crossfit_summary.csv').open()))
    actual=list(csv.DictReader((output/'calibration_refit_summary.csv').open()))
    assert len(reference)==len(actual)==52
    maxdiff=0.;coeffdiff=0.
    for a,b in zip(reference,actual,strict=True):
        assert a.keys()==b.keys()
        for key in a:
            if key=='fold_fits':
                x=json.loads(a[key]);y=json.loads(b[key]);assert len(x)==len(y)==5
                for u,v in zip(x,y,strict=True):
                    assert u.keys()==v.keys()
                    for k in u:
                        delta=abs(u[k]-v[k]);coeffdiff=max(coeffdiff,delta)
                        assert delta<=(1e-8 if k in ['slope','intercept'] else 0),(a['prm'],key,k,delta)
            elif a[key]!=b[key]:
                delta=abs(float(a[key])-float(b[key]));maxdiff=max(maxdiff,delta)
                assert delta<=1e-12,(a['prm'],key,delta)
    count=0;decisions_checked=0;question_max=0.
    with gzip.open(output/'reference_crossfit_questions.jsonl.gz','rt') as f,gzip.open(output/'calibration_refit_questions.jsonl.gz','rt') as g:
        from itertools import zip_longest
        for a,b in zip_longest(f,g):
            assert a is not None and b is not None
            x=json.loads(a);y=json.loads(b);assert x.keys()==y.keys()
            for k in x:
                if k.endswith('_correct') or k=='heldout_fold':assert x[k]==y[k],(x['prm'],x['question_id'],k)
                elif isinstance(x[k],(int,float)):
                    diff=abs(x[k]-y[k]);question_max=max(question_max,diff);assert diff<=1e-12,(x['prm'],k,diff)
                else:assert x[k]==y[k]
            count+=1;decisions_checked+=3
    assert count==26000
    result={'status':'passed','summary_rows':52,'heldout_question_rows':count,'selection_correctness_checks':decisions_checked,
        'max_summary_absolute_error':maxdiff,'max_question_absolute_error':question_max,'max_fit_coefficient_absolute_error':coeffdiff,
        'global_ECE_reconstructed':True,'calibration_maps_refitted':True,'original_files_changed':False}
    atomic_json(output/'refit_reference_validation.json',result);return result


def analyze(output,workers):
    start=time.monotonic();m=json.loads((output/'input_manifest.json').read_text())
    for name,h in m['files'].items():
        if sha256(output/name)!=h:raise ValueError('Input identity changed: '+name)
    all_results=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for d in pool.map(analyze_model,[(output/'calibration_inputs.npz',i) for i in range(13)]):
            all_results.append(d);print(f'Completed refit and transfer {d["prm"]}',flush=True)
    dump_csv(output/'calibration_refit_summary.csv',[x for d in all_results for x in d['crossfit']])
    dump_csv(output/'calibration_transfer_summary.csv',[x for d in all_results for x in d['transfer']])
    for field,name in [('crossfit_questions','calibration_refit_questions.jsonl.gz'),('transfer_questions','calibration_transfer_questions.jsonl.gz'),('fits','calibration_fits.jsonl.gz')]:
        with gzip.open(output/name,'wt') as f:
            for d in all_results:
                for x in d[field]:f.write(json.dumps(x,allow_nan=False)+'\n')
    validation=compare_reference(output)
    atomic_json(output/'calibration_analysis.json',{'status':'completed','models':13,'source_questions':500,'target_questions':90,
        'refit_rows':52,'transfer_rows':208,'refit_validation':validation,'elapsed_seconds':time.monotonic()-start,
        'new_PRM_training':False,'GPU_used':False,'code_sha256':sha256(Path(__file__)),
        'input_sha256':sha256(output/'calibration_inputs.npz'),'protocol_sha256':sha256(output/'protocol.json'),
        'package_versions':{n:importlib.metadata.version(n) for n in ['numpy','scipy','scikit-learn']},
        'numerical_runtime':{'OPENBLAS_NUM_THREADS':os.environ.get('OPENBLAS_NUM_THREADS'),'OMP_NUM_THREADS':os.environ.get('OMP_NUM_THREADS')},
        'uncertainty':'Pointwise paired question bootstrap conditional on frozen MATH-source fit; same single generated target pool, not repeated sampling evidence',
        'outputs':{n:sha256(output/n) for n in ['calibration_refit_summary.csv','calibration_transfer_summary.csv','calibration_refit_questions.jsonl.gz','calibration_transfer_questions.jsonl.gz','calibration_fits.jsonl.gz']}})
    print(json.dumps({'status':'completed','models':13,'refit_rows':52,'transfer_rows':208,'reference_validation':validation}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--prepare',action='store_true')
    p.add_argument('--source',type=Path,default=Path('experiments/runs/main'))
    p.add_argument('--archive',type=Path,default=Path('candidate_archives'));p.add_argument('--workers',type=int,default=2)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.prepare:prepare(a.output,a.source,a.archive)
    analyze(a.output,a.workers)

#!/usr/bin/env python3
"""Question-disjoint score calibration and fixed-pool selection sensitivity."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from archive_io import iter_records
from revision_analysis import stable_id,normalized_identity,selected_index
from summarize_revision import interval,dump_csv


def ece(scores,labels,weights=None):
    bins=np.minimum(9,(np.clip(scores,0,1)*10).astype(int))
    if weights is None:weights=np.ones(len(scores))
    return float(np.abs(np.bincount(bins,weights=weights*(scores-labels),minlength=10)).sum()/weights.sum())


def fold(question):return int(hashlib.sha256(question.encode()).hexdigest()[:8],16)%5


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root
    directory=Path(os.environ.get('PRM_ORIGINAL_DATA','candidate_archives'))/'Llama-3.2-3B-Instruct/math500'
    cache=root/'analysis/answer_cache/Llama-3.2-3B-Instruct/math500'
    overlays={}
    overlay_path=root/'candidate_score_overlays.jsonl'
    if overlay_path.exists():overlays={(d['prm'],d['question_index'],d['candidate_index']):d for d in map(json.loads,overlay_path.open())}
    result=[];question_details=[]
    for path in sorted(directory.glob('*/best_of_n_completions.jsonl')):
        prm=path.parent.name;rows=list(iter_records(path));data=[]
        for i,row in enumerate(rows):
            c=json.loads((cache/f'{i}.json').read_text());scores=list(row['scores'])
            hashes=[hashlib.sha256(normalized_identity(x).encode()).hexdigest() for x in row['completions']]
            for j,(a_hash,b_hash) in enumerate(zip(hashes,c['candidate_hashes'])):
                if a_hash==b_hash:continue
                correction=overlays.get((prm,i,j))
                if correction and correction['root_hash']==b_hash and correction['score_archive_hash']==a_hash:
                    scores[j]=correction['scores'];hashes[j]=b_hash
            if hashes!=c['candidate_hashes']:continue
            x=np.array([s[-1] for s in scores]);domain='pure_probability' if prm=='PURE_PRM_7B' else 'native'
            if prm=='PURE_PRM_7B':x=(x+1)/2
            data.append({'question_id':c['question_id'],'fold':fold(row['problem']),'scores':x,'cache':c,'domain':domain})
        for evaluator in ['legacy','strict']:
            for method in ['platt_logit','isotonic']:
                calibrated={};fits=[]
                for heldout in range(5):
                    train=[d for d in data if d['fold']!=heldout];test=[d for d in data if d['fold']==heldout]
                    x=np.concatenate([d['scores'] for d in train]);y=np.concatenate([d['cache'][evaluator+'_labels'] for d in train])
                    if method=='platt_logit':
                        model=LogisticRegression(C=1.,solver='lbfgs',max_iter=500,tol=1e-8)
                        transform=lambda values:np.log(np.clip(values,1e-6,1-1e-6)/(1-np.clip(values,1e-6,1-1e-6))).reshape(-1,1)
                        model.fit(transform(x),y);predict=lambda values:model.predict_proba(transform(values))[:,1]
                        fits.append({'fold':heldout,'train_questions':len(train),'test_questions':len(test),'slope':float(model.coef_[0,0]),'intercept':float(model.intercept_[0])})
                    else:
                        model=IsotonicRegression(y_min=0,y_max=1,out_of_bounds='clip',increasing=True).fit(x,y)
                        predict=model.predict
                        fits.append({'fold':heldout,'train_questions':len(train),'test_questions':len(test),'knots':len(model.X_thresholds_)})
                    for d in test:calibrated[d['question_id']]=predict(d['scores'])
                before=[];after=[];raw_correct=[];cal_correct=[];majority=[]
                for d in data:
                    y=np.array(d['cache'][evaluator+'_labels']);raw=d['scores'];cal=calibrated[d['question_id']]
                    groups=np.array(d['cache']['group_ids']);first=np.array(d['cache']['group_first_indices'])
                    before.append(float(np.mean((raw-y)**2)));after.append(float(np.mean((cal-y)**2)))
                    iraw=selected_index(raw,groups,first,'weighted');ical=selected_index(cal,groups,first,'weighted');imaj=selected_index(raw,groups,first,'majority')
                    raw_correct.append(int(y[iraw]));cal_correct.append(int(y[ical]));majority.append(int(y[imaj]))
                    question_details.append({'prm':prm,'domain':d['domain'],'evaluator':evaluator,'method':method,'question_id':d['question_id'],'heldout_fold':d['fold'],
                        'raw_brier':before[-1],'crossfit_brier':after[-1],'raw_weighted_correct':raw_correct[-1],'calibrated_weighted_correct':cal_correct[-1],'majority_correct':majority[-1],
                        'raw_ece':ece(raw,y),'crossfit_ece':ece(cal,y)})
                difference,low,high=interval(np.array(cal_correct)-raw_correct)
                bdiff,blo,bhi=interval(np.array(after)-before)
                raw=np.concatenate([d['scores'] for d in data]);cal=np.concatenate([calibrated[d['question_id']] for d in data]);ys=np.concatenate([d['cache'][evaluator+'_labels'] for d in data])
                result.append({'generator':'Llama-3.2-3B-Instruct','benchmark':'math500','prm':prm,'domain':data[0]['domain'],'evaluator':evaluator,'method':method,
                    'questions':len(data),'n':256,'fold_rule':'sha256(problem) mod5; question disjoint',
                    'raw_brier':float(np.mean(before)),'crossfit_brier':float(np.mean(after)),'brier_difference':bdiff,'brier_difference_ci95_low':blo,'brier_difference_ci95_high':bhi,
                    'raw_ece':ece(raw,ys),'crossfit_ece':ece(cal,ys),'raw_weighted_accuracy':float(np.mean(raw_correct)),
                    'crossfit_weighted_accuracy':float(np.mean(cal_correct)),'majority_accuracy':float(np.mean(majority)),'weighted_accuracy_difference':difference,
                    'weighted_difference_ci95_low':low,'weighted_difference_ci95_high':high,'fold_fits':json.dumps(fits)})
        print(f'calibrated {prm} {len(data)} question-disjoint pools',flush=True)
    dump_csv(root/'crossfit_calibration_summary.csv',result)
    (root/'crossfit_calibration_questions.jsonl').write_text(''.join(json.dumps(d)+'\n' for d in question_details))
    print(json.dumps({'status':'completed','models':len(result)//4,'summary_rows':len(result)}),flush=True)


if __name__=='__main__':main()

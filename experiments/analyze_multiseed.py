#!/usr/bin/env python3
"""Analyze completed independent pools, reusing one answer cache per seed."""
from __future__ import annotations
import argparse
import json
import signal
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np
from revision_analysis import question_answers,selected_index,aggregate_scores,auc,auprc,BUDGETS,AGGREGATES,timeout_handler
from summarize_revision import dump_csv
from revision_run import atomic_json,sha256


def completed(path):
    metadata=path.with_suffix('.metadata.json')
    return metadata.exists() and json.loads(metadata.read_text()).get('status')=='completed'


@lru_cache(maxsize=32)
def hierarchical_draws(questions,seeds,repetitions):
    # Reuse the same paired draws across comparisons. Preserve the exact RNG
    # call order used before vectorization, including question/seed nesting.
    rng=np.random.default_rng(26110303)
    qdraw=np.empty((repetitions,questions),dtype=np.int64)
    sdraw=np.empty((repetitions,seeds),dtype=np.int64)
    for i in range(repetitions):
        qdraw[i]=rng.integers(0,questions,questions)
        sdraw[i]=rng.integers(0,seeds,seeds)
    return qdraw,sdraw


def paired_hierarchical(values,repetitions=2000):
    # rows=questions, columns=independent seeds. Both structures are resampled;
    # seeds never inflate the number of unique benchmark questions.
    values=np.asarray(values,dtype=float)
    qdraw,sdraw=hierarchical_draws(len(values),values.shape[1],repetitions)
    means=values[qdraw[:,:,None],sdraw[:,None,:]].mean(axis=(1,2))
    return float(values.mean()),float(np.quantile(means,.025)),float(np.quantile(means,.975))


def summarize_outcomes(root, outcomes, available):
    """Rebuild paired summaries from the exact retained per-question outcomes."""
    grouped=defaultdict(list)
    for r in outcomes:grouped[(r['prm'],r['benchmark'],r['evaluator'],r['n'],r['aggregate'],r['strategy'],r['domain'])].append(r)
    summaries=[];margins=[]
    for key,rows in grouped.items():
        byseed=defaultdict(dict)
        for r in rows:
            if r['question_id'] in byseed[r['seed']]:raise ValueError('Duplicate per-question sampling outcome')
            if r['correct'] not in (0,1):raise ValueError('Nonbinary final-answer indicator')
            byseed[r['seed']][r['question_id']]=r['correct']
        seeds=sorted(byseed);ids=sorted(set.intersection(*(set(byseed[s]) for s in seeds)))
        expected=200 if key[1]=='math200_stratified' else 90 if key[1]=='aime90' else None
        if expected is None or len(ids)!=expected or any(len(byseed[s])!=expected for s in seeds):
            raise ValueError('Sampling summary does not cover the complete frozen benchmark')
        values=np.array([[byseed[s][q] for s in seeds] for q in ids])
        mean,low,high=paired_hierarchical(values)
        seedmeans=values.mean(0)
        summaries.append(dict(zip(['prm','benchmark','evaluator','n','aggregate','strategy','domain'],key),questions=len(ids),seeds=len(seeds),
            accuracy=mean,seed_accuracy=json.dumps({s:float(v) for s,v in zip(seeds,seedmeans)}),seed_sd=float(np.std(seedmeans,ddof=1)) if len(seeds)>1 else None,
            hierarchical_ci95_low=low,hierarchical_ci95_high=high,status='complete_three_seed' if len(seeds)==3 else 'partial_no_stability_claim'))
        for baseline_n in ([64] if key[3]==128 else [128,64] if key[3]==256 else []):
            before=grouped.get((*key[:3],baseline_n,*key[4:]))
            if not before:continue
            before_index={(r['seed'],r['question_id']):r['correct'] for r in before}
            difference=np.array([[byseed[s][q]-before_index[(s,q)] for s in seeds] for q in ids])
            d,lo,hi=paired_hierarchical(difference)
            margins.append(dict(zip(['prm','benchmark','evaluator','n','aggregate','strategy','domain'],key),baseline_n=baseline_n,questions=len(ids),seeds=len(seeds),
                accuracy_difference=d,ci95_low=lo,ci95_high=hi,seed_differences=json.dumps({s:float(v) for s,v in zip(seeds,difference.mean(0))})))
    paired=[]
    for key,current in grouped.items():
        if key[0]=='generator_only' or key[5] not in ['naive','weighted']:continue
        baseline=grouped.get(('generator_only',key[1],key[2],key[3],'last','majority','native'))
        if not baseline:continue
        left={(r['question_id'],r['seed']):r['correct'] for r in current};right={(r['question_id'],r['seed']):r['correct'] for r in baseline}
        seeds=sorted({s for q,s in left});ids=sorted({q for q,s in left if all((q,t) in left and (q,t) in right for t in seeds)})
        matrix=np.array([[left[q,s]-right[q,s] for s in seeds] for q in ids])
        d,lo,hi=paired_hierarchical(matrix)
        paired.append(dict(zip(['prm','benchmark','evaluator','n','aggregate','strategy','domain'],key),comparison='PRM minus majority at same N',questions=len(ids),seeds=len(seeds),
            accuracy_difference=d,ci95_low=lo,ci95_high=hi,seed_differences=json.dumps({s:float(v) for s,v in zip(seeds,matrix.mean(0))})))
    dump_csv(root/'multiseed_scaling_summary.csv',summaries);dump_csv(root/'multiseed_marginal_gains.csv',margins)
    dump_csv(root/'multiseed_strategy_comparisons.csv',paired)
    atomic_json(root/'multiseed_analysis_metadata.json',{'status':'completed_current_available_files','completed_models':available,'outcome_rows':len(outcomes),'summary_rows':len(summaries),'outcomes_sha256':sha256(root/'multiseed_outcomes.jsonl'),'code_sha256':sha256(Path(__file__))})
    print(json.dumps({'available_score_pools':len(available),'summaries':len(summaries)}),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--from-outcomes',action='store_true',help='Rebuild summaries from the supplied complete per-question outcomes without model inputs.')
    a=p.parse_args();root=a.root
    signal.signal(signal.SIGALRM,timeout_handler)
    if a.from_outcomes:
        path=root/'multiseed_outcomes.jsonl'
        metadata=json.loads((root/'multiseed_analysis_metadata.json').read_text())
        if metadata.get('outcomes_sha256') and sha256(path)!=metadata['outcomes_sha256']:
            raise ValueError('Retained multiseed outcome identity differs')
        outcomes=list(map(json.loads,path.open()))
        if len(outcomes)!=metadata['outcome_rows']:
            raise ValueError('Retained multiseed outcomes have incomplete row coverage')
        summarize_outcomes(root,outcomes,metadata['completed_models'])
        return
    outcomes=[];available=[]
    for seed in [26110301,26110302,26110303]:
        source=root/f'multiseed_{seed}.jsonl'
        if not completed(source):continue
        source_metadata=json.loads(source.with_suffix('.metadata.json').read_text())
        if sha256(source)!=source_metadata['output_sha256']:
            raise ValueError('Completed generation-pool hash differs')
        rows=list(map(json.loads,source.open()));byid={r['question_id']:r for r in rows}
        if len(rows)!=source_metadata['questions_expected'] or len(byid)!=len(rows):
            raise ValueError('Completed generator pool has duplicate or missing questions')
        cache=root/'multiseed_answer_cache'/str(seed);cache.mkdir(parents=True,exist_ok=True)
        answers={}
        for row in rows:answers[row['question_id']]=question_answers(row,row['benchmark'],cache/(row['question_id'].replace(':','_')+'.json'))
        # Generator baselines exist before PRM scoring finishes and need no
        # reward model. Keep one copy per seed rather than per PRM.
        for row in rows:
            cached=answers[row['question_id']]
            groups=np.asarray(cached['group_ids']);first=np.asarray(cached['group_first_indices'])
            for evaluator in ['legacy','strict']:
                for n in BUDGETS:
                    labels=np.asarray(cached[evaluator+'_labels'][:n])
                    for strategy in ['first','majority','oracle']:
                        chosen=None if strategy=='oracle' else 0 if strategy=='first' else selected_index(np.ones(n),groups[:n],first,'majority')
                        outcomes.append({'seed':seed,'prm':'generator_only','benchmark':'math200_stratified' if row['benchmark']=='math500' else 'aime90','year':row['benchmark'],
                            'question_id':row['question_id'],'evaluator':evaluator,'domain':'native','n':n,'aggregate':'last','strategy':strategy,
                            'correct':int(labels.any()) if chosen is None else int(labels[chosen]),'selected_candidate':chosen,'auc':None,'auprc':None,
                            'candidate_correct_fraction':float(labels.mean()),'oracle':int(labels.any())})
        files=list(root.glob(f'scores_{seed}_*.jsonl'))
        for path in files:
            if not completed(path):continue
            if 'Skywork7B' in path.name and path.name!=f'scores_{seed}_Skywork7B_precast.jsonl' and completed(root/f'scores_{seed}_Skywork7B_precast.jsonl'):continue
            if path.name in [f'scores_{seed}_Skywork7B.jsonl',f'scores_{seed}_Skywork7B_cached.jsonl'] and completed(root/f'scores_{seed}_Skywork7B_fast.jsonl'):continue
            if path.name==f'scores_{seed}_Skywork7B.jsonl' and completed(root/f'scores_{seed}_Skywork7B_cached.jsonl'):continue
            score_rows=list(map(json.loads,path.open()));meta=json.loads(path.with_suffix('.metadata.json').read_text())
            if (len(score_rows)!=len(rows) or {r['question_id'] for r in score_rows}!=set(byid)
                    or len({r['question_id'] for r in score_rows})!=len(score_rows)):
                raise ValueError('Completed score pool has duplicate or missing questions')
            if sha256(path)!=meta['output_sha256'] or meta['input_sha256']!=source_metadata['output_sha256']:
                raise ValueError('Completed score output/input hashes differ')
            interface=meta['arguments'].get('interface','archived');name=score_rows[0]['prm']+('_official' if interface=='official' else '')
            available.append({'seed':seed,'prm':name,'questions':len(rows),'score_output_sha256':meta['output_sha256']})
            for row in score_rows:
                source_row=byid[row['question_id']]
                if (row['completions']!=source_row['completions'] or len(row['scores'])!=len(source_row['completions'])
                        or row.get('candidate_seeds')!=source_row.get('candidate_seeds')):
                    raise ValueError('New pool candidate identity, seed, or score coverage mismatch')
                cached=answers[row['question_id']];groups=np.asarray(cached['group_ids']);first=np.asarray(cached['group_first_indices'])
                for evaluator in ['legacy','strict']:
                    labels_all=np.asarray(cached[evaluator+'_labels'])
                    domains=['native','pure_probability'] if row['prm']=='PURE_PRM_7B' else ['native']
                    for domain in domains:
                        aggregates,steps=aggregate_scores(row['scores'],domain)
                        for n in BUDGETS:
                            labels=labels_all[:n];g=groups[:n]
                            for aggregate in AGGREGATES:
                                values=aggregates[aggregate][:n]
                                if not np.all(np.isfinite(values)):continue
                                candidate_auc=auc(labels,values);candidate_auprc=auprc(labels,values)
                                prevalence=float(labels.mean());oracle=int(labels.any())
                                for strategy in ['naive','weighted']+(['majority','first','oracle'] if aggregate=='last' else []):
                                    if strategy=='oracle':correct=int(labels.any());chosen=None
                                    elif strategy=='first':correct=int(labels[0]);chosen=0
                                    else:
                                        weights=np.exp(values-values.max()) if aggregate=='product' and strategy=='weighted' else values
                                        chosen=selected_index(weights,g,first,strategy);correct=int(labels[chosen])
                                    outcomes.append({'seed':seed,'prm':name,'benchmark':'math200_stratified' if row['benchmark']=='math500' else 'aime90','year':row['benchmark'],
                                        'question_id':row['question_id'],'evaluator':evaluator,'domain':domain,'n':n,'aggregate':aggregate,'strategy':strategy,'correct':correct,'selected_candidate':chosen,
                                        'auc':candidate_auc,'auprc':candidate_auprc,'candidate_correct_fraction':prevalence,'oracle':oracle})
            print(f'analyzed {seed} {name}',flush=True)
    path=root/'multiseed_outcomes.jsonl';path.write_text(''.join(json.dumps(r)+'\n' for r in outcomes))
    summarize_outcomes(root,outcomes,available)

if __name__=='__main__':main()

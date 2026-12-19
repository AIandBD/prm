"""Validate, combine and analyze only a complete new100-question timing matrix."""
from __future__ import annotations
import argparse
import csv
import gzip
import json
import time
from pathlib import Path
import numpy as np
from analyze_revision_cost import timing_summary
from analyze_multiseed import paired_hierarchical
from revision_run import atomic_json,sha256
from summarize_revision import dump_csv,interval


OLD_FILES={'generation':'generation_cost.json','llama':'cost_Llama_PRM800K.json','qwen':'cost_QwenPRM800K_official.json',
           'sky1':'cost_Skywork-o1-Open-PRM-Qwen-2.5-1.5B.json','sky7':'cost_Skywork7B.json'}


def prepare(root):
    protocol=json.loads((root/'protocol.json').read_text());source=Path(protocol['source_run'])
    questions=[json.loads(l)['question_id'] for l in (root/'cost_math100_questions.jsonl').open()]
    expected={(n,rep,q) for n in protocol['budgets'] for rep in range(3) for q in questions}
    stages=[];inputs=[]
    for stage,settings in protocol['stages'].items():
        rows=[];checks=[]
        for shard in range(protocol['shards']):
            path=root/f'{stage}_shard{shard}.json';d=json.loads(path.read_text())
            if d['status']!='completed' or d['protocol_sha256']!=sha256(root/'protocol.json'):raise ValueError('Timing not complete: '+path.name)
            if 'RTX 5880' not in d['gpu_name'] or d['settings']!=settings:raise ValueError('Configuration mismatch')
            if stage!='generation' and not d['representative_validation']['scores_within_tolerance']:raise ValueError('Scorer failed validation')
            rows+=d['records'];inputs.append({'file':path.name,'sha256':sha256(path)});checks.append(d.get('representative_validation'))
        observed=[(r['n'],r['repeat'],r['question_id']) for r in rows]
        if len(observed)!=len(expected) or len(set(observed))!=len(expected) or set(observed)!=expected:raise ValueError('Missing/duplicate timing requests')
        if any(r['seconds']<=0 or r['physical_gpu'] not in [1,2,3] for r in rows):raise ValueError('Timing record guard')
        name=settings['model'] if stage=='generation' else settings['prm']+('_official' if settings['interface']=='official' else '')
        stages.append({'stage':'generation' if stage=='generation' else 'scoring','key':stage,'prm':name,'records':rows,
            'old10':json.loads((source/OLD_FILES[stage]).read_text())['records'],'validation':checks})
    compact=source.parent/'length_aggregation/budget_inputs.json.gz'
    with gzip.open(compact,'rt') as f:old=json.load(f)
    if set(old['accuracy_questions'])!=set(questions):raise ValueError('Accuracy sample changed')
    data={'stages':stages,'accuracy_questions':old['accuracy_questions'],'accuracy':old['accuracy'],
          'aggregation_means':old['aggregation_means'],'generation_seeds':old['generation_seeds']}
    with gzip.open(root/'cost100_analysis_inputs.json.gz','wt') as f:json.dump(data,f,separators=(',',':'))
    atomic_json(root/'cost100_inputs.json',{'status':'completed','timing_shards':inputs,'accuracy_compact_sha256':sha256(compact),
       'input_sha256':sha256(root/'cost100_analysis_inputs.json.gz'),'records':sum(len(s['records']) for s in stages)})


def replay(root):
    m=json.loads((root/'cost100_inputs.json').read_text());path=root/'cost100_analysis_inputs.json.gz'
    if sha256(path)!=m['input_sha256']:raise ValueError('Compact inputs changed')
    with gzip.open(path,'rt') as f:d=json.load(f)
    summaries=[];bridge=[]
    for stage in d['stages']:
        fresh=timing_summary(stage['records'],stage['stage'],stage['prm']);old=timing_summary(stage['old10'],stage['stage'],stage['prm'])
        summaries+=fresh
        for new,prev in zip(fresh,old):
            if new['n']!=prev['n']:raise ValueError('Budget ordering')
            n=new['n'];newmeans=json.loads(new['question_timing_means']);oldmeans=json.loads(prev['question_timing_means']);ids=sorted(oldmeans)
            a=np.array([newmeans[q] for q in ids]);b=np.array([oldmeans[q] for q in ids])
            draws=np.random.default_rng(26110823).integers(0,10,(2000,10));ratios=a[draws].mean(1)/b[draws].mean(1)
            low,high=np.quantile(ratios,[.025,.975])
            old_records=[r for r in stage['old10'] if r['n']==n]
            new_records=[r for r in stage['records'] if r['n']==n and r['question_id'] in ids]
            if len(old_records)!=30 or len(new_records)!=30:raise ValueError('Bridge repetition coverage')
            old_tokens=float(np.mean([r.get('output_tokens',0) for r in old_records])) if stage['stage']=='generation' else None
            new_tokens=float(np.mean([r.get('output_tokens',0) for r in new_records])) if stage['stage']=='generation' else None
            bridge.append({'stage':stage['stage'],'prm':stage['prm'],'n':n,'questions':10,'old10_mean_seconds':float(b.mean()),
                'new_same10_mean_seconds':float(a.mean()),'same10_ratio_new_old':float(a.mean()/b.mean()),'ratio_ci95_low':float(low),'ratio_ci95_high':float(high),
                'new100_mean_seconds':new['mean_gpu_seconds_per_question'],'new100_to_old10_ratio':new['mean_gpu_seconds_per_question']/float(b.mean()),
                'old10_mean_generated_tokens':old_tokens,'new_same10_mean_generated_tokens':new_tokens,
                'generation_workload_token_ratio':new_tokens/old_tokens if old_tokens else None,
                'bridge_interpretation':'Separate-session comparison at identical request settings; generated workloads can differ, so timing ratio is not isolated hardware drift.'})
    profiles={(r['stage'],r['prm'],r['n']):json.loads(r['question_timing_means']) for r in summaries}
    models=sorted({r['prm'] for r in summaries if r['stage']=='scoring'});g='Llama-3.2-3B-Instruct'
    ids=sorted(d['accuracy_questions']);idx={q:i for i,q in enumerate(d['accuracy_questions'])}
    acc={(r['prm'],r['indicator'],r['n'],r['strategy']):np.array(r['correct'])[[idx[q] for q in ids]] for r in d['accuracy']}
    qcost={k:np.array([v[q] for q in ids]) for k,v in profiles.items()};means={k:v.mean() for k,v in qcost.items()}
    agg=lambda n,s:d['aggregation_means'][str(n)+':'+s]
    qdraw=np.random.default_rng(26110824).integers(0,100,(5000,100));bmeans={k:v[qdraw].mean(1) for k,v in qcost.items()}
    comparisons=[];frequencies=[];sensitivity=[];marginals=[]
    for model in models:
        for strategy in ['naive','weighted']:
            for allowance in [32,64,128,256]:
                candidates=[n for n in [16,32,64,128,256] if n<allowance]
                budget=means['generation',g,allowance]+agg(allowance,'majority')
                viable=[n for n in candidates if means['generation',g,n]+means['scoring',model,n]+agg(n,strategy)<=budget]
                n=max(viable,default=0);selected=np.zeros(5000,dtype=int)
                for nn in candidates:
                    feasible=bmeans['generation',g,nn]+bmeans['scoring',model,nn]+agg(nn,strategy)<=bmeans['generation',g,allowance]+agg(allowance,'majority')
                    selected[feasible]=nn
                for evaluator in ['legacy','strict']:
                    b=acc['generator_only',evaluator,allowance,'majority']
                    if n:
                        a=acc[model,evaluator,n,strategy];diff,lo,hi=paired_hierarchical(a-b)
                        c=qcost['generation',g,n]+qcost['scoring',model,n]+agg(n,strategy);bc=qcost['generation',g,allowance]+agg(allowance,'majority')
                        ratios=c[qdraw].mean(1)/bc[qdraw].mean(1);rl,rh=np.quantile(ratios,[.025,.975])
                        comparisons.append({'prm':model,'strategy':strategy,'evaluator':evaluator,'prm_n':n,'majority_n':allowance,
                            'questions':100,'generation_seeds':3,'prm_accuracy':float(a.mean()),'majority_accuracy':float(b.mean()),
                            'difference':diff,'ci95_low':lo,'ci95_high':hi,'budget_gpu_seconds':float(budget),
                            'prm_gpu_seconds':float(c.mean()),'resource_fraction':float(c.mean()/bc.mean()),'ratio_ci95_low':float(rl),'ratio_ci95_high':float(rh)})
                    for nn in [0]+candidates:
                        count=int((selected==nn).sum());aa=acc[model,evaluator,nn,strategy] if nn else None
                        frequencies.append({'prm':model,'strategy':strategy,'evaluator':evaluator,'majority_n':allowance,
                            'original_n':n,'selected_n':nn,'frequency':count/5000,'draws':count,
                            'fixed_accuracy':float(aa.mean()) if nn else None,'majority_accuracy':float(b.mean())})
                    sensitivity.append({'prm':model,'strategy':strategy,'evaluator':evaluator,'majority_n':allowance,'original_n':n,
                        'original_n_frequency':float((selected==n).mean()),'no_feasible_frequency':float((selected==0).mean()),'draws':5000})
            for evaluator in ['legacy','strict']:
                y=acc[model,evaluator,256,strategy]-acc[model,evaluator,64,strategy];diff,lo,hi=paired_hierarchical(y)
                c64=qcost['generation',g,64]+qcost['scoring',model,64]+agg(64,strategy)
                c256=qcost['generation',g,256]+qcost['scoring',model,256]+agg(256,strategy)
                cost,cl,ch=interval(c256-c64,seed=26110824,repetitions=2000)
                marginals.append({'prm':model,'strategy':strategy,'evaluator':evaluator,'questions':100,'generation_seeds':3,
                    'accuracy_delta_256_minus_64':diff,'accuracy_ci95_low':lo,'accuracy_ci95_high':hi,
                    'mean_seconds_N64':float(c64.mean()),'mean_seconds_N256':float(c256.mean()),'cost_delta_256_minus_64':cost,'cost_ci95_low':cl,'cost_ci95_high':ch})
    for name,rows in [('cost100_timing_summary.csv',summaries),('cost100_bridge_comparison.csv',bridge),('cost100_matched_budget.csv',comparisons),
                      ('cost100_allocation_frequencies.csv',frequencies),('cost100_allocation_sensitivity.csv',sensitivity),('cost100_marginal_cost_accuracy.csv',marginals)]:dump_csv(root/name,rows)
    atomic_json(root/'cost100_analysis.json',{'status':'completed','timing_questions':100,'accuracy_questions':100,'timing_repeats':3,
        'generation_seeds':3,'timing_records':m['records'],'stages':5,'GPU0_used':False,'rows':{'timing':len(summaries),'bridge':len(bridge),'matched_budget':len(comparisons),'allocation_distribution':len(frequencies),'allocation_sensitivity':len(sensitivity),'marginal':len(marginals)},
        'code_sha256':sha256(Path(__file__)),'input_sha256':sha256(path),'scope':'Fresh homogeneousRTX5880Ada warm100question measurement; old10 timings separate bridge; existing accuracy unchanged; no new accuracy seeds; loading/extraction excluded.',
        'resampling':'Timing question resampling separately from fixed-N accuracy problem/seed resampling. Allocation frequencies descriptive; no mixture accuracy CI.'})
    print(json.dumps({'status':'completed','records':m['records'],'timing_rows':len(summaries),'matched_budget_rows':len(comparisons)}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--from-inputs',action='store_true');a=p.parse_args()
    if not a.from_inputs:prepare(a.root)
    replay(a.root)

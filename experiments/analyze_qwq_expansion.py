#!/usr/bin/env python3
"""Complete-suite paired analysis of the frozen QwQ expansion.

All model/aggregate/context conditions share exactly the same candidates.
Candidate outcomes are computed once and retained for CPU-only table replay.
"""
from __future__ import annotations
import argparse
import json
import signal
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from analyze_qwq_length import complete_box
from fast_prm import FastPRM
from qwq_expansion import PRMS,frozen,read_rows
from revision_analysis import AGGREGATES,aggregate_scores,auc,question_answers,selected_index,timeout_handler
from revision_run import BASE,atomic_json,sha256
from summarize_revision import dump_csv,interval


def outcomes_for_question(row,scores,answers,budgets):
    qid=row['question_id'];baseline=[];outcomes=[]
    full_groups=np.asarray(answers['group_ids']);first=np.asarray(answers['group_first_indices'])
    for n in budgets:
        groups=full_groups[:n]
        majority=selected_index(np.ones(n),groups,first,'majority')
        for evaluator in ('legacy','strict'):
            labels=np.asarray(answers[evaluator+'_labels'][:n])
            baseline.append({'question_id':qid,'benchmark':row['benchmark'],'n':n,'evaluator':evaluator,
                             'first':int(labels[0]),'majority':int(labels[majority]),'oracle':int(labels.any()),
                             'candidate_correct_fraction':float(labels.mean()),
                             'length_finish_fraction':float(np.mean([v=='length' for v in row['finish_reasons'][:n]])),
                             'complete_box_fraction':float(np.mean([complete_box(t) for t in row['completions'][:n]])),
                             'mean_output_tokens':float(np.mean(row['completion_tokens'][:n]))})
    for prm,record in scores.items():
        policies=['full'] if prm=='Llama_PRM800K' else ['full','rolling4096']
        for policy in policies:
            aggregates,_=aggregate_scores(record[policy],'native')
            for n in budgets:
                groups=full_groups[:n];majority=selected_index(np.ones(n),groups,first,'majority')
                for aggregate in AGGREGATES:
                    values=aggregates[aggregate][:n]
                    for evaluator in ('legacy','strict'):
                        labels=np.asarray(answers[evaluator+'_labels'][:n]);ranking=auc(labels,values)
                        for strategy in ('naive','weighted'):
                            weights=np.exp(values-values.max()) if aggregate=='product' and strategy=='weighted' else values
                            selected=selected_index(weights,groups,first,strategy)
                            outcomes.append({'question_id':qid,'benchmark':row['benchmark'],'n':n,'evaluator':evaluator,
                                 'prm':prm,'context_policy':policy,'aggregate':aggregate,'strategy':strategy,
                                 'correct':int(labels[selected]),'majority_correct':int(labels[majority]),
                                 'oracle_correct':int(labels.any()),'selected_candidate':selected,'candidate_auc':ranking})
    return baseline,outcomes


def cpu_encoder(prm):
    from transformers import AutoTokenizer
    engine=FastPRM.__new__(FastPRM);engine.name=prm;engine.native_process=prm.startswith('Qwen2.5')
    if prm=='Llama_PRM800K':relative='UW-Madison-Lee-Lab/Llama-PRM800K'
    else:relative=('Skywork/' if prm.startswith('Skywork-') else 'Qwen/')+prm
    engine.tokenizer=AutoTokenizer.from_pretrained('models/'+relative,local_files_only=True,trust_remote_code=True)
    if prm.startswith('Skywork-'):sys.path.insert(0,str(BASE/'search_local/vendor/skywork_o1_prm'))
    return engine


def collect(root,suite):
    protocol,source_questions=frozen(root)
    source=root/f'{suite}_native16384_n64.jsonl';meta=json.loads(source.with_suffix('.metadata.json').read_text())
    if meta['status']!='completed' or sha256(source)!=meta['output_sha256']:raise ValueError('Generation pool incomplete')
    if meta['protocol_sha256']!=sha256(root/'protocol.json'):raise ValueError('Pool protocol differs')
    rows=read_rows(source);byid={r['question_id']:r for r in rows}
    expected={r['question_id']:r for r in source_questions if (r['benchmark'].startswith('aime') if suite=='aime90' else r['benchmark']=='math500')}
    if set(byid)!=set(expected) or len(rows)!=len(expected):raise ValueError('Incomplete suite questions')
    for r in rows:
        if any(r[k]!=v for k,v in expected[r['question_id']].items()) or len(r['completions'])!=64:raise ValueError('Source identity differs')
    scored={};identities=[];coverage=[];hardware={}
    for prm in PRMS:
        records={};engine=cpu_encoder(prm);steps=maximum=extrapolated=0
        for worker in range(3):
            path=root/f'{suite}_scores_{prm}_worker{worker}.jsonl';m=json.loads(path.with_suffix('.metadata.json').read_text())
            if m['status']!='completed' or m['input_sha256']!=sha256(source) or sha256(path)!=m['output_sha256']:
                raise ValueError('Incomplete score shard or changed identity')
            if m['protocol_sha256']!=sha256(root/'protocol.json'):raise ValueError('Score protocol differs')
            device=m.get('execution',{}).get('gpu_name','NVIDIA RTX 5880 Ada Generation')
            if prm in hardware and hardware[prm]!=device:raise ValueError('Mixed hardware inside one PRM cost series')
            hardware[prm]=device
            identities.append({'path':path.name,'sha256':sha256(path)})
            for r in read_rows(path):
                qid=r['question_id']
                if qid in records or qid not in byid or r['prm']!=prm or r['candidate_seeds']!=byid[qid]['candidate_seeds']:
                    raise ValueError('Duplicate/mismatched score candidate')
                encoded=[engine.encode(byid[qid]['problem'],text) for text in byid[qid]['completions']]
                counts=[len(x[1]) for x in encoded];lengths=[len(x[0]) for x in encoded]
                if counts!=r['step_counts'] or lengths!=r['input_lengths']:raise ValueError('Full-input boundary audit failed')
                for policy in (['full'] if prm=='Llama_PRM800K' else ['full','rolling4096']):
                    if len(r[policy])!=64 or any(len(s)!=n or not np.isfinite(s).all() for s,n in zip(r[policy],counts)):
                        raise ValueError('Missing/nonfinite native step scores')
                steps+=sum(counts);maximum=max(maximum,max(lengths));extrapolated+=sum(v>r['released_context_limit'] for v in lengths)
                records[qid]=r
        if set(records)!=set(byid):raise ValueError('Missing score problems')
        scored[prm]=records
        coverage.append({'prm':prm,'questions':len(byid),'candidates':len(byid)*64,'scored_boundaries_per_policy':steps,
                         'maximum_native_input_tokens':maximum,'full_input_beyond_released_context_candidates':extrapolated,
                         'truncated_candidates':0,'validation':'Every candidate retokenized; full and windowed boundary counts verified'})
    baseline=[];outcomes=[];resources=[]
    cache=root/'answer_cache'/suite;cache.mkdir(parents=True,exist_ok=True)
    for qid in sorted(byid):
        row=byid[qid];answers=question_answers(row,row['benchmark'],cache/(qid.replace(':','_')+'.json'))
        b,o=outcomes_for_question(row,{p:scored[p][qid] for p in PRMS},answers,protocol['budgets'])
        baseline.extend(b);outcomes.extend(o)
        gp=row['generation_profiles']
        for prm in PRMS:
            r=scored[prm][qid]
            for policy in (['full'] if prm=='Llama_PRM800K' else ['full','rolling4096']):
                profile=r['full_profile'] if policy=='full' else r['rolling_profile']
                if prm=='Llama_PRM800K':
                    parts=r['block_profiles'];score32=sum(p['forward_seconds'] for p in parts[:1]);score64=sum(p['forward_seconds'] for p in parts)
                else:
                    times=profile['call_seconds'] if policy=='full' else profile['candidate_forward_seconds']
                    if len(times)!=64:raise ValueError('Per-candidate cost coverage incomplete')
                    score32=sum(times[:32]);score64=sum(times)
                resources.append({'question_id':qid,'benchmark':row['benchmark'],'prm':prm,'context_policy':policy,
                                  'generation_gpu':'NVIDIA RTX 5880 Ada Generation','scoring_gpu':hardware[prm],
                                  'generation32_seconds':gp[0]['seconds'],'generation64_seconds':sum(p['seconds'] for p in gp),
                                  'scoring32_seconds':score32,'scoring64_seconds':score64,
                                  'score_peak_allocated_bytes':profile['peak_allocated_bytes'],
                                  'score_peak_reserved_bytes':profile['peak_reserved_bytes']})
    for kind,values in [('baseline_outcomes',baseline),('PRM_outcomes',outcomes),('resources',resources)]:
        (root/f'{suite}_{kind}.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in values))
    return baseline,outcomes,resources,{'coverage':coverage,'score_sources':identities,'source_sha256':sha256(source)}


def summarize(root,suite,baseline,outcomes,resources):
    views=[suite]+(['aime2023','aime2024','aime2025'] if suite=='aime90' else [])
    base_summary=[];prm_summary=[];contrasts=[];costs=[];matched=[]
    def ci(v):return interval(v,seed=261106,repetitions=2000)
    for view in views:
        b=[r for r in baseline if view==suite or r['benchmark']==view]
        o=[r for r in outcomes if view==suite or r['benchmark']==view]
        bg=defaultdict(dict);og=defaultdict(dict)
        for r in b:
            key=r['evaluator'],r['n']; bg[key][r['question_id']]=r
        for r in o:
            key=tuple(r[k] for k in ['prm','context_policy','evaluator','aggregate','strategy','n']);og[key][r['question_id']]=r
        for (evaluator,n),qs in sorted(bg.items()):
            ids=sorted(qs)
            for metric in ['first','majority','oracle','candidate_correct_fraction','length_finish_fraction','complete_box_fraction','mean_output_tokens']:
                mean,lo,hi=ci([qs[q][metric] for q in ids])
                base_summary.append({'suite':suite,'view':view,'evaluator':evaluator,'n':n,'metric':metric,'mean':mean,'ci95_low':lo,'ci95_high':hi,'questions':len(ids)})
        for key,qs in sorted(og.items()):
            ids=sorted(qs);ident=dict(zip(['prm','context_policy','evaluator','aggregate','strategy','n'],key));ident.update(suite=suite,view=view,questions=len(ids))
            values=[qs[q]['correct'] for q in ids];mean,lo,hi=ci(values)
            d,dl,dh=ci([qs[q]['correct']-qs[q]['majority_correct'] for q in ids])
            eligible=[qs[q]['candidate_auc'] for q in ids if qs[q]['candidate_auc'] is not None]
            prm_summary.append({**ident,'accuracy':mean,'ci95_low':lo,'ci95_high':hi,'majority_accuracy':float(np.mean([qs[q]['majority_correct'] for q in ids])),
                    'minus_majority':d,'minus_majority_ci95_low':dl,'minus_majority_ci95_high':dh,
                    'candidate_auc':float(np.mean(eligible)) if eligible else None,'auc_eligible_questions':len(eligible)})
            comparisons=[]
            if key[-1]==64:comparisons.append(('N64 minus N32',(*key[:-1],32)))
            if key[3]!='last':comparisons.append((key[3]+' minus last',(*key[:3],'last',*key[4:])))
            if key[1]=='rolling4096':comparisons.append(('rolling4096 minus full',(key[0],'full',*key[2:])))
            for label,other in comparisons:
                old=og[other]
                if set(old)!=set(qs):raise ValueError('Paired condition question mismatch')
                d,lo,hi=ci([qs[q]['correct']-old[q]['correct'] for q in ids])
                contrasts.append({**ident,'comparison':label,'difference':d,'ci95_low':lo,'ci95_high':hi})
    grouped=defaultdict(list)
    for r in resources:grouped[r['prm'],r['context_policy']].append(r)
    for (prm,policy),rs in sorted(grouped.items()):
        gen_devices={r.get('generation_gpu','NVIDIA RTX 5880 Ada Generation') for r in rs}
        score_devices={r.get('scoring_gpu','NVIDIA RTX 5880 Ada Generation') for r in rs}
        if len(gen_devices)!=1 or len(score_devices)!=1:raise ValueError('Resource rows require a single hardware type per stage')
        generation_gpu=next(iter(gen_devices));scoring_gpu=next(iter(score_devices))
        comparable=generation_gpu==scoring_gpu
        for n in (32,64):
            gen=[r[f'generation{n}_seconds'] for r in rs];score=[r[f'scoring{n}_seconds'] for r in rs]
            for stage,values in [('generation',gen),('scoring_forward',score),('generation_plus_scoring_forward',np.asarray(gen)+score)]:
                mean,lo,hi=ci(values)
                if stage=='generation_plus_scoring_forward' and not comparable:mean=lo=hi=None
                costs.append({'suite':suite,'prm':prm,'context_policy':policy,'n':n,'stage':stage,'mean_gpu_seconds':mean,'ci95_low':lo,'ci95_high':hi,
                    'generation_gpu':generation_gpu,'scoring_gpu':scoring_gpu,'hardware_comparable':comparable,
                    'questions':len(rs),'score_peak_allocated_bytes':max(r['score_peak_allocated_bytes'] for r in rs),
                    'scope':'Actual sequential 32-candidate request blocks; loading/validation/CPU parsing excluded; different GPU types retained as separate resource components'})
        ids=sorted(r['question_id'] for r in rs);resource={r['question_id']:r for r in rs}
        consumed=np.array([resource[q]['generation32_seconds']+resource[q]['scoring32_seconds'] for q in ids])
        allowance=np.array([resource[q]['generation64_seconds'] for q in ids])
        draws=np.random.default_rng(261106).integers(0,len(ids),(2000,len(ids)))
        ratios=consumed[draws].mean(axis=1)/allowance[draws].mean(axis=1)
        for evaluator in ('legacy','strict'):
            majority={r['question_id']:r['majority'] for r in baseline if r['evaluator']==evaluator and r['n']==64}
            for strategy in ('naive','weighted'):
                chosen={r['question_id']:r['correct'] for r in outcomes if r['prm']==prm and r['context_policy']==policy and
                        r['evaluator']==evaluator and r['n']==32 and r['aggregate']=='last' and r['strategy']==strategy}
                if set(chosen)!=set(ids) or set(majority)!=set(ids):raise ValueError('Resource comparison question mismatch')
                d,lo,hi=ci([chosen[q]-majority[q] for q in ids])
                matched.append({'suite':suite,'prm':prm,'context_policy':policy,'evaluator':evaluator,'aggregate':'last','strategy':strategy,
                        'PRM_n':32,'majority_n':64,'questions':len(ids),'PRM_accuracy':float(np.mean([chosen[q] for q in ids])),
                        'majority_accuracy':float(np.mean([majority[q] for q in ids])),'difference':d,'ci95_low':lo,'ci95_high':hi,
                        'generation_gpu':generation_gpu,'scoring_gpu':scoring_gpu,'hardware_comparable':comparable,
                        'PRM_generation_gpu_seconds':float(np.mean([resource[q]['generation32_seconds'] for q in ids])),
                        'PRM_scoring_gpu_seconds':float(np.mean([resource[q]['scoring32_seconds'] for q in ids])),
                        'PRM_mean_gpu_seconds':float(consumed.mean()) if comparable else None,'majority_mean_gpu_seconds':float(allowance.mean()),
                        'time_ratio':float(consumed.mean()/allowance.mean()) if comparable else None,
                        'time_ratio_ci95_low':float(np.quantile(ratios,.025)) if comparable else None,
                        'time_ratio_ci95_high':float(np.quantile(ratios,.975)) if comparable else None,
                        'within_measured_majority_allowance':bool(consumed.mean()<=allowance.mean()) if comparable else None,
                        'budget_selection':'Predeclared N32+PRM versus N64 majority; all pairs reported regardless of feasibility or accuracy'})
    for name,values in [('baseline_summary',base_summary),('PRM_summary',prm_summary),('paired_comparisons',contrasts),('cost_summary',costs),('matched_budget',matched)]:
        dump_csv(root/f'{suite}_{name}.csv',values)
    return {'baseline_summary_rows':len(base_summary),'PRM_summary_rows':len(prm_summary),'paired_comparison_rows':len(contrasts),'cost_summary_rows':len(costs),'matched_budget_rows':len(matched)}


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--suite',choices=['aime90','math200'],required=True)
    p.add_argument('--from-outcomes',action='store_true');a=p.parse_args();root=a.root.resolve()
    signal.signal(signal.SIGALRM,timeout_handler)
    meta_path=root/f'{a.suite}_analysis.json'
    if a.from_outcomes:
        meta=json.loads(meta_path.read_text());data=[]
        for name in ['baseline_outcomes','PRM_outcomes','resources']:
            path=root/f'{a.suite}_{name}.jsonl'
            if sha256(path)!=meta['outcome_sha256'][name]:raise ValueError('Retained outcome identity changed')
            data.append(read_rows(path))
        result=summarize(root,a.suite,*data)
        print(json.dumps({'status':'replayed',**result}));return
    b,o,r,evidence=collect(root,a.suite);result=summarize(root,a.suite,b,o,r)
    atomic_json(meta_path,{'status':'completed','suite':a.suite,**result,**evidence,
          'outcome_sha256':{name:sha256(root/f'{a.suite}_{name}.jsonl') for name in ['baseline_outcomes','PRM_outcomes','resources']},
          'code_sha256':sha256(Path(__file__)),'protocol_sha256':sha256(root/'protocol.json'),
          'uncertainty':'2000 paired problem-cluster bootstrap draws; one generator seed pool; no candidate pseudoreplication',
          'context_interpretation':'Full-input scores for the three 4096-position models are native positional extrapolation, with paired question-retaining 4096-window sensitivity.'})
    print(json.dumps({'status':'completed','suite':a.suite,**result}))


if __name__=='__main__':main()

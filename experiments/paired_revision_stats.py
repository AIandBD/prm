#!/usr/bin/env python3
"""Question-paired archive comparisons, strata, ranking and year sensitivity."""
from __future__ import annotations
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import binomtest, norm
from summarize_revision import dump_csv,interval


MATCHED_GROUPS={
    'RLHFlow_Llama3.1_8B':('Llama3.1-8B-PRM-Deepseek-Data','Llama3.1-8B-PRM-Mistral-Data'),
    'Llemma7B_process_data':('llemma_7b_prm_prm800k','llemma_7b_prm_metamath'),
    'Qwen2.5_Math7B_disclosed_base':('Skywork-o1-Open-PRM-Qwen-2.5-7B','Qwen2.5-Math-7B-PRM800K','math-psa'),
}


def row_key(r):return (r['generator'],r['benchmark'],r['prm'],r['domain'],r['n'],r['aggregate'],r['strategy'],r['evaluator'])


def primary_statistics(root):
    """Keep primary intervals on one aligned per-question protocol.

    These tables supplement the original aggregate figures. They never use
    a published aggregate as one side of a paired comparison.
    """
    from revision_run import atomic_json, sha256
    names=('Llama_PRM800K','Skywork-o1-Open-PRM-Qwen-2.5-7B')
    paths=[root/'analysis'/f'Llama-3.2-3B-Instruct_{b}_outcomes.jsonl'
           for b in ['math500','aime2023','aime2024','aime2025']]
    if not all(p.exists() for p in paths):
        # The reproducibility package includes the small exact rows needed
        # for the primary statistics, separately from the bulky 13-PRM file.
        paths=[root/'primary_outcomes.jsonl']
    index=defaultdict(dict)
    for path in paths:
        meta=(root/'primary_statistics_metadata.json') if path.name=='primary_outcomes.jsonl' else path.with_name(path.name.replace('_outcomes.jsonl','_metadata.json'))
        saved=json.loads(meta.read_text())
        if saved.get('status')!='completed' or saved.get('unmatched_question_model_rows',0):
            raise ValueError('Primary paired statistics require completed aligned inputs')
        if path.name=='primary_outcomes.jsonl' and saved['compact_outcomes_sha256']!=sha256(path):
            raise ValueError('Packaged primary outcomes digest differs from completed metadata')
        for line in path.open():
            r=json.loads(line)
            if (r['prm'] not in names or r['domain']!='native' or r['n']!=256
                    or r['aggregate']!='last'):
                continue
            if not r['ordered_candidates_match_root'] or r['correct'] not in [0,1]:
                raise ValueError('Primary outcomes violate identity or binary-label contract')
            index[row_key(r)][r['question_id']]=r
            if r['benchmark'].startswith('aime'):
                pooled=dict(r,benchmark='aime90')
                index[row_key(pooled)][r['question_id']]=pooled
    accuracies=[];comparisons=[]
    z=float(norm.ppf(.975))
    for key,byquestion in sorted(index.items()):
        values=np.asarray([byquestion[q]['correct'] for q in sorted(byquestion)],dtype=float)
        n=len(values);p=float(values.mean());denominator=1+z*z/n
        centre=(p+z*z/(2*n))/denominator
        radius=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/denominator
        accuracies.append(dict(zip(['generator','benchmark','prm','domain','n','aggregate','strategy','evaluator'],key),
            questions=n,correct_questions=int(values.sum()),accuracy=p,
            wilson_ci95_low=float(centre-radius),wilson_ci95_high=float(centre+radius),
            source='supplementary aligned per-question reanalysis'))
    def compare(key_a,key_b,label):
        left,right=index[key_a],index[key_b]
        if set(left)!=set(right):
            raise ValueError('Primary comparisons must include the same complete question set')
        shared=sorted(left)
        x=np.asarray([left[q]['correct'] for q in shared]);y=np.asarray([right[q]['correct'] for q in shared])
        mean,low,high=interval(x-y,repetitions=2000)
        discordant=int(np.sum(x!=y));wins=int(np.sum((x==1)&(y==0)))
        comparisons.append({'generator':key_a[0],'benchmark':key_a[1],'comparison':label,
            'prm_a':key_a[2],'prm_b':key_b[2],'aggregate_a':key_a[5],'aggregate_b':key_b[5],
            'strategy_a':key_a[6],'strategy_b':key_b[6],'domain_a':key_a[3],'domain_b':key_b[3],
            'n':key_a[4],'evaluator':key_a[7],'paired_questions':len(shared),
            'accuracy_a':float(x.mean()),'accuracy_b':float(y.mean()),'difference':mean,
            'ci95_low':low,'ci95_high':high,'discordant_questions':discordant,'wins_a':wins,
            'mcnemar_exact_p':float(binomtest(wins,discordant,.5).pvalue) if discordant else 1.,
            'bootstrap_repetitions':2000,'bootstrap_seed':261103,'question_order':'sorted question_id',
            'source':'supplementary aligned per-question reanalysis'})
    for benchmark in ['math500','aime2023','aime2024','aime2025','aime90']:
        for evaluator in ['legacy','strict']:
            def key(prm,strategy):
                return ('Llama-3.2-3B-Instruct',benchmark,prm,'native',256,'last',strategy,evaluator)
            for strategy in ['first','majority','oracle']:
                a,b=index[key(names[0],strategy)],index[key(names[1],strategy)]
                if set(a)!=set(b) or any(a[q]['correct']!=b[q]['correct'] for q in a):
                    raise ValueError('Shared generator baselines differ between PRM rows')
            for prm in names:
                for strategy in ['naive','weighted']:
                    compare(key(prm,strategy),key(prm,'majority'),strategy+'_minus_majority')
                    compare(key(prm,strategy),key(prm,'first'),strategy+'_minus_first')
                    compare(key(prm,'oracle'),key(prm,strategy),'oracle_minus_'+strategy)
            for strategy in ['naive','weighted']:
                compare(key(names[1],strategy),key(names[0],strategy),'Skywork7B_minus_LlamaPRM800K')
    dump_csv(root/'primary_accuracy_uncertainty.csv',accuracies)
    dump_csv(root/'primary_paired_comparisons.csv',comparisons)
    compact=[index[key][q] for key in sorted(index) if key[1]!='aime90' for q in sorted(index[key])]
    compact_path=root/'primary_outcomes.jsonl'
    compact_path.write_text(''.join(json.dumps(r)+'\n' for r in compact))
    # Calculate both score-calibration intervals from the same clustered
    # candidate labels used above, rather than a separate wrapper parser.
    calibration_path=root/'analysis/Llama-3.2-3B-Instruct_math500_calibration_questions.jsonl'
    if not calibration_path.exists():
        calibration_path=root/'primary_calibration_questions.jsonl'
        saved=json.loads((root/'primary_statistics_metadata.json').read_text())
        if saved['compact_calibration_sha256']!=sha256(calibration_path):
            raise ValueError('Packaged primary calibration rows differ from completed metadata')
    calibration=defaultdict(dict)
    for r in map(json.loads,calibration_path.open()):
        if r['prm'] in names and r['domain']=='native' and r['evaluator']=='legacy':
            if not r['ordered_candidates_match_root']:
                raise ValueError('Outcome calibration candidates must align')
            calibration[r['prm']][r['question_id']]=r
    questions=sorted(calibration[names[0]])
    if len(questions)!=500 or set(questions)!=set(calibration[names[1]]):
        raise ValueError('Primary calibration requires the same 500 questions')
    rng=np.random.default_rng(261103)
    qdraw=rng.integers(0,len(questions),(2000,len(questions)))
    cal_summaries=[];cal_points=[];cal_draws=[]
    for prm in names:
        rows=[calibration[prm][q] for q in questions]
        brier=np.asarray([r['brier'] for r in rows])
        counts=np.asarray([r['bins_count'] for r in rows])
        scores=np.asarray([r['bins_score_sum'] for r in rows])
        labels=np.asarray([r['bins_correct_sum'] for r in rows])
        bdraw=brier[qdraw].mean(1)
        edraw=np.abs((scores-labels)[qdraw].sum(1)).sum(1)/counts[qdraw].sum(axis=(1,2))
        point=np.asarray([brier.mean(),np.abs((scores-labels).sum(0)).sum()/counts.sum()])
        draws=np.column_stack([bdraw,edraw])
        cal_points.append(point);cal_draws.append(draws)
        low,high=np.quantile(draws,[.025,.975],axis=0)
        cal_summaries.append({'prm':prm,'evaluator':'legacy','questions':500,'candidates':int(counts.sum()),
            'brier':float(point[0]),'brier_ci95_low':float(low[0]),'brier_ci95_high':float(high[0]),
            'ece':float(point[1]),'ece_ci95_low':float(low[1]),'ece_ci95_high':float(high[1]),
            'bootstrap_repetitions':2000,'bootstrap_seed':261103,'question_order':'sorted question_id',
            'calibration_target':'candidate final-answer correctness; not human step validity'})
    delta=cal_points[0]-cal_points[1]
    low,high=np.quantile(cal_draws[0]-cal_draws[1],[.025,.975],axis=0)
    cal_summaries.append({'prm':'Llama_minus_Skywork7B','evaluator':'legacy','questions':500,'candidates':128000,
        'brier':float(delta[0]),'brier_ci95_low':float(low[0]),'brier_ci95_high':float(high[0]),
        'ece':float(delta[1]),'ece_ci95_low':float(low[1]),'ece_ci95_high':float(high[1]),
        'bootstrap_repetitions':2000,'bootstrap_seed':261103,'question_order':'sorted question_id',
        'calibration_target':'paired candidate final-answer calibration difference'})
    dump_csv(root/'primary_outcome_calibration.csv',cal_summaries)
    compact_calibration=root/'primary_calibration_questions.jsonl'
    compact_calibration.write_text(''.join(json.dumps(calibration[prm][q])+'\n' for prm in names for q in questions))
    atomic_json(root/'primary_statistics_metadata.json',{
        'status':'completed','accuracy_rows':len(accuracies),'paired_rows':len(comparisons),
        'calibration_rows':len(cal_summaries),'compact_outcome_rows':len(compact),
        'compact_outcomes_sha256':sha256(compact_path),'compact_calibration_sha256':sha256(compact_calibration),
        'inputs':[{'path':str(p),'sha256':sha256(p)} for p in paths+[calibration_path]],
        'code_sha256':sha256(Path(__file__)),
        'protocol':'shared ordered candidates, last-step aggregation, N256; sorted question IDs; 2000 draws, seed261103; Wilson individual intervals',
        'original_aggregate_figures':'preserved; never substituted for per-question observations'})
    print(json.dumps({'primary_accuracy_rows':len(accuracies),'primary_paired_rows':len(comparisons)}),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--primary-only',action='store_true',help='Recalculate primary aligned intervals without rebuilding unchanged strata/ranking tables')
    a=p.parse_args();root=a.root
    if a.primary_only:
        primary_statistics(root)
        return
    index=defaultdict(dict)
    for path in (root/'analysis').glob('*_outcomes.jsonl'):
        meta=path.with_name(path.name.replace('_outcomes.jsonl','_metadata.json'))
        if not meta.exists() or json.loads(meta.read_text()).get('status')!='completed':continue
        for line in path.open():
            r=json.loads(line)
            if not r['ordered_candidates_match_root']:continue
            index[row_key(r)][r['question_id']]=r
            if r['benchmark'].startswith('aime'):
                pooled=dict(r,benchmark='aime90');index[row_key(pooled)][r['question_id']]=pooled
    overlap=json.loads((root/'prm800k_training_overlap.json').read_text()) if (root/'prm800k_training_overlap.json').exists() else {}
    from revision_analysis import stable_id
    excluded={stable_id('math500',r['question']) for r in overlap.get('confirmed_duplicate_questions',[])}
    comparisons=[];ranking=[];strata=[];years=[]
    def compare(key_a,key_b,label,group='inference_control'):
        if key_a not in index or key_b not in index:return
        shared=sorted(index[key_a].keys()&index[key_b].keys())
        if not shared:return
        x=np.array([index[key_a][q]['correct'] for q in shared]);y=np.array([index[key_b][q]['correct'] for q in shared])
        mean,low,high=interval(x-y,repetitions=2000)
        discordant=int(np.sum(x!=y));wins=int(np.sum((x==1)&(y==0)))
        result={'generator':key_a[0],'benchmark':key_a[1],'comparison':label,'controlled_group':group,
            'prm_a':key_a[2],'prm_b':key_b[2],'aggregate_a':key_a[5],'aggregate_b':key_b[5],
            'strategy_a':key_a[6],'strategy_b':key_b[6],'domain_a':key_a[3],'domain_b':key_b[3],
            'n':key_a[4],'evaluator':key_a[7],'paired_questions':len(shared),'accuracy_a':float(x.mean()),
            'accuracy_b':float(y.mean()),'difference':mean,'ci95_low':low,'ci95_high':high,
            'discordant_questions':discordant,'wins_a':wins,'mcnemar_exact_p':float(binomtest(wins,discordant,.5).pvalue) if discordant else 1.}
        comparisons.append(result)
        if key_a[1]=='aime90':
            influence=(x-y).astype(float)
            loo=(influence.sum()-influence)/(len(influence)-1)
            byyear=defaultdict(list)
            for q,d in zip(shared,influence):byyear[q.split(':')[0]].append(d)
            leaveyear=[float(np.mean([d for q,d in zip(shared,influence) if q.split(':')[0]!=year])) for year in byyear]
            years.append(dict(result,leave_one_question_difference_low=float(loo.min()),leave_one_question_difference_high=float(loo.max()),
                leave_one_year_difference_low=min(leaveyear),leave_one_year_difference_high=max(leaveyear),year_differences=json.dumps({y:float(np.mean(v)) for y,v in byyear.items()})))
    settings=sorted({(k[0],k[1],k[4],k[7]) for k in index})
    prmdomains=sorted({(k[2],k[3]) for k in index})
    for generator,benchmark,n,evaluator in settings:
        for prm,domain in prmdomains:
            baseline=(generator,benchmark,prm,domain,n,'last','majority',evaluator)
            compare((generator,benchmark,prm,domain,n,'last','weighted',evaluator),baseline,'weighted_minus_majority')
            compare((generator,benchmark,prm,domain,n,'last','naive',evaluator),baseline,'naive_minus_majority')
            for aggregate in ['min','max','mean','product','geometric_mean']:
                compare((generator,benchmark,prm,domain,n,aggregate,'naive',evaluator),(generator,benchmark,prm,domain,n,'last','naive',evaluator),aggregate+'_minus_last_naive')
        for group,names in MATCHED_GROUPS.items():
            for i,a_name in enumerate(names):
                for b_name in names[i+1:]:
                    for strategy in ['naive','weighted']:
                        for aggregate in ['last','mean','geometric_mean']:
                            compare((generator,benchmark,a_name,'native',n,aggregate,strategy,evaluator),(generator,benchmark,b_name,'native',n,aggregate,strategy,evaluator),'matched_released_pair',group)
    for key,byquestion in index.items():
        if key[6]!='naive' or key[4] not in [64,128,256]:continue
        rows=list(byquestion.values());eligible=[r for r in rows if r['auc'] is not None]
        base=dict(zip(['generator','benchmark','prm','domain','n','aggregate','strategy','evaluator'],key))
        if eligible:
            amean,alo,ahi=interval([r['auc'] for r in eligible]);apmean,aplo,aphi=interval([r['auprc'] for r in eligible])
        else:amean=alo=ahi=apmean=aplo=aphi=None
        oracle=[r for r in rows if r['oracle']]
        ranking.append(dict(base,paired_questions=len(rows),auc_eligible_questions=len(eligible),
            mean_question_auc=amean,auc_ci95_low=alo,auc_ci95_high=ahi,mean_question_auprc=apmean,auprc_ci95_low=aplo,auprc_ci95_high=aphi,
            mean_eligible_correct_candidate_fraction=float(np.mean([r['candidate_correct_fraction'] for r in eligible])) if eligible else None,
            oracle_available_questions=len(oracle),oracle_conditional_recovery=float(np.mean([r['correct'] for r in oracle])) if oracle else None,
            selection_gap=float(np.mean([r['oracle']-r['correct'] for r in rows]))))
        if key[4]!=256 or key[5] not in ['last','product','geometric_mean','mean']:continue
        grouping=defaultdict(list)
        grouping[('all','all')]=rows
        for row in rows:
            if row.get('level') is not None:grouping[('MATH_level',str(row['level']))].append(row)
            if row.get('subject'):grouping[('MATH_subject',row['subject'])].append(row)
            if row['question_id'] not in excluded:grouping[('public_PRM800K_overlap','excluded_confirmed_paraphrase')].append(row)
        token_quantiles=np.quantile([r['mean_generated_tokens'] for r in rows],[.25,.5,.75]);step_quantiles=np.quantile([r['mean_step_count'] for r in rows],[.25,.5,.75])
        for row in rows:
            grouping[('question_mean_token_quartile',str(int(np.searchsorted(token_quantiles,row['mean_generated_tokens']))+1))].append(row)
            grouping[('question_mean_step_quartile',str(int(np.searchsorted(step_quantiles,row['mean_step_count']))+1))].append(row)
        for (kind,label),selected in grouping.items():
            mean,low,high=interval([r['correct'] for r in selected])
            valid_auc=[r['auc'] for r in selected if r['auc'] is not None]
            strata.append(dict(base,stratum_kind=kind,stratum=label,questions=len(selected),accuracy=mean,ci95_low=low,ci95_high=high,
                auc_eligible_questions=len(valid_auc),mean_question_auc=float(np.mean(valid_auc)) if valid_auc else None))
    dump_csv(root/'paired_comparisons.csv',comparisons);dump_csv(root/'candidate_ranking_summary.csv',ranking)
    dump_csv(root/'difficulty_length_overlap_strata.csv',strata);dump_csv(root/'aime_influence_summary.csv',years)
    print(json.dumps({'status':'completed','paired_comparisons':len(comparisons),'ranking_rows':len(ranking),'strata_rows':len(strata),'aime_influence_rows':len(years)}),flush=True)
    primary_statistics(root)


if __name__=='__main__':main()

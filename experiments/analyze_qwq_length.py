#!/usr/bin/env python3
"""Analyze only complete QwQ length pairs using retained candidate outputs.

Legacy-template and QwQ-native configurations are separate pairs. Question
resampling retains all candidates and the paired output caps; legacy answer
matching is preserved and exact matching is a separately named sensitivity.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import signal
from pathlib import Path

import numpy as np

from revision_analysis import (AGGREGATES, aggregate_scores, auc, question_answers,
                               selected_index, timeout_handler)
from revision_run import atomic_json, sha256
from collections import defaultdict
from summarize_revision import dump_csv, interval


BOX_START = re.compile(r'\\(?:boxed|fbox)\s*\{')
ANSWER_MARKER = re.compile(r'(?:final\s+answer\s+is|the\s+answer\s+is|\u7b54\u6848\u662f)', re.I)


def complete_box(text):
    """Presence of a nonempty brace-balanced box; this is not a quality label."""
    for match in BOX_START.finditer(text):
        depth = 1
        for index in range(match.end(), len(text)):
            if text[index] == '{':
                depth += 1
            elif text[index] == '}':
                depth -= 1
                if depth == 0:
                    if text[match.end():index].strip():
                        return True
                    break
    return False


def declared_pair(short_meta, long_meta):
    if short_meta['input_sha256'] != long_meta['input_sha256']:
        raise ValueError('Length conditions use different questions')
    sa, la = short_meta['arguments'], long_meta['arguments']
    for key in ['model', 'seed', 'n', 'chat_template']:
        if sa[key] != la[key]:
            raise ValueError('Matched length pair differs in '+key)
    if (sa['max_tokens'], la['max_tokens']) != (2048, 8192):
        raise ValueError('Length pair uses unexpected caps')
    if short_meta.get('actual_chat_template', short_meta.get('chat_template')) != long_meta.get('actual_chat_template', long_meta.get('chat_template')):
        raise ValueError('Actual chat templates differ within the length pair')
    if short_meta.get('system_prompt') != long_meta.get('system_prompt'):
        raise ValueError('System prompts differ within the length pair')
    if short_meta.get('prompt_date_string')!=long_meta.get('prompt_date_string'):
        raise ValueError('Date-dependent prompt content differs within the length pair')
    for key in ('dtype','max_model_len'):
        if sa.get(key)!=la.get(key):raise ValueError('Length pair changes '+key)
    if 'protocol' in short_meta or 'protocol' in long_meta:
        left, right = dict(short_meta['protocol']), dict(long_meta['protocol'])
        left.pop('max_output_tokens')
        right.pop('max_output_tokens')
        if left != right:
            raise ValueError('Native pair changes a setting other than output cap')


def completed_prm_pair(root, configuration, paths, source_rows):
    """Return only a complete, identity-checked score pair; reuse answer caches."""
    prefix = 'qwq_length' if configuration == 'archived_template' else 'qwq_native_length'
    sources = {cap: root/f'scores_{prefix}_{cap}_seed26110305_LlamaPRM800K.jsonl'
               for cap in (2048, 8192)}
    meta_paths = {cap: path.with_suffix('.metadata.json') for cap, path in sources.items()}
    if any(not path.exists() for path in meta_paths.values()):
        return None
    metadata = {cap: json.loads(path.read_text()) for cap, path in meta_paths.items()}
    if any(meta.get('status') != 'completed' for meta in metadata.values()):
        return None
    results = {}
    for index, cap in enumerate((2048, 8192)):
        path, meta = sources[cap], metadata[cap]
        if sha256(path) != meta['output_sha256'] or meta['input_sha256'] != sha256(paths[index]):
            raise ValueError('QwQ PRM score/source identity differs')
        if meta['configuration'] != configuration or meta['prm'] != 'Llama_PRM800K':
            raise ValueError('Unexpected QwQ PRM condition')
        if not meta['all_steps_retained'] or meta['truncated_candidates']:
            raise ValueError('QwQ PRM evaluation must retain full reasoning chains')
        rows = [json.loads(line) for line in path.open()]
        byid = {row['question_id']: row for row in rows}
        if len(rows) != 30 or set(byid) != set(source_rows[index]):
            raise ValueError('Incomplete QwQ PRM problem coverage')
        for qid, row in byid.items():
            if (row['completions'] != source_rows[index][qid]['completions'] or
                    len(row['scores']) != 32 or not row['all_steps_retained'] or row['truncated_candidates']):
                raise ValueError('QwQ PRM candidate identity or full-step contract failed')
            aggregate_scores(row['scores'], 'native')
        results[cap] = byid
    return results, metadata, sources



def replay_outcomes(root):
    """Reconstruct the supplied complete length summaries without raw chains."""
    metadata_path=root/'qwq_length_analysis_metadata.json'
    metadata=json.loads(metadata_path.read_text())
    path=root/'qwq_length_question_outcomes.jsonl'
    if sha256(path)!=metadata['question_outcomes_sha256']:
        raise ValueError('Retained QwQ outcome identity differs')
    rows=list(map(json.loads,path.open()))
    excluded={'configuration','max_output_tokens','question_id','year'}
    grouped=defaultdict(dict)
    for row in rows:
        key=(row['configuration'],row['max_output_tokens'])
        if row['question_id'] in grouped[key]:raise ValueError('Duplicate retained QwQ outcome')
        grouped[key][row['question_id']]=row
    summary_templates={(row['configuration'],int(row['max_output_tokens']),row['metric']):row
                       for row in csv.DictReader((root/'cross_generator_length_sensitivity.csv').open())}
    summary,comparisons=[],[]
    configurations=list(dict.fromkeys(row['configuration'] for row in rows))
    for configuration in configurations:
        short,long=grouped[configuration,2048],grouped[configuration,8192]
        ids=sorted(short)
        if len(ids)!=30 or set(short)!=set(long):raise ValueError('Retained QwQ pair is incomplete')
        metrics=[key for key in next(iter(short.values())) if key not in excluded]
        for cap in (2048,8192):
            for metric in metrics:
                mean,low,high=interval([grouped[configuration,cap][qid][metric] for qid in ids])
                row=dict(summary_templates[configuration,cap,metric])
                row.update(mean=mean,ci95_low=low,ci95_high=high)
                summary.append(row)
        for metric in metrics:
            difference,low,high=interval([long[qid][metric]-short[qid][metric] for qid in ids])
            comparisons.append({'configuration':configuration,'metric':metric,'comparison':'8192 minus 2048',
                                'difference':difference,'ci95_low':low,'ci95_high':high,'questions':30,
                                'candidates_per_question':32,'seed':26110305,'status':'complete_matched_length_pair'})
    dump_csv(root/'cross_generator_length_sensitivity.csv',summary)
    dump_csv(root/'qwq_length_paired_comparisons.csv',comparisons)
    prm_path=root/'qwq_length_PRM_question_outcomes.jsonl'
    if metadata.get('completed_PRM_pairs'):
        if metadata.get('PRM_question_outcomes_sha256') and sha256(prm_path)!=metadata['PRM_question_outcomes_sha256']:
            raise ValueError('Retained QwQ PRM outcome identity differs')
        prm=list(map(json.loads,prm_path.open()))
        grouped=defaultdict(dict)
        for row in prm:
            key=(row['configuration'],row['max_output_tokens'],row['evaluator'],row['aggregate'],row['strategy'])
            if row['question_id'] in grouped[key]:raise ValueError('Duplicate retained QwQ PRM outcome')
            grouped[key][row['question_id']]=row
        template=list(csv.DictReader((root/'qwq_length_PRM_summary.csv').open()))
        scores=[]
        for prior in template:
            key=(prior['configuration'],int(prior['max_output_tokens']),prior['evaluator'],prior['aggregate'],prior['strategy'])
            question=grouped[key];ids=sorted(question)
            if len(ids)!=30:raise ValueError('Retained QwQ PRM condition is incomplete')
            accuracy,low,high=interval([question[qid]['accuracy'] for qid in ids])
            difference,dlow,dhigh=interval([question[qid]['difference_from_majority'] for qid in ids])
            eligible=[question[qid]['candidate_auc'] for qid in ids if question[qid]['candidate_auc'] is not None]
            row=dict(prior,accuracy=accuracy,ci95_low=low,ci95_high=high,
                     same_N_majority_accuracy=float(np.mean([question[qid]['same_N_majority_accuracy'] for qid in ids])),
                     difference_from_majority=difference,difference_from_majority_ci95_low=dlow,
                     difference_from_majority_ci95_high=dhigh,candidate_auc=float(np.mean(eligible)) if eligible else None,
                     candidate_auc_eligible_questions=len(eligible))
            scores.append(row)
        contrasts=[]
        configs=list(dict.fromkeys(row['configuration'] for row in prm))
        for configuration in configs:
            keys=[key for key in grouped if key[0]==configuration and key[1]==2048]
            for key in keys:
                left,right=grouped[key],grouped[(key[0],8192,*key[2:])]
                ids=sorted(left)
                if set(left)!=set(right):raise ValueError('Retained QwQ PRM pair changes questions')
                for metric in ('accuracy','difference_from_majority'):
                    difference,low,high=interval([right[qid][metric]-left[qid][metric] for qid in ids])
                    contrasts.append({'configuration':configuration,'prm':'Llama_PRM800K','evaluator':key[2],
                                      'aggregate':key[3],'strategy':key[4],'metric':metric,'comparison':'8192 minus 2048',
                                      'difference':difference,'ci95_low':low,'ci95_high':high,'questions':30,
                                      'candidates_per_question':32,'seed':26110305,'status':'complete_matched_length_PRM_pair'})
        dump_csv(root/'qwq_length_PRM_summary.csv',scores)
        dump_csv(root/'qwq_length_PRM_paired_comparisons.csv',contrasts)
    print(json.dumps({'status':'replayed_complete_retained_outcomes','length_summary_rows':len(summary),
                      'length_comparison_rows':len(comparisons)}),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--from-outcomes',action='store_true',help='Rebuild complete QwQ result tables from their retained per-question outcomes.')
    args = parser.parse_args()
    root = args.root.resolve()
    if args.from_outcomes:
        replay_outcomes(root)
        return
    seed = 26110305
    signal.signal(signal.SIGALRM, timeout_handler)
    pairs = {
        'archived_template': [root/f'qwq_length_{cap}_seed{seed}.jsonl' for cap in (2048, 8192)],
        'qwq_native_recommended': [root/f'qwq_native_length_{cap}_seed{seed}.jsonl' for cap in (2048, 8192)],
    }
    summary, comparisons, outcomes, included = [], [], [], []
    prm_summary, prm_comparisons, prm_outcomes, prm_included = [], [], [], []
    for configuration, paths in pairs.items():
        if any(not path.with_suffix('.metadata.json').exists() for path in paths):
            continue
        metadata = [json.loads(path.with_suffix('.metadata.json').read_text()) for path in paths]
        if any(meta['status'] != 'completed' for meta in metadata):
            continue
        declared_pair(*metadata)
        source_rows = []
        for path, meta in zip(paths, metadata):
            if sha256(path) != meta['output_sha256']:
                raise ValueError('Completed QwQ output differs from its recorded hash')
            rows = [json.loads(line) for line in path.open()]
            byid = {row['question_id']: row for row in rows}
            if len(rows) != 30 or len(byid) != 30:
                raise ValueError('Formal length pair requires 30 unique complete problems per cap')
            source_rows.append(byid)
        if set(source_rows[0]) != set(source_rows[1]):
            raise ValueError('Paired output caps do not share exact question identities')
        ids = sorted(source_rows[0])
        scored = completed_prm_pair(root, configuration, paths, source_rows)
        prm_question_metrics = {2048: {}, 8192: {}}
        bycap = {}
        for cap, path, meta, rows in zip((2048, 8192), paths, metadata, source_rows):
            cache = root/'qwq_length_answer_cache'/configuration/str(cap)
            cache.mkdir(parents=True, exist_ok=True)
            question_metrics = {}
            profiles = {qid: batch for batch in meta['batches'] for qid in batch['question_ids']}
            if set(profiles) != set(ids):
                raise ValueError('Length timing records do not cover the exact problem set')
            for qid in ids:
                row = rows[qid]
                if row['candidate_seeds'] != source_rows[0][qid]['candidate_seeds']:
                    raise ValueError('Length pair does not share candidate seeds')
                if row['problem'] != source_rows[0][qid]['problem'] or row['answer'] != source_rows[0][qid]['answer']:
                    raise ValueError('Length pair changes problem or reference text')
                if len(row['completions']) != 32 or len(row['finish_reasons']) != 32 or len(row['completion_tokens']) != 32:
                    raise ValueError('Incomplete QwQ candidate record')
                cached = question_answers(row, row['benchmark'], cache/(qid.replace(':', '_')+'.json'))
                groups = np.asarray(cached['group_ids'])
                first = np.asarray(cached['group_first_indices'])
                majority = selected_index(np.ones(32), groups, first, 'majority')
                batch = profiles[qid]
                time_per_question = batch['seconds']/len(batch['question_ids'])
                explicit = [complete_box(text) or bool(ANSWER_MARKER.search(text)) for text in row['completions']]
                box = [complete_box(text) for text in row['completions']]
                values = {
                    'length_finish_fraction': float(np.mean([reason == 'length' for reason in row['finish_reasons']])),
                    'stop_finish_fraction': float(np.mean([reason == 'stop' for reason in row['finish_reasons']])),
                    'complete_box_fraction': float(np.mean(box)),
                    'explicit_answer_marker_fraction': float(np.mean(explicit)),
                    'nonempty_extraction_fraction': float(np.mean([bool(answer) for answer in cached['answers']])),
                    'mean_output_tokens': float(np.mean(row['completion_tokens'])),
                    'allocated_gpu_seconds_per_question': float(time_per_question),
                    'logical_input_tokens_per_question': float(batch['logical_input_tokens']/len(batch['question_ids'])),
                }
                for evaluator in ['legacy', 'strict']:
                    labels = np.asarray(cached[evaluator+'_labels'])
                    values.update({evaluator+'_first_accuracy': float(labels[0]),
                                   evaluator+'_majority_accuracy': float(labels[majority]),
                                   evaluator+'_oracle_accuracy': float(labels.any()),
                                   evaluator+'_candidate_correct_fraction': float(labels.mean())})
                question_metrics[qid] = values
                outcomes.append({'configuration': configuration, 'max_output_tokens': cap,
                                 'question_id': qid, 'year': row['benchmark'], **values})
                if scored:
                    score_rows, score_metadata, score_paths = scored
                    score_row = score_rows[cap][qid]
                    aggregates, counts = aggregate_scores(score_row['scores'], 'native')
                    for evaluator in ('legacy', 'strict'):
                        labels = np.asarray(cached[evaluator+'_labels'])
                        for aggregate in AGGREGATES:
                            scores = aggregates[aggregate]
                            candidate_auc = auc(labels, scores)
                            for strategy in ('naive', 'weighted'):
                                weights = np.exp(scores-scores.max()) if aggregate == 'product' and strategy == 'weighted' else scores
                                selected = selected_index(weights, groups, first, strategy)
                                key = (evaluator, aggregate, strategy)
                                metrics = {'accuracy': int(labels[selected]),
                                           'same_N_majority_accuracy': int(labels[majority]),
                                           'difference_from_majority': int(labels[selected])-int(labels[majority]),
                                           'candidate_auc': candidate_auc}
                                prm_question_metrics[cap].setdefault(key, {})[qid] = metrics
                                prm_outcomes.append({'configuration': configuration, 'max_output_tokens': cap,
                                                     'prm': 'Llama_PRM800K', 'evaluator': evaluator,
                                                     'aggregate': aggregate, 'strategy': strategy,
                                                     'question_id': qid, 'year': row['benchmark'],
                                                     'selected_candidate': selected,
                                                     'mean_reasoning_steps': float(counts.mean()), **metrics})
            bycap[cap] = question_metrics
            pooled = list(rows.values())
            for metric in next(iter(question_metrics.values())):
                mean, low, high = interval([question_metrics[qid][metric] for qid in ids])
                summary.append({'configuration': configuration, 'max_output_tokens': cap,
                                'metric': metric, 'mean': mean, 'ci95_low': low, 'ci95_high': high,
                                'questions': 30, 'candidates_per_question': 32, 'outputs': 960,
                                'length_finishes': sum(reason == 'length' for row in pooled for reason in row['finish_reasons']),
                                'stop_finishes': sum(reason == 'stop' for row in pooled for reason in row['finish_reasons']),
                                'status': 'complete_matched_length_pair', 'output_sha256': meta['output_sha256'],
                                'memory_max_sampled_device_bytes': max(batch.get('sampled_peak_device_used_bytes', 0) for batch in meta['batches']),
                                'time_scope': 'allocated batch seconds split equally across its questions; loading excluded; cap pairs have separately recorded batching'})
            if scored:
                score_rows, score_metadata, score_paths = scored
                maximum = max(row['maximum_input_tokens'] for row in score_rows[cap].values())
                for (evaluator, aggregate, strategy), question_values in prm_question_metrics[cap].items():
                    accuracy, low, high = interval([question_values[qid]['accuracy'] for qid in ids])
                    difference, dlow, dhigh = interval([question_values[qid]['difference_from_majority'] for qid in ids])
                    eligible = [question_values[qid]['candidate_auc'] for qid in ids if question_values[qid]['candidate_auc'] is not None]
                    prm_summary.append({'configuration': configuration, 'max_output_tokens': cap,
                                        'prm': 'Llama_PRM800K', 'evaluator': evaluator,
                                        'aggregate': aggregate, 'strategy': strategy,
                                        'questions': 30, 'candidates_per_question': 32,
                                        'accuracy': accuracy, 'ci95_low': low, 'ci95_high': high,
                                        'same_N_majority_accuracy': float(np.mean([question_values[qid]['same_N_majority_accuracy'] for qid in ids])),
                                        'difference_from_majority': difference,
                                        'difference_from_majority_ci95_low': dlow, 'difference_from_majority_ci95_high': dhigh,
                                        'candidate_auc': float(np.mean(eligible)) if eligible else None,
                                        'candidate_auc_eligible_questions': len(eligible),
                                        'maximum_PRM_input_tokens': maximum,
                                        'released_PRM_context_limit': score_metadata[cap]['released_context_limit'],
                                        'all_steps_retained': True, 'truncated_candidates': 0,
                                        'status': 'complete_matched_length_PRM_pair',
                                        'score_output_sha256': score_metadata[cap]['output_sha256']})
                prm_included.append({'configuration': configuration, 'max_output_tokens': cap,
                                     'prm': 'Llama_PRM800K', 'output': score_paths[cap].name,
                                     'output_sha256': score_metadata[cap]['output_sha256']})
            included.append({'configuration': configuration, 'max_output_tokens': cap,
                             'output': path.name, 'output_sha256': meta['output_sha256'],
                             'metadata_sha256': sha256(path.with_suffix('.metadata.json'))})
        for metric in next(iter(bycap[2048].values())):
            difference, low, high = interval([bycap[8192][qid][metric]-bycap[2048][qid][metric] for qid in ids])
            comparisons.append({'configuration': configuration, 'metric': metric,
                                'comparison': '8192 minus 2048', 'difference': difference,
                                'ci95_low': low, 'ci95_high': high, 'questions': 30,
                                'candidates_per_question': 32, 'seed': seed,
                                'status': 'complete_matched_length_pair'})
        if scored:
            for (evaluator, aggregate, strategy), values in prm_question_metrics[2048].items():
                other = prm_question_metrics[8192][evaluator, aggregate, strategy]
                for metric in ('accuracy', 'difference_from_majority'):
                    difference, low, high = interval([other[qid][metric]-values[qid][metric] for qid in ids])
                    prm_comparisons.append({'configuration': configuration, 'prm': 'Llama_PRM800K',
                                            'evaluator': evaluator, 'aggregate': aggregate, 'strategy': strategy,
                                            'metric': metric, 'comparison': '8192 minus 2048',
                                            'difference': difference, 'ci95_low': low, 'ci95_high': high,
                                            'questions': 30, 'candidates_per_question': 32, 'seed': seed,
                                            'status': 'complete_matched_length_PRM_pair'})
    if not included:
        print('No complete matched QwQ length pair; partial conditions remain excluded', flush=True)
        return
    dump_csv(root/'cross_generator_length_sensitivity.csv', summary)
    dump_csv(root/'qwq_length_paired_comparisons.csv', comparisons)
    path = root/'qwq_length_question_outcomes.jsonl'
    path.write_text(''.join(json.dumps(row)+'\n' for row in outcomes))
    if prm_included:
        dump_csv(root/'qwq_length_PRM_summary.csv', prm_summary)
        dump_csv(root/'qwq_length_PRM_paired_comparisons.csv', prm_comparisons)
        (root/'qwq_length_PRM_question_outcomes.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in prm_outcomes))
    atomic_json(root/'qwq_length_analysis_metadata.json', {
        'status': 'complete_available_matched_pairs', 'included': included,
        'summary_rows': len(summary), 'comparison_rows': len(comparisons),
        'question_outcomes_sha256': sha256(path), 'code_sha256': sha256(Path(__file__)),
        'answer_protocol': 'unchanged legacy wrapper-strip/substring labels; exact matching separately named strict',
        'explicit_answer_definition': 'nonempty brace-balanced boxed/fbox expression or textual final-answer marker; formatting presence only',
        'sampling_unit': '30 unique question clusters; both caps and all 32 candidates kept together; 2000 paired problem draws',
        'scope': 'archived-template and native-template/recommended-sampling pairs analyzed separately; no native-template-only causal attribution',
        'completed_PRM_pairs': prm_included,
        'PRM_summary_rows': len(prm_summary), 'PRM_comparison_rows': len(prm_comparisons),
        'PRM_question_outcomes_sha256':sha256(root/'qwq_length_PRM_question_outcomes.jsonl') if prm_included else None,
    })
    print(json.dumps({'matched_pairs': len(included)//2, 'summary_rows': len(summary)}), flush=True)


if __name__ == '__main__':
    main()

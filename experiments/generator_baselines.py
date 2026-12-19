#!/usr/bin/env python3
"""Generator-only baselines with the same declared supplementary answer rule."""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from archive_io import iter_records
from revision_analysis import extract_answer, legacy_correct, normalized_identity, stable_id
from revision_run import atomic_json, sha256
from summarize_revision import dump_csv


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args()
    root=args.root
    data=Path(os.environ.get('PRM_ORIGINAL_DATA','candidate_archives'))
    records=[];sources=[];grouped=defaultdict(list)
    for generator in ['Llama-3.2-1B-Instruct','Llama-3.2-3B-Instruct','QwQ-32B-AWQ']:
        for benchmark in ['gsm8k','math500','aime2023','aime2024','aime2025']:
            path=data/generator/benchmark/'completions.jsonl'
            if not path.exists():
                continue
            questions=0
            for index,row in enumerate(iter_records(path)):
                completions=row['completions']
                if len(completions)!=256 or len(row['completion_tokens'])!=256:
                    raise ValueError('Generator baseline requires 256 ordered candidate records')
                cache=root/'analysis/answer_cache'/generator/benchmark/f'{index}.json'
                if cache.exists():
                    import hashlib
                    saved=json.loads(cache.read_text())
                    hashes=[hashlib.sha256(normalized_identity(x).encode()).hexdigest() for x in completions]
                    if saved['candidate_hashes']!=hashes or saved['reference']!=row['answer']:
                        raise ValueError('Generator baseline cache differs from source candidates')
                    labels=np.asarray([legacy_correct(answer,row['answer']) for answer in saved['answers']])
                else:
                    # Oracle baselines require only an existence check, not
                    # extraction of all 256 answers after a match is found.
                    first_label=legacy_correct(extract_answer(completions[0],'math'),row['answer'])
                    oracle64=bool(first_label) or any(legacy_correct(extract_answer(x,'math'),row['answer']) for x in completions[1:64])
                    oracle256=oracle64 or any(legacy_correct(extract_answer(x,'math'),row['answer']) for x in completions[64:])
                    labels=None
                if labels is not None:
                    if not np.isin(labels,[0,1]).all():
                        raise ValueError('Generator baseline labels must be binary')
                    first_label=int(labels[0]);oracle64=bool(labels[:64].any());oracle256=bool(labels.any())
                problem=row.get('problem',row.get('question'))
                result={'generator':generator,'benchmark':benchmark,
                    'question_id':stable_id(benchmark,problem),'evaluator':'legacy',
                    'first':int(first_label),'oracle64':int(oracle64),'oracle256':int(oracle256),
                    'tokens64':int(sum(row['completion_tokens'][:64])),
                    'tokens128':int(sum(row['completion_tokens'][:128])),
                    'tokens256':int(sum(row['completion_tokens']))}
                records.append(result)
                grouped[generator,benchmark].append(result)
                if benchmark.startswith('aime'):
                    grouped[generator,'aime90'].append(result)
                questions+=1
            sources.append({'generator':generator,'benchmark':benchmark,'questions':questions,
                'path':str(path),'sha256':sha256(path)})
            print(json.dumps({'generator':generator,'benchmark':benchmark,'questions':questions}),flush=True)
    summary=[]
    for (generator,benchmark),rows in sorted(grouped.items()):
        summary.append({'generator':generator,'benchmark':benchmark,'questions':len(rows),
            'evaluator':'legacy',**{k:float(np.mean([r[k] for r in rows])) for k in
                ['first','oracle64','oracle256','tokens64','tokens128','tokens256']},
            'source':'supplementary baselines on retained ordered candidates; original figure values unchanged'})
    dump_csv(root/'generator_baseline_summary.csv',summary)
    (root/'generator_baseline_outcomes.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    atomic_json(root/'generator_baseline_metadata.json',{
        'status':'completed','summary_rows':len(summary),'question_records':len(records),'sources':sources,
        'code_sha256':sha256(Path(__file__)),
        'answer_rule':'extract_answer(math), historical boxed-wrapper strip(characters), whitespace-free reference substring',
        'original_figures':'unchanged; these are new supplementary baselines'})


if __name__=='__main__':
    main()

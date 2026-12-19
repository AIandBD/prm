#!/usr/bin/env python3
"""Exact full-query prefix and explicit-question checks on released PRM data."""
from __future__ import annotations
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import pyarrow.parquet as pq
from revision_overlap import normalize
from revision_run import atomic_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root
    manifest=json.loads((root/'released_training_sources.json').read_text());queries={}
    for name in ['math500_questions','aime90_questions']:
        for row in map(json.loads,(root/f'{name}.jsonl').open()):
            text=row['problem'];queries.setdefault(normalize(text),{'question':text,'benchmark':row['benchmark'],'question_id':row['question_id']})
    for row in map(json.loads,(root/'prm800k_test_chains.jsonl').open()):
        key=normalize(row['question'])
        if key in queries:queries[key]['also_PRM800K_phase2_test']=True
        else:queries[key]={'question':row['question'],'benchmark':'PRM800K_phase2_test','question_id':'PRM800K:'+hashlib.sha256(row['question'].encode()).hexdigest()[:20]}
    buckets=defaultdict(list)
    for key in queries:buckets[key[:32]].append(key)
    sources=[];matches=[]
    for spec in manifest['sources']:
        path=root/spec['file'];repository=spec['repository'];found=defaultdict(list);count=0;malformed=0
        if path.suffix=='.parquet':
            f=pq.ParquetFile(path)
            def iterator():
                for batch in f.iter_batches(batch_size=1024):yield from batch.to_pylist()
            records=iterator()
        elif path.suffix=='.json':records=json.loads(path.read_text())
        else:records=map(json.loads,path.open())
        for i,row in enumerate(records):
            count+=1
            if repository=='meta-math/MetaMathQA':texts=[row.get('original_question',''),row.get('query','')];rule='explicit original_question/query exact normalized match'
            elif repository=='peiyi9979/Math-Shepherd':texts=[row.get('input','')];rule='complete benchmark question matches start of combined question/step1 input'
            else:
                turns=row.get('conversations',[])
                texts=[turns[0].get('content','')] if turns else [];rule='complete benchmark question matches start of first user turn'
            if not texts:malformed+=1;continue
            for text in texts:
                normalized=normalize(text)
                for key in buckets.get(normalized[:32],[]):
                    # Combined-step corpora do not expose an explicit query
                    # delimiter. Retain the full-query prefix evidence and its
                    # immediate suffix; it is not a guessed step truncation.
                    equal=normalized==key if repository=='meta-math/MetaMathQA' else normalized.startswith(key)
                    if equal:
                        found[key].append({'record_index':i,'evidence_suffix':normalized[len(key):len(key)+160],'rule':rule})
        bybenchmark={}
        for benchmark in sorted({row['benchmark'] for row in queries.values()}):
            ids=[key for key,row in queries.items() if row['benchmark']==benchmark]
            bybenchmark[benchmark]={'questions':len(ids),'exact_complete_query_matches':sum(key in found for key in ids)}
        for key,evidence in found.items():matches.append({'repository':repository,**queries[key],'matching_records':len(evidence),'evidence':evidence[:5]})
        sources.append({'repository':repository,'records_checked':count,'malformed':malformed,'query_extraction':rule,'by_benchmark':bybenchmark,'verified_source_sha256':spec['sha256']})
        print(json.dumps({'repository':repository,'records':count,'matched_unique_questions':len(found),'by_benchmark':bybenchmark}),flush=True)
    atomic_json(root/'released_source_overlap.json',{'status':'completed_exact_public_source_audit','sources':sources,'matches':matches,
        'normalization':'remove whitespace only; preserve equations, signs and numbers',
        'scope':'Released source files, not undocumented private training mixtures or generator pretraining.',
        'near_duplicates':'PRM800K charTFIDF screen separately; this larger source audit provides exact full-question/prefix evidence only.'})


if __name__=='__main__':main()

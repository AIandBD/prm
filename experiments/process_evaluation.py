#!/usr/bin/env python3
"""Direct process evaluation against official human PRM800K test labels.

Threshold tuning is question-disjoint. Only explicitly human-labeled steps are
used for step calibration; later steps after first error remain unlabelled.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from fast_prm import FastPRM
from revision_run import atomic_json,sha256


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--prm',required=True)
    parser.add_argument('--limit',type=int)
    parser.add_argument('--batch-chains',type=int,default=32)
    parser.add_argument('--token-budget',type=int,default=16384)
    parser.add_argument('--max-batch',type=int,default=32)
    args=parser.parse_args()
    rows=[json.loads(line) for line in args.input.open()]
    if args.limit:rows=rows[:args.limit]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    metadata_path=args.output.with_suffix('.metadata.json')
    previous=json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    done=set()
    if args.output.exists():
        for line in args.output.open():done.add(json.loads(line)['id'])
    pending=[row for row in rows if row['id'] not in done]
    engine=FastPRM(args.prm,token_budget=args.token_budget,max_batch=args.max_batch,native_process=True)
    metadata={'status':'running','prm':args.prm,'source':'Official PRM800K phase2 test human ratings','input_sha256':sha256(args.input),'code_sha256':previous.get('code_sha256',sha256(Path(__file__))),'expected_chains':len(rows),'chains_completed':len(done),'profiles':previous.get('profiles',[]),'step_protocol':'explicit human step boundaries; original native token conventions; no automatic labels',
              'arguments':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}}
    if previous and done:
        metadata['resume_history']=previous.get('resume_history',[])+[{'previous_status':previous.get('status'),'previous_chains':len(done),'validation_code_sha256':sha256(Path(__file__))}]
    atomic_json(metadata_path,metadata)
    try:
        indices=sorted(set([0,1,min(range(len(rows)),key=lambda i:len(''.join(rows[i]['steps']))),max(range(len(rows)),key=lambda i:len(''.join(rows[i]['steps'])))]))
        samples=[rows[i] for i in indices]
        try:
            metadata['representative_validation']=engine.validate([r['question'] for r in samples],['\n\n'.join(r['steps']) for r in samples],[r['steps'] for r in samples])
        except ValueError as exc:
            if not str(exc).startswith('Native scoring validation failed:') or engine.max_batch<=1:
                raise
            metadata['rejected_batch_validation']=str(exc)
            engine.max_batch=1
            engine.native_process_max_batch=1
            try:
                metadata['representative_validation']=engine.validate([r['question'] for r in samples],['\n\n'.join(r['steps']) for r in samples],[r['steps'] for r in samples])
            except ValueError as single_exc:
                if not str(single_exc).startswith('Native scoring validation failed:'):
                    raise
                metadata['rejected_boundary_head_validation']=str(single_exc)
                engine.head_mode='native_full'
                metadata['representative_validation']=engine.validate([r['question'] for r in samples],['\n\n'.join(r['steps']) for r in samples],[r['steps'] for r in samples])
            print('Using validated single-chain '+engine.head_mode+' fallback for '+args.prm,flush=True)
        metadata['effective_max_batch']=engine.max_batch
        metadata['engine_sha256']=sha256(Path(__file__).parent/'fast_prm.py')
        atomic_json(metadata_path,metadata)
        if not pending:
            metadata.update(status='completed',output_sha256=sha256(args.output))
            atomic_json(metadata_path,metadata)
            print('Existing complete process output revalidated: '+args.prm,flush=True)
            return
        from score_overlays import save_candidate_overlay
        save_candidate_overlay(engine,args.output.parent)
        with args.output.open('a') as handle:
            for offset in range(0,len(pending),args.batch_chains):
                batch=pending[offset:offset+args.batch_chains]
                q=[row['question'] for row in batch]
                # Native step boundaries, including inner paragraph breaks,
                # are explicit and mapped to the human step index.
                texts=['\n\n'.join(row['steps']) for row in batch]
                scores=engine.score(q,texts,explicit_steps=[row['steps'] for row in batch])
                for row,values in zip(batch,scores):
                    if len(values)!=len(row['steps']):raise ValueError(f"Step mapping mismatch {row['id']}: {len(values)} != {len(row['steps'])}")
                    result=dict(row);result['scores']=values;result['prm']=args.prm
                    question_hash=hashlib.sha256(row['question'].encode()).digest()
                    result['split']='development' if int.from_bytes(question_hash[:4],'big')%5==0 else 'test'
                    handle.write(json.dumps(result,ensure_ascii=False,allow_nan=False)+'\n');done.add(row['id'])
                handle.flush();metadata['profiles'].append(dict(engine.last_profile));metadata['chains_completed']=len(done);atomic_json(metadata_path,metadata)
                print(f"process scored {args.prm} {len(done)}/{len(rows)} chains; {engine.last_profile['forward_seconds']:.2f}s",flush=True)
        metadata.update(status='completed',output_sha256=sha256(args.output));atomic_json(metadata_path,metadata)
    except BaseException as exc:
        metadata.update(status='failed',error=repr(exc));atomic_json(metadata_path,metadata);raise


if __name__=='__main__':main()

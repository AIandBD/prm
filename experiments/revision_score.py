#!/usr/bin/env python3
"""Score shared candidate pools once, preserving all steps and input cost.

Resumes at complete question records. Predictions/statistics are produced by the
shared offline analyzer so GPU time is not spent repeating answer parsing.
"""
from __future__ import annotations
import argparse
import json
import time
import os
import fcntl
import sys
from pathlib import Path
import numpy as np
from fast_prm import FastPRM
from revision_run import BASE,atomic_json,sha256


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--prm',required=True)
    parser.add_argument('--wait-for-input',action='store_true')
    parser.add_argument('--expected-questions',type=int)
    parser.add_argument('--chunk-candidates',type=int,default=256)
    parser.add_argument('--token-budget',type=int,default=32768)
    parser.add_argument('--max-batch',type=int,default=64)
    parser.add_argument('--interface',choices=['archived','official'],default='archived')
    parser.add_argument('--float32-matmul-precision',choices=['highest','high'],default='highest')
    parser.add_argument('--cache-autocast-weights',action='store_true')
    parser.add_argument('--precast-autocast-linears',action='store_true')
    parser.add_argument('--attention',choices=['sdpa','flash_attention_2'],default='sdpa')
    parser.add_argument('--official-batch-validation',type=Path)
    parser.add_argument('--inference-precision',choices=['native','float16'],default='native')
    parser.add_argument('--precision-validation',type=Path)
    parser.add_argument('--shared-prefix-validation',type=Path)
    args=parser.parse_args()
    args.input=args.input.resolve();args.output=args.output.resolve()
    if args.output.is_relative_to(Path(os.environ.get('PRM_ORIGINAL_DATA','candidate_archives')).resolve()):raise ValueError('Original project is immutable')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    metadata_path=args.output.with_suffix('.metadata.json')
    arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    done=set()
    if metadata_path.exists():
        saved=json.loads(metadata_path.read_text())
        previous=dict(saved['arguments'])
        previous.setdefault('interface','archived');previous.setdefault('float32_matmul_precision','highest');previous.setdefault('cache_autocast_weights',False);previous.setdefault('precast_autocast_linears',False);previous.setdefault('attention','sdpa');previous.setdefault('official_batch_validation',None)
        previous.setdefault('inference_precision','native');previous.setdefault('precision_validation',None)
        previous.setdefault('shared_prefix_validation',None)
        if args.shared_prefix_validation and previous['shared_prefix_validation'] is None:
            evidence=json.loads(args.shared_prefix_validation.read_text())
            if (evidence.get('status')!='accepted' or evidence.get('prm')!=args.prm
                    or evidence.get('inference_precision')!='native_float32'
                    or args.inference_precision!='native'):
                raise ValueError('Resume acceleration requires matching native-prefix acceptance')
            previous['shared_prefix_validation']=str(args.shared_prefix_validation)
        if previous!=arguments:raise ValueError('Resume protocol differs')
    if args.output.exists():
        for line in args.output.open():
            row=json.loads(line);done.add(row['question_id'])
    if metadata_path.exists() and saved.get('status')=='completed':
        if (not args.expected_questions or len(done)==args.expected_questions):
            if sha256(args.output)!=saved['output_sha256'] or sha256(args.input)!=saved['input_sha256']:
                raise ValueError('Completed score artifact does not match its recorded identity')
            print(json.dumps({'status':'already_completed','prm':args.prm,'questions':len(done)}),flush=True)
            return
    metadata={'status':'running','started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'arguments':arguments,'code_sha256':sha256(Path(__file__)),'questions_completed':len(done),'profiles':[],'original_results':'preserved'}
    if done and metadata_path.exists():
        metadata['profiles']=saved.get('profiles',[])
        metadata['resume_history']=saved.get('resume_history',[])+[{'previous_status':saved.get('status'),'previous_questions':len(done),'previous_code_sha256':saved.get('code_sha256')}]
    atomic_json(metadata_path,metadata)
    if args.inference_precision!='native':
        if not args.precision_validation:raise ValueError('Optional scoring precision requires accepted benchmark evidence')
        precision_evidence=json.loads(args.precision_validation.read_text())
        if precision_evidence.get('status')!='accepted' or precision_evidence.get('prm')!=args.prm or precision_evidence.get('inference_precision')!=args.inference_precision:
            raise ValueError('PRM inference precision acceptance mismatch')
        selected=precision_evidence['selected']
        if args.max_batch!=selected['max_batch'] or args.token_budget!=selected['token_budget']:raise ValueError('Precision benchmark batch/token configuration differs')
        metadata['precision_validation_sha256']=sha256(args.precision_validation)
    engine=FastPRM(args.prm,token_budget=args.token_budget,max_batch=args.max_batch,native_process=args.interface=='official',float32_matmul_precision=args.float32_matmul_precision,cache_autocast_weights=args.cache_autocast_weights,precast_autocast_linears=args.precast_autocast_linears,attention=args.attention,inference_precision=args.inference_precision,shared_prefix_validation=args.shared_prefix_validation)
    if args.shared_prefix_validation:
        metadata['shared_prefix_validation_sha256']=sha256(args.shared_prefix_validation)
        metadata['shared_prefix_helper_sha256']=sha256(BASE/'prefix_cached_forward.py')
        metadata['equivalent_implementation']='native FP32 scoring with validated exact-token-prefix KV reuse; completed question records retained'
    if args.official_batch_validation:
        validated=json.loads(args.official_batch_validation.read_text())
        if validated.get('status')!='accepted' or validated['prm']!=args.prm or args.interface!='official':raise ValueError('Official batch acceptance is absent or mismatched')
        engine.native_process_max_batch=validated['selected']['max_batch'];engine.max_batch=engine.native_process_max_batch
        engine.token_budget=validated['selected']['token_budget']
        metadata['official_batch_validation_sha256']=sha256(args.official_batch_validation)
    metadata['gpu_name']=engine.torch.cuda.get_device_name()
    metadata['engine_sha256']=sha256(BASE/'fast_prm.py')
    atomic_json(metadata_path,metadata)
    try:
        # Revalidate older completed process artifacts when this same model
        # is already resident. Do not pay another model load or full rerun.
        process_meta=args.output.parent/f'process_{args.prm}.metadata.json'
        process_input=args.output.parent/'prm800k_test_chains.jsonl'
        if process_meta.exists() and process_input.exists():
            process_saved=json.loads(process_meta.read_text())
            if process_saved.get('status')=='completed' and 'representative_validation' not in process_saved:
                human_rows=list(map(json.loads,process_input.open()))
                indices=sorted(set([0,1,min(range(len(human_rows)),key=lambda i:len(''.join(human_rows[i]['steps']))),max(range(len(human_rows)),key=lambda i:len(''.join(human_rows[i]['steps'])))]))
                samples=[human_rows[i] for i in indices]
                process_saved['representative_validation']=engine.validate([r['question'] for r in samples],['\n\n'.join(r['steps']) for r in samples],[r['steps'] for r in samples])
                process_saved['postrun_validation_engine_sha256']=sha256(BASE/'fast_prm.py')
                atomic_json(process_meta,process_saved)
        from score_overlays import save_candidate_overlay
        save_candidate_overlay(engine,args.output.parent)
        with args.output.open('a') as handle:
            while True:
                if args.input.exists():
                    with args.input.open() as source:
                        for line in source:
                            try:row=json.loads(line)
                            except json.JSONDecodeError:break # writer has not completed last record
                            if row['question_id'] in done:continue
                            candidates=row['completions'];scores=[];profiles=[]
                            if 'representative_validation' not in metadata:
                                indices=sorted(set([0,1,2,len(candidates)//2,min(range(len(candidates)),key=lambda i:len(candidates[i])),max(range(len(candidates)),key=lambda i:len(candidates[i]))]))
                                samples=[candidates[i] for i in indices]
                                metadata['representative_validation']=engine.validate([row['problem']]*len(samples),samples)
                                atomic_json(metadata_path,metadata)
                            for offset in range(0,len(candidates),args.chunk_candidates):
                                chunk=candidates[offset:offset+args.chunk_candidates]
                                scores.extend(engine.score([row['problem']]*len(chunk),chunk))
                                profiles.append(dict(engine.last_profile))
                            if len(scores)!=len(candidates) or any(not values for values in scores):raise ValueError('Incomplete step scores')
                            result=dict(row);result['scores']=[[float(x) for x in values] for values in scores]
                            result['agg_scores']=[values[-1] for values in result['scores']]
                            result['prm']=args.prm;result['score_profiles']=profiles
                            handle.write(json.dumps(result,ensure_ascii=False,allow_nan=False)+'\n');handle.flush()
                            done.add(row['question_id']);metadata['questions_completed']=len(done)
                            metadata['profiles'].append({'question_id':row['question_id'],'candidates':len(candidates),'forward_seconds':sum(x['forward_seconds'] for x in profiles),'prm_input_tokens':sum(x['prm_input_tokens'] for x in profiles),'peak_allocated_bytes':max(x['peak_allocated_bytes'] for x in profiles),'peak_reserved_bytes':max(x['peak_reserved_bytes'] for x in profiles)})
                            atomic_json(metadata_path,metadata)
                            print(f"scored {args.prm} {len(done)} questions; {sum(x['prm_input_tokens'] for x in profiles)} input tokens; {sum(x['forward_seconds'] for x in profiles):.2f}s",flush=True)
                if args.expected_questions and len(done)>=args.expected_questions:break
                if not args.wait_for_input:break
                source_meta=args.input.with_suffix('.metadata.json')
                if source_meta.exists() and json.loads(source_meta.read_text()).get('status')=='completed':break
                time.sleep(10)
        metadata.update(status='completed',output_sha256=sha256(args.output),input_sha256=sha256(args.input),completed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        atomic_json(metadata_path,metadata)
    except BaseException as exc:
        metadata.update(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error=repr(exc),questions_completed=len(done))
        atomic_json(metadata_path,metadata)
        raise


if __name__=='__main__':
    # Serializes an exact output before loading any weights. A second queue
    # can pick up a slow remaining seed without appending duplicate questions.
    selector=argparse.ArgumentParser(add_help=False)
    selector.add_argument('--output',type=Path)
    selection,_=selector.parse_known_args(sys.argv[1:])
    if selection.output is None:
        main()
    else:
        selection.output.parent.mkdir(parents=True,exist_ok=True)
        lock=selection.output.with_name('.'+selection.output.name+'.score.lock')
        with lock.open('a') as handle:
            fcntl.flock(handle,fcntl.LOCK_EX)
            main()

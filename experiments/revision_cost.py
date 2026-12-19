#!/usr/bin/env python3
"""Matched timing repeats on frozen shared candidates, using native scorers."""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import numpy as np
from fast_prm import FastPRM
from revision_run import atomic_json,sha256
from gpu_memory_monitor import DeviceMemoryMonitor


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--prm',required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--float32-matmul-precision',choices=['highest','high'],default='highest')
    p.add_argument('--interface',choices=['archived','official'],default='archived')
    p.add_argument('--official-batch-validation',type=Path)
    p.add_argument('--inference-precision',choices=['native','float16'],default='native')
    p.add_argument('--precision-validation',type=Path)
    p.add_argument('--shared-prefix-validation',type=Path);a=p.parse_args();root=a.root
    questions=list(map(json.loads,(root/'cost_timing_questions.jsonl').open()))
    desired={d['question_id'] for d in questions}
    shared={d['question_id']:d for d in map(json.loads,(root/'multiseed_26110301.jsonl').open()) if d['question_id'] in desired}
    if len(shared)!=len(desired):raise ValueError('Timing subset input incomplete')
    if a.interface=='official' and a.official_batch_validation is None:
        validation_path=root/'qwen_full_native_batch_validation.json'
        if validation_path.exists():
            accepted=json.loads(validation_path.read_text())
            if accepted.get('status')=='accepted' and accepted.get('prm')==a.prm:
                a.official_batch_validation=validation_path
    engine=FastPRM(a.prm,token_budget=16384 if '7B' in a.prm and a.prm.startswith('Skywork-') else 65536 if a.prm.startswith('Skywork-') else 32768,
        max_batch=32 if '7B' in a.prm and a.prm.startswith('Skywork-') else 128 if a.prm.startswith('Skywork-') else 64,
        float32_matmul_precision=a.float32_matmul_precision,cache_autocast_weights=a.prm.startswith('Skywork-'),native_process=a.interface=='official',inference_precision=a.inference_precision,shared_prefix_validation=a.shared_prefix_validation)
    if a.inference_precision!='native':
        if not a.precision_validation:raise ValueError('Cost inference precision needs matching benchmark evidence')
        precision_evidence=json.loads(a.precision_validation.read_text())
        if precision_evidence.get('status')!='accepted' or precision_evidence.get('prm')!=a.prm or precision_evidence.get('inference_precision')!=a.inference_precision:
            raise ValueError('Cost inference precision acceptance mismatch')
        engine.max_batch=precision_evidence['selected']['max_batch'];engine.token_budget=precision_evidence['selected']['token_budget']
    if a.official_batch_validation:
        accepted=json.loads(a.official_batch_validation.read_text())
        if a.interface!='official' or accepted.get('status')!='accepted' or accepted.get('prm')!=a.prm:
            raise ValueError('Cost timing needs matching official batch acceptance')
        engine.native_process_max_batch=accepted['selected']['max_batch'];engine.max_batch=engine.native_process_max_batch
        engine.token_budget=accepted['selected']['token_budget']
    samples=[shared[d['question_id']] for d in questions]
    validation=engine.validate([s['problem'] for s in samples],[s['completions'][0] for s in samples])
    engine.score([samples[0]['problem']]*4,samples[0]['completions'][:4]) # explicit untimed warm-up
    records=[]
    result={'status':'running','prm':a.prm+('_official' if a.interface=='official' else ''),'checkpoint':a.prm,'interface':a.interface,'questions':len(samples),'timing_repeats':3,'gpu_name':engine.torch.cuda.get_device_name(),
        'protocol':'same frozen ten question subset for generation and scoring; native dtype; untimed warm-up; synchronized end-to-end encode/forward; model load excluded',
        'representative_validation':validation,'input_sha256':sha256(root/'cost_timing_questions.jsonl'),'code_sha256':sha256(Path(__file__)),
        'allocation':'one exclusive RTX5880Ada; synchronized end-to-end seconds equal allocated GPU-seconds', 'records':records}
    if a.official_batch_validation:result['official_batch_validation_sha256']=sha256(a.official_batch_validation)
    result['inference_precision']=a.inference_precision
    if a.precision_validation:result['precision_validation_sha256']=sha256(a.precision_validation)
    if a.shared_prefix_validation:
        result['shared_prefix_validation_sha256']=sha256(a.shared_prefix_validation)
        result['shared_prefix_helper_sha256']=sha256(Path(__file__).parent/'prefix_cached_forward.py')
        result['scoring_implementation']='validated native FP32 shared-token-prefix cache, including prefix prefill and cache expansion in request latency'
    atomic_json(a.output,result)
    for n in [16,32,64,128,256]:
        for repeat in range(3):
            for row in samples:
                engine.torch.cuda.synchronize();start=time.perf_counter()
                with DeviceMemoryMonitor() as monitor:
                    scores=engine.score([row['problem']]*n,row['completions'][:n]);engine.torch.cuda.synchronize();seconds=time.perf_counter()-start
                records.append({**engine.last_profile,'question_id':row['question_id'],'n':n,'repeat':repeat,'seconds':seconds,'allocated_gpu_seconds':seconds,**monitor.record()})
            atomic_json(a.output,result)
            print(f'timing {a.prm} N{n} repeat{repeat} done',flush=True)
    result['status']='completed'
    atomic_json(a.output,result)
    print(json.dumps({'status':'completed','prm':a.prm,'records':len(records)}),flush=True)


if __name__=='__main__':main()

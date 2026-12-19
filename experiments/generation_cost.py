#!/usr/bin/env python3
"""Repeated fixed-input vLLM timing at candidate budgets16 through256."""
from __future__ import annotations
import argparse
import time
import json
import os
import torch
from pathlib import Path
from vllm import LLM,SamplingParams
from sal.config import Config
from revision_run import candidate_seed,atomic_json,sha256
from gpu_memory_monitor import DeviceMemoryMonitor


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();r=a.root
    # Timing and PRM scoring use the same frozen ten-question subset.
    rows=list(map(json.loads,(r/'cost_timing_questions.jsonl').open()));config=Config()
    llm=LLM(model=str(Path(os.environ.get('PRM_MODEL_ROOT','models'))/'Llama-3.2-3B-Instruct'),dtype='bfloat16',seed=26110301,gpu_memory_utilization=.94,
        max_model_len=8192,max_num_seqs=512,max_num_batched_tokens=16384,enable_prefix_caching=True,enable_chunked_prefill=True)
    tokenizer=llm.get_tokenizer();tokenizer.chat_template=config.custom_chat_template
    prompts=[tokenizer.apply_chat_template([{'role':'system','content':config.system_prompt},{'role':'user','content':row['problem']}],tokenize=False,add_generation_prompt=True,date_string='03 Nov 2026') for row in rows]
    llm.generate(prompts,SamplingParams(temperature=.8,top_p=1.,max_tokens=64,seed=26110304),use_tqdm=False)
    records=[]
    metadata={'status':'running','gpu_name':torch.cuda.get_device_name(),'question_input_sha256':sha256(r/'cost_timing_questions.jsonl'),
        'question_ids':[row['question_id'] for row in rows],'code_sha256':sha256(Path(__file__)),
        'warmup':'one64-token untimed output for each of the ten questions','prefix_cache':'enabled with warm repeated identical prompts','repeats':3,'records':records,
        'scope':'timing repetitions of identical requests; not independent accuracy seeds','model_load_excluded':True,
        'allocation':'one exclusive RTX5880Ada; seconds equal allocated GPU-seconds; vLLM worker memory reported separately'}
    atomic_json(r/'generation_cost.json',metadata)
    for n in [16,32,64,128,256]:
        for repeat in range(3):
            for row,prompt in zip(rows,prompts):
                text=[prompt]*n
                parameters=[SamplingParams(n=1,temperature=.8,top_p=1.,max_tokens=2048,seed=candidate_seed(26110301,row['question_id'],i)) for i in range(n)]
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
                with DeviceMemoryMonitor() as monitor:
                    responses=llm.generate(text,parameters,use_tqdm=False);torch.cuda.synchronize();elapsed=time.perf_counter()-start
                record={'question_id':row['question_id'],'n':n,'repeat':repeat,'questions':1,'seconds':elapsed,'allocated_gpu_seconds':elapsed,
                    'output_tokens':sum(len(x.outputs[0].token_ids) for x in responses),'logical_input_tokens':sum(len(x.prompt_token_ids) for x in responses),
                    'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),**monitor.record()}
                records.append(record);atomic_json(r/'generation_cost.json',metadata);print(json.dumps(record),flush=True)
    metadata['status']='completed';atomic_json(r/'generation_cost.json',metadata)


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Frozen, resumable QwQ AIME90/MATH200 expansion with exact candidate reuse."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import time
from pathlib import Path

from revision_run import BASE, atomic_json, candidate_seed, sha256

SEED = 26110305
CAP = 16384
BLOCK = 32
PRMS = ['Llama_PRM800K', 'Skywork-o1-Open-PRM-Qwen-2.5-1.5B',
        'Skywork-o1-Open-PRM-Qwen-2.5-7B', 'Qwen2.5-Math-7B-PRM800K']


def read_rows(path):
    return list(map(json.loads, Path(path).open()))


def check_device():
    device = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if device not in ('1', '2', '3'):
        raise ValueError('One physical GPU from {1,2,3} is required')
    return int(device)


def frozen(root):
    protocol = json.loads((root/'protocol.json').read_text())
    if sha256(root/'questions.jsonl') != protocol['questions_sha256']:
        raise ValueError('Frozen expansion questions changed')
    rows = read_rows(root/'questions.jsonl')
    return protocol, rows


def check_block(record, source):
    if any(record.get(k) != v for k, v in source.items()):
        raise ValueError('Expansion source question fields changed')
    start = record['candidate_start']
    if start not in (0,32) or record['generation_output_cap'] != CAP:
        raise ValueError('Invalid candidate block or output budget')
    if record['generation_seed'] != SEED:
        raise ValueError('Expansion seed changed')
    if record['candidate_seeds'] != [candidate_seed(SEED, source['question_id'], i)
                                    for i in range(start, start+BLOCK)]:
        raise ValueError('Expansion candidate identities changed')
    if any(len(record[k]) != BLOCK for k in ('completions','finish_reasons','completion_tokens')):
        raise ValueError('Incomplete expansion candidate block')
    if any(x <= 0 or x > CAP for x in record['completion_tokens']):
        raise ValueError('Invalid generated length')
    if record['generation_profile']['output_tokens'] != sum(record['completion_tokens']):
        raise ValueError('Expansion timing/token mismatch')


def prepare(root, prior):
    root.mkdir(parents=True, exist_ok=True)
    if (root/'protocol.json').exists():
        frozen(root)
        print('Expansion protocol already frozen')
        return
    aime = read_rows(prior/'aime90_questions.jsonl')
    math = read_rows(prior/'math200_stratified_questions.jsonl')
    rows = aime+math
    assert len(aime)==90 and len(math)==200 and len({r['question_id'] for r in rows})==290
    byid = {r['question_id']:r for r in rows}
    original = prior/f'qwq_native_length_{CAP}_seed{SEED}.jsonl'
    original_meta = json.loads(original.with_suffix('.metadata.json').read_text())
    assert original_meta['status']=='completed' and sha256(original)==original_meta['output_sha256']
    retained = read_rows(original)
    assert len(retained)==30
    profiles = {b['question_ids'][0]:b for b in original_meta['batches']}
    reused=[]
    for r in retained:
        qid=r['question_id']
        copy=dict(r,candidate_start=0,generation_profile=profiles[qid],
                  source_kind='retained_native16384',source_output_sha256=sha256(original))
        check_block(copy,byid[qid]); reused.append(copy)
    questions=root/'questions.jsonl'
    questions.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    reuse=root/'retained_blocks.jsonl'
    reuse.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in reused))
    known={r['question_id'] for r in retained}
    tasks={}
    # Fixed allocation uses only pre-existing elapsed times and question length.
    # Every problem/candidate is included; observed answer quality is never used.
    for suite,sources in [('aime90',aime),('math200',math)]:
        batches=[(r,start) for r in sources for start in (0,32)
                 if not (r['question_id'] in known and start==0)]
        bins=[[],[],[]]; costs=[0.,0.,0.]
        default=sum(p['seconds'] for p in profiles.values())/len(profiles)
        for r,start in sorted(batches,key=lambda x:(-profiles.get(x[0]['question_id'],{}).get('seconds',default),x[0]['question_id'],x[1])):
            worker=min(range(3),key=lambda i:(costs[i],i))
            bins[worker].append({'question_id':r['question_id'],'candidate_start':start})
            costs[worker]+=profiles.get(r['question_id'],{}).get('seconds',default)
        tasks[suite]=bins
    protocol={
        'status':'frozen_before_new_generation','frozen_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        'questions_sha256':sha256(questions),'questions':290,'suite_questions':{'aime90':90,'math200':200},
        'seed':SEED,'candidates_per_question':64,'candidate_block_size':BLOCK,'max_output_tokens':CAP,
        'retained_candidates':960,'new_candidates':17600,'allowed_physical_gpus':[1,2,3],
        'model_path':original_meta['protocol']['model_path'],
        'generation_protocol':original_meta['protocol'],
        'actual_chat_template':original_meta['actual_chat_template'],'system_prompt':original_meta['system_prompt'],
        'retained_source':str(original.resolve()),'retained_source_sha256':sha256(original),
        'retained_blocks_sha256':sha256(reuse),'prior_root':str(prior.resolve()),
        'tasks':tasks,'prms':PRMS,'budgets':[1,2,4,8,16,32,64],
        'aggregates':['last','min','max','product','mean','geometric_mean'],
        'primary_comparisons':['last naive minus majority','last weighted minus majority','N64 minus N32'],
        'secondary_comparisons':['mean minus last','six aggregates','per-year AIME','candidate ranking','measured generation/scoring costs'],
        'answer_indicators':['legacy','strict'],'bootstrap_draws':2000,'bootstrap_seed':261106,
        'sampling_unit':'problem cluster; this expansion uses one candidate seed pool; no claim of independent seed replication',
        'context_policy':{'Llama_PRM800K':'complete native input within released 131072 positions',
                          'other_three':'complete native forward beyond released 4096 positions, explicitly labeled extrapolation; paired 4096-token rolling-window sensitivity retains question and scores every boundary'},
        'window_policy':{'length':4096,'new_tokens_per_window':1024,'retain_question':True,'position_ids':'restart in each window','scored_boundaries':'each original boundary exactly once'},
        'generation_reuse':'Keep original first 32 candidates on the 30 pilot problems byte-for-byte; generate only missing candidate-index blocks under the same native request shape and numerical settings.',
        'completion_gates':'Full suite identity and every-step coverage, paired analysis and numerical validation before formal manuscript claims.',
        'manuscript_results':'Submitted figures and numbers remain unchanged; expansion reported separately.'}
    atomic_json(root/'protocol.json',protocol)
    print(json.dumps({'status':'frozen','suites':protocol['suite_questions'],'retained':960,
                      'new_candidates':17600,'aime_new_candidates':4800}))


def generate(root,suite,worker):
    device=check_device()
    protocol,rows=frozen(root); byid={r['question_id']:r for r in rows}
    tasks=protocol['tasks'][suite][worker]
    output=root/f'{suite}_generation_worker{worker}.jsonl'
    meta_path=output.with_suffix('.metadata.json')
    with output.with_name('.'+output.name+'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        expected={(t['question_id'],t['candidate_start']) for t in tasks}
        existing=read_rows(output) if output.exists() else []
        done=set()
        for r in existing:
            check_block(r,byid[r['question_id']]); key=(r['question_id'],r['candidate_start'])
            if key in done or key not in expected:raise ValueError('Duplicate or unexpected retained block')
            done.add(key)
        previous=json.loads(meta_path.read_text()) if meta_path.exists() else {}
        if previous and previous['protocol_sha256']!=sha256(root/'protocol.json'):
            raise ValueError('Generation protocol changed on resume')
        if done==expected:
            if previous.get('status')=='completed' and previous['output_sha256']!=sha256(output):raise ValueError('Completed block hash changed')
            print('Generation worker already complete');return
        import torch
        import vllm
        from vllm import LLM,SamplingParams
        from gpu_memory_monitor import DeviceMemoryMonitor
        torch.cuda.set_device(0)
        model=Path(protocol['model_path']); gp=protocol['generation_protocol']
        for field,name in [('model_config_sha256','config.json'),('tokenizer_config_sha256','tokenizer_config.json')]:
            if sha256(model/name)!=gp[field]:raise ValueError('Retained model/tokenizer changed')
        started=time.perf_counter()
        llm=LLM(model=str(model),dtype='float16',seed=SEED,gpu_memory_utilization=.94,
                max_model_len=20480,max_num_seqs=6,max_num_batched_tokens=4096,
                enforce_eager=True,enable_prefix_caching=True,enable_chunked_prefill=True,tensor_parallel_size=1)
        load_seconds=time.perf_counter()-started
        tok=llm.get_tokenizer()
        if tok.chat_template!=protocol['actual_chat_template']:raise ValueError('Native template changed')
        def prompt(row):
            value=tok.apply_chat_template([{'role':'system','content':protocol['system_prompt']},
                 {'role':'user','content':row['problem']}],tokenize=False,add_generation_prompt=True)
            if not value.endswith('<think>\n') or len(tok.encode(value,add_special_tokens=False))+CAP>20480:
                raise ValueError('Native prompt/context invariant failed')
            return value
        warm=read_rows(Path(protocol['prior_root'])/'qwq_length_pilot_questions.jsonl')[0]
        llm.generate([prompt(warm)],[SamplingParams(n=1,temperature=.6,top_p=.95,top_k=20,min_p=0.,
                     max_tokens=16,seed=candidate_seed(SEED,warm['question_id'],0))],use_tqdm=False)
        torch.cuda.synchronize()
        meta={'status':'running','suite':suite,'worker':worker,'physical_gpu':device,
              'protocol_sha256':sha256(root/'protocol.json'),'code_sha256':sha256(Path(__file__)),
              'blocks_expected':len(tasks),'blocks_completed':len(done),'load_seconds':load_seconds,
              'torch_version':torch.__version__,'vllm_version':vllm.__version__,'gpu_name':torch.cuda.get_device_name()}
        atomic_json(meta_path,meta)
        try:
            with output.open('a') as handle:
                for task in tasks:
                    qid,start=task['question_id'],task['candidate_start']
                    if (qid,start) in done:continue
                    row=byid[qid]; text=prompt(row)
                    seeds=[candidate_seed(SEED,qid,i) for i in range(start,start+BLOCK)]
                    params=[SamplingParams(n=1,temperature=.6,top_p=.95,top_k=20,min_p=0.,max_tokens=CAP,seed=s) for s in seeds]
                    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();t=time.perf_counter()
                    with DeviceMemoryMonitor() as monitor:
                        outputs=llm.generate([text]*BLOCK,params,use_tqdm=False)
                        torch.cuda.synchronize();elapsed=time.perf_counter()-t
                    if len(outputs)!=BLOCK or any(len(x.outputs)!=1 for x in outputs):raise ValueError('Incomplete generation')
                    values=[x.outputs[0] for x in outputs]
                    profile={'question_ids':[qid],'candidate_start':start,'seconds':elapsed,'allocated_gpu_seconds':elapsed,
                             'output_tokens':sum(len(v.token_ids) for v in values),
                             'logical_input_tokens':sum(len(x.prompt_token_ids) for x in outputs),
                             'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
                             'physical_gpu':device,**monitor.record()}
                    result=dict(row,candidate_start=start,generation_seed=SEED,candidate_seeds=seeds,
                                completions=[v.text for v in values],completion_tokens=[len(v.token_ids) for v in values],
                                finish_reasons=[v.finish_reason for v in values],prompt_tokens=len(outputs[0].prompt_token_ids),
                                generation_configuration='qwq_native_recommended',generation_output_cap=CAP,
                                generation_profile=profile,source_kind='expansion')
                    check_block(result,row)
                    handle.write(json.dumps(result,ensure_ascii=False,allow_nan=False)+'\n');handle.flush();os.fsync(handle.fileno())
                    done.add((qid,start));meta['blocks_completed']=len(done);atomic_json(meta_path,meta)
                    print(json.dumps({'stage':'generation','suite':suite,'worker':worker,'done':len(done),
                                      'total':len(tasks),'question_id':qid,'start':start,'seconds':elapsed}),flush=True)
            meta.update(status='completed',output_sha256=sha256(output));atomic_json(meta_path,meta)
        except BaseException as exc:
            meta.update(status='failed',error=repr(exc));atomic_json(meta_path,meta);raise


def merge(root,suite):
    protocol,rows=frozen(root)
    selected=[r for r in rows if (r['benchmark'].startswith('aime') if suite=='aime90' else r['benchmark']=='math500')]
    byid={r['question_id']:r for r in selected}; blocks={}; sources=[]
    retained=root/'retained_blocks.jsonl'
    if sha256(retained)!=protocol['retained_blocks_sha256']:raise ValueError('Retained candidates changed')
    for r in read_rows(retained):
        if r['question_id'] in byid:blocks[r['question_id'],r['candidate_start']]=r
    for worker in range(3):
        path=root/f'{suite}_generation_worker{worker}.jsonl'; meta=json.loads(path.with_suffix('.metadata.json').read_text())
        if meta['status']!='completed' or sha256(path)!=meta['output_sha256']:raise ValueError('Incomplete or changed worker')
        if meta['protocol_sha256']!=sha256(root/'protocol.json'):raise ValueError('Worker protocol differs')
        sources.append({'path':path.name,'sha256':sha256(path)})
        for r in read_rows(path):
            key=r['question_id'],r['candidate_start']
            if key in blocks:raise ValueError('Duplicate generated block')
            check_block(r,byid[r['question_id']]);blocks[key]=r
    if set(blocks)!={(qid,start) for qid in byid for start in (0,32)}:raise ValueError('Missing candidate blocks')
    output=root/f'{suite}_native16384_n64.jsonl'
    if output.exists():raise ValueError('Refuse to replace existing canonical pool')
    with output.with_suffix('.tmp').open('w') as f:
        for qid,row in byid.items():
            left,right=blocks[qid,0],blocks[qid,32]
            item=dict(row,generation_seed=SEED,generation_output_cap=CAP,generation_configuration='qwq_native_recommended',
                      generation_profiles=[left['generation_profile'],right['generation_profile']])
            for key in ['completions','completion_tokens','finish_reasons','candidate_seeds']:item[key]=left[key]+right[key]
            f.write(json.dumps(item,ensure_ascii=False,allow_nan=False)+'\n')
    output.with_suffix('.tmp').replace(output)
    atomic_json(output.with_suffix('.metadata.json'),{'status':'completed','suite':suite,'questions':len(byid),
                'candidates_per_question':64,'output_sha256':sha256(output),'sources':sources,
                'protocol_sha256':sha256(root/'protocol.json'),'code_sha256':sha256(Path(__file__))})
    print(json.dumps({'status':'merged','suite':suite,'questions':len(byid),'candidates':64*len(byid)}))


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','generate','merge'])
    p.add_argument('--root',type=Path,required=True);p.add_argument('--prior',type=Path)
    p.add_argument('--suite',choices=['aime90','math200']);p.add_argument('--worker',type=int,choices=[0,1,2])
    args=p.parse_args();root=args.root.resolve()
    if args.mode=='prepare':prepare(root,args.prior.resolve())
    elif args.mode=='generate':generate(root,args.suite,args.worker)
    else:merge(root,args.suite)


if __name__=='__main__':main()

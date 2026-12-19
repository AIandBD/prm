#!/usr/bin/env python3
"""Full-input and question-preserving rolling-window PRM scores.

Long inputs beyond a released 4096-position configuration are explicitly
identified as positional extrapolation. Rolling windows are a separate
context sensitivity, never substituted for native full-input scores.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import time
from pathlib import Path

import numpy as np
from fast_prm import FastPRM
from qwq_expansion import check_device, frozen, read_rows, PRMS
from revision_run import atomic_json, sha256


def encoder_prefix(engine,question,ids):
    if engine.name.startswith('Skywork-'):
        prefix=engine.tokenizer.encode(engine.tokenizer.bos_token+question+'\n')
    else:
        empty,positions,_=engine.encode(question,'')
        prefix=empty[:positions[0]]
    if ids[:len(prefix)]!=prefix or len(prefix)>=3072:
        raise ValueError('Question prefix cannot be retained in the declared context')
    return prefix


def rolling_windows(ids,positions,prefix,limit=4096,stride=1024):
    if not positions or sorted(set(positions))!=positions:
        raise ValueError('Expected ordered unique native boundaries')
    if positions[0]<len(prefix):raise ValueError('Scored boundary is inside question prefix')
    if len(ids)<=limit:return [(ids,positions,list(range(len(positions))))]
    windows=[]; previous=-1;end=limit
    while True:
        indices=[i for i,p in enumerate(positions) if previous<p<end]
        if indices:
            start=max(len(prefix),end-(limit-len(prefix))) if previous>=0 else len(prefix)
            tokens=prefix+ids[start:end]
            mapped=[len(prefix)+positions[i]-start for i in indices]
            if any(p<0 or p>=len(tokens) for p in mapped) or len(tokens)>limit:
                raise ValueError('Invalid rolling boundary mapping')
            windows.append((tokens,mapped,indices))
        if end>=len(ids):break
        previous=end-1;end=min(len(ids),end+stride)
    if [i for _,_,ix in windows for i in ix]!=list(range(len(positions))):
        raise ValueError('Rolling windows drop or duplicate native boundaries')
    return windows


def native_head_reference(engine,ids,positions,kind):
    """All-token native reward head, no unused language-model vocabulary tensor."""
    torch=engine.torch
    tensor=torch.tensor([ids],device=next(engine.model.parameters()).device)
    with torch.inference_mode():
        if kind=='skywork':
            with torch.autocast('cuda',dtype=torch.float16):
                hidden=engine.model.pretrained_model.model(input_ids=tensor,attention_mask=torch.ones_like(tensor),
                         use_cache=False,return_dict=True).last_hidden_state
                values=engine.model.v_head(hidden).squeeze(-1).sigmoid()
                return values[0,positions].float().cpu().tolist()
        return engine.model(input_ids=tensor,attention_mask=torch.ones_like(tensor),use_cache=False).logits[0,positions].softmax(-1)[:,1].float().cpu().tolist()


def new_engine(prm):
    return FastPRM(prm,max_batch=1,token_budget=20000,native_process=prm.startswith('Qwen2.5'),
                   cache_autocast_weights=prm.startswith('Skywork-'))


def encoded_scores(engine,encoded):
    torch=engine.torch; out=[];call_seconds=[]
    started=time.perf_counter();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    manager=torch.autocast('cuda',dtype=torch.float16) if engine.name.startswith('Skywork-') else contextlib.nullcontext()
    with torch.inference_mode(),manager:
        for ids,positions,kind in encoded:
            call_started=time.perf_counter()
            # Use the full native reward head at every token. Selecting hidden
            # boundary rows first can move half-precision near ties, even when
            # the absolute score error is small.
            values=native_head_reference(engine,ids,positions,kind)
            if len(values)!=len(positions) or not np.isfinite(values).all():raise ValueError('Invalid native scores')
            out.append(values)
            call_seconds.append(time.perf_counter()-call_started)
    torch.cuda.synchronize()
    return out,{'forward_seconds':time.perf_counter()-started,'prm_input_tokens':sum(len(x[0]) for x in encoded),
                'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
                'forward_calls':len(encoded),'call_seconds':call_seconds}


def measure_contexts(engine,question,texts):
    begin=time.perf_counter();encoded=[engine.encode(question,t) for t in texts]
    context=engine.model.config.max_position_embeddings if not engine.name.startswith('Skywork-') else engine.model.pretrained_model.config.max_position_embeddings
    full,full_profile=encoded_scores(engine,encoded)
    rolling=[]; windows=[];links=[]
    for candidate,(ids,positions,kind) in enumerate(encoded):
        if len(ids)<=context:
            rolling.append(full[candidate]);continue
        rolling.append([None]*len(positions))
        prefix=encoder_prefix(engine,question,ids)
        for tokens,mapped,indices in rolling_windows(ids,positions,prefix):
            windows.append((tokens,mapped,kind));links.append((candidate,indices))
    window_scores,window_profile=encoded_scores(engine,windows) if windows else ([],{'forward_seconds':0.,'prm_input_tokens':0,'peak_allocated_bytes':0,'peak_reserved_bytes':0,'forward_calls':0,'call_seconds':[]})
    for values,(candidate,indices) in zip(window_scores,links,strict=True):
        for index,value in zip(indices,values,strict=True):rolling[candidate][index]=value
    if any(any(x is None for x in v) for v in rolling):raise ValueError('Missing rolling scores')
    candidate_window_seconds=[full_profile['call_seconds'][i] if len(e[0])<=context else 0. for i,e in enumerate(encoded)]
    for seconds,(candidate,_) in zip(window_profile['call_seconds'],links,strict=True):candidate_window_seconds[candidate]+=seconds
    window_profile['candidate_forward_seconds']=candidate_window_seconds
    window_profile['standalone_forward_seconds']=sum(candidate_window_seconds)
    return {'full':full,'rolling4096':rolling,'input_lengths':[len(x[0]) for x in encoded],
            'step_counts':[len(x[1]) for x in encoded],'released_context_limit':context,
            'extrapolated_candidates':sum(len(x[0])>context for x in encoded),
            'full_profile':full_profile,'rolling_profile':window_profile,'elapsed_seconds':time.perf_counter()-begin}


def preflight(root,prm):
    device=check_device();protocol,_=frozen(root)
    rows=read_rows(Path(protocol['retained_source']))
    engine=new_engine(prm)
    # Identity-frozen fixture selection uses token length only, never labels.
    flattened=[(r,i,t) for r in rows for i,t in enumerate(r['completions'])]
    order=sorted(flattened,key=lambda x:len(x[2]))
    selected=[order[i] for i in sorted({0,len(order)//3,2*len(order)//3,len(order)-1})]
    report={'status':'running','prm':prm,'physical_gpu':device,'engine_sha256':sha256(Path(__file__).with_name('fast_prm.py')),
            'code_sha256':sha256(Path(__file__)),'checks':[],'configuration_changed':False,'absolute_tolerance':.005}
    target=root/f'context_preflight_{prm}.json';atomic_json(target,report)
    try:
        for row,index,text in selected:
            ids,positions,kind=engine.encode(row['problem'],text)
            reference=native_head_reference(engine,ids,positions,kind)
            scored=measure_contexts(engine,row['problem'],[text])
            maximum=float(np.max(np.abs(np.asarray(reference)-np.asarray(scored['full'][0]))))
            check={'question_id':row['question_id'],'candidate_index':index,'input_tokens':len(ids),'steps':len(positions),
                   'max_absolute_error':maximum,'full_profile':scored['full_profile'],'rolling_profile':scored['rolling_profile'],
                   'all_steps_present':len(scored['full'][0])==len(scored['rolling4096'][0])==len(positions)}
            if maximum>.005 or not check['all_steps_present']:raise ValueError('Native full-head comparison failed')
            prefix=encoder_prefix(engine,row['problem'],ids)
            windows=rolling_windows(ids,positions,prefix)
            tokens,mapped,ix=windows[-1]
            window_reference=native_head_reference(engine,tokens,mapped,kind)
            window_actual=[scored['rolling4096'][0][i] for i in ix]
            check['window_max_absolute_error']=float(np.max(np.abs(np.asarray(window_reference)-window_actual)))
            if check['window_max_absolute_error']>.005:raise ValueError('Rolling full-head validation failed')
            report['checks'].append(check);atomic_json(target,report)
            print(json.dumps({'prm':prm,**check}),flush=True)
        # Verify omitted vocabulary logits are unused by the public reward
        # adapter using one short real chain inside released context.
        short_root=Path(protocol['prior_root'])/'qwq_native_length_2048_seed26110305.jsonl'
        short=read_rows(short_root)[0];text=min(short['completions'],key=len)
        if prm.startswith('Skywork-'):
            previous=engine.model.pretrained_model.config.use_cache
            engine.model.pretrained_model.config.use_cache=False
            try:original=engine.reference([short['problem']],[text])[0][0]
            finally:engine.model.pretrained_model.config.use_cache=previous
            ids,pos,kind=engine.encode(short['problem'],text)
            replacement=native_head_reference(engine,ids,pos,kind)
            report['unused_vocabulary_check']={'input_tokens':len(ids),'steps':len(pos),
                'max_absolute_error':float(np.max(np.abs(np.asarray(original)-replacement)))}
            if report['unused_vocabulary_check']['max_absolute_error']>.005:raise ValueError('Public Skywork reference differs')
        report.update(status='passed',scope='Numerical implementation validation; does not establish in-distribution reliability beyond released 4096 positions.',
                      released_context_limit=4096,selected_max_batch=1)
        atomic_json(target,report)
    except BaseException as exc:
        report.update(status='failed',error=repr(exc));atomic_json(target,report);raise


def score(root,suite,prm,worker):
    import fcntl
    device=check_device();protocol,questions=frozen(root)
    path=root/f'{suite}_native16384_n64.jsonl';meta=json.loads(path.with_suffix('.metadata.json').read_text())
    if meta['status']!='completed' or sha256(path)!=meta['output_sha256']:raise ValueError('Incomplete canonical pool')
    rows=read_rows(path)[worker::3]
    output=root/f'{suite}_scores_{prm}_worker{worker}.jsonl';record_path=output.with_suffix('.metadata.json')
    with output.with_name('.'+output.name+'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        saved=read_rows(output) if output.exists() else []
        done={r['question_id'] for r in saved};byid={r['question_id']:r for r in rows}
        if len(done)!=len(saved) or not done.issubset(byid):raise ValueError('Invalid saved score identities')
        for r in saved:
            if r['candidate_seeds']!=byid[r['question_id']]['candidate_seeds']:raise ValueError('Score candidate identities changed')
        if len(done)==len(rows):return
        check=json.loads((root/f'context_preflight_{prm}.json').read_text())
        if check['status']!='passed' or check['code_sha256']!=sha256(Path(__file__)):raise ValueError('Accepted current context preflight required')
        engine=new_engine(prm)
        metadata={'status':'running','prm':prm,'suite':suite,'worker':worker,'physical_gpu':device,
                  'input_sha256':sha256(path),'protocol_sha256':sha256(root/'protocol.json'),'questions_expected':len(rows),
                  'questions_completed':len(done),'code_sha256':sha256(Path(__file__)),
                  'engine_sha256':sha256(Path(__file__).with_name('fast_prm.py')),'preflight_sha256':sha256(root/f'context_preflight_{prm}.json')}
        atomic_json(record_path,metadata)
        try:
            with output.open('a') as f:
                for row in rows:
                    if row['question_id'] in done:continue
                    values=measure_contexts(engine,row['problem'],row['completions'])
                    item={'question_id':row['question_id'],'candidate_seeds':row['candidate_seeds'],'prm':prm,**values}
                    f.write(json.dumps(item,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
                    done.add(row['question_id']);metadata['questions_completed']=len(done);atomic_json(record_path,metadata)
                    print(json.dumps({'stage':'scoring','suite':suite,'prm':prm,'worker':worker,'done':len(done),
                                      'total':len(rows),'seconds':values['elapsed_seconds']}),flush=True)
            metadata.update(status='completed',output_sha256=sha256(output));atomic_json(record_path,metadata)
        except BaseException as exc:
            metadata.update(status='failed',error=repr(exc));atomic_json(record_path,metadata);raise


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['preflight','score']);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--prm',choices=PRMS[1:],required=True);p.add_argument('--suite',choices=['aime90','math200'])
    p.add_argument('--worker',type=int,choices=[0,1,2]);a=p.parse_args()
    if a.mode=='preflight':preflight(a.root.resolve(),a.prm)
    else:score(a.root.resolve(),a.suite,a.prm,a.worker)


if __name__=='__main__':main()

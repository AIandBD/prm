"""Memory-bounded native PRM scoring: batch hidden states, score only boundaries.

This module never edits original checkpoints or historical reward methods. It
reuses their tokenizer/input conventions and reward heads. Equivalence to the
historical scoring path is checked before use in supplementary experiments.
"""
from __future__ import annotations

import contextlib
import io
import os
import sys
import time
from pathlib import Path

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'search_local/src'))


class FastPRM:
    def __init__(self,name,token_budget=32768,max_batch=64,attention='sdpa',head_mode='native_boundary',native_process=False,float32_matmul_precision='highest',cache_autocast_weights=False,precast_autocast_linears=False,inference_precision='native',shared_prefix_validation=None):
        from sal.config import Config
        from sal.models.reward_models import load_prm
        # Historical module forces debug synchronization. Supplementary code
        # uses explicit synchronization at measurement boundaries instead.
        os.environ['CUDA_LAUNCH_BLOCKING']='0'
        import torch
        self.torch=torch
        self.name=name
        self.token_budget=token_budget
        self.max_batch=max_batch
        self.config=Config(prm_path=name,prm_file=name,n=256)
        self.native_process=native_process
        if native_process and name.startswith('Qwen2.5-Math-'):
            from transformers import AutoModel,AutoTokenizer
            model_path=str(Path(os.environ.get('PRM_MODEL_ROOT','models'))/'Qwen'/name)
            self.tokenizer=AutoTokenizer.from_pretrained(model_path,trust_remote_code=True)
            self.model=AutoModel.from_pretrained(model_path,device_map='auto',torch_dtype=torch.bfloat16,trust_remote_code=True).eval()
            self.prm=None
        else:
            self.prm=load_prm(self.config)
            self.model=self.prm.model
            self.tokenizer=self.prm.tokenizer
        self.model.eval()
        self.torch.cuda.empty_cache()
        if inference_precision!='native' and (name!='Llama_PRM800K' or inference_precision!='float16'):
            raise ValueError('Optional inference precision is restricted to validated Llama-PRM800K FP16')
        # Delay conversion until score(), so the first validate() compares the
        # optimized path with the original full FP32 reference head.
        self.inference_precision=inference_precision
        self.precision_prepared=False
        self.last_profile={}
        self.attention=attention
        self.native_process_max_batch=1
        self.head_mode=head_mode
        self.float32_matmul_precision=float32_matmul_precision
        self.cache_autocast_weights=cache_autocast_weights
        self.precast_autocast_linears=precast_autocast_linears
        self.autocast_linear_modules=0
        self.shared_prefix_validation=shared_prefix_validation
        if shared_prefix_validation is not None:
            import json
            evidence=json.loads(Path(shared_prefix_validation).read_text())
            if (name!='Llama_PRM800K' or inference_precision!='native' or float32_matmul_precision!='high'
                    or evidence.get('status')!='accepted' or evidence.get('prm')!=name
                    or evidence.get('inference_precision')!='native_float32'
                    or evidence.get('selected')!={'max_batch':max_batch,'token_budget':token_budget}):
                raise ValueError('Shared-prefix native precision/batch acceptance mismatch')
        if attention=='flash_attention_2':
            # Opt-in only after a representative native score comparison.
            # Transformers5.52 Qwen2 dispatches via this configuration while
            # preserving loaded checkpoint tensors and step formatting.
            if not name.startswith('Skywork-'):raise ValueError('Flash attention path is restricted to the verified Skywork interface')
            self.model.pretrained_model.config._attn_implementation='flash_attention_2'
            self.model.pretrained_model.model.config._attn_implementation='flash_attention_2'
        if native_process and name.startswith('Qwen2.5-Math-'):
            # Qwen's BF16 process MLP changes >.005 under padded boundary-only
            # GEMM shapes on the long validation fixture. Use its full native
            # forward per chain until an equivalent batching route is verified.
            self.max_batch=1

    def native_llemma_input(self,question,text):
        # Preserve the released archive adapter exactly: reward is the sigmoid
        # of mean *vocabulary* logits at its newline token, not a +/- softmax.
        formatted=self.normalize_llama(question+' '+text)+'\n\n'
        formatted=formatted.replace('\n\n\n\n','\n\n').replace('\n\n\n','\n\n')
        ids=self.tokenizer.encode(formatted)
        markers=self.tokenizer.encode('\n\n',add_special_tokens=False)[1:]
        if not markers:raise ValueError('Llemma scoring marker cannot be empty')
        positions=[i for i in range(len(ids)) if ids[i:i+len(markers)]==markers]
        return ids,positions,'llemma'

    @staticmethod
    def normalize_llama(text):
        return text.replace('\n\n\n\n','\n\n').replace('\n\n\n','\n\n').replace('\n\n##','\n##').replace('\n##','\n\n##')

    def encode(self,question,text,explicit_steps=None):
        tok=self.tokenizer
        name=self.name
        if self.native_process and name.startswith('Qwen2.5-Math-'):
            steps=text.split('\n\n') if explicit_steps is None else explicit_steps
            messages=[{'role':'system','content':'Please reason step by step, and put your final answer within \\boxed{}.'},
                      {'role':'user','content':question},
                      {'role':'assistant','content':'<extra_0>'.join(steps)+'<extra_0>'}]
            formatted=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=False)
            ids=tok.encode(formatted)
            marker=tok.encode('<extra_0>')[0]
            positions=[i for i,x in enumerate(ids) if x==marker]
            if len(positions)!=len(steps):raise ValueError('Official Qwen marker count mismatch')
            return ids,positions,'qwen_process'
        if name.startswith('Skywork-'):
            from model_utils.io_utils import prepare_input
            if explicit_steps is None:
                ids,steps,flags=prepare_input(question,text,tokenizer=tok,step_token='\n\n')
                positions=[i for i,x in enumerate(flags) if x]
            else:
                ids=tok.encode(tok.bos_token+question+'\n')
                positions=[]
                marker=tok.encode('\n\n')[-1]
                for step in explicit_steps:
                    ids.extend(tok.encode(step) if step else [])
                    ids.append(marker)
                    positions.append(len(ids)-1)
            return ids,positions,'skywork'
        if name=='Llama_PRM800K':
            steps=self.normalize_llama(text).split('\n\n') if explicit_steps is None else explicit_steps
            formatted=question+' \n\n'+' \n\n\n\n'.join(steps)+' \n\n\n\n'
            ids=tok.encode(formatted)
            positions=[i for i,value in enumerate(ids) if value==23535]
            if explicit_steps is not None:
                positions=self.explicit_marker_positions(question+' \n\n',steps,' \n\n\n\n',23535,formatted)
            return ids,positions,'llama'
        if name.startswith('Llama3.1-8B-PRM-') or name.startswith('Qwen2.5-Math-') or name=='math-psa':
            steps=text.split('\n\n') if explicit_steps is None else explicit_steps
            is_qwen=name.startswith('Qwen2.5-Math-')
            assistant='<extra_0>' if is_qwen else (' \n\n\n\n\n' if name=='math-psa' else '+')
            conversation=[]
            dummy=[]
            for i,step in enumerate(steps):
                value=question+' '+step if i==0 else step
                conversation.extend([{'role':'user','content':value},{'role':'assistant','content':assistant}])
                dummy.extend([{'role':'user','content':value},{'role':'assistant','content':'ки'}])
            ids=tok.apply_chat_template(conversation)
            dummy_ids=tok.apply_chat_template(dummy)
            if len(ids)!=len(dummy_ids):raise ValueError('Native dialogue/dummy length mismatch')
            marker=tok('ки',return_tensors='pt').input_ids[0]
            if not is_qwen and name!='math-psa':marker=marker[1]
            else:
                if marker.numel()!=1:raise ValueError('Qwen marker must be single token')
                marker=marker[0]
            positions=[i-1 for i,value in enumerate(dummy_ids) if value==int(marker) and i>0]
            return ids,positions,'dialogue'
        if name=='math-shepherd-mistral-7b-prm':
            if explicit_steps is None:
                marked=text.replace('\n\n',' ки\n\n')
                if text[-2:]!='\n\n':marked+=' ки'
            else:marked=' ки\n\n'.join(explicit_steps)+' ки'
            prompt=self.config.system_prompt+'\n'+question+'\n'
            ids=tok.encode(prompt+' '+marked)
            positions=[i for i,value in enumerate(ids) if value==12902]
            return ids,positions,'math_shepherd'
        if name.startswith('llemma_'):
            if explicit_steps is None:
                return self.native_llemma_input(question,text)
            # For human steps, select the adapter's separator following the
            # explicit step; internal paragraph breaks are not new labels.
            # The released process-evaluation example uses Question/Solution
            # headings. Keep archived candidate encoding above unchanged.
            prefix='# Question\n\n'+question+'\n\n# Solution\n\n'
            formatted=prefix+'\n\n'.join(explicit_steps)+'\n\n'
            ids=tok.encode(formatted)
            marker=tok.encode('\n\n',add_special_tokens=False)[-1]
            positions=self.explicit_marker_positions(prefix,explicit_steps,'\n\n',marker,formatted)
            return ids,positions,'llemma'
        if name=='PURE_PRM_7B':
            steps=self.normalize_llama(text).split('\n\n') if explicit_steps is None else explicit_steps
            ids=tok(question,add_special_tokens=False)['input_ids']
            # The released direct-step interface scores a single newline.
            # Candidate scoring retains the original archive's double newline.
            sep=tok('\n\n' if explicit_steps is None else '\n',add_special_tokens=False)['input_ids']
            positions=[]
            for step in steps:
                ids+=tok(step,add_special_tokens=False)['input_ids']+sep
                positions.append(len(ids)-1)
            return ids,positions,'pure'
        raise NotImplementedError(name)

    def explicit_marker_positions(self,prefix,steps,separator,marker,formatted):
        boundaries=[]
        offset=len(prefix)
        for step in steps:
            offset+=len(step)
            boundaries.append((offset,offset+len(separator)))
            offset+=len(separator)
        encoded=self.tokenizer(formatted,return_offsets_mapping=True)
        ids=encoded['input_ids']
        offsets=encoded['offset_mapping']
        found=[]
        for start,end in boundaries:
            choices=[i for i,(value,(left,right)) in enumerate(zip(ids,offsets)) if value==marker and left<end and right>start]
            if not choices:raise ValueError('Llama boundary token not found')
            found.append(choices[-1])
        return found

    def forward(self,ids,positions,kind):
        torch=self.torch
        device=next(self.model.parameters()).device
        lengths=[len(x) for x in ids]
        maximum=max(lengths)
        pad=self.tokenizer.pad_token_id
        if pad is None:pad=self.tokenizer.eos_token_id
        input_ids=torch.full((len(ids),maximum),pad,dtype=torch.long,device=device)
        mask=torch.zeros((len(ids),maximum),dtype=torch.long,device=device)
        for i,row in enumerate(ids):
            input_ids[i,:len(row)]=torch.tensor(row,dtype=torch.long,device=device)
            mask[i,:len(row)]=1
        contexts=contextlib.nullcontext()
        if kind=='skywork':contexts=torch.autocast('cuda',dtype=torch.float16)
        with torch.inference_mode(),(contextlib.nullcontext() if self.cache_autocast_weights and kind=='skywork' else contexts):
            if kind in ('qwen_process','pure'):
                # The BF16 two-class head is inexpensive at all tokens, and
                # selecting hidden rows first changes its GEMM shape enough
                # to move PURE rewards beyond the validation tolerance.
                logits=self.model(input_ids=input_ids,attention_mask=mask,use_cache=False).logits
                probabilities=[logits[i,row].softmax(-1) for i,row in enumerate(positions)]
                return [(p[:,1] if kind=='qwen_process' else p[:,1]-p[:,0]).float().cpu().tolist() for p in probabilities]
            if self.head_mode=='native_full' and kind!='skywork':
                # Preserve the reference full-vocabulary GEMM when selecting
                # hidden rows first fails the score validation tolerance.
                logits=self.model(input_ids=input_ids,attention_mask=None if kind=='dialogue' else mask,use_cache=False).logits
                if kind=='llemma':
                    scores=logits.mean(-1).sigmoid()
                    return [scores[i,row].float().cpu().tolist() for i,row in enumerate(positions)]
                tokens=[12,10] if kind=='llama' else ([648,387] if kind=='math_shepherd' else self.prm.candidate_tokens)
                return [logits[i,row][:,tokens].softmax(-1)[:,1 if kind=='llama' else 0].float().cpu().tolist() for i,row in enumerate(positions)]
            if kind=='skywork':
                base=self.model.pretrained_model
                output=base.model(input_ids=input_ids,attention_mask=mask,use_cache=False,return_dict=True)
                hidden=output.last_hidden_state
            else:
                base=self.model.get_base_model() if self.name=='math-psa' else self.model
                # Historical dialogue PRMs do not pass an attention mask.
                # Right-padding follows all scored positions, so preserve the
                # same causal-kernel route at native reward boundaries.
                output=base.model(input_ids=input_ids,attention_mask=None if kind=='dialogue' or (kind=='llama' and self.inference_precision=='float16') else mask,use_cache=False,return_dict=True)
                hidden=output.last_hidden_state
            batch_indices=[]
            token_indices=[]
            for i,row in enumerate(positions):
                batch_indices.extend([i]*len(row));token_indices.extend(row)
            selected=hidden[batch_indices,token_indices]
            if kind=='skywork':
                values=self.model.v_head(selected).squeeze(-1).sigmoid()
            elif kind=='pure':
                logits=self.model.score(selected)
                probabilities=logits.softmax(dim=-1)
                values=probabilities[:,1]-probabilities[:,0]
            elif kind=='qwen_process':
                logits=self.model.score(selected)
                values=logits.softmax(dim=-1)[:,1]
            elif kind=='llemma':
                values=base.lm_head(selected).mean(dim=-1).sigmoid()
            else:
                tokens=[12,10] if kind=='llama' else ([648,387] if kind=='math_shepherd' else self.prm.candidate_tokens)
                if self.head_mode=='native_boundary':
                    # Full native head only at reward boundaries keeps native
                    # GEMM output shape while avoiding B*T*V materialization.
                    logits=base.lm_head(selected)[:,tokens]
                else:
                    weights=base.lm_head.weight[tokens]
                    logits=torch.nn.functional.linear(selected,weights)
                values=logits.softmax(dim=-1)[:,1 if kind=='llama' else 0]
            # One transfer per batch instead of .item() at every step.
            raw=values.float().cpu().tolist()
        results=[];offset=0
        for row in positions:
            values=raw[offset:offset+len(row)]
            results.append(values if values else [0.0])
            offset+=len(row)
        return results

    def score(self,questions,texts,explicit_steps=None):
        torch=self.torch
        if self.inference_precision=='float16' and not self.precision_prepared:
            self.model.to(dtype=torch.float16)
            torch.cuda.empty_cache()
            self.precision_prepared=True
        if self.native_process and self.name.startswith('Qwen2.5-Math-') and self.native_process_max_batch>1:
            self.max_batch=self.native_process_max_batch
        if self.precast_autocast_linears and not self.autocast_linear_modules:
            if not self.name.startswith('Skywork-'):raise ValueError('Autocast linear precasting only validated forSkywork')
            # These linear operations are already cast toFP16 by the reference
            # autocast. Keep embeddings, RMSNorms andvalue head inoriginalFP32.
            # This removes repeated temporary copieswithout changing their
            # effective forward dtype; validate against the pre-cast baseline.
            for module in self.model.pretrained_model.model.modules():
                if isinstance(module,torch.nn.Linear):module.to(dtype=torch.float16);self.autocast_linear_modules+=1
            torch.cuda.empty_cache()
        if explicit_steps is None and self.name.startswith('Qwen2.5-Math-') and not self.native_process:
            # Keep the historical full-vocabulary BF16 projection for this
            # legacy adapter until selective projection satisfies its contract.
            # Native batched adapter reuses the model and preserves all scores.
            started=time.perf_counter()
            with contextlib.redirect_stdout(io.StringIO()):
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                nested=self.prm.score(questions,[[text] for text in texts],batched=True,batch_size=4)
                torch.cuda.synchronize()
            result=[row[0] for row in nested]
            elapsed=time.perf_counter()-started
            lengths=[len(self.encode(q,text)[0]) for q,text in zip(questions,texts)]
            self.last_profile={'encode_seconds':0.0,'forward_seconds':elapsed,'allocated_gpu_seconds':elapsed,
                'candidates':len(texts),'prm_input_tokens':sum(lengths),'max_input_tokens':max(lengths),
                'input_tokens_per_second':sum(lengths)/elapsed,
                'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
                'oom_batch_retries':0,'model_dtype':str(next(self.model.parameters()).dtype),
                'optimization':'reference Qwen legacy adapter, native BF16 full head, batch_size4; no unvalidated selective projection'}
            return result
        encode_started=time.perf_counter()
        encoded=[self.encode(q,text,None if explicit_steps is None else explicit_steps[i]) for i,(q,text) in enumerate(zip(questions,texts))]
        if len({row[2] for row in encoded})!=1:raise ValueError('Mixed scoring heads')
        order=sorted(range(len(encoded)),key=lambda i:len(encoded[i][0]))
        result=[None]*len(order)
        batches=[]
        current=[];maximum=0
        for i in order:
            length=len(encoded[i][0])
            if current and ((len(current)+1)*max(maximum,length)>self.token_budget or len(current)>=self.max_batch):
                batches.append(current);current=[];maximum=0
            current.append(i);maximum=max(maximum,length)
        if current:batches.append(current)
        encode_seconds=time.perf_counter()-encode_started
        torch.set_float32_matmul_precision(self.float32_matmul_precision)
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        started=time.perf_counter()
        retries=0
        prefix_context=contextlib.nullcontext({'prefix_tokens':0,'prefix_prefill_seconds':0.0})
        if self.shared_prefix_validation is not None and explicit_steps is None:
            from prefix_cached_forward import cached_prefix_forward,common_prefix
            prefix=common_prefix([row[0] for row in encoded])
            prefix_context=cached_prefix_forward(self.model.model,prefix)
        # A score call includes many padded forwards. Keeping the identical
        # autocast context across them caches FP16 copies of immutable FP32
        # weights once, avoiding repeated conversion in every minibatch.
        shared_context=torch.autocast('cuda',dtype=torch.float16) if self.cache_autocast_weights and encoded[0][2]=='skywork' else contextlib.nullcontext()
        with torch.inference_mode(),shared_context,prefix_context as prefix_profile:
            while batches:
                batch=batches.pop(0)
                try:
                    outputs=self.forward([encoded[i][0] for i in batch],[encoded[i][1] for i in batch],encoded[batch[0]][2])
                    for i,value in zip(batch,outputs):result[i]=value
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache();retries+=1
                    if len(batch)==1:raise
                    middle=len(batch)//2
                    batches=[batch[:middle],batch[middle:]]+batches
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-started
        self.last_profile={
            'encode_seconds':encode_seconds,'forward_seconds':elapsed,
            'allocated_gpu_seconds':elapsed,'candidates':len(encoded),
            'prm_input_tokens':sum(len(row[0]) for row in encoded),
            'max_input_tokens':max(len(row[0]) for row in encoded),
            'input_tokens_per_second':sum(len(row[0]) for row in encoded)/elapsed,
            'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
            'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'oom_batch_retries':retries,
            'model_dtype':str(next(self.model.parameters()).dtype),
            'inference_precision':self.inference_precision,
            'float32_matmul_precision':self.float32_matmul_precision,
            'attention_implementation':self.attention,
            'cache_autocast_weights':self.cache_autocast_weights,
            'precast_autocast_linear_modules':self.autocast_linear_modules,
            'head_mode':self.head_mode,'effective_max_batch':self.max_batch,
            'shared_prefix_tokens':prefix_profile['prefix_tokens'],
            'prefix_prefill_seconds':prefix_profile['prefix_prefill_seconds'],
            'optimization':'native input; length-sorted batches; '+('full native head' if self.head_mode=='native_full' or encoded[0][2] in ('pure','qwen_process') else 'reward boundary head')+'; packed CPU score transfers',
        }
        return result

    def reference(self,questions,texts):
        with contextlib.redirect_stdout(io.StringIO()):
            return self.prm.score(questions,[[text] for text in texts])

    def reference_explicit(self,question,steps):
        """Full native forward at the same declared human-step boundaries."""
        torch=self.torch
        ids,positions,kind=self.encode(question,'\n\n'.join(steps),steps)
        tensor=torch.tensor([ids],device=next(self.model.parameters()).device)
        context=torch.autocast('cuda',dtype=torch.float16) if kind=='skywork' else contextlib.nullcontext()
        with torch.inference_mode(),context:
            if kind=='skywork':
                _,_,values=self.model(input_ids=tensor,attention_mask=torch.ones_like(tensor),return_probs=True)
                scores=values[0,positions]
            else:
                output=self.model(input_ids=tensor,attention_mask=None if kind=='dialogue' else torch.ones_like(tensor),use_cache=False)
                logits=output.logits
                if kind=='qwen_process':scores=logits[0,positions].softmax(-1)[:,1]
                elif kind=='pure':
                    probabilities=logits[0,positions].softmax(-1)
                    scores=probabilities[:,1]-probabilities[:,0]
                elif kind=='llemma':scores=logits.mean(-1)[0,positions].sigmoid()
                else:
                    tokens=[12,10] if kind=='llama' else ([648,387] if kind=='math_shepherd' else self.prm.candidate_tokens)
                    scores=logits[0,positions][:,tokens].softmax(-1)[:,1 if kind=='llama' else 0]
        return scores.float().cpu().tolist()

    def validate(self,questions,texts,explicit_steps=None,tolerance=.005):
        """Compare short and long real examples before using a batched path."""
        import numpy as np
        self.torch.set_float32_matmul_precision('highest')
        if explicit_steps is None:
            if self.native_process and self.name.startswith('Qwen2.5-Math-'):
                references=[self.reference_explicit(q,text.split('\n\n')) for q,text in zip(questions,texts)]
            else:references=[row[0] for row in self.reference(questions,texts)]
        else:
            references=[self.reference_explicit(q,s) for q,s in zip(questions,explicit_steps)]
        optimized=self.score(questions,texts,explicit_steps)
        if any(len(a)!=len(b) for a,b in zip(references,optimized)):
            raise ValueError('Validation step count mismatch')
        differences=[abs(float(a)-float(b)) for x,y in zip(references,optimized) for a,b in zip(x,y)]
        maximum=max(differences,default=0.)
        choices={}
        for name,function in [('last',lambda x:x[-1]),('min',min),('max',max),('mean',np.mean)]:
            choices[name]=int(np.argmax([function(x) for x in references]))==int(np.argmax([function(x) for x in optimized]))
        result={'prm':self.name,'candidates':len(texts),'steps':len(differences),
            'max_absolute_error':maximum,'mean_absolute_error':float(np.mean(differences)) if differences else 0.,
            'absolute_tolerance':tolerance,'scores_within_tolerance':maximum<=tolerance,
            'aggregate_argmax_equal':choices,'protocol':'official process head' if self.native_process and self.name.startswith('Qwen2.5-Math-') else 'archive native head',
            'profile':dict(self.last_profile)}
        # BF16 near ties can change argmax. Keep that evidence visible and halt
        # rather than silently accepting a numerically different decision.
        if maximum>tolerance or not all(choices.values()):
            raise ValueError('Native scoring validation failed: '+str(result))
        return result

#!/usr/bin/env python3
"""Batched, resumable supplementary generation with a shared candidate archive.

Each question/candidate gets a seed derived from the independent run seed and
stable ID. This makes candidates independent of process sharding and batch order.
All scoring, aggregation, statistics and cost analyses reuse this one archive.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / 'search_local/src'))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def candidate_seed(master: int, question_id: str, index: int) -> int:
    raw = f'{master}\0{question_id}\0{index}'.encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:4], 'big') & 0x7FFFFFFF


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', default='Llama-3.2-3B-Instruct')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--n', type=int, default=256)
    parser.add_argument('--max-tokens', type=int, default=2048)
    parser.add_argument('--max-model-len', type=int, default=8192)
    parser.add_argument('--max-num-seqs', type=int, default=512)
    parser.add_argument('--max-num-batched-tokens', type=int, default=16384)
    parser.add_argument('--questions-per-batch', type=int, default=4)
    parser.add_argument('--memory-fraction', type=float, default=0.94)
    parser.add_argument('--dtype', default='bfloat16')
    parser.add_argument('--chat-template', choices=['archived', 'native'], default='archived')
    parser.add_argument('--enforce-eager', action='store_true')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    args.input = args.input.resolve()
    args.output = args.output.resolve()
    if args.output.is_relative_to(Path(os.environ.get('PRM_ORIGINAL_DATA','candidate_archives')).resolve()):
        raise ValueError('Cannot write supplementary outputs inside original project')
    rows = [json.loads(line) for line in args.input.read_text().splitlines() if line.strip()]
    if args.limit:
        rows = rows[:args.limit]
    ids = [row['question_id'] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Question IDs must be unique')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = args.output.with_suffix('.metadata.json')
    arguments = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    done = set()
    if metadata_path.exists():
        previous = json.loads(metadata_path.read_text())
        if previous['arguments'] != arguments or previous['input_sha256'] != sha256(args.input):
            raise ValueError('Resume requires exactly the same input and protocol')
    if args.output.exists():
        with args.output.open() as handle:
            for line in handle:
                row = json.loads(line)
                if len(row['completions']) != args.n:
                    raise ValueError('Incomplete output record; refusing ambiguous resume')
                if row['question_id'] in done:
                    raise ValueError('Duplicate output ID')
                done.add(row['question_id'])
        if not done.issubset(ids):
            raise ValueError('Output contains IDs outside input')
    pending = [row for row in rows if row['question_id'] not in done]
    if not pending:
        print('All selected questions already generated', flush=True)
        return
    metadata = {
        'status': 'running', 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'arguments': arguments, 'input_sha256': sha256(args.input),
        'code_sha256': sha256(Path(__file__)), 'host': platform.node(),
        'seed_policy': 'sha256(master_seed, stable_question_id, candidate_index), first 31-bit integer',
        'questions_expected': len(rows), 'questions_completed': len(done),
        'original_results': 'preserved', 'batches': [],
    }
    atomic_json(metadata_path, metadata)
    os.chdir(args.output.parent)
    from sal.config import Config
    import torch
    from vllm import LLM, SamplingParams

    model = Path(args.model)
    if not model.is_absolute():
        model = Path(os.environ.get('PRM_MODEL_ROOT','models')) / model
    config = Config()
    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats()
    load_started = time.perf_counter()
    llm = LLM(
        model=str(model), dtype=args.dtype, seed=args.seed,
        gpu_memory_utilization=args.memory_fraction,
        max_model_len=args.max_model_len, max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        enforce_eager=args.enforce_eager, enable_prefix_caching=True,
        enable_chunked_prefill=True, tensor_parallel_size=1,
        disable_log_stats=False,
    )
    tokenizer = llm.get_tokenizer()
    if args.chat_template == 'archived':
        tokenizer.chat_template = config.custom_chat_template
    metadata.update(
        model_path=str(model), model_config_sha256=sha256(model / 'config.json'),
        model_load_seconds=time.perf_counter()-load_started,
        system_prompt=config.system_prompt, chat_template=tokenizer.chat_template,
        prompt_date_string='03 Nov 2026', gpu_name=torch.cuda.get_device_name(),
        gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory,
        torch_version=torch.__version__, vllm_version=__import__('vllm').__version__,
        profiling='Per-batch synchronized end-to-end generation; model load separate; steady timing experiment separate.',
    )
    atomic_json(metadata_path, metadata)
    try:
        with args.output.open('a', encoding='utf-8') as handle:
            for offset in range(0, len(pending), args.questions_per_batch):
                batch = pending[offset:offset+args.questions_per_batch]
                prompts, parameters = [], []
                for row in batch:
                    messages = [{'role':'system','content':config.system_prompt}, {'role':'user','content':row['problem']}]
                    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, date_string='03 Nov 2026')
                    for index in range(args.n):
                        prompts.append(prompt)
                        parameters.append(SamplingParams(
                            n=1, temperature=0.8, top_p=1.0, max_tokens=args.max_tokens,
                            seed=candidate_seed(args.seed, row['question_id'], index),
                        ))
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                started = time.perf_counter()
                responses = llm.generate(prompts, parameters, use_tqdm=False)
                torch.cuda.synchronize()
                elapsed = time.perf_counter()-started
                output_tokens = sum(len(response.outputs[0].token_ids) for response in responses)
                batch_metadata = {
                    'question_ids':[row['question_id'] for row in batch],
                    'seconds':elapsed, 'allocated_gpu_seconds':elapsed,
                    'output_tokens':output_tokens,
                    'output_tokens_per_second':output_tokens/elapsed,
                    'logical_input_tokens':sum(len(response.prompt_token_ids) for response in responses),
                    'prefix_cache_enabled':True,
                    'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
                    'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
                }
                for index, row in enumerate(batch):
                    selected = responses[index*args.n:(index+1)*args.n]
                    if len(selected)!=args.n or any(len(response.outputs)!=1 for response in selected):
                        raise ValueError('Incorrect candidate count')
                    result = dict(row)
                    candidates = [response.outputs[0] for response in selected]
                    result.update(
                        generation_seed=args.seed,
                        candidate_seeds=[candidate_seed(args.seed,row['question_id'],j) for j in range(args.n)],
                        completions=[candidate.text for candidate in candidates],
                        completion_tokens=[len(candidate.token_ids) for candidate in candidates],
                        finish_reasons=[candidate.finish_reason for candidate in candidates],
                        prompt_tokens=len(selected[0].prompt_token_ids),
                        generation_batch_offset=offset,
                    )
                    handle.write(json.dumps(result,ensure_ascii=False,allow_nan=False)+'\n')
                    done.add(row['question_id'])
                handle.flush()
                metadata['batches'].append(batch_metadata)
                metadata['questions_completed']=len(done)
                atomic_json(metadata_path, metadata)
                print(f"generated {len(done)}/{len(rows)} questions; {output_tokens/elapsed:.1f} output tokens/s; batch {elapsed:.1f}s",flush=True)
        metadata.update(status='completed',output_sha256=sha256(args.output),completed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        atomic_json(metadata_path, metadata)
    except BaseException as exc:
        metadata.update(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error=repr(exc),questions_completed=len(done))
        atomic_json(metadata_path, metadata)
        raise


if __name__ == '__main__':
    main()

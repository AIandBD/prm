#!/usr/bin/env python3
"""Describe the exact retained model/tokenizer assets without loading weights.

Weight digests come from the completed source-to-local verification. Small
configuration and tokenizer files are hashed here. Download metadata identifies
the revision actually retained; a current Hub revision is never substituted.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import re
from pathlib import Path

from revision_run import atomic_json, sha256


ASSETS = [
    ('Llama-3.2-1B-Instruct', 'generator', 'Llama-3.2-1B-Instruct', 'meta-llama/Llama-3.2-1B-Instruct', None),
    ('Llama-3.2-3B-Instruct', 'generator', 'Llama-3.2-3B-Instruct', 'meta-llama/Llama-3.2-3B-Instruct', None),
    ('QwQ-32B-AWQ', 'generator', 'Qwen/QwQ-32B-AWQ', 'Qwen/QwQ-32B-AWQ', None),
    ('Llama_PRM800K', 'prm', 'UW-Madison-Lee-Lab/Llama-PRM800K', 'UW-Madison-Lee-Lab/Llama-PRM800K', None),
    ('Llama3.1-8B-PRM-Deepseek-Data', 'prm', 'RLHFlow/Llama3.1-8B-PRM-Deepseek-Data', 'RLHFlow/Llama3.1-8B-PRM-Deepseek-Data', None),
    ('Llama3.1-8B-PRM-Mistral-Data', 'prm', 'RLHFlow/Llama3.1-8B-PRM-Mistral-Data', 'RLHFlow/Llama3.1-8B-PRM-Mistral-Data', None),
    ('llemma_7b_oprm_prm800k', 'prm', 'ScalableMath/llemma_7b_oprm_prm800k-level-1to3-hf', 'ScalableMath/llemma_7b_oprm_prm800k-level-1to3-hf', 'EleutherAI/llemma_7b'),
    ('llemma_7b_prm_metamath', 'prm', 'ScalableMath/llemma_7b_prm_metamath-level-1to3-hf', 'ScalableMath/llemma_7b_prm_metamath-level-1to3-hf', 'EleutherAI/llemma_7b'),
    ('llemma_7b_prm_prm800k', 'prm', 'ScalableMath/llemma_7b_prm_prm800k-level-1to3-hf', 'ScalableMath/llemma_7b_prm_prm800k-level-1to3-hf', 'EleutherAI/llemma_7b'),
    ('math-psa', 'prm_adapter', 'checkpoint-2127', None, 'Qwen2.5-Math-7B-Instruct'),
    ('math-shepherd-mistral-7b-prm', 'prm', 'peiyi9979/math-shepherd-mistral-7b-prm', 'peiyi9979/math-shepherd-mistral-7b-prm', None),
    ('PURE_PRM_7B', 'prm', 'PURE-PRM-7B', 'jinachris/PURE-PRM-7B', None),
    ('Qwen2.5-Math-7B-PRM800K', 'prm', 'Qwen/Qwen2.5-Math-7B-PRM800K', 'Qwen/Qwen2.5-Math-7B-PRM800K', None),
    ('Qwen2.5-Math-PRM-7B', 'prm', 'Qwen/Qwen2.5-Math-PRM-7B', 'Qwen/Qwen2.5-Math-PRM-7B', None),
    ('Skywork-o1-Open-PRM-Qwen-2.5-7B', 'prm', 'Skywork/Skywork-o1-Open-PRM-Qwen-2.5-7B', 'Skywork/Skywork-o1-Open-PRM-Qwen-2.5-7B', None),
    ('Skywork-o1-Open-PRM-Qwen-2.5-1.5B', 'prm', 'Skywork/Skywork-o1-Open-PRM-Qwen-2.5-1.5B', 'Skywork/Skywork-o1-Open-PRM-Qwen-2.5-1.5B', None),
    ('Qwen2.5-Math-7B-Instruct', 'adapter_base', 'Qwen2.5-Math-7B-Instruct', 'Qwen/Qwen2.5-Math-7B-Instruct', None),
    ('llemma_7b_tokenizer', 'tokenizer', 'EleutherAI/llemma_7b', 'EleutherAI/llemma_7b', None),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--models', type=Path, default=Path('models'))
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    evidence_path = base/'migration/model_assets/all_model_sha256_verification.json'
    evidence = json.loads(evidence_path.read_text())
    if evidence['checked'] != evidence['verified'] or evidence['mismatches']:
        raise ValueError('The retained weight verification is incomplete')
    verified = {r['path']: r for r in evidence['results']}
    assets = []
    for name, role, relative, repository, tokenizer_relative in ASSETS:
        directory = args.models/relative
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        downloads = {}
        metadata_directory = directory/'.cache/huggingface/download'
        for path in sorted(metadata_directory.glob('**/*.metadata')):
            lines = path.read_text().splitlines()
            if len(lines) < 2 or not re.fullmatch(r'[0-9a-f]{40}', lines[0]):
                raise ValueError('Invalid retained download revision: '+str(path))
            filename = str(path.relative_to(metadata_directory))[:-len('.metadata')]
            downloads[filename] = {'revision': lines[0], 'etag': lines[1]}
        revisions = sorted({r['revision'] for r in downloads.values()})
        small = []
        for path in sorted(directory.iterdir()):
            if not path.is_file() or path.stat().st_size > 25*1024*1024:
                continue
            if path.suffix not in ('.json', '.model', '.txt', '.md', '.py'):
                continue
            small.append({'file': path.name, 'bytes': path.stat().st_size,
                          'sha256': sha256(path), 'download': downloads.get(path.name)})
        weights = [dict(file=r['path'][len(relative)+1:], bytes=(args.models/r['path']).stat().st_size,
                        sha256=r['actual_sha256'], verified=r['verified'], method=r['method'])
                   for r in verified.values() if r['path'].startswith(relative+'/')
                   and r['path'].endswith(('.safetensors', '.bin', '.pth'))]
        local_weights = {p.name for p in directory.iterdir()
                         if p.is_file() and p.suffix in ('.safetensors', '.bin', '.pth')
                         and 'training_args' not in p.name}
        documented_weights = {r['file'] for r in weights}
        if not local_weights.issubset(documented_weights):
            raise ValueError('Undocumented local weights: '+relative+' '+str(local_weights-documented_weights))
        configuration_path = directory/'config.json'
        configuration = json.loads(configuration_path.read_text()) if configuration_path.exists() else {}
        tokenizer_directory = args.models/(tokenizer_relative or relative)
        tokenizer_files = [{'file': path.name, 'sha256': sha256(path), 'bytes': path.stat().st_size}
                           for path in sorted(tokenizer_directory.iterdir()) if path.is_file()
                           and (path.name.startswith(('tokenizer', 'special_tokens')) or path.name in ('vocab.json', 'merges.txt'))]
        assets.append({'name': name, 'role': role, 'asset_directory': relative,
                       'repository_id': repository, 'retained_download_revisions': revisions,
                       'revision_policy': 'retained download metadata' if revisions else 'content-hash-pinned local checkpoint; no Hub revision inferred',
                       'weights': weights, 'small_files': small,
                       'tokenizer_asset_directory': tokenizer_relative or relative,
                       'tokenizer_files': tokenizer_files,
                       'architecture': configuration.get('architectures'),
                       'model_type': configuration.get('model_type'),
                       'declared_checkpoint_dtype': configuration.get('torch_dtype')})
    packages = {}
    for name in ('torch', 'transformers', 'vllm', 'peft', 'numpy', 'scipy', 'scikit-learn', 'flash-attn', 'datasets', 'safetensors'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    output = {'status': 'verified_retained_assets', 'model_root_policy': 'paths are relative to the supplied models directory',
              'assets': assets, 'packages': packages,
              'weight_verification_sha256': sha256(evidence_path), 'code_sha256': sha256(Path(__file__)),
              'local_adapter_policy': 'math-psa uses the retained checkpoint-2127 LoRA on the documented Qwen Instruct base; its content identity is pinned rather than a guessed public revision',
              'interface_policy': 'historical Qwen LM-head candidate adapters and official binary process heads are distinct; input/score definitions are supplied with evaluation code'}
    atomic_json(args.root/'model_asset_manifest.json', output)
    print(json.dumps({'assets': len(assets), 'prm_assets': sum(a['role'].startswith('prm') for a in assets),
                      'revision_identified_assets': sum(bool(a['retained_download_revisions']) for a in assets)}), flush=True)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Fetch explicitly selected released PRM supervision, verify LFS digests."""
from __future__ import annotations
import concurrent.futures
import hashlib
import json
import urllib.request
from pathlib import Path
from revision_run import atomic_json

ROOT=Path(__file__).resolve().parent/'runs/main'
SOURCES=[
    ('RLHFlow/Deepseek-PRM-Data','deepseek_instruct_data.jsonl','db60a29aadde1ab44ff0f42cf1af0909a620bf6b076ef55e3827637eb0ec14d3',366922384),
    ('RLHFlow/Mistral-PRM-Data','data/train-00000-of-00001.parquet','2ca144175a6f6d310dcae1fdd0d45fd057427dd7fb78073b7eca0ac249b3fedf',106069510),
    ('meta-math/MetaMathQA','MetaMathQA-395K.json','fb39a5d8c05c042ece92eae37dfd5ea414a5979df2bf3ad3b86411bef8205725',395626321),
    ('peiyi9979/Math-Shepherd','math-shepherd.jsonl','bbe67ca2e1d551734e100297349779b597ddfa9fd7655364ea1f99cc23beb4b6',793059998),
]


def fetch(spec):
    repository,file,digest,size=spec
    url=f'https://huggingface.co/datasets/{repository}/resolve/main/{file}'
    target=ROOT/(repository.replace('/','_')+'_'+Path(file).name)
    temporary=target.with_suffix(target.suffix+'.part')
    if not target.exists():
        with urllib.request.urlopen(url,timeout=60) as src,temporary.open('wb') as out:
            while True:
                chunk=src.read(8*1024*1024)
                if not chunk:break
                out.write(chunk)
        temporary.replace(target)
    h=hashlib.sha256()
    with target.open('rb') as source:
        for chunk in iter(lambda:source.read(8*1024*1024),b''):h.update(chunk)
    if target.stat().st_size!=size or h.hexdigest()!=digest:raise ValueError('Released dataset LFS checksum mismatch: '+repository)
    result={'repository':repository,'url':url,'file':target.name,'bytes':size,'sha256':digest,'verified':True}
    print(json.dumps(result),flush=True);return result


def main():
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(fetch,SOURCES))
    atomic_json(ROOT/'released_training_sources.json',{'status':'verified','sources':results})


if __name__=='__main__':main()

"""Rescore only audited archive-text mismatches without changing old files."""
from __future__ import annotations
import fcntl
import hashlib
import json
import time
import os
from pathlib import Path
from archive_io import iter_records
from revision_run import sha256


def save_candidate_overlay(engine,root):
    root=Path(root)
    manifest=root/'math500_candidate_mismatches.json'
    if not manifest.exists():return
    targets=[r for r in json.loads(manifest.read_text()) if r['prm']==engine.name]
    if not targets:return
    # Official process-head evaluation is a separate contract. An archive
    # correction must use the unchanged historical adapter instead.
    if engine.native_process and engine.name.startswith('Qwen2.5-Math-'):return
    output=root/'candidate_score_overlays.jsonl'
    with output.open('a+') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        handle.seek(0)
        existing={(r['prm'],r['question_index'],r['candidate_index']) for r in map(json.loads,handle)}
        pending=[r for r in targets if (r['prm'],r['question_index'],r['candidate_index']) not in existing]
        if not pending:return
        archive=Path(os.environ.get('PRM_ORIGINAL_DATA','candidate_archives'))/'Llama-3.2-3B-Instruct/math500/completions.jsonl'
        wanted={r['question_index'] for r in pending}
        questions={i:r for i,r in enumerate(iter_records(archive)) if i in wanted}
        for target in pending:
            row=questions[target['question_index']]
            text=row['completions'][target['candidate_index']]
            normalized='\n'.join(line.rstrip() for line in text.splitlines() if line.strip()).strip()
            if hashlib.sha256(normalized.encode()).hexdigest()!=target['root_hash']:
                raise ValueError('Audited root candidate hash differs')
            engine.torch.cuda.synchronize();start=time.perf_counter()
            scores=engine.reference([row['problem']],[text])[0][0]
            engine.torch.cuda.synchronize()
            result=dict(target,scores=[float(x) for x in scores],
                source='unchanged archive native scorer on root candidate',
                engine_sha256=sha256(Path(__file__).parent/'fast_prm.py'),
                forward_seconds=time.perf_counter()-start)
            handle.write(json.dumps(result,allow_nan=False)+'\n');handle.flush()
        fcntl.flock(handle,fcntl.LOCK_UN)

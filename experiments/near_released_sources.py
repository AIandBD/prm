#!/usr/bin/env python3
"""Bounded char-ngram screening for released sources, retaining math symbols."""
from __future__ import annotations
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from revision_overlap import normalize
from revision_run import atomic_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root
    manifest=json.loads((root/'released_training_sources.json').read_text());queries=[]
    for name in ['math500_questions','aime90_questions']:queries.extend(map(json.loads,(root/f'{name}.jsonl').open()))
    results=[]
    for spec in manifest['sources']:
        path=root/spec['file'];repo=spec['repository'];unique={}
        if path.suffix=='.json':records=json.loads(path.read_text())
        elif path.suffix=='.parquet':
            def records_iter():
                for b in pq.ParquetFile(path).iter_batches(batch_size=1024):yield from b.to_pylist()
            records=records_iter()
        else:records=map(json.loads,path.open())
        for row in records:
            if repo=='meta-math/MetaMathQA':texts=[row.get('original_question',''),row.get('query','')]
            elif repo=='peiyi9979/Math-Shepherd':texts=[row['input'].split('Step 1:',1)[0].strip()]
            else:
                text=row['conversations'][0]['content'];texts=[text.split('Step 1:',1)[0].strip() if 'Step 1:' in text else text]
            for text in texts:
                if len(text)>10:unique.setdefault(normalize(text),text)
        texts=list(unique.values())
        vectorizer=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,max_features=200000,dtype=np.float32)
        x=vectorizer.fit_transform(texts);z=vectorizer.transform([q['problem'] for q in queries])
        nn=NearestNeighbors(n_neighbors=3,metric='cosine',algorithm='brute',n_jobs=8).fit(x);dist,ids=nn.kneighbors(z)
        suspects=[]
        for q,ds,indices in zip(queries,dist,ids):
            for d,i in zip(ds,indices):
                if 1-float(d)<.90:continue
                suspects.append({'query':q['problem'],'question_id':q['question_id'],'benchmark':q['benchmark'],'source_text':texts[int(i)],
                    'cosine':1-float(d),'verification':'unreviewed_similarity_candidate'})
        results.append({'repository':repo,'unique_source_strings':len(texts),'source_extraction':'explicitoriginal question, Step1 delimiter wherepresent, otherwise full firstuserturn; no arbitrary heuristic sentence deletion',
            'verified_source_sha256':spec['sha256'],'suspects':suspects})
        print(json.dumps({'repository':repo,'unique_source_strings':len(texts),'suspect_pairs':len(suspects)}),flush=True)
    atomic_json(root/'released_source_near_duplicates.json',{'status':'screen_complete_text_review_pending','sources':results,
        'rule':'char3-5 TF-IDF min_df2 max200000 features, cosine>=.90 top3; preserve numerals and math symbols',
        'scope':'Similarity screen, not proof of mathematical identity; combined source/user-step text may reduce screen sensitivity.'})


if __name__=='__main__':main()

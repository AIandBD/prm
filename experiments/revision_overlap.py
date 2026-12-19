#!/usr/bin/env python3
"""Verify PRM800K labels and audit public train/test problem identities."""
from __future__ import annotations
import argparse
import hashlib
import json
import re
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from revision_run import atomic_json,sha256


def normalize(text):return re.sub(r'\s+','',text)


def build_chains(path):
    rows=[]
    for i,d in enumerate(map(json.loads,path.open())):
        if d['label']['finish_reason']=='give_up':continue
        steps=d['question']['pre_generated_steps'];labels=[];valid=True
        for k,s in enumerate(d['label']['steps']):
            if k>=len(steps):valid=False;break
            matches=[x for x in s['completions'] if x['text']==steps[k]]
            if not matches or any(x.get('flagged') for x in matches) or len({x.get('rating') for x in matches})!=1 or matches[0].get('rating') not in [-1,0,1]:
                valid=False;break
            labels.append(matches[0]['rating'])
            if labels[-1]==-1:break
        first=next((k for k,x in enumerate(labels) if x==-1),-1)
        if first<0 and len(labels)!=len(steps):valid=False
        if d['label']['finish_reason']=='found_error' and first<0:valid=False
        if d['label']['finish_reason']=='solution' and first>=0:valid=False
        if valid:rows.append({'id':f'prm800k_phase2_test_{i}','question':d['question']['problem'],'steps':steps,'step_labels':labels,'first_error':first,'reference':d['question']['ground_truth_answer'],'finish_reason':d['label']['finish_reason']})
    return rows


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();r=a.root
    reconstructed=build_chains(r/'phase2_test.jsonl')
    actual=list(map(json.loads,(r/'prm800k_test_chains.jsonl').open()))
    if reconstructed!=actual:raise ValueError('Human label reconstruction differs from scored input')
    training={};train_counts={};train_sources={}
    for name in ['phase1_train','phase2_train']:
        path=r/f'{name}.jsonl';unique={};count=0
        for row in map(json.loads,path.open()):
            count+=1;text=row['question']['problem'];key=normalize(text)
            unique.setdefault(key,text);training.setdefault(key,text);train_sources.setdefault(key,set()).add(name)
        train_counts[name]={'records':count,'unique_questions':len(unique),'sha256':sha256(path)}
    queries={}
    for row in actual:queries.setdefault(normalize(row['question']),{'question':row['question'],'sources':set()})['sources'].add('PRM800K_phase2_test')
    for name in ['math500_questions','aime90_questions']:
        for row in map(json.loads,(r/f'{name}.jsonl').open()):
            key=normalize(row['problem']);queries.setdefault(key,{'question':row['problem'],'sources':set()})['sources'].add(row['benchmark'])
    exact=[]
    for key,row in queries.items():
        if key in training:exact.append({'question':row['question'],'query_sources':sorted(row['sources']),'training_sources':sorted(train_sources[key]),'normalized_hash':hashlib.sha256(key.encode()).hexdigest()})
    # Fixed similarity screen retains exact math symbols and numerals. It finds
    # *suspects*, never calls cosine similarity proof of training contamination.
    train_keys=sorted(training);query_keys=sorted(queries)
    vectorizer=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,dtype=np.float32)
    x=vectorizer.fit_transform([training[k] for k in train_keys]);z=vectorizer.transform([queries[k]['question'] for k in query_keys])
    nn=NearestNeighbors(n_neighbors=3,metric='cosine',algorithm='brute',n_jobs=8).fit(x)
    distances,indices=nn.kneighbors(z)
    near=[]
    for key,ds,ids in zip(query_keys,distances,indices):
        if key in training:continue
        for distance,index in zip(ds,ids):
            similarity=1-float(distance)
            if similarity<.90:continue
            train_key=train_keys[int(index)]
            near.append({'query':queries[key]['question'],'query_sources':sorted(queries[key]['sources']),
                'training_question':training[train_key],'training_sources':sorted(train_sources[train_key]),
                'character_tfidf_cosine':similarity,'verification':'suspected_near_duplicate_pending_text_review'})
    by_source={}
    for source in sorted({x for row in queries.values() for x in row['sources']}):
        keys=[k for k,row in queries.items() if source in row['sources']]
        by_source[source]={'unique_questions':len(keys),'exact_overlap':sum(k in training for k in keys),'near_duplicate_suspects':sum(source in d['query_sources'] for d in near)}
    result={'status':'completed_public_PRM800K_audit','training':train_counts,'training_union_unique_questions':len(training),
        'human_chain_input_verified':True,'chains':len(actual),'labeled_steps':sum(len(x['step_labels']) for x in actual),
        'label_definition':'-1 invalid; 0 and +1 valid; post-first-error unlabelled steps excluded',
        'exact_rule':'remove whitespace only, preserve numerals and mathematical symbols',
        'near_rule':'char3-5 TF-IDF, top3, cosine >=0.90; candidates require text review',
        'by_query_source':by_source,'exact_matches':exact,'near_duplicate_suspects':near,
        'scope':'Public PRM800K phase1/phase2 training files only; checkpoint-private and generator pretraining are outside this audit.'}
    atomic_json(r/'prm800k_training_overlap.json',result)
    source=json.loads((r/'prm800k_source.json').read_text());source['train_overlap_audit']='completed_public_phase1_and_phase2_exact_and_near_screen';atomic_json(r/'prm800k_source.json',source)
    print(json.dumps({'status':result['status'],'by_query_source':by_source,'near_suspects':len(near)},indent=2),flush=True)


if __name__=='__main__':main()

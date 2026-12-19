"""Equal-size 2x2 training-source swaps. Separate diagnostic; never a monthly fit."""
from __future__ import annotations
import os
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[v]='1'
from pathlib import Path
import hashlib
import argparse
import json
import time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits
from metrics_defensive import sha,rank_metrics,write_json
from paired_audit import write_rows,capacity
from source_hold import preprocess
from train import HERE,get_protocol,train_model
from tabmini import Mini,Encoder

SEEDS=tuple(range(6081,6101))
ARMS=('AA','MA','AM','MM')  # training positives first, negatives second
MODELS=('logistic_regression','random_forest','mlp','ple32')
COLUMNS=[f'n{i}' for i in range(12)]+['req_missing','resp_missing','band','dest','code']


def sample_sources(day,y,seed):
    rng=np.random.default_rng(seed)
    pools={}
    for c in [1,0]:
        m=np.flatnonzero((day=='0508')&(y==c))
        a=np.flatnonzero((day<'05')&(y==c))
        pools['A',c]=rng.choice(a,len(m),replace=False)
        pools['M',c]=rng.permutation(m)
    order=rng.permutation(int(np.sum(day=='0508')))
    arms={k:np.concatenate([pools[k[0],1],pools[k[1],0]])[order] for k in ARMS}
    for k,s in arms.items():
        if (not np.array_equal(y[s],y[arms['AA']]) or len(np.unique(s))!=len(s)
            or np.any(day[s]=='0509')):raise ValueError('Invalid source selection')
    return arms


def target_masks(a,test):
    keep=np.ones(len(test),bool)
    available=a['day']<'0509'
    for k in ['fingerprint','session','body']:
        keep&=~np.isin(a[k][test],list(set(a[k][available])-{-1}))
    return {'full':np.ones(len(test),bool),'strict_unseen':keep}


def contributions(values):
    ap,mp,an,mn=[float(values[k]) for k in ARMS]
    pos=.5*((mp-ap)+(mn-an))
    neg=.5*((an-ap)+(mn-mp))
    if not np.isclose(pos+neg,mn-ap):raise ValueError('Bad decomposition')
    return dict(far=ap,near=mn,net_change=mn-ap,positive_change=pos,negative_change=neg,
                interaction=mn-mp-an+ap)


def fit_score(method,X,y,T,cols,seed):
    if method in ['random_forest','logistic_regression']:
        model=(LogisticRegression(C=1.,max_iter=2000,class_weight='balanced',random_state=seed)
               if method=='logistic_regression' else
               RandomForestClassifier(n_estimators=80,max_depth=None,min_samples_leaf=3,n_jobs=1,
                                      class_weight='balanced',random_state=seed))
        model.fit(X,y)
        return model.predict_proba(T)[:,1]
    if method=='mlp':
        # Logging on training data alone; number of steps fixed. No test or dev selection.
        net,_,_=train_model(X,y,X,y,seed,(32,16),epochs=30)
        return net.predict_proba(T)[:,1]
    if method=='ple32':
        enc=Encoder.fit(X,cols,16)
        fe=enc.transform(X)
        model=Mini(fe.shape[1],32,32,seed)
        _,hist=model.fit_train(fe,y,fe,y,seed,epochs=(25,))
        if hist['selected_epoch']!=25:raise RuntimeError('Epoch count changed')
        return model.member_scores(enc.transform(T)).mean(axis=1,dtype=np.float64)
    raise ValueError('Unknown method')


def one(a,seed,test,masks):
    sample=sample_sources(a['day'],a['y'],seed)
    outputs={}
    for name,ids in sample.items():
        if np.bincount(a['y'][ids]).tolist()!=[3492,11]:raise ValueError('Wrong matched size')
        data_hash=hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest()
        pp=preprocess()
        xt=pp.fit_transform(a['X'][ids]);tt=pp.transform(a['X'][test])
        columns=pp.get_feature_names_out(COLUMNS)
        for method in MODELS:
            start=time.perf_counter()
            score=fit_score(method,xt,a['y'][ids],tt,columns,seed)
            outputs[method,name]=dict(score=score,seconds=time.perf_counter()-start,n_feature=xt.shape[1],
                                       training_indices_sha256=data_hash)
    rows=[]
    for (method,name),out in outputs.items():
        score=out.pop('score')
        for cohort,mask in masks.items():
            y=a['y'][test][mask];s=score[mask]
            rows.append(dict(seed=seed,method=method,arm=name,cohort=cohort,
                      n_positive_train=11,n_negative_train=3492,
                      n_positive=int(y.sum()),n_negative=int((1-y).sum()),**out,
                      **rank_metrics(y,s),**capacity(y,s,int(len(s)//100))))
    return rows


def run(src=HERE.parent/'baseline'/'strict',root=HERE/'strict'):
    os.umask(0o077)
    protocol=src/'protocol';mf=get_protocol(protocol)
    path=protocol/'arrays.npz'
    if sha(path)!=mf['file_sha256']['arrays.npz']:raise ValueError('Wrong archive')
    with np.load(path,allow_pickle=False) as z:
        a={k:z[k] for k in ['X','day','y','fingerprint','body','session']}
    test=np.flatnonzero(a['day']=='0509')
    masks=target_masks(a,test)
    dest=root/'results';rows=[]
    stamp=dict(sha256={n:sha(HERE/'src'/n) for n in ['matched.py','tabmini.py','metrics_defensive.py',
                                           'train.py','paired_audit.py','source_hold.py']},
               archive_sha=sha(path),seeds=list(SEEDS),methods=list(MODELS),arms=list(ARMS))
    with threadpool_limits(limits=1):
        for seed in SEEDS:
            p=dest/'matched'/(str(seed)+'.json')
            if p.exists():
                r=json.loads(p.read_text())
                if stamp!=r['protocol']:raise RuntimeError('Changed matched experiment')
                values=r['values']
            else:
                values=one(a,seed,test,masks)
                write_json(p,dict(protocol=stamp,values=values))
                print('Source swap',seed, 'complete',len(values),'rows', flush=True)
            rows.extend(values)
    diffs=[]
    for seed in SEEDS:
        for method in MODELS:
            for cohort in masks:
                sub=[r for r in rows if r['seed']==seed and r['method']==method and r['cohort']==cohort]
                for metric in ['ap','roc_auc','expected_tp']:
                    diffs.append(dict(seed=seed,method=method,cohort=cohort,metric=metric,
                         **contributions({r['arm']:r[metric] for r in sub})))
    write_rows(dest/'matched.csv',rows);write_rows(dest/'matched_deltas.csv',diffs)
    write_json(dest/'matched_manifest.json',dict(protocol=stamp,results_sha=sha(dest/'matched.csv'),
              contrasts_sha=sha(dest/'matched_deltas.csv'),
              note='A: April random labels within class, M: all 5/8. First letter positives. Same May 9 target. Frozen scoring, not independent test repeats.'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'strict')
    p.add_argument('--src',type=Path,default=HERE.parent/'baseline'/'strict')
    run(**vars(p.parse_args()))

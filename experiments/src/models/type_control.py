"""Source-only type standardization for positive examples, not a deployment rule."""
from __future__ import annotations
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import argparse,hashlib,json,time
from pathlib import Path
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from matched import SEEDS,MODELS,COLUMNS,sample_sources,target_masks,fit_score
from train import HERE,get_protocol
from source_hold import preprocess
from paired_audit import capacity,write_rows
from metrics_defensive import write_json,sha,rank_metrics

def feasible(ids,labels,groups):
    """Accept source-only arrays. Return anonymous demand and supply counts."""
    a=Counter(groups[(ids<'05') & (labels==1)])
    m=Counter(groups[(ids=='0508') & (labels==1)])
    return sorted([int(n),int(a[k])] for k,n in m.items())

def by_type(day,y,types,seed):
    if any(np.asarray(day)>='0509'):
        raise ValueError('Source selection must not receive May 9 rows')
    orig=sample_sources(day,y,seed)
    rng=np.random.default_rng([seed,629])
    target=orig['MM']
    pos=y[target]==1
    matched=target.copy()
    for g in np.unique(types[target[pos]]):
        slot=pos & (types[target]==g)
        pool=np.flatnonzero((day<'05') & (y==1) & (types==g))
        if len(pool)<sum(slot):
            raise ValueError('Insufficient examples for source-only matching')
        matched[slot]=rng.choice(pool,int(sum(slot)),replace=False)
    if not np.array_equal(types[matched[pos]],types[target[pos]]):
        raise AssertionError('Mismatched event type')
    out={}
    for arm in ('CA','CM'):
        ids=orig['A'+arm[1]].copy()
        ids[pos]=matched[pos]
        if len(np.unique(ids))!=len(ids) or not np.array_equal(y[ids],y[target]):
            raise ValueError('Duplicate or mismatched source label')
        out[arm]=ids
    return out

def source_rows(a,seed):
    source=np.flatnonzero(a['day']<'0509')
    d,y,t=[a[k][source] for k in ('day','y','event_type')]
    return {k:source[idx] for k,idx in by_type(d,y,t,seed).items()}

def run(src=HERE.parent/'baseline'/'strict',root=HERE/'strict'):
    os.umask(0o077)
    protocol=src/'protocol';mf=get_protocol(protocol)
    path=protocol/'arrays.npz';dest=root/'results'
    if sha(path)!=mf['file_sha256']['arrays.npz']:raise ValueError('Inconsistent archive')
    original=json.loads((dest/'matched_manifest.json').read_text())
    if sha(dest/'matched.csv')!=original['results_sha']:raise ValueError('Inconsistent pair cache')
    with np.load(path,allow_pickle=False) as pack:
        a={k:pack[k] for k in ('X','day','y','session','fingerprint','body','event_type','event_name')}
    source=np.flatnonzero(a['day']<'0509')
    broad,narrow=[feasible(a['day'][source],a['y'][source],a[k][source]) for k in ('event_type','event_name')]
    if any(n>m for n,m in broad):raise ValueError('No common support')
    test=np.flatnonzero(a['day']=='0509')
    masks=target_masks(a,test)
    stamp=dict(fixed_code_sha=sha(Path(__file__)),original_protocol_sha=sha(dest/'matched_manifest.json'),
               broad_counts=broad,unmatched_fine_labels=sum(max(n-m,0) for n,m in narrow),
               note='C: April positives sample matched by 5/8 type. Type only used to select source rows. Fine names not matched.')
    all_rows=[]
    with threadpool_limits(limits=1):
        for seed in SEEDS:
            cache=dest/'type_control'/f'{seed}.json'
            if cache.exists():
                record=json.loads(cache.read_text())
                if record['protocol']!=stamp:raise ValueError('Changed type-control protocol')
                all_rows.extend(record['values']);continue
            arms=source_rows(a,seed)
            rows=[]
            for arm,ids in arms.items():
                assert np.bincount(a['y'][ids]).tolist()==[3492,11]
                data_hash=hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest()
                prep=preprocess()
                xt=prep.fit_transform(a['X'][ids]);tt=prep.transform(a['X'][test])
                names=prep.get_feature_names_out(COLUMNS)
                for method in MODELS:
                    start=time.perf_counter()
                    st=fit_score(method,xt,a['y'][ids],tt,names,seed)
                    elapsed=time.perf_counter()-start
                    for cohort,mask in masks.items():
                        s=st[mask];yt=a['y'][test][mask]
                        rows.append(dict(seed=seed,method=method,arm=arm,cohort=cohort,
                            n_positive_train=11,n_negative_train=3492,
                            n_positive=int(yt.sum()),n_negative=int((1-yt).sum()),
                            seconds=elapsed,n_feature=xt.shape[1],training_indices_sha256=data_hash,
                            **rank_metrics(yt,s),**capacity(yt,s,len(s)//100)))
            write_json(cache,dict(protocol=stamp,values=rows))
            all_rows.extend(rows)
            print('Type control',seed,'complete',flush=True)
    write_rows(dest/'type_control.csv',all_rows)
    write_json(dest/'type_control_manifest.json',dict(protocol=stamp,results_sha=sha(dest/'type_control.csv')))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'strict')
    p.add_argument('--src',type=Path,default=HERE.parent/'baseline'/'strict')
    run(**vars(p.parse_args()))

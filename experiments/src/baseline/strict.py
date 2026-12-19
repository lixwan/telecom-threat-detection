"""Recompute cross_batch splits only: join shared feature/body/session across the whole source month."""
import argparse,os,json,shutil
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from prepare import ROOT,sha,digest,dump,groups,holdout,preprocess,N,C
def build(old,target):
    os.umask(0o077)
    if target.exists():raise FileExistsError(target)
    m=json.loads((old/'manifest.json').read_text())
    for f,h in m['file_sha256'].items():assert sha((old/f).read_bytes())==h
    (target/'matrices').mkdir(parents=True)
    splits=json.loads((old/'splits.json').read_text())
    a=dict(np.load(old/'arrays.npz',allow_pickle=False));ix=np.flatnonzero(a['day']<'05');yy=a['y']
    ap={k:v[ix] for k,v in a.items()};ap['day']=np.full(len(ix),'04')
    monthly=groups(ap,['session','fingerprint','body'])
    a['group_full_april']=a['group'].copy();a['group_full_april'][ix]=ix[monthly]
    np.savez_compressed(target/'arrays.npz',**a)
    audit=json.loads((old/'audit.json').read_text());dump(target/'audit.json',audit)
    for e in splits:
        name=f"{e['scenario']}__{e['seed']}.npz"
        if e['scenario']!='cross_batch':
            shutil.copyfile(old/'matrices'/name,target/'matrices'/name)
            continue
        tr,va=holdout(ix,yy,a['group_full_april'],5,e['seed'])
        te=np.asarray(e['indices']['test'])
        assert set(te)==set(np.flatnonzero(a['day']>'05'))
        assert not set(a['group_full_april'][tr])&set(a['group_full_april'][va])
        for k in ['session','body','fingerprint']:
            assert not ((set(a[k][tr])&set(a[k][va]))-{-1})
            shared=np.isin(a[k][te],list(set(a[k][tr])-{-1}))
            e['training_test_overlap'][k]=dict(n=int(shared.sum()),positives=int(yy[te][shared].sum()))
        e['indices']={'train':tr.tolist(),'validation':va.tolist(),'test':te.tolist()};e['split_sha256']=digest(e['indices'])
        pp=preprocess();z={}
        for role,ids in e['indices'].items():
            e['counts'][role]={'non_attack':int((yy[ids]==0).sum()),'attack':int((yy[ids]==1).sum())}
            z['X_'+role]=pp.fit_transform(a['X'][ids]) if role=='train' else pp.transform(a['X'][ids])
            z['y_'+role]=yy[ids]
        z['split_sha256']=np.array(e['split_sha256']);z['feature_names']=np.array(pp.get_feature_names_out(N+C),dtype='U')
        np.savez_compressed(target/'matrices'/name,**z);print(name,e['counts'],flush=True)
    dump(target/'splits.json',splits)
    m['frozen_utc']=datetime.now(timezone.utc).isoformat();m['based_on_v1_manifest_sha256']=sha((old/'manifest.json').read_bytes())
    m['code_sha256']['strict.py']=sha(Path(__file__).read_bytes())
    m['partition']='v2: cross_batch only: pool 4/5 and 4/6 group closure before source 80/20. group_full_april key only for cross_batch source. All other scenarios same as v1. Target intact.'
    m['file_sha256']={str(p.relative_to(target)):sha(p.read_bytes()) for p in sorted(target.rglob('*')) if p.suffix in ('.npz','.json')}
    dump(target/'manifest.json',m)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--old',type=Path,default=ROOT/'protocol');p.add_argument('--target',type=Path,default=ROOT/'strict/protocol');z=p.parse_args();build(z.old,z.target)

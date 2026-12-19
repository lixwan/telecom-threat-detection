"""Offline evaluation. fit never requests labels from the evaluation window."""
import sys, json, time
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'ranking/src'))
import base as b
P=root/'private'
R=root/'results'

def sample(flag,i):
    rng=np.random.default_rng(i)
    normal,rare=np.flatnonzero(~flag),np.flatnonzero(flag)
    n=max(65-len(normal),min(len(rare),int(.9*65)))
    return np.r_[np.sort(rng.choice(normal,65-n,replace=False)),
                 np.sort(rng.choice(rare,n,replace=False))]

def training():
    prior,meta=b.unseal('holdout')
    scores={}; records=[]
    last=None
    for row in meta:
        if row['method']!='service': continue
        sc,f,i=row['scene'],row['fold'],row['init']
        if last!=(sc,f):
            w=b.Window(sc,f)
            last=(sc,f)
        with np.load(b.P/f'hist-{sc}-{f}-{i}.npz') as data:
            s,h=data['pool'],data['test']
        risk=b.rank(s,i)
        u=np.sort(b.service(w,risk)[:65])
        assert np.array_equal(u,prior[row['tag']+'q'])
        y=w.ask(u,65)
        use=0<y.sum()<65 and not np.isin(u[y==1],risk[:65]).any()
        assert int(use)==row['used']
        recent=prior[row['tag']] if use else h
        tag=str(len(records))
        scores[tag+'history']=h
        scores[tag+'serviceQ']=u
        scores[tag+'relax']=recent
        scores[tag+'old']=recent if y.sum()>=2 else h
        start=time.perf_counter()
        iso=IsolationForest(n_estimators=100,contamination=.1,random_state=i,n_jobs=1).fit(w.X)
        flag=iso.predict(w.pool)<0
        v=sample(flag,i)
        t=time.perf_counter()-start
        random=np.sort(np.random.default_rng(i).choice(len(w.p),65,replace=False))
        for key,q in [('outlier',v),('random',random),('service',u)]:
            z=w.ask(q,65)
            scores[tag+key+'Q']=q
            pred=h
            if 0<z.sum()<65:
                pp=b.prepare.preprocess()
                model=RandomForestClassifier(n_estimators=100,random_state=i,class_weight='balanced',n_jobs=1)
                model.fit(pp.fit_transform(w.raw[q]),z)
                pred=model.predict_proba(pp.transform(w.end))[:,1]
            scores[tag+key+'100']=pred
        z=w.ask(v,65)
        change=0<z.sum()<65 and not np.isin(v[z==1],risk[:65]).any()
        scores[tag+'transfer']=b.fit(w.raw[np.sort(v)],w.ask(np.sort(v),65),w.end,i,True)[0] if change else h
        if sc=='may':
            scores[tag+'all']=b.fit(w.raw,w.ask(np.arange(len(w.p)),len(w.p)),w.end,i,True)[0]
        records.append(dict(scene=sc,fold=f,init=i,tag=tag,used=int(use),
                            pool_outliers=int(flag.sum()),queried_outliers=int(flag[v].sum()),
                            selection_ms=1000*t))
    np.savez_compressed(P/'scores.npz',**scores)
    b.dump(P/'runs.json',records)
    b.dump(R/'lock.json',{str(p.relative_to(root)):b.sha(p) for p in
                         [P/'scores.npz',P/'runs.json',root/'course.py']})

def promote(order,codes):
    _,idx=np.unique(codes[order],return_index=True)
    first=np.zeros(len(order),bool)
    first[idx]=True
    return np.r_[order[first],order[~first]]

def choose(h,r,k,mode,encoded,service):
    if mode=='layers':
        h=promote(h[:k],service)
    if mode in ('uniqueH','uniqueBoth'):
        h=promote(h,encoded)
    head=h[:k//3]
    rest=r[~np.isin(r,head)]
    if mode in ('uniqueR','uniqueBoth'):
        # Prioritize distinct encodings among the recent slots.
        rest=promote(rest,encoded)
    return np.r_[head,rest[:k-len(head)]]

def evaluation():
    for file,digest in json.loads((R/'lock.json').read_text()).items():
        assert b.sha(root/file)==digest
    z=np.load(P/'scores.npz')
    names=np.load(b.A/'arrays.npz')['event_name']
    out=[];cases=[];queues={};last=None
    for row in json.loads((P/'runs.json').read_text()):
        sc,f,i,tag=[row[k] for k in ('scene','fold','init','tag')]
        if last!=(sc,f):
            last=sc,f
            w=b.Window(sc,f)
            y=b.label(w.t);a=b.label(w.p)
            pn,tn=names[w.p],names[w.t]
            major=Counter(pn[a==1]).most_common(1)[0][0]
            seen=np.isin(tn,np.unique(pn[a==1]))
            encoded=np.unique(w.test,axis=0,return_inverse=True)[1].ravel()
            service=np.unique(np.c_[w.end[:,15],w.end[:,16]//100,w.end[:,12:14]],axis=0,return_inverse=True)[1].ravel()
            cases.append(dict(scene=sc,fold=f,pool=len(a),pool_pos=a.sum(),pool_names=len(set(pn[a==1])),
                              pool_major=np.sum((pn==major)&(a==1)),test=len(y),test_pos=y.sum(),
                              test_names=len(set(tn[y==1])),test_major=np.sum((tn==major)&(y==1)),
                              unseen_positives=np.sum((y==1)&~seen),unseen_names=len(set(tn[y==1])-set(pn[a==1]))))
        for subset,mask,k in [('full',np.ones(len(y),bool),65),('cost',np.ones(len(y),bool),35),
                              ('clean',w.keep,round(65*w.keep.mean()))]:
            perm=np.random.default_rng([i,f,313]).permutation(np.flatnonzero(mask))
            def rank(key):
                return perm[np.argsort(-z[tag+key][perm],kind='stable')]
            h=rank('history');r=rank('relax')
            methods={'history':h[:k],'old':rank('old')[:k],'relax':r[:k],
                     'transfer':choose(h,rank('transfer'),k,'plain',encoded,service)}
            for mode in ('protect','uniqueH','uniqueR','uniqueBoth','layers'):
                methods[mode]=choose(h,r,k,mode if row['used'] else 'plain',encoded,service)
            for key in ('service100','random100','outlier100'):methods[key]=rank(key)[:k]
            if sc=='may' and subset!='cost':
                methods['all']=choose(h,rank('all'),k,'plain',encoded,service)
            for key,ids in methods.items():
                assert len(ids)==len(set(ids))==k
                queues[tag+subset+key]=ids
                qkey={'transfer':'outlier','outlier100':'outlier','random100':'random'}.get(key,'service')
                q=z[tag+qkey+'Q']
                if key=='history':q=np.array([],int)
                if key=='all':q=np.arange(len(a))
                hits=ids[y[ids]==1]
                main=int((tn[hits]==major).sum())
                out.append(dict(scene=sc,fold=f,init=i,method=key,subset=subset,k=k,
                         queries=len(q),direct=a[q].sum(),query_major=np.sum((a[q]==1)&(pn[q]==major)),
                         hits=len(hits),major=main,other=len(hits)-main,names=len(set(tn[hits])),
                         other_names=len(set(tn[hits])-{major}),unseen=(~seen[hits]).sum(),
                         no_refit=y[h[:k]].sum()+a[q].sum(),combined=len(hits)+a[q].sum(),
                         hold100=y[h[:100]].sum()))
    np.savez_compressed(P/'queues.npz',**queues)
    b.csvout(R/'windows.csv',cases)
    b.csvout(R/'runs.csv',out)
    agg=[]
    for sc,subset,key in dict.fromkeys((r['scene'],r['subset'],r['method']) for r in out):
        g=[r for r in out if (r['scene'],r['subset'],r['method'])==(sc,subset,key)]
        v=dict(scene=sc,subset=subset,method=key,n=len(g),median=np.median([r['hits'] for r in g]))
        v.update({c:np.mean([r[c] for r in g]) for c in list(g[0])[5:]})
        agg.append(v)
    b.csvout(R/'means.csv',agg)

if __name__=='__main__':
    {'fit':training,'score':evaluation}[sys.argv[1]]()

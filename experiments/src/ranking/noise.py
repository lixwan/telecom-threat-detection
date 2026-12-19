from base import *

def run():
    z,meta=unseal('holdout')
    pack={};records=[]
    for r in meta:
        if r['method']!='service':continue
        scene,f,i=r['scene'],r['fold'],r['init']
        w=Window(scene,f)
        u=z[r['tag']+'q']
        y=w.ask(u,65)
        s,h,_=history(w,i)
        top=rank(s,i)[:65]
        rng=np.random.default_rng([f,i,717])
        miss=y.copy()
        if y.sum():miss[rng.choice(np.flatnonzero(y))]=0
        false=rng.choice(np.flatnonzero(y==0))
        extra=y.copy();extra[false]=1
        wrong=np.zeros_like(y);wrong[false]=1
        for kind,v in [('original',y),('miss',miss),('extra',extra),('wrong_only',wrong)]:
            tag=str(len(records))
            flag=0<v.sum()<65 and not np.isin(u[v==1],top).any()
            pack[tag]=fit(w.raw[u],v,w.end,i,True)[0] if flag else h
            if kind=='original' and flag:assert np.array_equal(pack[tag],z[r['tag']])
            records.append(dict(scene=scene,fold=f,init=i,kind=kind,tag=tag,real=int(y.sum()),
                                observed=int(v.sum()),trigger=int(flag)))
    seal('noise',pack,records,['noise.py','../results/holdout-lock.json'])

def score():
    z,meta=unseal('noise')
    previous={}
    for r in rows(ROOT.parent/'feedback/results/runs.csv'):
        if r['subset']=='full' and r['method'] in ('protect','relax','history'):
            key=r['scene'],int(r['fold']),int(r['init'])
            previous.setdefault(key,{})[{'protect':'protected'}.get(r['method'],r['method'])]=int(r['hits'])
    out=[]
    for r in meta:
        a,f,i=r['scene'],r['fold'],r['init']
        y=label(indices(a,f)[2])
        h=np.load(P/f'hist-{a}-{f}-{i}.npz')['test']
        perm=np.random.default_rng([i,f,313]).permutation(len(y))
        def order(scores):return sorted(perm,key=lambda j:-scores[j])
        first=order(h);second=order(z[r['tag']])
        queue=list(dict.fromkeys(first[:21]+second))[:65]
        vals=dict(history=int(y[first[:65]].sum()),relax=int(y[second[:65]].sum()),protected=int(y[queue].sum()))
        if r['kind']=='original':
            assert all(v==int(previous[a,f,i][k]) for k,v in vals.items())
        vals['old']=vals['relax'] if r['observed']>=2 else vals['history']
        out.append(dict(**r,**vals))
    csvout(R/'noise.csv',out)
    for a,k in dict.fromkeys((r['scene'],r['kind']) for r in out):
        g=[r for r in out if r['scene']==a and r['kind']==k]
        print(a,k,*[round(float(np.mean([r[j] for r in g])),3) for j in ['trigger','history','old','relax','protected']])
if __name__=='__main__':
    if sys.argv[1]=='fit':run()
    else:score()

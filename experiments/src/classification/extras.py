from classic import *
from sklearn.ensemble import ExtraTreesClassifier
def selection(s,y,X):
    # Fixed LR across selectors. One full run is shared by both curves.
    seed=s['seed'];a=y[0];x=X[0];rows=[]
    for method in ['all','ANOVA','ExtraTrees']:
        t=clock()
        if method=='ANOVA':
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                scores=np.nan_to_num(f_classif(x,a)[0])
        if method=='ExtraTrees':
            scores=ExtraTreesClassifier(n_estimators=40,class_weight='balanced',random_state=seed,n_jobs=1).fit(x,a).feature_importances_
        rank=np.arange(x.shape[1]) if method=='all' else np.argsort(-scores,kind='stable')
        sel=clock()-t
        for pct in ([100] if method=='all' else [25,50,75]):
            cols=np.sort(rank[:round(len(rank)*pct/100)])
            sub=[v[:,cols] for v in X] if pct<100 else X
            us=bench(lambda z:z[:,cols],X[1]) if pct<100 else 0
            _,r=fit([grid('LR',seed)[1]],sub,y)
            rows.append(dict(r,level='F2',model='LR',selector=method,pct=pct,kept=len(cols),selection_s=sel,slice_us=us))
    return rows
def calibration(s,y,X):
    seed=s['seed'];x,v,e=X;a=y[0];ratio=(a==0).sum()/a.sum()
    groups=A['group'][s['indices']['train']]
    rows=[]
    for label,w in [('unit',1.),('sqrt',math.sqrt(ratio)),('balanced',ratio)]:
        model,r=fit([grid('GBDT',seed,{0:1.,1:w})[1]],X,y)
        r.update(level='F2',model='GBDT',weight=label,scale=w,cal='raw',cal_s=0.)
        rows.append(r)
        t=clock();oof=np.full(len(a),np.nan)
        for tr,va in StratifiedGroupKFold(3,shuffle=True,random_state=seed).split(x,a,groups):
            assert not set(groups[tr])&set(groups[va])
            oof[va]=clone(model).fit(x[tr],a[tr]).decision_function(x[va])
        assert np.isfinite(oof).all()
        sigmoid=LR(C=1,max_iter=1000).fit(oof[:,None],a)
        def transform(q):return sigmoid.predict_proba(logit(np.clip(q,1e-15,1-1e-15))[:,None])[:,1]
        rows.append(dict(r,cal='Platt',cal_s=clock()-t,slope=sigmoid.coef_[0,0],bytes=r['bytes']+len(pickle.dumps(sigmoid)),us=r['us']+bench(transform,r['sv']),sv=transform(r['sv']),se=transform(r['se'])))
    return rows
def collision(x,y):
    # exact row bytes, canonicalize signed zeros
    counts={}
    if isinstance(x,np.ndarray):
        keys=(np.where(row==0,0.,row).tobytes() for row in x)
    else:
        x.sort_indices();x.eliminate_zeros()
        keys=((x.indices[i:j].tobytes(),x.data[i:j].tobytes()) for i,j in zip(x.indptr,x.indptr[1:]))
    for k,l in zip(keys,y):counts.setdefault(k,[0,0])[l]+=1
    pairs=[v for v in counts.values() if min(v)]
    return dict(vectors=len(pairs),affected=sum(map(sum,pairs)),positive=sum(b for a,b in pairs),min_errors=sum(map(min,pairs)))
def extra(s):
    path=D/(key(s)+'.extra')
    if path.exists():return
    y,names,info,X=load(D/(key(s)+'.pkl'))
    collisions=[]
    for level,block in X.items():
        for part,z,a in zip(['train','validation','test'],block,y):
            collisions.append(dict(level=level,part=part,**collision(z,a)))
        if s['scenario'].startswith('same'):
            z=np.vstack(block) if level!='sparse' else __import__('scipy').sparse.vstack(block)
            collisions.append(dict(level=level,part='whole_day',**collision(z,np.concatenate(y))))
    sel=selection(s,y,X['sparse']) if s['scenario']!='cross_batch' else []
    cal=calibration(s,y,X['F2']) if s['scenario'].count('_')==2 else []
    save(path,(info,collisions,sel,cal));print(path,flush=True)
def importance(s):
    path=D/(key(s)+'.imp')
    if path.exists():return
    y,names,info,X=load(D/(key(s)+'.pkl'))
    m=load(D/(key(s)+'_F2_RF.rf'))
    x=X['F2'][1];a=y[1];rng=np.random.default_rng(s['seed'])
    def family(n):
        if n.startswith('text__'):return 'text_svd'
        if n.startswith('cat__') or n.endswith(('web_port','status_family')):return 'port_status'
        if n.endswith(('occurrences','duration_min','per_event')):return 'activity'
        return 'http_structure'
    scores=m.feature_importances_;base=ap(a,run.score(m,x));rows=[]
    for k in np.argsort(-scores)[:12]:
        rows.append(dict(feature=names[k],family=family(names[k]),mdi=scores[k]))
    for name in sorted(set(map(family,names))):
        cols=[i for i,n in enumerate(names) if family(n)==name]
        drops=[]
        for _ in range(5):
            z=x.copy();z[:,cols]=x[rng.permutation(len(a))][:,cols]
            drops.append(base-ap(a,run.score(m,z)))
        rows.append(dict(feature='ALL',family=name,mdi=scores[cols].sum(),ap_drop=np.mean(drops),sd=np.std(drops)))
    save(path,rows)
if __name__=='__main__':
    for s in sorted(splits,key=lambda s:len(s['indices']['train'])):
        if sys.argv[1]=='extra':extra(s)
        elif s['scenario']!='cross_batch':importance(s)

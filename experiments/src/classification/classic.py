from neural import bench
from features import *
import run,sys
from sklearn.ensemble import HistGradientBoostingClassifier as GB,RandomForestClassifier as RF
from sklearn.linear_model import LogisticRegression as LR
from sklearn.tree import DecisionTreeClassifier as DT
from sklearn.svm import SVC
from sklearn.metrics import average_precision_score as ap
from sklearn.feature_selection import f_classif
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.base import clone
from scipy.special import logit
import warnings
def grid(mode,seed,w='balanced'):
    shared=dict(class_weight=w,random_state=seed)
    if mode=='LR':return [(c,LR(C=c,max_iter=3000,**shared)) for c in (.01,.1,1,10)]
    if mode=='RF':return [(str((depth,leaf)),RF(n_estimators=80,max_depth=depth,min_samples_leaf=leaf,n_jobs=1,**shared)) for depth,leaf in [(8,3),(16,1),(None,3),(None,1)]]
    if mode=='DT':return [(str((d,n)),DT(max_depth=d,min_samples_leaf=n,**shared)) for d,n in [(4,10),(8,10),(12,3),(None,2)]]
    if mode=='GBDT':return [(str((l,n)),GB(learning_rate=.08,max_iter=85,max_leaf_nodes=l,min_samples_leaf=n,l2_regularization=1,early_stopping=False,**shared)) for l,n in [(7,10),(15,10),(15,30),(31,15)]]
    if mode=='SVM':return [(c,SVC(C=c,cache_size=160,**shared)) for c in (.1,1,5)]
def fit(models,X,y):
    x,v,e=X;a,b,_=y
    trials=[];best=-1;total=0
    for params,m in models:
        t=clock();m.fit(x,a);dt=clock()-t;total+=dt
        sv=run.score(m,v);z=ap(b,sv);trials.append((params,z))
        if z>best:
            best=z;model=m;out=dict(params=params,sv=sv,fit_s=dt)
    out.update(trials=trials,grid_s=total,us=bench(lambda q:run.score(model,q),v),bytes=len(pickle.dumps(model,5)),se=run.score(model,e))
    return model,out
def work(s,mode):
    y,names,info,sets=load(D/(key(s)+'.pkl'))
    seed=s['seed']
    for level in (['F0'] if mode=='original' else ['F1','F2']):
        path=D/(key(s)+'_'+level+'_'+mode+'.out')
        if path.exists():continue
        x=sets['sparse' if mode=='LR' and level=='F2' else level]
        if mode=='original':
            chosen=next(r['selected'] for r in csv.DictReader(open(P.parent/'results/validation_choices.csv')) if r['scenario']==s['scenario'] and int(r['seed'])==seed)
            (z,m,sv,dt),trials=run.fit(chosen,seed,x[0],y[0],x[1],y[1])
            r=dict(params=chosen,fit_s=dt,grid_s=sum(q['fit_seconds'] for q in trials),us=bench(lambda q:run.score(m,q),x[1]),bytes=len(pickle.dumps(m,5)),sv=sv,se=run.score(m,x[2]),trials=[(str(i),q['validation_ap']) for i,q in enumerate(trials) if q['converged']])
        else:
            m,r=fit(grid(mode,seed),x,y)
        r.update(level=level,model=mode)
        if mode=='RF' and level=='F2':save(path.with_suffix('.rf'),m)
        save(path,r);print(path,r['grid_s'],flush=True)
if __name__=='__main__':
    for s in sorted(splits,key=lambda s:len(s['indices']['train'])):
        for mode in sys.argv[1:]:work(s,mode)

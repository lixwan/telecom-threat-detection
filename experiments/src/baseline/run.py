"""Reproduce teacher-data classical baselines; all selection uses source validation only."""
import argparse,hashlib,json,csv,os,sys,time,pickle,resource,warnings,platform
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import SelectPercentile,f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score,roc_curve,precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from evaluation import threshold_on_validation
from prepare import ROOT,dump,sha
CORE=['logistic_regression','decision_tree','random_forest','svm_rbf']
EXTRA=['majority_baseline','random_forest_select75']
def ts():return datetime.now(timezone.utc).isoformat()
def candidates(name,seed):
    opts=dict(class_weight='balanced',random_state=seed)
    if name==CORE[0]:return [LogisticRegression(C=c,max_iter=2000,**opts) for c in (.1,1.)]
    if name==CORE[1]:return [DecisionTreeClassifier(max_depth=d,min_samples_leaf=10,**opts) for d in (4,8)]
    if name in [CORE[2],EXTRA[1]]:return [RandomForestClassifier(n_estimators=80,max_depth=d,min_samples_leaf=3,n_jobs=1,**opts) for d in (8,None)]
    if name==CORE[3]:return [SVC(C=c,kernel='rbf',gamma='scale',probability=False,cache_size=128,max_iter=20000,**opts) for c in (.1,1.)]
    if name==EXTRA[0]:return [DummyClassifier(strategy='prior')]
    raise ValueError(name)
def score(m,x):
    assert m.classes_.tolist()==[0,1]
    s=m.predict_proba(x)[:,1] if hasattr(m,'predict_proba') else m.decision_function(x)
    assert s.ndim==1 and np.all(np.isfinite(s))
    return s
def div(a,b):return float(a/b) if b else 0.
def measured(y,s,threshold):
    alert=s>=threshold;p=y==1;n=~p
    tn,fp,fn,tp=map(int,((~alert & n).sum(),(alert & n).sum(),(~alert & p).sum(),(alert & p).sum()))
    rec=div(tp,tp+fn);fpr=div(fp,tn+fp);f1=div(2*tp,2*tp+fp+fn);bf=div(2*tn,2*tn+fn+fp)
    return dict(threshold=float(threshold),tn=tn,fp=fp,fn=fn,tp=tp,accuracy=div(tn+tp,len(y)),precision=div(tp,tp+fp),recall=rec,
                f1=f1,roc_auc=float(roc_auc_score(y,s)),average_precision=float(average_precision_score(y,s)),fpr=fpr,fnr=1-rec,
                benign_precision=div(tn,tn+fn),benign_recall=1-fpr,benign_f1=bf,macro_f1=(bf+f1)/2,balanced_accuracy=(rec+1-fpr)/2)
def fit(method,seed,xt,yt,xv,yv):
    trials=[];best=None
    for est in candidates(method,seed):
        steps=([('select',SelectPercentile(f_classif,percentile=75))] if method==EXTRA[1] else [])+[('model',clone(est))]
        m=Pipeline(steps)
        for attempt in [0,1]:
            t=time.perf_counter()
            with warnings.catch_warnings(record=True) as notices:
                warnings.simplefilter('always');m.fit(xt,yt)
            fit_time=time.perf_counter()-t
            converged=not any(issubclass(w.category,ConvergenceWarning) for w in notices) and not getattr(m.named_steps['model'],'fit_status_',0)
            trial=dict(parameters=m.named_steps['model'].get_params(),converged=converged,fit_seconds=fit_time,notices=dict(__import__('collections').Counter(w.category.__name__ for w in notices)))
            trials.append(trial)
            if converged:break
            if attempt or method not in ['svm_rbf','logistic_regression']:raise RuntimeError(f'{method} nonconvergence')
            m.set_params(model__max_iter=(-1 if method=='svm_rbf' else 20000))
        sv=score(m,xv);ap=float(average_precision_score(yv,sv));trial['validation_ap']=ap
        if best is None or ap>best[0]:best=(ap,m,sv,fit_time)
    return best,trials
def one(split,method,mat,path):
    key=f"{split['scenario']}__{split['seed']}__{method}"
    xt,yt,xv,yv,xe,ye=[mat[j] for j in ('X_train','y_train','X_validation','y_validation','X_test','y_test')]
    (ap,m,sv,fit_time),trials=fit(method,split['seed'],xt,yt,xv,yv)
    cut,_=threshold_on_validation(yv,sv)
    default=0. if method=='svm_rbf' else .5
    val=measured(yv,sv,cut)
    st=score(m,xe)
    scorepath=path/'private/scores'/f'{key}.npz'
    with scorepath.with_suffix('.part').open('xb') as f:
        np.savez_compressed(f,y_validation=yv,s_validation=sv,y_test=ye,s_test=st,split_sha256=mat['split_sha256'],threshold=cut,default=default)
    scorepath.with_suffix('.part').rename(scorepath)
    t=[]
    for _ in range(3):
        start=time.perf_counter();score(m,xe);t.append(time.perf_counter()-start)
    fpr,tpr,_=roc_curve(ye,st);prec,rec,_=precision_recall_curve(ye,st)
    np.savez_compressed(path/'private/curves'/f'{key}.npz',fpr=fpr,tpr=tpr,precision=prec,recall=rec)
    retained=int(m.named_steps['select'].get_support().sum()) if 'select' in m.named_steps else xt.shape[1]
    e={k:split[k] for k in ('scenario','seed','split_sha256')}
    e.update(method=method,validation=val,default=measured(ye,st,default),validation_tuned=measured(ye,st,cut),
             encoded_features=xt.shape[1],retained_features=retained,fit_seconds_best=fit_time,fit_seconds_all_candidates=sum(t['fit_seconds'] for t in trials),
             inference_us_per_row_median=float(np.median(t))*1e6/len(ye),pickle_bytes_in_memory=len(pickle.dumps(m,protocol=5)),
             tuning_trials=trials,selected_parameters=m.named_steps['model'].get_params(),scores_sha256=sha(scorepath.read_bytes()))
    dump(path/'results/runs'/f'{key}.json',e)
    a=e['validation_tuned']
    print(ts(),key,f"AP={a['average_precision']:.4f} F1={a['f1']:.4f} TP={a['tp']}/{a['tp']+a['fn']} FP={a['fp']}/{a['tn']+a['fp']}",flush=True)
    return e
def table(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def select(runs):
    return max((e for e in runs if e['method'] in CORE),key=lambda e:(e['validation']['average_precision'],e['validation']['recall'],-e['validation']['fpr'],-CORE.index(e['method'])))['method']
def main():
    os.umask(0o077)
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT);p.add_argument('--protocol',type=Path,default=ROOT/'protocol');args=p.parse_args()
    path=args.out;protocol=args.protocol
    manifest=json.loads((protocol/'manifest.json').read_text())
    for f,sha256 in manifest['file_sha256'].items():assert sha((protocol/f).read_bytes())==sha256
    for f,sha256 in manifest['code_sha256'].items():assert sha((ROOT/'src'/f).read_bytes())==sha256
    for d in ['private/scores','private/curves','results/runs']:(path/d).mkdir(exist_ok=False,parents=True)
    registry=dict(start_utc=ts(),version=manifest['versions'],platform=platform.platform(),protocol_sha256=sha((protocol/'manifest.json').read_bytes()),
                  code_sha256=sha(Path(__file__).read_bytes()),grid={m:[c.get_params() for c in candidates(m,5071)] for m in CORE+EXTRA},
                  fallback='Keep and flag nonconverged trials; repeat SVC unlimited or LR 20000 iterations. No report if second fit fails.',
                  selection=manifest['model_selection'],methods_order=CORE,overhead='CPU single thread. Median of three warm batches excludes CSV and matrix preprocessing. Model bytes excludes preprocessing.')
    dump(path/'results/frozen.json',registry)
    splits=json.loads((protocol/'splits.json').read_text())
    flat=[];choices=[];grouped={};history=[]
    with threadpool_limits(limits=1):
        for phase in [0,1,2]:
            for split in splits:
                cross=split['scenario']=='cross_batch'
                if (phase==2)==cross:continue
                k=f"{split['scenario']}__{split['seed']}"
                with np.load(protocol/'matrices'/f'{k}.npz',allow_pickle=False) as f:mat=dict(f)
                assert mat['split_sha256'].item()==split['split_sha256']
                for method in ((CORE[:3]+EXTRA) if phase==0 else ([CORE[3]] if phase==1 else CORE+EXTRA)):
                    item=one(split,method,mat,path)
                    grouped.setdefault(k,[]).append(item);history.append(item)
                    for mode in ['default','validation_tuned']:
                        r={j:item[j] for j in ['scenario','seed','method','split_sha256','fit_seconds_best','fit_seconds_all_candidates','inference_us_per_row_median','pickle_bytes_in_memory','encoded_features','retained_features']}
                        r.update(mode=mode,val_ap=item['validation']['average_precision'],val_recall=item['validation']['recall'],val_fpr=item['validation']['fpr'],**item[mode])
                        flat.append(r)
                if len(grouped[k])==6:
                    choices.append(dict(seed=split['seed'],scenario=split['scenario'],selected=select(grouped[k])))
    assert len(flat)==252 and len(choices)==21
    table(path/'results/metrics.csv',flat);table(path/'results/validation_choices.csv',choices)
    dump(path/'results/completed.json',dict(finished_utc=ts(),n_models=len(history),n_metrics=len(flat),n_validation_choices=len(choices),
                 method_failures=sum(not t['converged'] for r in history for t in r['tuning_trials']),
                 process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024)))
if __name__=='__main__':main()

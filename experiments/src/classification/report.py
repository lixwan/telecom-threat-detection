from audit import *
import pandas as pd
from sklearn.metrics import precision_recall_curve,average_precision_score
from collections import defaultdict
R=Path('results')
models=['LR','DT','RF','SVM','GBDT','MLP','PLE32']
order=['same_0405','same_0406','same_0508','same_0509','cross_0405_0406','cross_0508_0509','cross_batch']
def group(sc):return '同日' if sc.startswith('same') else ('跨月' if sc=='cross_batch' else '相邻日')
def rules(y,v):
    cuts={k:run.threshold_on_validation(y,v,z)[0] for k,z in [('1%',.01),('0.5%',.005),('2%',.02)]}
    pr,re,th=precision_recall_curve(y,v)
    cuts['bestF1']=th[np.argmax((2*pr*re/np.maximum(1e-30,pr+re))[:-1][::-1])*(-1)-1]
    return cuts
def evaluate(meta,info,yv,ye,r,full=False):
    v,t=r['sv'],r['se']
    assert len(v)==len(yv) and len(t)==len(ye) and np.isfinite(v).all() and np.isfinite(t).all()
    cuts=rules(yv,v)
    level=r['level'];rep='sparse' if level=='F2' and r['model']=='LR' else level
    for rule,cut in cuts.items():
        if not full and rule!='1%':continue
        val=run.measured(yv,v,cut)
        test=run.measured(ye,t,cut)
        row=dict(meta,**{k:z for k,z in r.items() if k not in ('sv','se','trials')},representation=rep,feature_us=info[rep],rule=rule,val_ap=val['average_precision'],val_fpr=val['fpr'],val_recall=val['recall'],val_f1=val['f1'],**test)
        row['ap']=row.pop('average_precision')
        if rule!='bestF1':assert row['val_fpr']<=float(rule[:-1])/100
        if 'cal' in r:row.update(brier=np.mean((ye-t)**2),val_brier=np.mean((yv-v)**2))
        assert row['tp']+row['fn']==ye.sum() and row['tn']+row['fp']==len(ye)-ye.sum()
        yield row
def choose(rows):
    return max(rows,key=lambda r:(r['val_ap'],r['val_recall'],-r['val_fpr']))
def collect():
    out=defaultdict(list)
    for s in splits:
        meta={k:s[k] for k in ('scenario','seed','split_sha256')};meta['period']=group(s['scenario'])
        yv,ye=[A['y'][s['indices'][k]] for k in ('validation','test')]
        prefix=str(D/key(s))
        info,coll,selection,cal=load(Path(prefix+'.extra'))
        out['features'].append(dict(meta,**info))
        for r in coll:out['conflicts'].append(dict(meta,**r))
        if s['scenario']!='cross_batch':
            for r in load(Path(prefix+'.imp')):out['importance'].append(dict(meta,**r))
        for r in selection:out['selection'].extend(evaluate(meta,info,yv,ye,r))
        for r in cal:out['calibration'].extend(evaluate(meta,info,yv,ye,r,True))
        rows=[]
        for level in ('F0','F1','F2'):
            for model in (['original'] if level=='F0' else models):
                r=load(Path(prefix+'_'+level+'_'+model+'.out'))
                assert r['level']==level and r['model']==model
                if level=='F0':
                    out['local_refit'].extend(evaluate(meta,info,yv,ye,r))
                    name=key(s)+'__'+r['params']
                    old=json.loads((P.parent/'results/runs'/(name+'.json')).read_text())
                    with np.load(P.parent/'private/scores'/(name+'.npz')) as a:
                        r.update(sv=a['s_validation'],se=a['s_test'],trials=[(str(i),q['validation_ap']) for i,q in enumerate(old['tuning_trials']) if q['converged']])
                metrics=list(evaluate(meta,info,yv,ye,r,True))
                assert abs(metrics[0]['val_ap']-max(z for _,z in r['trials']))<1e-12
                for param,z in r['trials']:out['trials'].append(dict(meta,level=level,model=model,params=param,val_ap=z))
                out['thresholds'].extend(metrics);rows.append(metrics[0])
        out['metrics'].extend(rows)
        for policy,pool in [('F0',rows[:1]),('F1',rows[1:8]),('F2',rows[8:]),('upgrade',rows[1:])]:
            out['chosen'].append(dict(choose(pool),policy=policy))
    return {name:pd.DataFrame(rows) for name,rows in out.items()}
def publish():
    audit=verify()
    data=collect()
    for k,n in dict(metrics=315,thresholds=1260,chosen=84,calibration=144,selection=126,importance=288,features=21).items():assert len(data[k])==n
    deltas=data['local_refit'][['f1','recall','ap','roc_auc','fpr']].to_numpy()-data['metrics'].query("level=='F0'")[['f1','recall','ap','roc_auc','fpr']].to_numpy()
    audit.update(status='PASS frozen replay' if audit['replay_max_error']<1e-12 else 'FAIL',refit_exact=bool(abs(deltas).max()<1e-12),refit_metric_max_abs=dict(zip(['f1','recall','ap','roc_auc','fpr'],abs(deltas).max(axis=0))),refit_differing_folds=int((abs(deltas).max(axis=1)>1e-12).sum()))
    for k,df in data.items():df.to_csv(R/(k+'.csv'),index=False)
    main=data['chosen']
    cols=['accuracy','precision','recall','f1','fpr','roc_auc','ap','tp','fp','fn','fit_s','grid_s','us','feature_us','bytes']
    for k in ['period','scenario']:
        main.groupby([k,'policy'])[cols].mean().to_csv(R/(k+'.csv'))
    audit.update(rows={k:len(df) for k,df in data.items()},fit_scope='Code review + index, manifest, matrix and validation replay checks. Train only for transformations and learners. Calibration uses training group OOF scores on frozen outer-train representation. Validation selects AP and thresholds. No test-based selection.',natural_content_overlap_present=True,validation_caps_checked=True,selection_ap_checked=True,source_sha256={f.name:p.sha(f.read_bytes()) for f in Path('.').glob('*.py')},csv_sha256={f.name:p.sha(f.read_bytes()) for f in R.glob('*.csv')})
    p.dump(R/'verification.json',audit)
if __name__=='__main__':publish()

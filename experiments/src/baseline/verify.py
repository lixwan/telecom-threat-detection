"""Independent checks using scikit metrics, brute-force score ties, manifests and confusion counts."""
import argparse,csv,json,os
from pathlib import Path
import numpy as np
from sklearn.metrics import confusion_matrix,average_precision_score,roc_auc_score,f1_score
from evaluation import threshold_on_validation
from prepare import ROOT,sha,digest,dump,SEEDS,SCENARIOS
from run import CORE,EXTRA
def brute(y,s):
    opts=[]
    for t in np.r_[np.unique(s),np.nextafter(max(s),np.inf)]:
        pred=s>=t;tp=(pred & (y==1)).sum();fp=(pred & (y==0)).sum();fpr=fp/(y==0).sum()
        if fpr<=.01:opts.append((tp/(y==1).sum(),tp/max(tp+fp,1),-fpr,float(t)))
    a=max(opts);return a[-1],-a[-2]
def check(y,s,cut,z):
    pred=s>=cut
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    assert [z[k] for k in ('tn','fp','fn','tp')]==[tn,fp,fn,tp]
    np.testing.assert_allclose([z[k] for k in ['accuracy','precision','recall','f1','fpr','average_precision','roc_auc','macro_f1']],
        [(tn+tp)/len(y),tp/max(1,tp+fp),tp/(tp+fn),f1_score(y,pred),fp/(tn+fp),average_precision_score(y,s),roc_auc_score(y,s),f1_score(y,pred,average='macro')],atol=1e-12,rtol=0)
def verify(out,pr):
    os.umask(0o077);ma=json.loads((pr/'manifest.json').read_text());reg=json.loads((out/'results/frozen.json').read_text())
    assert reg['protocol_sha256']==sha((pr/'manifest.json').read_bytes()) and reg['code_sha256']==sha((ROOT/'src/run.py').read_bytes())
    for f,h in ma['file_sha256'].items():assert sha((pr/f).read_bytes())==h
    for f,h in ma['code_sha256'].items():assert sha((ROOT/'src'/f).read_bytes())==h
    for i in range(60):
        rng=np.random.RandomState(i);y=np.r_[np.ones(5+i),np.zeros(100+10*i)];s=rng.randint(-i,i+1,len(y)).astype(float)
        assert threshold_on_validation(y,s)==brute(y,s)
    m=list(csv.DictReader((out/'results/metrics.csv').open()))
    csvmap={(r['scenario'],int(r['seed']),r['method'],r['mode']):r for r in m}
    choices={(r['scenario'],int(r['seed'])):r['selected'] for r in csv.DictReader((out/'results/validation_choices.csv').open())}
    a=dict(np.load(pr/'arrays.npz',allow_pickle=False))
    assert len(a['y'])==57932 and a['y'].sum()==990
    plans=json.loads((pr/'splits.json').read_text());assert len(plans)==len(choices)==len(SCENARIOS)*len(SEEDS)
    assert len(csvmap)==len(m)==len(plans)*12
    for e in plans:
        name=e['scenario'];sd=e['seed'];key=f'{name}__{sd}'
        assert e['split_sha256']==digest(e['indices'])
        tr,va,te=(e['indices'][p] for p in ('train','validation','test'))
        src,tgt=SCENARIOS[name]
        assert set(a['day'][tr])==set(a['day'][va])==set(src)
        assert set(a['day'][te])==set(tgt or src)
        if tgt:assert np.array_equal(te,np.flatnonzero(np.isin(a['day'],tgt)))
        for u,v in [(tr,va),(tr,te),(va,te)]:
            assert not set(a['group'][u]) & set(a['group'][v])
            if not tgt or v is va:
                for fld in ['session','fingerprint','body']:
                    assert not ((set(a[fld][u]) & set(a[fld][v]))-{-1})
        mat=dict(np.load(pr/'matrices'/f'{key}.npz',allow_pickle=False))
        for k,ix in e['indices'].items():
            assert np.array_equal(mat['y_'+k],a['y'][ix]) and np.isfinite(mat['X_'+k]).all()
            assert len(ix)==len(mat['X_'+k])
        assert mat['split_sha256'].item()==e['split_sha256']
        qualifying=[]
        for method in CORE+EXTRA:
            k=f'{key}__{method}';rec=json.loads((out/'results/runs'/f'{k}.json').read_text());fn=out/'private/scores'/f'{k}.npz'
            assert sha(fn.read_bytes())==rec['scores_sha256']
            s=dict(np.load(fn,allow_pickle=False))
            assert s['split_sha256'].item()==rec['split_sha256']==e['split_sha256']
            for part in ('validation','test'):assert np.array_equal(s['y_'+part],mat['y_'+part])
            sv=s['s_validation'];yv=s['y_validation'];yt=s['y_test'];st=s['s_test'];cut=s['threshold'].item()
            assert float(s['default'])==(0 if method=='svm_rbf' else .5)
            eligible=[t for t in rec['tuning_trials'] if t['converged']]
            assert len(eligible)==(1 if method=='majority_baseline' else 2)
            assert max(eligible,key=lambda t:t['validation_ap'])['parameters']==rec['selected_parameters']
            assert cut==threshold_on_validation(yv,sv)[0] and rec['validation']['fpr']<=.01
            check(yv,sv,cut,rec['validation']);check(yt,st,cut,rec['validation_tuned']);check(yt,st,float(s['default']),rec['default'])
            for mode in ('default','validation_tuned'):
                assert all(float(csvmap[(name,sd,method,mode)][f])==v for f,v in rec[mode].items())
            if method in CORE:
                v=rec['validation'];qualifying.append((v['average_precision'],v['recall'],-v['fpr'],-CORE.index(method),method))
        assert max(qualifying)[-1]==choices[(name,sd)]
    ok=dict(status='PASS',data_splits=len(plans),scores_checked=len(m)//2,test_metric_rows=len(m),validation_choices=len(choices),brute_force_threshold_checks=60,aggregate_metrics_sha256=sha((out/'results/metrics.csv').read_bytes()))
    dump(out/'results/verification.json',ok);print(ok)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default=ROOT,type=Path);p.add_argument('--protocol',default=ROOT/'protocol',type=Path);z=p.parse_args();verify(z.out,z.protocol)

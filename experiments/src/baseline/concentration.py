"""What part of the error burden comes from the most frequent previously unseen name?
Choose by unlabelled counts alone; no filtering of official metrics and no name-based classifier.
"""
import argparse,os,json
from pathlib import Path
from collections import Counter
import numpy as np
from run import CORE,EXTRA,table
from prepare import ROOT
def main(path,protocol):
    os.umask(0o077)
    a=dict(np.load(protocol/'arrays.npz',allow_pickle=False));rows=[]
    for e in json.loads((protocol/'splits.json').read_text()):
        if e['scenario']!='cross_batch':continue
        tr,va,te=[np.asarray(e['indices'][role]) for role in ['train','validation','test']]
        event=a['event_name']
        old=set(event[np.r_[tr,va]].tolist())
        counts=Counter(v for v in event[te].tolist() if v not in old)
        biggest=max(counts,key=lambda v:(counts[v],-v))
        ix=event[te]==biggest
        # y revealed only after the diagnostic cohorts have been computed
        y=a['y'][te]
        for method in CORE+EXTRA:
            f=path/'private/scores'/f"cross_batch__{e['seed']}__{method}.npz"
            with np.load(f,allow_pickle=False) as v:
                assert np.array_equal(v['y_test'],y) and v['split_sha256']==e['split_sha256']
                flags=v['s_test']>=v['threshold']
            fp=int((flags&(y==0)).sum())
            scopes=[('all',np.ones(len(te),bool)),('largest_new_name',ix),('all_others',~ix)]
            for day in sorted(set(a['day'][te])):
                on_day=a['day'][te]==day
                scopes.extend([(day+'_all',on_day),(day+'_largest_new_name',on_day&ix)])
            for scope,select in scopes:
                pos=select&(y==1);neg=select&(y==0);p=int(pos.sum());n=int(neg.sum())
                tp=int((pos&flags).sum());fn=int((pos&~flags).sum());local_fp=int((neg&flags).sum())
                rows.append(dict(seed=e['seed'],method=method,cohort=scope,attack=p,nonattack=n,tp=tp,fn=fn,fp=local_fp,
                            fp_share=local_fp/fp if fp else None,fpr=local_fp/n if n else None,
                            nonattack_groups=len(set(a['group'][te][neg].tolist())),distinct_dates=len(set(a['day'][te][select].tolist()))))
    table(path/'results/error_concentration.csv',rows);print('Cohort analysis only:',len(rows))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default=ROOT/'strict',type=Path);p.add_argument('--protocol',default=ROOT/'strict/protocol',type=Path);z=p.parse_args()
    main(z.out,z.protocol)

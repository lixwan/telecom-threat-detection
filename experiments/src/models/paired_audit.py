import csv
import numpy as np

def write_rows(path,rows):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)


def capacity(y,s,k):
    """Report expected and sharp possible TP for a tied cut; labels never break ties."""
    y=np.asarray(y);s=np.asarray(s)
    if not 0<k<=len(y) or y.shape!=s.shape or not np.isfinite(s).all(): raise ValueError('Invalid quota')
    cut=np.partition(s,len(s)-k)[len(s)-k]
    a=s>cut; b=s==cut
    sure=int(y[a].sum()); left=k-int(a.sum())
    pos=int(y[b].sum()); total=int(b.sum()); neg=total-pos
    return dict(budget=k,expected_tp=sure+left*pos/total,low_tp=sure+max(0,left-neg),
            high_tp=sure+min(left,pos),all_ties_tp=sure+pos,all_ties_n=int(a.sum()+b.sum()))

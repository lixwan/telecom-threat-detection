"""Vectorized equivalent of the old validation rule, including all ties and no alerts."""
import numpy as np

def threshold_on_validation(y,score,target_fpr=.01):
    y=np.asarray(y); score=np.asarray(score,dtype=float)
    if y.ndim!=1 or y.shape!=score.shape or set(np.unique(y))!={0,1} or not np.isfinite(score).all() or not 0<=target_fpr<=1:
        raise ValueError('Expect both classes and finite numeric scores')
    ix=np.argsort(-score,kind='stable')
    ys=y[ix].astype(np.int64)
    sc=score[ix]
    end=np.r_[np.flatnonzero(sc[:-1]!=sc[1:]),len(ys)-1]
    tp=np.r_[0,np.cumsum(ys)[end]]
    fp=np.r_[0,end+1]-tp
    fpr=fp/(len(y)-ys.sum())
    th=np.r_[np.nextafter(sc[0],np.inf),sc[end]]
    # Descending thresholds: first eligible maximum TP also minimizes FP,
    # maximizes precision and breaks any remaining tie with the higher threshold.
    i=int(np.argmax(np.where(fpr<=target_fpr,tp,-1)))
    return float(th[i]),float(fpr[i])

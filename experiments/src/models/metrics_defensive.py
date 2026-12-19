"""Offline, deterministic evaluation. Labels never set thresholds on test data."""
from __future__ import annotations

from pathlib import Path
from hashlib import sha256
import json
import os
import tempfile

import numpy as np
from sklearn.metrics import (
    auc, average_precision_score, precision_recall_curve, roc_auc_score, roc_curve,
)

PRIMARY = .01
BUDGETS = (.001, .005, PRIMARY)
METHODS = ("logistic_regression", "decision_tree", "random_forest", "svm_rbf")
PARTS = ("train", "validation", "test")


def sha(p: Path):
    with p.open('rb') as f:
        return sha256(f.read()).hexdigest()


def write_json(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=p.parent, delete=False, encoding='utf-8') as fd:
        json.dump(obj, fd, ensure_ascii=False, allow_nan=False, indent=2)
        fd.write("\n")
    os.replace(fd.name, p)


def write_npz(p, **arr):
    p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('wb', dir=p.parent, delete=False) as fd:
        np.savez_compressed(fd, **arr)
    os.replace(fd.name, p)


def manifest_keys(protocol):
    manifest = json.loads((protocol / "splits.json").read_text())
    keys = set()
    for m in manifest:
        key = f"{m['scenario']}__{m['seed']}"
        if key in keys or not all(c.isalnum() or c in '_-' for c in key):
            raise ValueError('Duplicate or malformed scenario')
        keys.add(key)
        idx = [m["indices"][k] for k in PARTS]
        if not all(len(r)>0 for r in idx):
            raise ValueError('Empty partition')
        if len(set().union(*idx)) != sum(map(len,idx)):
            raise ValueError('Duplicate row within or across splits')
        yield key, m


def checked_vectors(y, scores):
    y, scores = np.asarray(y), np.asarray(scores, dtype=float)
    if y.ndim != 1 or scores.shape != y.shape or not np.isfinite(scores).all():
        raise ValueError('Need two aligned finite vectors')
    if set(np.unique(y).tolist()) != {0,1}:
        raise ValueError('Need two classes coded 0 and 1')
    return y.astype(np.int8, copy=False), scores


def threshold(y, scores, budget=PRIMARY):
    """Exact event-level threshold; never split a tie to meet a quota."""
    y, s = checked_vectors(y, scores)
    if not 0 <= budget <= 1:
        raise ValueError("FPR budget outside [0,1]")
    order = np.argsort(-s, kind='stable')
    s, y = s[order], y[order]
    ends = np.r_[np.flatnonzero(np.diff(s) != 0), len(s)-1]
    tp = np.r_[0, np.cumsum(y, dtype=np.int64)[ends]]
    fp = np.r_[0, ends+1] - tp
    fpr = fp / int(np.sum(y==0))
    admissible = np.flatnonzero(fpr <= budget)
    # As threshold falls, TP and FP are nondecreasing. First maximum TP has
    # greatest precision, lowest FPR and highest threshold for that recall.
    winner = admissible[np.argmax(tp[admissible])]
    thresholds = np.r_[np.nextafter(s[0], np.inf), s[ends]]
    if not np.isfinite(thresholds[winner]):
        raise ValueError("Comparator cannot form finite above-maximum threshold")
    return float(thresholds[winner])


def wilson(k, total, z=1.959963984540054):
    if not total:
        return None
    p = k / total
    factor = 1 + z*z / total
    center = (p + z*z/(2*total)) / factor
    radius = z * np.sqrt((p*(1-p) + z*z/(4*total))/total) / factor
    return [max(0., float(center-radius)), min(1., float(center+radius))]


def binary_metrics(y, pred):
    y, p = np.asarray(y), np.asarray(pred)
    if y.ndim != 1 or p.shape != y.shape or set(np.unique(y).tolist()) != {0,1}:
        raise ValueError('Labels should be a two-class, aligned vector')
    if not set(np.unique(p).tolist()) <= {0,1}: raise ValueError('Predictions must be binary')
    p, y = p.astype(bool), y.astype(bool)
    tn, fp = int(np.sum(~y & ~p)), int(np.sum(~y & p))
    fn, tp = int(np.sum(y & ~p)), int(np.sum(y & p))
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,
        alerts=tp+fp, n=tp+fp+fn+tn,
        recall=tp/(tp+fn), fpr=fp/(fp+tn), fnr=fn/(tp+fn),
        precision=(tp/(tp+fp) if tp+fp else 0.), precision_defined=bool(tp+fp),
        accuracy=(tp+tn)/(tp+tn+fp+fn), f1=2*tp/(2*tp+fp+fn),
        recall_wilson95=wilson(tp,tp+fn), fpr_wilson95=wilson(fp,fp+tn))


def rank_metrics(y, scores):
    y,s = checked_vectors(y,scores)
    precision, recall, _ = precision_recall_curve(y,s)
    return dict(ap=float(average_precision_score(y,s)), pr_auc_trapz=float(auc(recall,precision)),
                roc_auc=float(roc_auc_score(y,s)), prevalence=float(np.mean(y)))


def curves(y, scores):
    y,s = checked_vectors(y,scores)
    fpr, tpr, _ = roc_curve(y,s)
    precision, recall, _ = precision_recall_curve(y, s, drop_intermediate=True)
    return dict(fpr=fpr.tolist(),tpr=tpr.tolist(),precision=precision.tolist(),recall=recall.tolist())


def evaluate(yv, sv, yt, st):
    yv,sv = checked_vectors(yv,sv)
    thresholds = [threshold(yv,sv,b) for b in BUDGETS]
    yt,st = checked_vectors(yt,st)
    rows = []
    for b,t in zip(BUDGETS,thresholds):
        dev, test = binary_metrics(yv,sv>=t),binary_metrics(yt,st>=t)
        assert dev["fpr"] <= b
        rows.append(dict(budget=b, threshold=t, dev=dev, test=test))
    return dict(dev_rank=rank_metrics(yv,sv),test_rank=rank_metrics(yt,st),operating_points=rows)


def point(result, budget=PRIMARY):
    return next(r for r in result["operating_points"] if r["budget"] == budget)


def pick_classical(yv, val_scores):
    """Compare only development scores; test labels absent by construction."""
    def key(name):
        s = np.asarray(val_scores[name])
        m = binary_metrics(yv, s>=threshold(yv,s))
        return average_precision_score(yv,s), m['recall'], -m['fpr'], -METHODS.index(name)
    return max(METHODS,key=key)


def tail_strength(dev_negative_scores, scores):
    """Ties count as at least as extreme; finite even above the dev maximum."""
    neg=np.sort(np.asarray(dev_negative_scores,dtype=float))
    scores=np.asarray(scores,dtype=float)
    if neg.ndim != 1 or not len(neg) or not np.isfinite(neg).all() or not np.isfinite(scores).all():
        raise ValueError('Invalid negative reference or scores')
    ge = len(neg) - np.searchsorted(neg,scores,side='left')
    return -np.log10((ge+1)/(len(neg)+1))


def paired_counts(y, classical, neural):
    y, c, n = np.asarray(y), np.asarray(classical, dtype=bool), np.asarray(neural, dtype=bool)
    if c.shape != y.shape or n.shape != y.shape or y.ndim != 1:
        raise ValueError('Paired predictions must be aligned')
    return {name: dict(both=int(np.sum((y==label)&c&n)),
            classical_only=int(np.sum((y==label)&c&~n)),
            neural_only=int(np.sum((y==label)&~c&n)),
            neither=int(np.sum((y==label)&~c&~n))) for label,name in [(0,'nonattack'),(1,'attack')]}

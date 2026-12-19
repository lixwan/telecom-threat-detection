"""Local CPU training only. No raw payloads, network, upload or external APIs."""
from __future__ import annotations
import os
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[v]='1'

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import sklearn
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits
from metrics_defensive import (binary_metrics, rank_metrics, point, evaluate, curves, manifest_keys,
                               PARTS, sha, write_json, write_npz)

HERE=Path(__file__).resolve().parents[1]
PROTOCOL=HERE.parent/'baseline'/'protocol'
ARCHIVE='e1ee68e2de96dbd559d518a74f10263dfc703a5021345d64640843d4b663ffab'
CANDIDATES=((32,), (32,16))
EPOCHS=30
HYPER=dict(solver='adam',activation='relu',learning_rate_init=0.003,alpha=0.01,
           batch_size=512,shuffle=True,early_stopping=False,n_iter_no_change=EPOCHS+1)
DEFAULT_EXPERIMENT='v1'


def get_protocol(path):
    mf=json.loads((path/'manifest.json').read_text())
    digest=mf['file_sha256']
    if mf['archive_sha256']!=ARCHIVE or sha(path/'splits.json') != digest['splits.json']:
        raise ValueError('Need exact teacher-data protocol')
    return mf


def checked_matrix(path,mf,key,m):
    file=path/'matrices'/(key+'.npz')
    digest=sha(file)
    if digest != mf['file_sha256'][str(file.relative_to(path))]:
        raise ValueError('Matrix digest differs from baseline')
    codes=hashlib.sha256(json.dumps(m['indices'],sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if codes != m['split_sha256']:
        raise ValueError('Index digest mismatch')
    a=np.load(file,allow_pickle=False)
    if str(a['split_sha256'])!=codes:
        raise ValueError('Matrix attached to wrong split')
    return a,digest


def get_part(a,m,part):
    x,y=a['X_'+part],a['y_'+part]
    if x.shape != (len(m['indices'][part]),len(a['feature_names'])) or y.shape != (len(x),):
        raise ValueError('Mismatched matrix sizes')
    if not np.isfinite(x).all() or set(np.unique(y))!={0,1}:
        raise ValueError('Need finite numeric inputs and both classes')
    counts=m['counts'][part]
    if [counts['non_attack'],counts['attack']] != list(np.bincount(y)):
        raise ValueError('Label counts differ')
    return x,y


def train_model(xt,yt,xv,yv,seed,layers,epochs=EPOCHS):
    net=MLPClassifier(hidden_layer_sizes=layers,random_state=np.random.RandomState(seed),**HYPER)
    weights=compute_sample_weight('balanced',yt)
    if not np.allclose(np.bincount(yt,weights),len(yt)/2):
        raise ValueError('Unexpected class weights')
    start=time.perf_counter()
    for _ in range(epochs):
        net.partial_fit(xt,yt,classes=[0,1],sample_weight=weights)
    duration=time.perf_counter()-start
    if list(net.classes_)!=[0,1] or net.t_!=len(yt)*epochs or not np.isfinite(net.loss_curve_).all():
        raise RuntimeError('Training integrity check failed')
    sv=net.predict_proba(xv)[:,1]
    details=dict(layers=list(layers),epochs=epochs,train_weighted_loss=net.loss_curve_,
        fit_seconds=duration,dev_rank=rank_metrics(yv,sv),
        n_parameters=int(sum(a.size for a in net.coefs_+net.intercepts_)),
        weight_bytes=int(sum(a.nbytes for a in net.coefs_+net.intercepts_)))
    return net,sv,details

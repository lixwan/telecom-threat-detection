"""Small NumPy implementation of the shared-batch TabM-mini architecture.

The MiniEnsemble input adapter and separate heads follow Gorishniy et al.,
ICLR 2025 §§3.3–3.4. Optional numeric encoding follows Gorishniy et al.,
NeurIPS 2022 Eq. 1. This is a local task adaptation, not an upstream package.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.special import expit
from sklearn.metrics import average_precision_score


@dataclass(frozen=True)
class Encoder:
    edges: tuple

    @classmethod
    def fit(cls,x,names,bins=16):
        boundaries=[]
        for j,name in enumerate(names):
            if bins and name.startswith('num__') and not name.endswith('_missing'):
                values=np.unique(np.quantile(x[:,j],np.linspace(0.,1.,bins+1)))
                boundaries.append(values if len(values)>1 else None)
            else:
                boundaries.append(None)
        return cls(tuple(boundaries))

    @staticmethod
    def piecewise(col,b):
        # A cumulative linear code. The first/last coordinates continue
        # linearly below/above the training range, as in Eq. 1.
        f=(col[:,None]-b[None,:-1])/np.diff(b)[None,:]
        f[:,1:]=np.maximum(f[:,1:],0.)
        f[:,:-1]=np.minimum(f[:,:-1],1.)
        return f

    def transform(self,x):
        if len(self.edges)!=x.shape[1]:
            raise ValueError('Wrong input dimension')
        cols=[x[:,j:j+1] if b is None else self.piecewise(x[:,j],b)
              for j,b in enumerate(self.edges)]
        x=np.asarray(np.concatenate(cols,axis=1),dtype=np.float32,order='C')
        if not np.isfinite(x).all():
            raise ValueError('Nonfinite encoded data')
        return x


class Mini:
    def __init__(self,n_in,k=32,width=32,seed=5071,dtype=np.float32):
        self.k=k
        self.width=width
        rng=np.random.default_rng(seed)
        def weight(shape):
            return (rng.standard_normal(shape)*np.sqrt(2./shape[0])).astype(dtype)
        self.p=dict(w1=weight((n_in,width)),b1=np.zeros(width,dtype=dtype),
                    w2=weight((width,width)),b2=np.zeros(width,dtype=dtype),
                    head=weight((width,k)).T.copy(),bias=np.zeros(k,dtype=dtype),
                    scale=rng.choice([-1.,1.],size=(k,n_in)).astype(dtype))
        self.mm={name:np.zeros_like(v) for name,v in self.p.items()}
        self.vv={name:np.zeros_like(v) for name,v in self.p.items()}
        self.step=0

    def forward(self,x):
        p=self.p
        z=(x[:,None,:]*p['scale'][None,:,:]).reshape(len(x)*self.k,-1)
        h1=z@p['w1']; h1+=p['b1']; np.maximum(h1,0,out=h1)
        h2=h1@p['w2']; h2+=p['b2']; np.maximum(h2,0,out=h2)
        h2=h2.reshape(len(x),self.k,self.width)
        logits=np.einsum('bkh,kh->bk',h2,p['head'])+p['bias']
        return logits,(z,h1,h2)

    def member_scores(self,x,batch=512):
        return np.vstack([expit(self.forward(x[i:i+batch])[0]) for i in range(0,len(x),batch)])

    def loss_grad(self,x,y,weight,loss=True):
        p=self.p
        s,(z,h1,h2)=self.forward(x)
        y=y.reshape(-1,1)
        weights=weight.reshape(-1,1)/(len(x)*self.k)
        objective=float(np.sum(weights*(np.logaddexp(0.,s)-s*y))) if loss else None
        ds=(expit(s)-y)*weights
        grad={'head':np.einsum('bkh,bk->kh',h2,ds),'bias':ds.sum(axis=0)}
        dh2=ds[:,:,None]*p['head'][None,:,:]
        dh2[h2<=0]=0.
        dh2=dh2.reshape(len(x)*self.k,self.width)
        grad['w2']=h1.T@dh2;grad['b2']=dh2.sum(axis=0)
        dh1=dh2@p['w2'].T
        dh1[h1<=0]=0.
        grad['w1']=z.T@dh1;grad['b1']=dh1.sum(axis=0)
        dz=(dh1@p['w1'].T).reshape(len(x),self.k,-1)
        grad['scale']=np.einsum('bkd,bd->kd',dz,x)
        return objective,grad

    def update(self,grad,lr=.003,wd=.0001):
        self.step+=1
        b1,b2=.9,.999
        for n,t in self.p.items():
            m,v,g=self.mm[n],self.vv[n],grad[n]
            m*=b1; m+=(1-b1)*g
            v*=b2; v+=(1-b2)*g*g
            m_hat=m/(1-b1**self.step)
            v_hat=v/(1-b2**self.step)
            t*=1.-lr*wd
            t-=lr*m_hat/(np.sqrt(v_hat)+1.e-8)

    def fit_train(self,x,y,xv,yv,seed,epochs=(10,25),batch=512):
        if set(np.unique(y))!={0,1} or set(np.unique(yv))!={0,1}:
            raise ValueError('Two classes required')
        rng=np.random.default_rng(seed+3500)
        cw=len(y)/(2.*np.bincount(y))
        weights=cw[y].astype(x.dtype)
        y=y.astype(x.dtype)
        best=None;trials=[]
        for epoch in range(1,max(epochs)+1):
            ix=rng.permutation(len(y))
            for j in range(0,len(y),batch):
                idx=ix[j:j+batch]
                _,grad=self.loss_grad(x[idx],y[idx],weights[idx],loss=False)
                self.update(grad)
            if epoch in epochs:
                dev=self.member_scores(xv).mean(axis=1,dtype=np.float64)
                ap=float(average_precision_score(yv,dev))
                trials.append(dict(epoch=epoch,dev_ap=ap))
                if best is None or ap>best[0]:
                    best=(ap,epoch,{n:v.copy() for n,v in self.p.items()},dev)
        self.p=best[2]
        return best[3],dict(candidates=trials,selected_epoch=best[1],selected_dev_ap=best[0])

"""Batch selection on the unlabelled pool only. No global identifiers."""
import heapq
import numpy as np
from sklearn.cluster import KMeans,MiniBatchKMeans
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from sklearn.preprocessing import normalize
def typiclust(x,b,seed):
 km=KMeans(n_clusters=b,random_state=seed,n_init=1) if b<=50 else MiniBatchKMeans(n_clusters=b,random_state=seed,batch_size=5000,n_init=1)
 z=km.fit_predict(x)
 groups=sorted([np.flatnonzero(z==i) for i in range(b)],key=lambda v:-len(v))
 groups=[v for v in groups if len(v)>5]
 ans=[]
 while len(ans)<b:
  for j,v in enumerate(groups):
   if not len(v):continue
   k=min(20,len(v)//2)
   if k:
    scores=np.empty(len(v))
    for l in range(0,len(v),128):
     m=cdist(x[v[l:l+128]],x[v],'sqeuclidean')
     scores[l:l+128]=np.partition(m,k,axis=1)[:,1:k+1].mean(1)
    q=int(scores.argmin())
   else:q=0
   ans.append(v[q]);groups[j]=np.delete(v,q)
   if len(ans)==b:return np.asarray(ans)
  assert any(len(v) for v in groups)
def kcenter(x,b,seed):
 first=int(np.random.default_rng(seed).integers(len(x)))
 q=[first]
 best=np.full(len(x),np.inf)
 while len(q)<b:
  best=np.minimum(best,np.sum((x-x[q[-1]])**2,axis=1))
  best[q]=-1
  q.append(int(best.argmax()))
 return np.asarray(q)
def herd(x,b,risk=None):
 # Exact greedy with submodular lazy upper bounds. Matrix evaluated by row blocks.
 x=normalize(x)
 n=len(x)
 weight=np.ones(n) if risk is None else (rankdata(risk)/n)**2
 def kernel(v):
  return np.exp(-.5*cdist(v,x,'sqeuclidean'))
 bounds=np.empty(n)
 for l in range(0,n,128):bounds[l:l+128]=kernel(x[l:l+128]).sum(1)
 h=[(-v,i,0) for i,v in enumerate(weight*bounds)];heapq.heapify(h)
 cover=np.zeros(n);ans=[]
 while len(ans)<b:
  neg,i,stamp=heapq.heappop(h)
  sim=kernel(x[i:i+1])[0]
  if stamp==len(ans):
   cover=np.maximum(cover,sim);ans.append(i)
  else:heapq.heappush(h,(-weight[i]*np.maximum(0,sim-cover).sum(),i,len(ans)))
 return np.asarray(ans)

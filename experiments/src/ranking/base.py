"""Separated inputs, pool label requests and held-out scoring for local research."""
from pathlib import Path
import os,sys,json,csv,hashlib,pickle,time
from functools import lru_cache
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score,average_precision_score
from scipy.stats import rankdata
os.umask(0o077)
ROOT=Path(__file__).resolve().parents[1]
F=ROOT.parent/'models'
S=ROOT.parent/'network'
P=ROOT/'private'
R=ROOT/'results'
A=F/'baseline/strict/protocol'
sys.path[:0]=[str(F/'baseline/src'),str(S)]
import prepare,query
cfg=json.loads((ROOT/'protocol.json').read_text())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def dump(f,d):f.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def csvout(f,rs):
 with f.open('w',newline='') as fp:
  w=csv.DictWriter(fp,fieldnames=rs[0],lineterminator='\n')
  w.writeheader();w.writerows(rs)
def rows(f):
 with f.open() as fp:return list(csv.DictReader(fp))
def label(ids):
 with np.load(A/'arrays.npz') as z:return z['y'][ids]
@lru_cache(None)
def data():
 with np.load(A/'arrays.npz') as z:return {k:z[k] for k in ['X','day','session','body','fingerprint','group_full_april','group']}
@lru_cache(None)
def splits():return json.loads((A/'splits.json').read_text())
def indices(scene,fold):
 a=data(); d=a['day']
 with np.load(S/f'private/switch-{scene}.npz') as z:p,t=z['pool'],z['test']
 if scene=='may':
  v=next(x for x in splits() if x['scenario']=='cross_batch' and x['seed']==fold)
  tr=np.array(v['indices']['train'])
  prior=np.flatnonzero(d<'0509')
 else:
  h=np.load(P/'clock.npz')
  tr=h['train'+scene]
  assert np.array_equal(p,h['pool'+scene]) and np.array_equal(t,h['test'+scene])
  prior=np.r_[tr,p]
 assert len(np.unique(np.r_[tr,p,t]))==len(tr)+len(p)+len(t)
 keep=np.ones(len(t),bool)
 for field in ['session','body','fingerprint']:
  val=a[field];past=val[prior]
  keep&=~np.isin(val[t],past[past>=0])
 return tr,p,t,keep
class Window:
 def __init__(self,scene,fold):
  self.scene,self.fold=scene,fold
  tr,p,t,self.keep=indices(scene,fold)
  self.tr,self.p,self.t=tr,p,t
  x=data()['X']
  self.raw,self.end=x[p],x[t]
  self.y=label(tr)
  pp=prepare.preprocess()
  self.X=pp.fit_transform(x[tr])
  self.pool=pp.transform(self.raw)
  self.test=pp.transform(self.end)
 def ask(self,loc,b):
  u=np.asarray(loc)
  assert u.dtype.kind in 'iu' and u.ndim==1 and len(np.unique(u))==len(u)==b and np.all((u>=0)&(u<len(self.p)))
  return label(self.p[u])
def rf(seed):return RandomForestClassifier(n_estimators=80,min_samples_leaf=3,class_weight='balanced',n_jobs=1,random_state=seed)
def fit(x,y,t,seed,raw=False,weight=None):
 st=time.perf_counter()
 if raw:
  pp=prepare.preprocess()
  x=pp.fit_transform(x)
 m=rf(seed).fit(x,y,sample_weight=weight)
 et=time.perf_counter()
 s=m.predict_proba(pp.transform(t) if raw else t)[:,1]
 dur=time.perf_counter()-et
 return s,((et-st)*1000,dur*1000,len(pickle.dumps(m,protocol=5)))
def history(w,init):
 f=P/f'hist-{w.scene}-{w.fold}-{init}.npz'
 if not f.exists():
  s,c=fit(w.X,w.y,np.vstack([w.pool,w.test]),init)
  np.savez_compressed(f,pool=s[:len(w.p)],test=s[len(w.p):],cost=c)
 with np.load(f) as z:return z['pool'],z['test'],z['cost']
def rank(s,seed):
 perm=np.random.default_rng([seed,815]).permutation(len(s))
 return perm[np.argsort(-s[perm],kind='stable')]
def service(w,risk):return query.service(query.distinct(risk,w.pool),w.raw)
def cases(n=10):
 for scene in cfg['windows']:
  for fold in cfg['folds']:
   if scene!='may' and fold!=5071:continue
   w=Window(scene,fold)
   for i in cfg['may_inits'][:n] if scene=='may' else cfg['folds']:yield w,i
def hit(y,s,k):
 if not k:return 0.
 c=np.partition(s,-k)[-k]
 above=s>c
 return float(y[above].sum()+(k-above.sum())*y[s==c].mean())
def metrics(y,s,m,k=65):
 assert np.isfinite(s).all() and y.shape==s.shape
 h=hit(y,s,k); a=int(y.sum());n=len(y);kc=round(k*m.mean())
 return dict(n=n,positives=a,hits=h,fp=k-h,fn=a-h,accuracy=(n-a-k+2*h)/n,precision=h/k,recall=h/a,f1=2*h/(a+k),fpr=(k-h)/(n-a),ap=average_precision_score(y,s),auc=roc_auc_score(y,s),clean_n=int(m.sum()),clean_pos=int(y[m].sum()),clean_k=kc,clean=hit(y[m],s[m],kc))
def seal(name,pack,meta,files):
 f=P/(name+'.npz');j=P/(name+'.json')
 np.savez_compressed(f,**pack);dump(j,meta)
 dump(R/(name+'-lock.json'),{str(k.relative_to(ROOT)):sha(k) for k in [f,j,ROOT/'protocol.json',ROOT/'src/base.py']+[ROOT/'src'/v for v in files]})
def unseal(name):
 for k,v in json.loads((R/(name+'-lock.json')).read_text()).items():assert sha(ROOT/k)==v,k
 return np.load(P/(name+'.npz')),json.loads((P/(name+'.json')).read_text())
def summary(rs,keys,fields):
 d={}
 for r in rs:d.setdefault(tuple(r[k] for k in keys),[]).append(r)
 ans=[]
 for k,vs in sorted(d.items()):
  h=np.array([r['hits'] for r in vs]); diff=h-np.array([r['history'] for r in vs])
  row=dict(zip(keys,k),runs=len(vs),median=np.median(h),p10=np.quantile(h,.1),p90=np.quantile(h,.9),worst=h.min(),best=h.max(),win=np.mean(diff>1e-8),loss=np.mean(diff< -1e-8),no_positive=np.mean([r['positive']==0 for r in vs]),multiple=np.mean([r['positive']>1 for r in vs]))
  for col in fields:
   vals=[v[col] for v in vs if v[col]!='']
   row[col]=np.mean(vals) if vals else ''
  ans.append(row)
 return ans
if __name__=='__main__':
 from gate import windows
 z={}
 for scene,tr,p,t in windows(data()):z.update({'train'+scene:tr,'pool'+scene:p,'test'+scene:t})
 np.savez(P/'clock.npz',**z)
 for scene in cfg['windows']:
  w=Window(scene,5071)
  print(scene,len(w.tr),len(w.p),len(w.t),int(w.keep.sum()))

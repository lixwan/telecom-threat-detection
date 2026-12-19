from base import *
from adapt import nad
def prob(m,x):return m.predict_proba(x)[:,1] if len(m.classes_)==2 else np.full(len(x),m.classes_[0],float)
def run():
 pack={};meta=[]
 for w,i in cases():
  def model(x,y):return RandomForestClassifier(n_estimators=100,class_weight='balanced',random_state=i,n_jobs=1).fit(x,y)
  rng=np.random.default_rng(i)
  seed=np.sort(rng.choice(len(w.y),100,replace=False))
  x=w.X[seed];y=w.y[seed]
  ncls=len(np.unique(y))
  pool=np.sort(rng.choice(np.setdiff1d(np.arange(len(w.y)),seed),330,replace=False))
  m=model(x,y)
  for step in range(33):
   j=np.argmin(abs(prob(m,w.X[pool])-.5))
   x=np.vstack([x,w.X[pool[j]]]);y=np.r_[y,w.y[pool[j]]]
   pool=np.delete(pool,j);m=model(x,y)
  s=prob(m,w.pool);h=prob(m,w.test);risk=rank(s,i)
  svc=service(w,risk);size=len(s)
  base=f'{w.scene}-{w.fold}-{i}'
  pack[base]=h
  for method in ('random','service','nad330','nad','hybrid','oneshot'):
   start=time.perf_counter()
   avail=np.sort(np.random.default_rng(i).choice(size,330,replace=False)) if method=='nad330' else np.arange(size)
   if method in ('service','hybrid'):u=svc[:33]
   if method=='random':u=np.random.default_rng([w.fold,i,88]).permutation(size)[:33]
   if method=='oneshot':u=np.argsort(abs(s-.5),kind='stable')[:33]
   if method in ('nad','nad330'):u=np.array([],int)
   if len(u):
    response=w.ask(u,33)
    cur=model(np.vstack([x,w.pool[u]]),np.r_[y,response]);avail=np.setdiff1d(avail,u)
   else:cur=m;response=np.empty(0,y.dtype)
   for b in [33,65]:
    if b==65 and method in ('random','service','oneshot'):
     u={'random':np.random.default_rng([w.fold,i,88]).permutation(size),'service':svc,'oneshot':np.argsort(abs(s-.5),kind='stable')}[method][:65]
     response=np.r_[response,w.ask(u[33:],32)]
     cur=model(np.vstack([x,w.pool[u]]),np.r_[y,response])
    while len(u)<b:
     j=np.argmin(abs(prob(cur,w.pool[avail])-.5))
     u=np.r_[u,avail[j]]
     response=np.r_[response,w.ask(avail[j:j+1],1)]
     cur=model(np.vstack([x,w.pool[u]]),np.r_[y,response])
     avail=np.delete(avail,j)
    assert len(set(u))==b
    tag=str(len(meta))
    mid=time.perf_counter();sc=prob(cur,w.test);end=time.perf_counter()
    pack[tag]=sc;pack[tag+'q']=u.copy()
    idx=u.argsort();ids=u[idx];yy=response[idx]
    flag=0<yy.sum()<b and not np.isin(ids[yy==1],risk[:b]).any()
    pack[tag+'alt']=fit(w.raw[ids],yy,w.end,i,True)[0] if flag else h
    meta.append(dict(scene=w.scene,fold=w.fold,init=i,method=method,b=b,tag=tag,positive=int(yy.sum()),switched=int(flag),seed_classes=ncls,
                 base=base,update_ms=1000*(mid-start),predict_ms=1000*(end-mid),model_bytes=len(pickle.dumps(cur,protocol=5))))
    start+=time.perf_counter()-mid
  print(base,flush=True)
 seal('challenge',pack,meta,['challenge.py'])
def score():
 z,meta=unseal('challenge');out=[]
 for r in meta:
  _,p,t,m=indices(r['scene'],r['fold']);y=label(t);s=z[r['tag']];h=z[r['base']]
  u=z[r['tag']+'q'];b=r['b']
  assert len(set(u))==b and label(p[u]).sum()==r['positive']
  out.append(dict(**r,history=hit(y,h,65),**metrics(y,s,m),alternative=hit(y,z[r['tag']+'alt'],65),total100=hit(y,s,100-b)+r['positive'],static100=hit(y,h,100-b)+r['positive'],hold100=hit(y,h,100)))
 csvout(R/'challenge.csv',out)
 csvout(R/'challenge-means.csv',summary(out,['scene','method','b'],[k for k in out[0] if k not in ('scene','method','b','base','tag','init','fold')]))
if __name__=='__main__':
 if sys.argv[1]=='fit':run()
 else:score()

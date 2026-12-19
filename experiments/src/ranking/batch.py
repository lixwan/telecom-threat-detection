from base import *
from selectors3 import typiclust,kcenter,herd
def run():
 pack={};meta=[];cache={}
 for w,i in cases():
  scene=w.scene;fold=w.fold
  s,h,c=history(w,i);risk=rank(s,i)
  if scene not in cache:cache.clear()
  def select(method):
   if method=='random':return np.random.default_rng([i,fold,88]).permutation(len(s))[:65]
   if method=='risk':return risk[:65]
   if method=='service':return service(w,risk)[:65]
   if method=='typi':return typiclust(w.pool,65,i)
   if method=='kcenter':return kcenter(w.pool,65,i)
   if method=='herd':
    k=(scene,fold)
    if k not in cache:cache[k]=herd(w.pool,65)
    return cache[k]
   if method=='weighted':return herd(w.pool,65,s)
  for method in ['random','risk','service','typi','kcenter','herd','weighted']:
   st=time.perf_counter()
   # Reuse the deterministic query for each identical encoded pool.
   k=(scene,fold,method)
   if method=='herd' and k in cache:u,ms=cache[k]
   else:
    u=np.sort(select(method))
    ms=(time.perf_counter()-st)*1000
    if method=='herd':cache[k]=u,ms
   y=w.ask(u,65)
   switch=2<=y.sum()<65 and not np.isin(u[y==1],risk[:65]).any()
   score,cost=fit(w.raw[u],y,w.end,i,True) if 0<y.sum()<65 else (h,(0,0,0))
   tag=str(len(meta));pack[tag]=score;pack[tag+'q']=u
   meta.append(dict(scene=scene,fold=fold,init=i,method=method,tag=tag,positive=int(y.sum()),switch=int(switch),select_ms=ms,fit_ms=cost[0],pred_ms=cost[1],model_bytes=cost[2],history_ms=c[0],history_bytes=c[2]))
  cache[scene]=1
  print(scene,fold,i,flush=True)
 seal('batch',pack,meta,['batch.py','selectors3.py'])
def score():
 z,meta=unseal('batch');out=[]
 for r in meta:
  a=r['scene'];f=r['fold'];i=r['init']
  _,p,t,m=indices(a,f)
  y=label(t);u=z[r['tag']+'q']
  h=np.load(P/f'hist-{a}-{f}-{i}.npz')['test']
  assert r['positive']==label(p[u]).sum()
  s=z[r['tag']]
  row=dict(**r,history=hit(y,h,65),**metrics(y,s,m),gate=hit(y,s if r['switch'] else h,65),all100=hit(y,h,100),next35=hit(y,s,35),static35=hit(y,h,35),total100=hit(y,s,35)+r['positive'])
  out.append(row)
 csvout(R/'batch.csv',out)
 csvout(R/'batch-means.csv',summary(out,['scene','method'],[k for k in out[0] if k not in ('scene','fold','init','tag','method')]))
if __name__=='__main__':
 if sys.argv[1]=='fit':run()
 else:score()

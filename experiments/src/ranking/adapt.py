from base import *
from scipy.special import expit
def cycle(w,seed,method):
 # CPU two-head encoder. Each classifier uses logistic loss.
 rng=np.random.default_rng(seed)
 D=w.X.shape[1];H=32
 enc=rng.normal(0,1/np.sqrt(D),(D,H));bias=np.zeros(H)
 ct=rng.normal(0,.1,H+1);cu=ct.copy()
 def embed(x):return np.tanh(x@enc+bias)
 def predict(x,head):return expit(embed(x)@head[:-1]+head[-1])
 def epoch(x,y,head,update=True):
  order=rng.permutation(len(y))
  for j in range(0,len(y),256):
   k=order[j:j+256];z=embed(x[k]);d=expit(z@head[:-1]+head[-1])-y[k]
   if method=='balanced':d*=np.where(y[k],.5/max(.001,y.mean()),.5/max(.001,1-y.mean()))
   d*=.05/len(k)
   if update:
    dz=(1-z*z)*d[:,None]*head[:-1]
    enc[:]-=x[k].T@dz;bias[:]-=dz.sum(0)
   head[:-1]-=z.T@d;head[-1]-=d.sum()
 st=time.perf_counter()
 for _ in range(10):
  epoch(w.X,w.y,ct)
  pseudo=(predict(w.pool,ct)>=.5).astype(float)
  if method=='source':epoch(w.X,w.y,ct)
  else:
   epoch(w.pool,pseudo,cu,False)
   if method!='forward':epoch(w.X,w.y,cu)
 et=time.perf_counter()
 pred=predict(w.test,cu if method!='source' else ct)
 return pred,((et-st)*1000,(time.perf_counter()-et)*1000,enc.nbytes+bias.nbytes+ct.nbytes+cu.nbytes),int(pseudo.sum())
def nad(w,seed,size,mode):
 rng=np.random.default_rng(seed)
 start=np.sort(rng.choice(len(w.y),100,replace=False))
 x=w.X[start];y=w.y[start]
 def rf100():return RandomForestClassifier(n_estimators=100,random_state=seed,n_jobs=1,class_weight='balanced')
 def prob(m,x):return m.predict_proba(x)[:,1] if len(m.classes_)>1 else np.full(len(x),m.classes_[0],dtype=float)
 m=rf100().fit(x,y)
 initial=len(set(y))
 for stage in [0,1]:
  xx,yy=(w.X,w.y) if not stage else (w.pool,None)
  ids=np.setdiff1d(np.arange(len(xx)),start) if not stage else np.arange(len(xx))
  loc=np.sort(rng.choice(ids,330,replace=False)) if not stage else np.sort(np.random.default_rng(seed).choice(ids,size,replace=False))
  queried=[]
  st=time.perf_counter()
  for it in range(65 if stage else 33):
   if stage and mode=='random':j=rng.integers(len(loc))
   else:j=np.argmin(abs(prob(m,xx[loc])-.5))
   u=loc[j];queried.append(u);loc=np.delete(loc,j)
   v=yy[u] if not stage else w.ask(np.array([u]),1)[0]
   x=np.vstack((x,xx[u]));y=np.r_[y,v]
   m=rf100().fit(x,y)
   if stage and it in (32,64):
    et=time.perf_counter();s=prob(m,w.test)
    yield np.array(queried),s,((et-st)*1000,(time.perf_counter()-et)*1000,len(pickle.dumps(m,protocol=5))),initial
def run():
 pack={};meta=[]
 for fold in cfg['folds']:
  w=Window('may',fold)
  def add(name,tag,s,c,q,pseudo=-1,initial=0):
   pack[tag]=s;pack[tag+'q']=q
   meta.append(dict(fold=fold,method=name,b=len(q),tag=tag,fit_ms=c[0],pred_ms=c[1],bytes=c[2],pseudo=pseudo,seed_classes=initial))
  for arm in ['source','forward','cycle','balanced']:
   s,c,n=cycle(w,fold,arm)
   add(arm,f'{arm}-{fold}',s,c,np.array([],dtype=int),n)
  for size,mode in [(330,'trad'),(330,'random'),(3503,'trad')]:
   for q,s,c,initial in nad(w,fold,size,mode):
    arm='nad_'+mode+str(size)
    add(arm,f'{arm}-{fold}-{len(q)}',s,c,q,initial=initial)
  print(fold,flush=True)
 seal('adapt',pack,meta,['adapt.py'])
def score():
 z,rs=unseal('adapt')
 out=[]
 for r in rs:
  tr,p,t,m=indices('may',r['fold'])
  y=label(t);s=z[r['tag']];q=z[r['tag']+'q']
  assert len(q)==r['b']==len(set(q))
  pos=int(label(p[q]).sum())
  out.append(dict(**r,positive=pos,**metrics(y,s,m),total100=pos+hit(y,s,100-len(q))))
 csvout(R/'adapt.csv',out)
if __name__=='__main__':
 if sys.argv[1]=='fit':run()
 else:score()

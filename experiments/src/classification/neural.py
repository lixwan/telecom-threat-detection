from features import *
from tabmini import Mini,Encoder
import train,sys
def bench(fn,x):
    x=x[:1024]
    fn(x)
    times=[]
    for _ in range(5):
        t=clock();fn(x);times.append(clock()-t)
    return np.median(times)*1e6/x.shape[0]
def work(s,mode):
    y,names,info,sets=load(D/(key(s)+'.pkl'))
    a,b,_=y
    for level in ('F1','F2'):
        path=D/(key(s)+'_'+level+'_'+mode+'.out')
        if path.exists():continue
        x,v,e=sets[level]
        t=clock()
        if mode=='PLE32':
            enc=Encoder.fit(x,names[:x.shape[1]])
            z=enc.transform(x)
            m=Mini(z.shape[1],32,32,s['seed'])
            sv,r=m.fit_train(z,a,enc.transform(v),b,s['seed'],epochs=(10,25),batch=256)
            trials=[(q['epoch'],q['dev_ap']) for q in r['candidates']]
            params=r['selected_epoch'];size=len(pickle.dumps((enc,m.p),5))
            pred=lambda X:m.member_scores(enc.transform(X),batch=256).mean(axis=1,dtype=np.float64)
            elapsed=fit=clock()-t
        else:
            best=-1;trials=[]
            for layers in train.CANDIDATES:
                net,q,r=train.train_model(x,a,v,b,s['seed'],layers)
                score=r['dev_rank']['ap'];trials.append((str(layers),score))
                if score>best:best,m,sv,params,fit=score,net,q,str(layers),r['fit_seconds']
            elapsed=clock()-t;size=len(pickle.dumps(m,5))
            pred=lambda X:m.predict_proba(X)[:,1]
        us=bench(pred,v)
        save(path,dict(level=level,model=mode,params=params,fit_s=fit,grid_s=elapsed,us=us,bytes=size,trials=trials,sv=sv,se=pred(e)))
        print(path,elapsed,flush=True)
if __name__=='__main__':
    for s in sorted(splits,key=lambda s:-len(s['indices']['train'])):
        while not (D/(key(s)+'.pkl')).exists():__import__('time').sleep(2)
        work(s,sys.argv[1])

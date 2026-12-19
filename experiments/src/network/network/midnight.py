import sys,json
from fields import X,Y,BASE,PROTO,save,read,np
sys.path.insert(0,str(BASE/'src'))
import prepare,run
late=read()[0]
out=[]
for v in json.loads((PROTO/'splits.json').read_text()):
    if v['scenario']!='cross_0405_0406':continue
    tr,va,te=[np.array(v['indices'][k]) for k in ('train','validation','test')]
    for clock,u,w in [('original',tr,va),('cut',tr[~late[tr]],va[~late[va]])]:
        pp=prepare.preprocess().fit(X[u])
        (_,model,sv,_),_=run.fit('random_forest',v['seed'],pp.transform(X[u]),Y[u],pp.transform(X[w]),Y[w])
        threshold=run.threshold_on_validation(Y[w],sv)[0]
        out.append(dict(clock=clock,seed=v['seed'],**run.measured(Y[te],run.score(model,pp.transform(X[te])),threshold)))
save('midnight.csv',out)

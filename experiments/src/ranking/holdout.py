from base import *

def run():
 pack={};rs=[]
 for scene in cfg['windows']:
  for f in (cfg['folds'] if scene=='may' else [5071]):
   w=Window(scene,f)
   for i in (range(9201,9211) if scene=='may' else range(9201,9204)):
    s,h,c=history(w,i);risk=rank(s,i)
    order=service(w,risk)
    for name,u in [('service',order[:65])]:
     u=np.sort(u);y=w.ask(u,65);a=int(y.sum())
     two=0<a<65
     flag=two and not np.isin(u[y==1],risk[:65]).any()
     recent,cost=fit(w.raw[u],y,w.end,i,True) if two else (h,(0,0,0))
     tag=str(len(rs));pack[tag]=recent;pack[tag+'q']=u
     rs.append(dict(tag=tag,scene=scene,fold=f,init=i,method=name,positive=a,used=int(flag),fit_ms=cost[0],pred_ms=cost[1],model_bytes=cost[2]))
   print(scene,f,flush=True)
 seal('holdout',pack,rs,['holdout.py'])

if __name__=='__main__':run()

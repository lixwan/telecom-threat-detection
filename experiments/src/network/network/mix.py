"""Retrospective standardization of observed field availability on shared categories."""
from fields import X,Y,D,A,np,save,read

def decompose():
    _,hours,devices,_=read()
    masks={'request':X[:,12]==0,'response':X[:,13]==0,'code':X[:,16]>0,'positive':Y==1}
    rows=[]
    for name,col in [('device',devices),('event',A['event_type']),('period',hours//8)]:
        by_month=[D<'05',D>'05']
        common=set(col[by_month[0]])&set(col[by_month[1]])
        common_ix=np.isin(col,sorted(common))
        for metric,mask in masks.items():
            stata=[]
            for mo in by_month:
                c=mo&common_ix
                n=np.bincount(col[c])
                pos=np.bincount(col[c&mask],minlength=len(n))
                ids=sorted(common)
                stata.append((n[ids]/c.sum(),pos[ids]/n[ids],c.sum(),mask[c].mean()))
            (w,r,n,a),(v,s,m,b)=stata
            composition=((v-w)*(r+s)/2).sum()
            within=((w+v)*(s-r)/2).sum()
            assert np.isclose(b-a,composition+within)
            rows.append(dict(field=name,outcome=metric,shared_classes=len(common),n4=n,n5=m,rate4=a,rate5=b,
                            delta=b-a,composition=composition,within=within))
    save('mix.csv',rows)

if __name__=='__main__':decompose()

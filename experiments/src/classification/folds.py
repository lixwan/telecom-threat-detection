from features import *
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap
from scipy.sparse import hstack,csr_matrix
def fold(s,base):
    X,texts,struct_us,clean_us=base
    seed=s['seed'];I=[np.array(s['indices'][k]) for k in ('train','validation','test')]
    a=dict(np.load(P/'matrices'/(key(s)+'.npz')))
    assert str(a['split_sha256'])==p.digest(s['indices'])==s['split_sha256']
    assert len(np.unique(np.concatenate(I)))==sum(map(len,I))
    y=[A['y'][i] for i in I]
    f0=[a['X_'+k] for k in ('train','validation','test')]
    pp=p.preprocess().fit(A['X'][I[0]])
    start=clock()
    for i,x in zip(I,f0):np.testing.assert_allclose(pp.transform(A['X'][i]),x,atol=1e-10)
    b=(clock()-start)*1e6/sum(map(len,I))
    start=clock();sc=StandardScaler().fit(X[I[0]])
    f1=[np.column_stack((x,sc.transform(X[i]))) for i,x in zip(I,f0)]
    c=struct_us+b+(clock()-start)*1e6/sum(map(len,I))
    fn=list(a['feature_names'])+names
    train_time=trans=svdt=svdu=0;blocks=[];low=[];sizes=[]
    for docs in texts:
        vec=TfidfVectorizer(token_pattern=r'[a-z]{2,24}|[^\w\s]',ngram_range=(1,2),min_df=2,max_features=768,sublinear_tf=True,lowercase=False)
        t=clock();tr=vec.fit_transform(docs[j] for j in I[0]);train_time+=clock()-t
        t=clock();block=[tr]+[vec.transform(docs[j] for j in i) for i in I[1:]]
        trans+=(clock()-t)*1e6/sum(map(len,I[1:]));blocks.append(block)
        t=clock();sv=TruncatedSVD(16,n_iter=4,random_state=seed).fit(tr)
        ss=StandardScaler().fit(sv.transform(tr));svdt+=clock()-t
        t=clock();low.append([np.clip(ss.transform(sv.transform(v)),-8,8) for v in block])
        svdu+=(clock()-t)*1e6/sum(map(len,I));sizes.append((len(pickle.dumps(vec)),len(pickle.dumps((ss,sv)))))
    sparse=[hstack((csr_matrix(x),q,r),format='csr') for x,q,r in zip(f1,*blocks)]
    dims={}
    for k in (6,16):
        dense=[np.column_stack((x,q[:,:k],r[:,:k])) for x,q,r in zip(f1,*low)]
        proxy=LogisticRegression(C=.1,class_weight='balanced',max_iter=1500).fit(dense[0],y[0])
        dims[k]=ap(y[1],proxy.predict_proba(dense[1])[:,1])
        if k==max(dims,key=dims.get):f2=dense;d=k
    fn+=['text__'+side+str(i+1) for side in ['req','res'] for i in range(d)]
    info=dict(d=d,ap6=dims[6],ap16=dims[16],tf_fit_s=train_time,svd_fit_s=svdt,tf_bytes=sum(x for x,_ in sizes),svd_bytes=sum(x for _,x in sizes),F0=b,F1=c,sparse=c+clean_us+trans,F2=c+clean_us+trans+svdu)
    return y,fn,info,dict(F0=f0,F1=f1,F2=f2,sparse=sparse)
if __name__=='__main__':
    base=load(D/'base.pkl')
    for s in sorted(splits,key=lambda s:-len(s['indices']['train'])):
        path=D/(key(s)+'.pkl')
        if not path.exists():
            print(key(s),flush=True);save(path,fold(s,base))

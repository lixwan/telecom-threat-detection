"""Post-hoc diagnostics only. No policy training or selection."""
from course import b, P, R, Counter, np, json
import statistics

def main():
    rows=b.rows(R/'runs.csv')
    z=np.load(P/'scores.npz')
    q=np.load(P/'queues.npz')
    n=np.load(b.A/'arrays.npz')['event_name']
    out=[]
    for rec in json.loads((P/'runs.json').read_text()):
        if rec['scene']!='may':continue
        f,i,j=rec['fold'],rec['init'],rec['tag']
        _,p,t,mask=b.indices('may',f)
        main_name=Counter(n[p][b.label(p)==1]).most_common(1)[0][0]
        a=b.label(t)==1;major=n[t]==main_name
        perm=np.random.default_rng([i,f,313]).permutation(len(t))
        def order(key):
            return perm[np.argsort(-z[j+key][perm],kind='stable')]
        h=order('history');r=order('relax')
        queues={'history':h,'relax':r,'all_direct':order('all'),
                'union':np.union1d(h[:65],r[:65]),'protected':q[j+'fullprotect'],
                'protected_H':q[j+'fullprotect'][:21],'protected_R':q[j+'fullprotect'][21:]}
        for key,idx in queues.items():
            first=np.flatnonzero((a & ~major)[idx])
            out.append(dict(fold=f,init=i,method=key,switched=rec['used'],slots=min(65,len(idx)) if key!='union' else len(idx),
                 main=(a&major)[idx[:65] if key!='union' else idx].sum(),
                 other=(a&~major)[idx[:65] if key!='union' else idx].sum(),
                 median_other_rank=np.median(first+1) if len(idx)==len(t) else ''))
    b.csvout(R/'diagnosis.csv',out)
    for k in queues:
        g=[v for v in out if v['method']==k]
        print(k,*(round(float(np.mean([v[x] for v in g])),4) for x in ('slots','main','other')),
              statistics.median([v['median_other_rank'] for v in g]) if g[0]['median_other_rank']!='' else '')
    compare=[]
    for subset in ['full','cost','clean']:
        g=[v for v in rows if v['scene']=='may' and v['subset']==subset]
        for key in ['layers','uniqueH','uniqueR','uniqueBoth','transfer','all','relax']:
            alt=[v for v in g if v['method']==key]
            if not alt:continue
            ref=[v for v in g if v['method']=='protect']
            for field in ['hits','other','names']:
                assert [(v['fold'],v['init']) for v in ref]==[(v['fold'],v['init']) for v in alt]
                d=[int(v[field])-int(w[field]) for v,w in zip(alt,ref)]
                compare.append(dict(subset=subset,method=key,metric=field,mean_delta=statistics.mean(d),
                               win=sum(x>0 for x in d),tie=d.count(0),loss=sum(x<0 for x in d)))
    b.csvout(R/'paired.csv',compare)
    for k in ('protect','outlier100','random100'):
        g=[v for v in rows if v['scene']=='may' and v['subset']=='full' and v['method']==k]
        print(k,Counter(v['direct'] for v in g),Counter(v['other'] for v in g))
if __name__=='__main__':main()

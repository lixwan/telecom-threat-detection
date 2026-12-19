"""Local, aggregate-only diagnostics. Keep row order aligned with strict arrays."""
import hashlib,io,csv,zipfile,re,math
from datetime import datetime
from collections import Counter
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]/'models'/'baseline'
PROTO=BASE/'strict'/'protocol'
ZIP=HERE.parents[1]/'data.zip'
A=dict(np.load(PROTO/'arrays.npz',allow_pickle=False))
X,Y,D=A['X'],A['y'],A['day']

def save(file,rows):
    with (HERE/file).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,rows[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def read():
    assert hashlib.sha256(ZIP.read_bytes()).hexdigest()=='e1ee68e2de96dbd559d518a74f10263dfc703a5021345d64640843d4b663ffab'
    seen=set()
    raw=Counter()
    times=[]
    device={}
    multi=[]
    source=[]
    with zipfile.ZipFile(ZIP) as z:
        for name,label,fmt in zip(z.namelist(),['研判','研判结果'],['%Y/%m/%d %H:%M','%Y-%m-%d %H:%M:%S']):
            with z.open(name) as f:
                for r in csv.DictReader(io.TextIOWrapper(f,encoding='gb18030',newline='')):
                    st,en=(datetime.strptime(r[k].strip(),fmt) for k in ['生成时间','结束时间'])
                    lab=r[label].strip()
                    raw[st.month,r['攻击结果'].strip(),lab]+=1
                    if lab=='无法研判':continue
                    h=hashlib.sha256(repr(tuple(v for k,v in r.items() if k not in ('','序号',label))).encode()).digest()
                    if h in seen:continue
                    seen.add(h)
                    i=len(times)
                    assert D[i]==st.strftime('%m%d') and Y[i]==int(lab=='攻击')
                    assert np.isclose(X[i,0],math.log1p(int(r['发生次数'].strip())))
                    times.append((st,en))
                    source.append(device.setdefault(r['设备来源'].strip(),len(device)))
                    multi.append([int(any(len(set(re.findall(r'(?<![0-9.])(?:[0-9]{1,3}\.){3}[0-9]{1,3}(?![0-9.])',r[k])))>1 for k in ['源IP','目的IP'])),
                                  int(any(',' in r[k].strip() for k in ['源端口','目的端口']))])
    assert len(times)==len(Y)
    save('decision.csv',[dict(month=m,result=r,label=l,count=raw[m,r,l]) for m in (4,5) for r in ['成功','企图','失败'] for l in ['攻击','非攻击','无法研判']])
    late=np.array([s.date()!=e.date() for s,e in times])
    hour=np.array([s.hour for s,e in times])
    multi=np.asarray(multi)
    summary=[]
    for d in sorted(set(D)):
        for j in [-1,0,1,2]:
            ix=(D==d)&((hour//8==j) if j>=0 else True)
            if not ix.any():continue
            s=[times[k][0] for k in np.where(ix)[0]]
            summary.append(dict(day=d,block=['00-08','08-16','16-24','all'][j],first=min(s).time(),last=max(s).time(),
                 last_end=max(times[k][1] for k in np.where(ix)[0]),n=len(s),attacks=Y[ix].sum(),overnight=late[ix].sum(),
                 overnight_pos=Y[ix&late].sum(),req=(X[ix,12]==0).sum(),resp=(X[ix,13]==0).sum(),
                 both=((X[ix,12]+X[ix,13])==0).sum(),code=(X[ix,16]>0).sum(),multi_ip=multi[ix,0].sum(),multi_port=multi[ix,1].sum()))
    save('windows.csv',summary)
    return late,hour,np.array(source),multi

def groups(hour,source,multi):
    occ,dur,req,resp=X[:,:4].T
    dest=X[:,15]
    service=np.select([dest<0,np.isin(dest,[80,443,8000,8080,8443]),np.isin(dest,[22,23,3389]),
                   np.isin(dest,[53,123]),np.isin(dest,[25,110,143,465,587,993,995]),dest<1024,dest<49152],
                   ['unknown','web_like','remote_like','infra_like','mail_like','other_low','other_mid'],'high')
    missing=(2*X[:,12]+X[:,13]).astype(int)
    code=(X[:,16]//100).astype(int)
    ratio=np.where(missing==0,resp-req,0)
    rate=np.log1p(np.expm1(occ)/(1+np.expm1(dur)))
    blocks={'service':np.column_stack([service==k for k in ['unknown','web_like','remote_like','infra_like','mail_like','other_low','other_mid','high']]),
            'status':np.column_stack([code==k for k in [-1,1,2,3,4,5]]),
            'ratio':ratio[:,None],'rate':rate[:,None],'multi':multi,'missing':np.eye(4)[missing]}
    descriptive=dict(service=service,status=code,request_chars=np.digitize(np.expm1(req),[.5,100.5,1000.5]),
                  response_chars=np.digitize(np.expm1(resp),[.5,100.5,1000.5]),
                  occurrences=np.digitize(np.expm1(occ),[1.5,5.5,20.5]),duration=np.digitize(np.expm1(dur),[.5,5.5,60.5]),
                  missing=missing,multi_ip=multi[:,0],multi_port=multi[:,1],time=hour//8,device=source,event=A['event_type'])
    drift=[];rows=[]
    for k,v in descriptive.items():
        totals=[]
        for month in ['04','05']:
            ix=np.char.startswith(D,month)
            n=ix.sum()
            c=Counter(v[ix])
            p=Counter(v[ix&(Y==1)])
            totals.append({b:t/n for b,t in c.items()})
            for b,t in sorted(c.items()):
                rows.append(dict(field=k,month=month,bin=b,n=t,positive=p[b],share=t/n))
        a,b=totals
        tv=sum(abs(a.get(t,0)-b.get(t,0)) for t in a.keys()|b.keys())/2
        drift.append(dict(field=k,tv=tv,lookup_accuracy=(1+tv)/2,n_april=len(a),n_may=len(b),new_share=sum(b[t] for t in b.keys()-a.keys())))
    save('shift.csv',drift);save('bins.csv',rows)
    return blocks,descriptive

if __name__=='__main__':
    groups(*read()[1:])

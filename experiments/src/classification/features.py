import prepare as p, numpy as np, json, re, csv, zipfile, io, math, pickle
from pathlib import Path
from collections import Counter
from time import perf_counter as clock
P=p.ROOT/'strict/protocol'
D=Path('private')
splits=json.loads((P/'splits.json').read_text())
A=dict(np.load(P/'arrays.npz'))
def key(s):return s['scenario']+'__'+str(s['seed'])
def save(file,obj):
    tmp=file.with_suffix('.tmp')
    with tmp.open('wb') as f:pickle.dump(obj,f,5)
    tmp.replace(file)
def load(file):
    with file.open('rb') as f:return pickle.load(f)
symbols=['%','=','&',';',"""'""",'"','<','>','..','/']
labels='entropy lines words longest_line pct equal amp semi quote double_quote lt gt traversal slash hex_escape'.split()
names=['num__'+a+'_'+b for a in ['req','res'] for b in labels]+['num__length_ratio','num__minutes_per_event','num__chars_per_event','num__status_family','num__web_port']
def structure(t):
    n=max(1,len(t))
    c=Counter(t)
    lines=t.splitlines()
    return [-sum(v/n*math.log2(v/n) for v in c.values()),math.log1p(len(lines)),math.log1p(len(t.split())),math.log1p(max(map(len,lines),default=0)),*[t.count(k)/n for k in symbols],len(re.findall(r'%[a-fA-F0-9]{2}',t))/n]
# Discard numeric identifiers, network addresses, timestamp literals and long opaque strings.
mask=re.compile(r'(?i)(?:[0-9a-f]*:){2,}[0-9a-f:]+|(?:\d+\.){3}\d+|\b(?:mon|tue|wed|thu|fri|sat|sun|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b|[a-z0-9_]{25,}|\d+')
def clean(t):return mask.sub(' ',t[:2048].lower())
def build():
    csv.field_size_limit(40000000)
    assert p.sha(p.ARCH.read_bytes())==p.DIGEST
    seen=set(); bodies=[]
    with zipfile.ZipFile(p.ARCH) as z:
        for name,(_,h,label) in p.SRC.items():
            data=z.read(name);assert p.sha(data)==h
            for r in csv.DictReader(io.TextIOWrapper(io.BytesIO(data),encoding='gb18030',newline='')):
                lab=r[label].strip()
                if lab=='无法研判':continue
                uid=p.sha(repr(tuple(v for k,v in r.items() if k not in ('','序号',label))).encode())
                if uid in seen:continue
                seen.add(uid)
                i=len(bodies)
                pair=[r[k].strip() for k in ('请求体','响应体')]
                assert A['y'][i]==int(lab=='攻击') and A['day'][i]==p.dt(r['生成时间'].strip()).strftime('%m%d')
                assert np.allclose(A['X'][i,2:14],np.array(list(zip(*map(p.textstats,pair)))).ravel(),rtol=1e-14,atol=1e-14)
                bodies.append(tuple('' if p.missing(t) else t for t in pair))
    assert len(bodies)==len(A['y'])
    t=clock();X=[]
    for (q,r),x in zip(bodies,A['X']):
        count=max(1,math.expm1(x[0]))
        X.append(structure(q)+structure(r)+[math.log((1+len(q))/(1+len(r))),math.log1p(math.expm1(x[1])/count),math.log1p((len(q)+len(r))/count),x[-1]//100,int(x[-2] in (80,443,8080,8443))])
    u=clock();texts=[[clean(t) for t in ts] for ts in zip(*bodies)]
    save(D/'base.pkl',(np.array(X),texts,(u-t)*1e6/len(X),(clock()-u)*1e6/len(X)))
if __name__=='__main__':build()

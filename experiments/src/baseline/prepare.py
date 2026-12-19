"""Teacher data → private encoded tables only. Read approved ZIP members in memory, not to disk."""
from collections import defaultdict,Counter
import csv,hashlib,io,json,math,os,sys,zipfile
from datetime import datetime,timezone
from pathlib import Path
from functools import lru_cache
import numpy as np
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import StratifiedGroupKFold
ROOT=Path(__file__).resolve().parents[1]
ARCH=ROOT.parents[1]/'data.zip'
DIGEST='e1ee68e2de96dbd559d518a74f10263dfc703a5021345d64640843d4b663ffab'
SRC={'data/20230406.csv':(65493435,'266705602407b778d27a4119555c8316bea7fe88f737a06eb1e0394bd1fc06fe','研判'),
     'data/20230509.csv':(8845724,'764544b8503200ee1e558fdbf0467709dc65dfdbeac805d8396495deb7b4fb6a','研判结果')}
N=['log_occurrences','log_duration_min','log_request_chars','log_response_chars',
   'request_digit_share','response_digit_share','request_ascii_letter_share','response_ascii_letter_share',
   'request_space_share','response_space_share','request_symbol_share','response_symbol_share',
   'request_missing','response_missing']
C=['source_port_band','destination_port','response_code']
SEEDS=[5071,5072,5073]
DATES=['0405','0406','0508','0509']
SCENARIOS={'cross_batch':(DATES[:2],DATES[2:]),'cross_0405_0406':(DATES[:1],DATES[1:2]),'cross_0508_0509':(DATES[2:3],DATES[3:])}
SCENARIOS.update({'same_'+d:([d],[]) for d in DATES})
def sha(raw):return hashlib.sha256(raw).hexdigest()
def digest(x):return sha(json.dumps(x,ensure_ascii=True,sort_keys=True,separators=(',',':')).encode())
def dump(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
def missing(t): return t.lower() in ('','-','--','null','none','nan','n/a','未知')
def port(t):return int(t) if t.isdecimal() and 0<=int(t)<=65535 else -1
def band(t):return 0 if t<0 else 1 if t<1024 else 2 if t<49152 else 3
def textstats(t):
    if missing(t):return (0.,0.,0.,0.,0.,1.)
    # Coarse proportions, not tokens, endpoints or content. Character counts on decoded Unicode.
    length=len(t);counts=Counter(t)
    dig=sum(n for c,n in counts.items() if c in '0123456789')
    let=sum(n for c,n in counts.items() if c.isascii() and c.isalpha())
    sp=sum(n for c,n in counts.items() if c.isspace())
    return (math.log1p(length),dig/length,let/length,sp/length,(length-dig-let-sp)/length,0.)
@lru_cache(maxsize=20000)
def dt(s):return datetime.strptime(s,'%Y/%m/%d %H:%M' if '/' in s else '%Y-%m-%d %H:%M:%S')
def preprocess():
    a=Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)),('scale',StandardScaler())])
    b=OneHotEncoder(handle_unknown='ignore',sparse_output=False,max_categories=32)
    trans=ColumnTransformer([('num',a,list(range(len(N)))),('cat',b,list(range(len(N),len(N+C))))])
    return Pipeline([('preprocess',trans),('nonconstant',VarianceThreshold())])
def extract():
    csv.field_size_limit(40000000)
    if sha(ARCH.read_bytes())!=DIGEST:raise RuntimeError('Unexpected archive fingerprint')
    rows=[]; ids=[{} for _ in range(6)];dups={};audit=defaultdict(Counter)
    def token(i,k):return ids[i].setdefault(k,len(ids[i]))
    with zipfile.ZipFile(ARCH) as z:
        if z.namelist()!=list(SRC):raise ValueError('Unexpected archive members')
        for name,(length,h,label) in SRC.items():
            info=z.getinfo(name)
            if info.file_size!=length or info.flag_bits & 1:raise ValueError('Invalid member')
            data=z.read(name)
            if sha(data)!=h:raise ValueError('Bad member integrity')
            reader=csv.DictReader(io.TextIOWrapper(io.BytesIO(data),encoding='gb18030',newline=''))
            for r in reader:
                if None in r or any(v is None for v in r.values()):raise ValueError('Bad CSV shape')
                start=dt(r['生成时间'].strip());end=dt(r['结束时间'].strip())
                day=start.strftime('%m%d');stats=audit[day];stats['n_raw']+=1
                assert day in DATES and start.year==2023
                lab=r[label].strip()
                if lab=='无法研判':stats['unknown']+=1;continue
                y={'攻击':1,'非攻击':0}[lab]
                exact=sha(repr(tuple(v for k,v in r.items() if k not in ('','序号',label))).encode())
                if exact in dups:
                    if dups[exact]!=y:raise ValueError('Conflicting labels on full duplicate event')
                    stats['dup_'+str(y)]+=1;continue
                dups[exact]=y;stats['attack' if y else 'non_attack']+=1
                r={k:v.strip() for k,v in r.items()}
                secs=(end-start).total_seconds()
                if secs<0:stats['negative_duration']+=1
                # Shared timestamp precision: discard seconds before subtracting.
                mins=(end.replace(second=0)-start.replace(second=0)).total_seconds()/60
                dur=math.log1p(mins) if secs>=0 else np.nan
                n=r['发生次数'];occ=math.log1p(int(n)) if n.isdecimal() else np.nan
                sp,dp=port(r['源端口']),port(r['目的端口']);code=r['响应码']
                rc=int(code) if code.isdecimal() and 100<=int(code)<=599 else -1
                for k,v in zip(['bad_src_port','bad_dst_port','other_or_missing_code'],(sp,dp,rc)):
                    if v<0:stats[k]+=1
                rq,rs=r['请求体'],r['响应体']
                x=[occ,dur]+[u for pair in zip(textstats(rq),textstats(rs)) for u in pair]+[band(sp),dp,rc]
                sess=token(0,tuple(sorted(((r['源IP'],r['源端口']),(r['目的IP'],r['目的端口'])))))
                # One-way hashes only for within-day duplicate grouping, not features.
                fp=token(1,sha(repr(x).encode()))
                typ=token(2,r['事件类型']);event=token(3,r['事件名称'])
                body=token(4,sha(repr((rq,rs)).encode())) if not(missing(rq) and missing(rs)) else -1
                rows.append((day,y,x,sess,fp,typ,event,body))
    d,y,x,s,f,t,e,b=zip(*rows)
    a=dict(day=np.array(d),y=np.array(y,dtype='int8'),X=np.array(x,dtype='float64'),session=np.array(s),fingerprint=np.array(f),event_type=np.array(t),event_name=np.array(e),body=np.array(b))
    return a,audit

def groups(a,cols):
    n=len(a['y']);parent=list(range(n));lookup={k:{} for k in cols}
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,d in enumerate(a['day']):
        for c in cols:
            key=a[c][i]
            if key<0:continue
            j=lookup[c].setdefault((d,key),i);u,v=root(j),root(i)
            if u!=v:parent[max(u,v)]=min(u,v)
    return np.array([root(i) for i in range(n)])
if __name__=='__main__' and '--profile' in sys.argv:
    a,audit=extract()
    print(audit)
    for cols in (['session'],['session','fingerprint'],['session','body']):
        g=groups(a,cols);print(cols)
        for d in DATES:
            ix=a['day']==d;c=Counter(g[ix]);p=Counter(g[ix & (a['y']==1)])
            print(d,len(c),list(c.values())[:0],c.most_common(1)[0][1],len(p),p.most_common(1)[0][1])

def holdout(pool,y,group,folds,seed):
    # Use all SGKF folds at this seed to select class/row counts closest
    # to the target proportions. No learned scores, no forward test statistics.
    sg=StratifiedGroupKFold(n_splits=folds,shuffle=True,random_state=seed)
    target=np.bincount(y[pool],minlength=2)/folds
    options=[]
    for i,j in sg.split(np.zeros(len(pool)),y[pool],group[pool]):
        n=np.bincount(y[pool[j]],minlength=2)
        if np.all(n>0) and np.all(n<target*folds):
            options.append((float(np.max(np.abs(n/target-1))),pool[i],pool[j]))
    if not options:raise ValueError('Unable to create nonempty two-class partitions')
    return min(options,key=lambda z:z[0])[1:]

def partition(a):
    d,y,g=a['day'],a['y'],a['group']
    splits=[]
    pools={day:np.flatnonzero(d==day) for day in DATES}
    for seed in SEEDS:
        h={day:holdout(p,y,g,5,seed) for day,p in pools.items()}
        for scenario,(s,t) in SCENARIOS.items():
            tr=np.sort(np.concatenate([h[day][0] for day in s]))
            if t:
                va=np.sort(np.concatenate([h[day][1] for day in s]))
                te=np.sort(np.concatenate([pools[day] for day in t]))
            else:
                te=h[s[0]][1]
                tr,va=holdout(tr,y,g,4,seed+1)
            inds=dict(train=tr,validation=va,test=te)
            counts={k:dict(zip(['non_attack','attack'],map(int,np.bincount(y[ix],minlength=2)))) for k,ix in inds.items()}
            for k,ix in inds.items():
                assert set(y[ix])=={0,1} and np.all(np.diff(ix)>0)
            assert len(set(np.r_[tr,va,te]))==len(tr)+len(va)+len(te)
            for i,j in ((tr,va),(tr,te),(va,te)):
                assert not(set(g[i]) & set(g[j]))
            overlap={}
            for key in ['fingerprint','session','body']:
                vals=a[key];trainset=set(vals[tr]) - {-1}
                shared=np.isin(vals[te],list(trainset))
                overlap[key]={'n':int(shared.sum()),'positives':int(y[te][shared].sum())}
                if not t:assert not shared.any()
            ix={k:v.tolist() for k,v in inds.items()}
            splits.append(dict(scenario=scenario,seed=seed,indices=ix,split_sha256=digest(ix),counts=counts,training_test_overlap=overlap))
    return splits

def freeze(target):
    os.umask(0o077)
    if target.exists() and any(target.iterdir()):raise FileExistsError(target)
    target.mkdir(exist_ok=True,parents=True)
    a,audit=extract()
    a['group']=groups(a,['session','fingerprint','body'])
    for day in DATES:
        ix=a['day']==day;freq=Counter(a['group'][ix]);pos=Counter(a['group'][ix & (a['y']==1)])
        audit[day].update(dict(groups=len(freq),max_group=max(freq.values()),positive_groups=len(pos),max_positive_per_group=max(pos.values())))
    splits=partition(a)
    np.savez_compressed(target/'arrays.npz',**a)
    dump(target/'splits.json',splits)
    dump(target/'audit.json',audit)
    print('Groups and splits frozen',dict(audit),flush=True)
    (target/'matrices').mkdir()
    for entry in splits:
        name=f"{entry['scenario']}__{entry['seed']}.npz"
        pp=preprocess();arr={}
        for part in ['train','validation','test']:
            ids=entry['indices'][part];x=a['X'][ids]
            arr['X_'+part]=pp.fit_transform(x) if part=='train' else pp.transform(x)
            arr['y_'+part]=a['y'][ids]
            assert np.isfinite(arr['X_'+part]).all()
        arr['split_sha256']=np.array(entry['split_sha256'])
        arr['feature_names']=np.array(pp.get_feature_names_out(N+C),dtype='U')
        np.savez_compressed(target/'matrices'/name,**arr)
        print(name,entry['counts'],arr['X_train'].shape,flush=True)
    manifest=dict(frozen_utc=datetime.now(timezone.utc).isoformat(),archive_sha256=DIGEST,members=SRC,features={'numeric':N,'categorical':C},seeds=SEEDS,
        model_selection='max validation AP, first on ties; validation FPR<=1% maximizing recall, precision, -FPR, threshold; test untouched until selection',
        partition='generated day, positive attack; within-day connected component of endpoint pair, exact preprocessor inputs and nonempty body-pair; no cross-day dedup/merge',
        code_sha256={p.name:sha(p.read_bytes()) for p in [Path(__file__),ROOT/'src/evaluation.py']},
        file_sha256={str(p.relative_to(target)):sha(p.read_bytes()) for p in sorted(target.rglob('*')) if p.suffix in ('.npz','.json')},
        versions=dict(python=sys.version.split()[0],numpy=np.__version__,sklearn=sklearn.__version__))
    dump(target/'manifest.json',manifest)
if __name__=='__main__' and '--profile' not in sys.argv:freeze(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'protocol')

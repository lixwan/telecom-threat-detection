"""Run the published Random-Outlier branch, with bounded-memory test batches."""
import ast, bz2, csv, hashlib, json, sys, time, resource
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

root = Path(__file__).resolve().parent
private = root/'private'
archive = private/'nad-cd.csv.bz2'
source = private/'drift-script.py'
months = [str(m) for m in pd.period_range('2022-10','2024-03',freq='M')]

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def prepare():
    assert digest(archive)=='ec8738e456f055e48ee99b73e377c4d54e7defa7ed6c7aea7c25f803add52c39'
    with bz2.open(archive) as f:
        header=f.readline()
        prev=None
        out=None
        counts={}
        for line in f:
            key=line.split(b',',2)[1][:7].decode()
            if key!=prev:
                if out: out.close()
                assert key==months[len(counts)]
                out=(private/f'dataset-{key}.csv').open('wb')
                out.write(header)
                counts[key]=0
                prev=key
                print(key,flush=True)
            out.write(line)
            counts[key]+=1
        out.close()
    assert list(counts)==months
    (root/'results/months.json').write_text(json.dumps(counts,indent=2)+'\n')

def official():
    assert digest(source)=='8415744d1621de0deee25e0259574b108b8d661132e6d2669caba845ef6e9279'
    tree=ast.parse(source.read_text())
    keys={'rf_estimators','monthly_points','proportion','drop_column_list'}
    nodes=[x for x in tree.body if (isinstance(x,ast.Assign) and getattr(x.targets[0],'id','') in keys)
           or (isinstance(x,ast.FunctionDef) and x.name=='build_rndoutl')]
    assert len(nodes)==5
    env=dict(np=np,pd=pd,sys=sys,RandomForestClassifier=RandomForestClassifier)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),env)
    env['points_from_pool']=env['monthly_points']
    return env

def run():
    env=official()
    counts=json.loads((root/'results/months.json').read_text())
    # All twenty fits read exactly the same table and do not mutate it.
    class Cached:
        concat=staticmethod(pd.concat)
        frame=pd.read_csv(private/'dataset-2022-10.csv')
        @staticmethod
        def read_csv(file):
            assert file==private/'dataset-2022-10.csv'
            return Cached.frame
    env['pd']=Cached
    assert len(Cached.frame)==counts['2022-10']
    models=[]
    for i in range(20):
        result=env['build_rndoutl'](private/'dataset-2022-10.csv',i)
        assert result and len(result['data'])==1000
        models.append(result['model'])
    del Cached.frame, result
    with (root/'results/public.csv').open('w') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['month','seed','tn','fp','fn','tp'])
        for month in months[1:]:
            cm=np.zeros((20,4),dtype=np.int64)
            for chunk in pd.read_csv(private/f'dataset-{month}.csv',chunksize=80000):
                x=chunk.drop(columns=env['drop_column_list'])
                y=chunk.Label.to_numpy()
                for i,model in enumerate(models):
                    cm[i]+=np.bincount(2*y+model.predict(x),minlength=4)
            assert np.all(cm.sum(1)==counts[month])
            for i,v in enumerate(cm):writer.writerow([month,i,*v])
            f.flush()
            print(month,counts[month],flush=True)

def check():
    data=pd.read_csv(root/'results/public.csv')
    assert len(data)==340 and not data.duplicated(['seed','month']).any()
    for m,ref in [('2022-11',.920),('2024-03',.613),('all',.760)]:
        sub=data if m=='all' else data[data.month==m]
        c=sub.groupby('seed')[['tp','fp','fn']].sum()
        v=2*c.tp/(2*c.tp+c.fp+c.fn)
        print(m,v.mean(),v.std(ddof=0),v.mean()-ref)

if __name__=='__main__':
    start=time.perf_counter()
    {'prepare':prepare,'run':run,'check':check}[sys.argv[1]]()
    print('seconds',round(time.perf_counter()-start,2),'cpu',time.process_time(),'peak_KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

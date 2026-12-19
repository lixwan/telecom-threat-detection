"""Independent verification from the public data and exported confusion matrices."""
from pathlib import Path
import csv, statistics, json
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

root=Path(__file__).resolve().parent
r=root/'results'
p=root/'private'
counts=json.loads((r/'months.json').read_text())
with (r/'public.csv').open() as f:
    rows={(v['month'],int(v['seed'])):tuple(int(v[k]) for k in ['tn','fp','fn','tp'])
          for v in csv.DictReader(f)}
assert len(rows)==340
for m in list(counts)[1:]:
    assert all(sum(rows[m,i])==counts[m] for i in range(20))
    assert len({sum(rows[m,i][-2:]) for i in range(20)})==1

# Read original input again. Sample integer positions directly, no author function.
def train():
    data=pd.read_csv(p/'dataset-2022-10.csv')
    rng=np.random.default_rng(0)
    ix=np.concatenate([np.sort(rng.choice(np.flatnonzero(data.SCAS.to_numpy()==state),n,replace=False))
                       for state,n in [(0,100),(1,900)]])
    cols=[c for c in data if c not in {'UNIXtime','Timestamp','SignatureText','SignatureID','ExtIP','IntIP','Label'}]
    return RandomForestClassifier(n_estimators=100,random_state=0,class_weight='balanced',
                                  n_jobs=1).fit(data.iloc[ix][cols],data.Label.iloc[ix]),cols
model,cols=train()
for m in ['2022-11','2024-03']:
    ct=np.zeros(4,dtype=int)
    for df in pd.read_csv(p/f'dataset-{m}.csv',chunksize=32000):
        ct+=confusion_matrix(df.Label,model.predict(df[cols]),labels=[0,1]).ravel()
    assert tuple(ct)==rows[m,0]
summary={}
for period,ref in [('2022-11',.920),('2024-03',.613),('all',.760)]:
    values=[]
    for i in range(20):
        totals=[v for (m,j),v in rows.items() if i==j and (m==period or period=='all')]
        tn,fp,fn,tp=map(sum,zip(*totals))
        values.append(2*tp/(2*tp+fp+fn))
    mean=statistics.mean(values)
    summary[period]=dict(mean=mean,sd=statistics.pstdev(values),reference=ref,delta=mean-ref)
print(summary)
(r/'public-check.json').write_text(json.dumps(dict(rows=len(rows),total=sum(counts.values()),
    refit_seed0_endpoints=True,summary=summary),indent=2)+'\n')

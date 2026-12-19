"""Check the shared aggregates or rerun selected experiments in an isolated work directory."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'


def rows(name):
    with (RESULTS / (name + '.csv')).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def mean(records, key):
    return statistics.mean(float(r[key]) for r in records)


def close(a, b):
    assert math.isclose(float(a), float(b), abs_tol=1e-9), (a, b)


def check():
    manifest = json.loads((RESULTS / 'manifest.json').read_text())
    for filename, info in manifest.items():
        assert hashlib.sha256((RESULTS / filename).read_bytes()).hexdigest() == info['sha256'], filename
    clean = rows('clean')
    assert [sum(int(r[k]) for r in clean) for k in ('n_raw','unknown','dup_0','attack')] == [59698,1759,7,990]
    assert sum(int(r['n']) for r in rows('days')) == 57932
    scores = rows('baseline') + [r for r in rows('extended') if r['level'] != 'F0']
    assert len(scores) == 420
    folds = {}
    for row in scores:
        tp, fp, tn, fn = [int(row[k]) for k in ('tp','fp','tn','fn')]
        for k, value in dict(accuracy=(tp+tn)/(tp+fp+tn+fn),precision=tp/max(tp+fp,1),
                             recall=tp/(tp+fn),fpr=fp/(fp+tn),f1=2*tp/(2*tp+fp+fn)).items():
            close(row[k], value)
        assert float(row['val_fpr']) <= .01
        key = row['scenario'], row['seed']
        assert folds.setdefault(key, row['split_sha256']) == row['split_sha256']
    assert len(folds) == 21
    choices = rows('chosen')
    assert len(choices) == 84
    for row in choices:
        assert folds[row['scenario'],row['seed']] == row['split_sha256']
    for group in ('period','scenario'):
        for row in rows(group):
            subset = [r for r in choices if r[group]==row[group] and r['policy']==row['policy']]
            assert len(subset) == (3 if group=='scenario' else {'同日':12,'相邻日':6,'跨月':3}[row[group]])
            for k in ('accuracy','precision','recall','f1','fpr','roc_auc','ap','feature_us'):
                close(row[k],mean(subset,k))
    print('清洗后 57,932 条，攻击 990 条。已核对 21 次划分、420 行分类结果和 84 行模型选择。')
    for row in rows('period'):
        if row['policy']=='upgrade':
            print(row['period'], '联合选择 F1', format(float(row['f1']),'.4f'))
    runs = rows('queue_runs')
    assert len(runs)==1464
    for row in rows('queues'):
        subset = [r for r in runs if all(r[k]==row[k] for k in ('scene','subset','method'))]
        assert len(subset) == int(row['n'])
        for k in ('k','direct','hits','major','other','combined','hold100'):
            close(row[k],mean(subset,k))
    for scene,method,expected in [('may','history',2),('may','protect',12.7),('may','service100',12.666666666666666)]:
        close(mean([r for r in runs if r['scene']==scene and r['subset']=='full' and r['method']==method],'hits'),expected)
    for scene,base,updated in [('may',2,11.9),('apr',48,122/3)]:
        part=[r for r in runs if r['scene']==scene and r['subset']=='cost' and r['method']=='protect']
        close(mean(part,'hold100'),base)
        close(mean(part,'combined'),updated)
    def net(field):
        return sum((1 if r['method']=='protect' else -1)*int(r[field]) for r in runs
                   if r['scene']=='may' and r['subset']=='full' and r['method'] in ('protect','history'))
    assert (net('major'),net('hits')) == (316,321)
    print('已核对复核队列，五月后段净增 321 次命中，其中 316 次来自同一名称。')
    for version,name in [('1.6.1','public'),('1.9.1','public-new')]:
        records = rows(name)
        assert len(records)==340
        for row in rows('paper'):
            if row['version'] != version:
                continue
            values=[]
            for seed in range(20):
                subset=[r for r in records if int(r['seed'])==seed and row['period'] in ('all',r['month'])]
                assert len(subset)==(17 if row['period']=='all' else 1)
                tp,fp,fn=[sum(int(r[k]) for r in subset) for k in ('tp','fp','fn')]
                values.append(2*tp/(2*tp+fp+fn))
            close(row['mean'],statistics.mean(values))
            close(row['sd'],statistics.pstdev(values))
    print('已核对公开数据实验的 680 组月度混淆计数及表 B2 的均值与标准差。')


def run_course(archive, work, prepare_only):
    if not archive.is_file():
        raise SystemExit('请指定已获授权的课程 data.zip 路径。')
    if work.exists():
        raise SystemExit('输出目录已存在，请用 --work 指定新的空路径。')
    os.umask(0o077)
    work.mkdir(parents=True)
    shutil.copyfile(archive, work/'data.zip')
    baseline = work/'models/baseline'
    models = work/'models/neural'
    ranking = work/'ranking'
    features = work/'classification'
    feedback = work/'feedback'
    network = work/'network'
    for name,path in [('baseline',baseline/'src'),('models',models/'src'),('classification',features),
                      ('network',network),('ranking',ranking/'src'),('feedback',feedback)]:
        shutil.copytree(ROOT/'src'/name,path,ignore=shutil.ignore_patterns('__pycache__','private','results'))
    (ranking/'src/protocol.json').rename(ranking/'protocol.json')
    for path in (network,ranking,features,feedback):
        for d in ('private','results'):
            (path/d).mkdir(exist_ok=True)
    for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        os.environ[name]='1'
    os.environ['PYTHONPATH']=os.pathsep.join(str(p/'src') for p in (baseline,models))
    def run(script,*args):
        print('运行',script.relative_to(work),*args,flush=True)
        subprocess.run([sys.executable,'-B',script,*args],cwd=script.parent,check=True)
    strict=baseline/'strict'
    proto=strict/'protocol'
    run(baseline/'src/prepare.py',baseline/'grouped')
    run(baseline/'src/strict.py','--old',baseline/'grouped','--target',proto)
    partitions = json.loads((proto/'splits.json').read_text())
    observed = {(x['scenario'],str(x['seed']),x['split_sha256']) for x in partitions}
    expected = {(x['scenario'],x['seed'],x['split_sha256']) for x in rows('baseline')}
    assert observed == expected and len(observed)==21, '课程划分与报告的 21 次划分不一致'
    run(ranking/'src/windows.py')
    if prepare_only:
        return
    for stage in ('run','verify','concentration'):
        run(baseline/f'src/{stage}.py','--out',strict,'--protocol',proto)
    for name in ('fields','mix','midnight'):
        run(network/f'network/{name}.py')
    for stage in ('features','folds'):
        run(features/f'{stage}.py')
    run(features/'classic.py','original','DT','RF','GBDT','LR','SVM')
    for model in ('MLP','PLE32'):
        run(features/'neural.py',model)
    for group in ('extra','importance'):
        run(features/'extras.py',group)
    run(features/'report.py')
    for stage in ('matched','type_control'):
        (models/'strict/results'/stage).mkdir(parents=True,exist_ok=True)
        run(models/f'src/{stage}.py')
    run(ranking/'src/holdout.py')
    for stage in ('fit','score'):
        run(feedback/'course.py',stage)
    run(feedback/'diagnosis.py')
    for module in ('noise','batch','adapt','challenge'):
        for stage in ('fit','score'):
            run(ranking/f'src/{module}.py',stage)


if __name__=='__main__':
    if not __debug__:
        sys.exit('请取消 Python 的 -O 选项，以启用结果校验。')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task',choices=['check','prepare','train'])
    parser.add_argument('--data',type=Path,default=ROOT/'data.zip')
    parser.add_argument('--work',type=Path,default=ROOT/'work')
    args=parser.parse_args()
    if args.task=='check':
        check()
    else:
        run_course(args.data.resolve(),args.work.resolve(),args.task=='prepare')

from features import *
import run,itertools
def verify():
    mf=json.loads((P/'manifest.json').read_text())
    assert p.sha(p.ARCH.read_bytes())==mf['archive_sha256']==p.DIGEST
    for file,h in mf['file_sha256'].items():assert p.sha((P/file).read_bytes())==h
    assert len(splits)==21 and {(s['scenario'],s['seed']) for s in splits}==set(itertools.product(p.SCENARIOS,p.SEEDS))
    checks=[];diff=[];replay=[]
    assert p.sha((P.parent/'results/metrics.csv').read_bytes())==json.loads((P.parent/'results/verification.json').read_text())['aggregate_metrics_sha256']
    reference={(r['scenario'],int(r['seed']),r['method']):r for r in csv.DictReader(open(P.parent/'results/metrics.csv')) if r['mode']=='validation_tuned'}
    for s in splits:
        sc=s['scenario'];seed=s['seed'];idx=s['indices']
        assert p.digest(idx)==s['split_sha256']
        ids=[np.array(idx[k]) for k in ('train','validation','test')]
        assert len(np.unique(np.concatenate(ids)))==sum(map(len,ids))
        g=A['group_full_april' if sc=='cross_batch' else 'group']
        assert not set(g[ids[0]])&set(g[ids[1]])
        if sc.startswith('same'):assert not set(g[np.r_[ids[0],ids[1]]])&set(g[ids[2]])
        m=dict(np.load(P/'matrices'/(key(s)+'.npz')))
        assert str(m['split_sha256'])==s['split_sha256']
        for role,i in idx.items():assert np.array_equal(A['y'][i],m['y_'+role])
        yv,ye=A['y'][ids[1]],A['y'][ids[2]]
        overlaps={}
        for col in ('body','session','fingerprint'):
            hits=np.isin(A[col][ids[2]],list(set(A[col][ids[0]])-{-1}))
            overlaps[col]=int(hits.sum())
            assert overlaps[col]==s['training_test_overlap'][col]['n']
        checks.append(dict(key=key(s),sha256=s['split_sha256'],train_sha=p.digest(idx['train']),train_test_content_overlap=overlaps))
        original=load(D/(key(s)+'_F0_original.out'))
        runs=[json.loads((P.parent/'results/runs'/(key(s)+'__'+method+'.json')).read_text()) for method in run.CORE]
        assert run.select(runs)==original['params']
        for method in run.CORE+run.EXTRA:
            name=key(s)+'__'+method
            r=reference[sc,seed,method]
            f=P.parent/'private/scores'/(name+'.npz')
            assert p.sha(f.read_bytes())==json.loads((P.parent/'results/runs'/(name+'.json')).read_text())['scores_sha256']
            a=dict(np.load(f));assert str(a['split_sha256'])==r['split_sha256']==s['split_sha256']
            assert np.array_equal(a['y_validation'],yv) and np.array_equal(a['y_test'],ye)
            def error(v,t):
                cut=run.threshold_on_validation(yv,v)[0]
                return max(abs(float(r[k])-z) for k,z in run.measured(ye,t,cut).items())
            replay.append(error(a['s_validation'],a['s_test']))
            if method==original['params']:diff.append(error(original['sv'],original['se']))
    assert len(diff)==21 and max(replay)<1e-12
    return dict(archive=p.DIGEST,split_file=mf['file_sha256']['splits.json'],checks=checks,manifest_hashes_verified=True,disjoint_rows=True,train_validation_groups_disjoint=True,reference_replayed=len(replay),replay_max_error=max(replay),selected_refits=len(diff),refit_max_error=max(diff),refit_errors=diff)
if __name__=='__main__':print(verify()['refit_errors'])

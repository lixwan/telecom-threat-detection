import numpy as np, inspect
def windows(a):
    # Reuse checked chronological split from transfer; recover clock metadata identically.
    import prepare
    src=inspect.getsource(prepare.extract)
    src=src.replace('rows=[];','times=[];rows=[];').replace('rows.append((day,y,x,sess,fp,typ,event,body))',
        'times.append((start.hour,(end-start.replace(hour=0,minute=0,second=0)).total_seconds()/3600,start<=end));rows.append((day,y,x,sess,fp,typ,event,body))')
    src=src.replace('return a,audit','return a,np.array(times)')
    env=dict(vars(prepare))
    exec(src,env)
    new,times=env['extract']()
    for k in ['session','day','fingerprint','body']:assert np.array_equal(new[k],a[k])
    h,end,ok=times.T
    d=a['day']
    g=a['group_full_april']
    tr=np.flatnonzero((d=='0405')&(h<20)&(end<20)&(ok==1))
    pool=np.flatnonzero((d=='0405')&(h>=20)&(end<24)&(ok==1)&~np.isin(g,g[tr]))
    assert len(pool)==4276 and len(tr)==6936
    yield 'apr',tr,pool,np.flatnonzero(d=='0406')
    for day,prev in [('0406','0405'),('0509','0508')]:
        tr=np.flatnonzero((d==prev)&(end<24)&(ok==1))
        pool=np.flatnonzero((d==day)&(h<8)&(end<8)&(ok==1))
        t=np.flatnonzero((d==day)&(h>=8))
        yield day,tr,pool,t

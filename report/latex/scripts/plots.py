"""Result tables -> vector TikZ. Coordinates use bp, with the origin at upper left."""
import hashlib, json, csv
from pathlib import Path
from statistics import mean
from collections import Counter

root = Path(__file__).resolve().parents[1]
data = root.parents[1]/'experiments/results'
db = {}
for name, meta in json.loads((data/'manifest.json').read_text()).items():
    if not meta.get('plot'): continue
    path = data/name
    assert hashlib.sha256(path.read_bytes()).hexdigest() == meta['sha256'], name
    with path.open(encoding='utf-8-sig') as f:
        db[path.stem] = list(csv.DictReader(f))

def select(src, **where):
    return [r for r in db[src] if all(r[k] == v for k,v in where.items())]

def one(src, **where):
    row, = select(src, **where)
    return row

def avg(src, key, n, **where):
    rows = select(src, **where)
    assert len(rows)==n, (src, where)
    return mean(float(r[key]) for r in rows)


# All coordinates are in printer's points. Uniform stroke widths and optical sizes
# are preserved by laying each plate out at the report's text width.
from math import log10

periods = ['同日','相邻日']
levels = ['基础通信','HTTP 结构','文本联合']
g=[]
def text(x,y,s,sz=8.7,anchor='center',color='ink',rotate=0):
    s=str(s).replace('%',r'\%').replace('μ',r'$\mu$').replace('→',r'$\rightarrow$')
    if s.startswith('-'): s='$-$'+s[1:]
    g.append(fr'\node[anchor={anchor},text={color},rotate={rotate},font=\fontsize{{{sz}}}{{{sz+1}}}\selectfont] at ({x:.5f},{y:.5f}) {{{s}}};')

def path(points,c='ink',lw=.5,attr=''):
    vertices=' -- '.join(f'({x:.6f},{y:.6f})' for x,y in points)
    g.append(fr'\draw[{c},line width={lw}bp,line join=round{attr}] {vertices};')

def rule(x,y,X,Y,c='ink',lw=.5,dash=False):
    path([(x,y),(X,Y)],c,lw,',dash pattern=on 2.4bp off 2bp' if dash else '')

def rect(x,y,w,h,c,edge='none',lw=.45):
    g.append(fr'\path[draw={edge},fill={c},line width={lw}bp] ({x:.5f},{y:.5f}) rectangle ++({w:.5f},{h:.5f});')

def symbol(x,y,shape='o',r=2.4,fill='white',edge='ink',lw=.7):
    geo={'o':f'circle[radius={r}bp]', 's':f'++(-{r},-{r}) rectangle ++({2*r},{2*r})',
         'd':f'++(0,-{r}) -- ++({r},{r}) -- ++(-{r},{r}) -- ++(-{r},-{r}) -- cycle'}
    g.append(fr'\path[draw={edge},fill={fill},line width={lw}bp] ({x:.6f},{y:.6f}) {geo[shape]};')

def groupmark(x,y,j):
    symbol(x,y,'s' if j else 'o',2.2 if j else 2.55,'deep' if j else 'white')

def legend(x,y,name,j,style='bar'):
    if style=='bar':
        rect(x,y-3,10,6,['deep','light'][j],'ink')
    else: groupmark(x+5,y,j)
    text(x+14,y,name,8.6,'west')

def panel(x,y,letter,title):
    text(x,y,r'\textbf{('+letter+r')}\enspace '+title,9.5)

def xaxis(x0,x1,y,marks):
    rule(x0,y,x1,y)
    for x,s in marks:
        rule(x,y,x,y+3)
        text(x,y+10,s,8.2)

def yaxis(x,yt,yb,marks):
    rule(x,yt,x,yb)
    for y,s in marks:
        rule(x-3,y,x,y)
        text(x-5,y,s,8.2,'east')

def save(n,h):
    head=[r'\begin{tikzpicture}[x=1bp,y=-1bp,inner sep=0pt,outer sep=0pt]',
          fr'\path[use as bounding box] (0,0) rectangle (424,{h});']
    (root/'figures'/f'{n}.tex').write_text('\n'.join(head+g+[r'\end{tikzpicture}'])+'\n')
    g.clear()

# 01. Preserve chronological order within each collection period. Monthly
# proportions are ratios of totals, never averages of daily percentages.
for j,name in enumerate(['四月','五月']):
    legend(164+57*j,8,name,j)
baseline=127
for x,width,scale,ticks in [(25,175,26,[0,1,2,3,4]),(243,178,1.47,[0,20,40,60])]:
    yaxis(x,23,baseline,[(baseline-scale*v,v) for v in ticks])
    rule(x,baseline,x+width,baseline)
rows=sorted((r for r in db['windows'] if r['block']!='all'),key=lambda r:(r['day'],r['block']))
assert len(rows)==6
for i,r in enumerate(rows):
    x=40+28*i+(5 if i>=3 else 0)
    val=int(r['attacks'])/int(r['n'])*100
    day=r['day']
    top=baseline-val*26
    rect(x-8,top,16,baseline-top,['deep','light'][int(day[:2])-4],'ink')
    text(x,top-6.5,f'{val:.2f}',8.4)
    text(x,136,f'{int(day[:2])}/{int(day[2:])}',8.2)
    text(x,147,r['block'].replace('-','–'),8.0)
for i,(key,name) in enumerate(zip(['req','resp','both','code'],['请求体','响应体','两者均有','有效响应码'])):
    x=264+44.8*i
    text(x,139,name,8.4)
    for j,m in enumerate(['04','05']):
        rr=[r for r in select('windows',block='all') if r['day'].startswith(m)]
        val=100*sum(int(r[key]) for r in rr)/sum(int(r['n']) for r in rr)
        top=baseline-val*1.47
        xx=x+(j-.5)*18
        rect(xx-7.4,top,14.8,baseline-top,['deep','light'][j],'ink')
        text(xx,top-7,f'{val:.2f}',7.65)
panel(110,165,'a','各时段攻击占比（%）')
panel(328,165,'b','HTTP 字段可用率（%）')
save('01-windows',175)

# 02. A marginal-free contingency table next to two empirical curves.
case=one('metrics',scenario='cross_0508_0509',seed='5072',model='RF')
rule(2,16,128,16,lw=.8)
rule(44,32,128,32,lw=.42)
rule(2,49,128,49)
rule(2,111,128,111,lw=.8)
text(86,24,'模型预测',8.6)
text(21,40,'人工研判',8.5)
for i,s in enumerate(['非攻击','攻击']):
    text(64+43*i,40,s,8.5)
    text(21,64+31*i,s,8.5)
for i,k in enumerate(['tn','fp','fn','tp']):
    x,y=64+43*(i%2),64+31*(i//2)
    text(x,y-6,k.upper(),8,'center','slate')
    text(x,y+5,f'{int(case[k]):,}',10)
panel(65,148,'a','混淆矩阵（条）')
for j,(kind,xkey,ykey,metric) in enumerate([('ROC','fpr','recall','roc_auc'),('PR','recall','precision','average_precision')]):
    x0=172+144*j
    w=99
    x=lambda v:x0+w*v
    y=lambda v:114-w*v
    ticks=[0,.25,.5,.75,1]
    xaxis(x0,x(1),y(0),[(x(v),f'{v:g}') for v in ticks])
    yaxis(x0,y(1),y(0),[(y(v),f'{v:g}') for v in ticks])
    text(x0-31,64,ykey.title(),9,rotate=90)
    text(x(.5),135,['FPR','Recall'][j],8.8)
    total=sum(int(case[k]) for k in ['tn','fp','fn','tp'])
    prevalence=(int(case['tp'])+int(case['fn']))/total
    rule(x(0),y(prevalence if j else 0),x(1),y(prevalence if j else 1),'middle',.65,True)
    points=[(x(float(r['x'])),y(float(r['y']))) for r in select('curves',curve=kind)]
    if j:
        points=[points[0]]+[pt for a,b in zip(points,points[1:]) for pt in [(b[0],a[1]),b]]
    path(points,'deep',1.05)
    symbol(x(float(case[xkey])),y(float(case[ykey])),'o',2.85,'copper','white',.5)
    text(x([.58,.705][j]),[97,29][j],['AUC','AP'][j]+f" = {float(case[metric]):.4f}",8.6)
    panel(x(.5),148,'bc'[j],kind+' 曲线')
save('02-classification',158)

# 03. Paired estimates share a 0–1 axis, with exact values in fixed columns.
scenes=sorted({r['scenario'] for r in db['scenario'] if r['scenario']!='cross_batch'},key=lambda s:(s.startswith('cross'),s))
legend(97,8,'基础通信单层选择',0,'symbol')
legend(204,8,'后两层特征联合模型选择',1,'symbol')
rule(2,21,422,21,lw=.75)
rule(2,43,422,43)
rule(2,119,422,119,'middle',.45,True)
text(25,32,'测试场景')
for j,k in enumerate(['f1','ap']):
    x0=92+j*190
    w=103
    groupmark(x0-21,32,0)
    groupmark(x0+w+18,32,1)
    panel(x0+w/2,32,'ab'[j],['F1 分数','AP'][j])
    for i,s in enumerate(scenes):
        y=53+i*18.6+(3 if i>=4 else 0)
        if j==0:
            text(25,y,' → '.join(f'{int(d[:2])}/{int(d[2:])}' for d in s.split('_')[1:]),8.6)
        a,b=[float(one('scenario',scenario=s,policy=p)[k]) for p in ['F0','upgrade']]
        text(x0-21,y,f'{a:.4f}',8.8)
        text(x0+w+18,y,f'{b:.4f}',8.8)
        rule(x0+a*w,y,x0+b*w,y,'slate',.95)
        groupmark(x0+a*w,y,0)
        groupmark(x0+b*w,y,1)
    xaxis(x0,x0+w,162,[(x0+w*i/4,f'{i/4:g}') for i in range(5)])
save('03-generalization',181)

# 04. Single sequential luminance scale, with an explicit calibrated key.
models=['LR','DT','RF','SVM','GBDT','MLP','PLE32']
def shade(v):
    return f'deep!{v/.7*100:.4f}!white'
for j,p in enumerate(periods):
    x=86+j*173
    panel(x+81,9,'ab'[j],p+' F1 分数')
    rule(x,19,x+162,19)
    for col,level in enumerate(levels):
        xx=x+54*col
        text(xx+27,29,level,8.7)
        for i,m in enumerate(models):
            y=39+17.8*i
            if not j and not col:
                text(79,y+8.9,{'SVM':'RBF-SVM','PLE32':'分段线性集成网络'}.get(m,m),8.7,'east')
            if not col and i>=4:
                text(xx+27,y+8.9,'—',9)
                continue
            if col:
                v=avg('extended','f1',[12,6][j],period=p,level=f'F{col}',model=m)
            else:
                v=mean(avg('metrics','f1',3,scenario=s,model=m) for s in (scenes[:4] if not j else scenes[4:]))
            assert 0<=v<=.7
            rect(xx,y,54,17.8,shade(v),'white',.38)
            text(xx+27,y+8.9,f'{v:.4f}',9.1,'center','white' if v>=.469 else 'black')
    rect(x,39,162,17.8*7,'none','middle',.4)
text(118,178,'F1',8.5)
g.append(r'\shade[left color=white,right color=deep] (133,175) rectangle (329,181);')
rect(133,175,196,6,'none','slate',.35)
for i in range(8):
    rule(133+i*28,181,133+i*28,183.5,lw=.4)
    text(133+i*28,190,f'{i/10:g}',8)
save('04-models',198)


# 05. Log ticks resolve small per-record latencies. The right panel has a
# true zero for sorting + fitting costs. No interpolation across categories.
def cost(method,pct,p):
    return sum(avg('selection',k,12 if p=='同日' else 6,selector=method,pct=pct,period=p)
               for k in ['selection_s','fit_s'])
legend(149,8,'同日',0,'symbol')
legend(215,8,'相邻日',1,'symbol')
for j in range(2):
    if j==0:
        names=levels+['联合模型']
        data=[[float(one('period',period=p,policy=l)['feature_us']) for p in periods] for l in ['F0','F1','F2','upgrade']]
        Y=lambda v:108-36*log10(v)
        ticks=[1,2,5,10,20,50,100,200]
    else:
        names=['全量','ANOVA','树筛选','树筛选']
        data=[[cost(m,v,p) for p in periods] for m,v in [('all','100'),('ANOVA','25'),('ExtraTrees','50'),('ExtraTrees','75')]]
        Y=lambda v:114-56*v
        ticks=[0,.5,1,1.5]
    x0=25+218*j
    yaxis(x0,20,114,[(Y(v),f'{v:g}') for v in ticks])
    rule(x0,114,x0+179,114)
    for i,vs in enumerate(data):
        x=x0+22.5+44.6*i
        rule(x,114,x,117)
        text(x,126,names[i],8.15)
        if not j and i==3: text(x,137,'选择',8.15)
        if j and i: text(x,137,['','25%','50%','75%'][i],8.2)
        for k,v in enumerate(vs):
            xx=x+(-5 if k==0 else 5)
            groupmark(xx,Y(v),k)
            text(x,155+13*k,f'{v:.{2+j}f}',8.7)
    for k in range(2): groupmark(x0-7,155+13*k,k)
    rule(x0-14,145,x0+179,145,'slate',.42)
    rule(x0-14,177,x0+179,177,'slate',.42)
    panel(x0+85,189,'ab'[j],['特征处理（μs/条，对数刻度）','列排序与 LR 拟合（秒/折）'][j])
save('05-cost',198)

# 06. Shared feature-family rows. The zero rule separates positive and
# negative permutation effects. Values in each pair are printed at right.
families=['activity','port_status','http_structure','text_svd']
legend(154,8,'同日',0,'symbol')
legend(218,8,'相邻日',1,'symbol')
for i,s in enumerate(['通信活动','端口与状态码','HTTP 结构','文本 SVD']):
    text(66,39+29*i,s,8.8,'east')
for j,key in enumerate(['mdi','ap_drop']):
    x0=[75,250][j]
    X=lambda v:x0+([2.05,167][j])*(v+[0,.05][j])
    x1=X([60,.7][j])
    ticks=[[0,15,30,45,60],[0,.2,.4,.6]][j]
    xaxis(x0,x1,146,[(X(v),f'{v:g}') for v in ticks])
    rule(X(0),22,X(0),146,'slate',.5)
    for i,family in enumerate(families):
        if i: rule(x0,24.5+29*i,x1+37,24.5+29*i,'light',.38)
        for k,p in enumerate(periods):
            y=33.5+29*i+11*k
            v=avg('importance',key,[12,6][k],period=p,family=family,feature='ALL')*[100,1][j]
            rule(X(0),y,X(v),y,'slate',.7)
            groupmark(X(v),y,k)
            text(x1+36,y,f'{v:.{2+2*j}f}',8.7,'east')
    panel((x0+x1)/2,171,'ab'[j],['不纯度下降占比（%）','置换前后 AP 差值'][j])
save('06-importance',181)

# 07. Component totals are computed at source precision. The false positive
# count not attributable to the new name is the remainder of the same split.
for j in range(2):
    x0=25+232*j
    scale=[4,0.113][j]
    ticks=[[0,5,10,15,20,25,30],[0,250,500,750,1000]][j]
    yaxis(x0,23,144,[(144-scale*t,t) for t in ticks])
    rule(x0,144,x0+163,144)
    colors=[['deep','light'],['copper','light']][j]
    keys=[['来源构成','来源内部'],['单一新增名称','其余名称']][j]
    for k,s in enumerate(keys):
        xx=x0+4+k*(87 if j else 80)
        rect(xx,5,10,6,colors[k],'ink')
        text(xx+14,8,s,8.6,'west')
    for i,field in enumerate(['request','response','code']):
        x=x0+28+i*53
        if not j:
            r=one('visibility',field='device',outcome=field)
            a,b,total=[-100*float(r[k]) for k in ('composition','within','delta')]
            assert abs(a+b-total)<1e-8
            lab=['请求体','响应体','响应码'][i]
        else:
            r=sorted(db['errors'],key=lambda d:d['seed'])[i]
            total=int(one('metrics',scenario='cross_batch',model='RF',seed=r['seed'])['fp'])
            a=int(r['fp'])
            b=total-a
            lab=f'划分 {i+1}'
        y=144
        for k,v in enumerate([a,b]):
            h=scale*v
            rect(x-15,y-h,30,h,colors[k],'ink',.42)
            if h>=12:
                text(x,y-h/2,f'{v:.2f}' if not j else v,8.4,'center','white' if not k else 'black')
            y-=h
        text(x,y-7,f'{total:.2f}' if not j else total,8.9)
        text(x,154,lab,8.6)
    panel(x0+81,170,'ab'[j],['字段可用率降幅（百分点）','基础通信 + RF 误报数（条）'][j])
save('07-shift',180)

# 08. The whiskers span the actual paired runs, not a confidence interval.
rule(130,8,157,8,'slate',.65)
for x in [130,157]: rule(x,5,x,11,'slate')
text(162,8,'20 次取值范围',8.6,'west')
symbol(250,8,'o',2.5,'deep')
text(257,8,'均值',8.6,'west')
arms=['AA','CA','AM','MA','MM']
labels=['四月样本','四月正例按大类配平','仅替换非攻击','仅替换攻击','两类同时替换']
for j,(x0,dx,ticks) in enumerate([(97,6.35,range(0,19,3)),(270,14.5,range(0,9,2))]):
    for i,(arm,name) in enumerate(zip(arms,labels)):
        rows=select('type_control' if arm=='CA' else 'matched',arm=arm,cohort=['full','strict_unseen'][j],method='random_forest')
        assert len({r['seed'] for r in rows})==20
        vs=[float(r['expected_tp']) for r in rows]
        y=31+i*21.5
        if not j: text(86,y,name,8.7,'east')
        l=x0+min(vs)*dx
        r=x0+max(vs)*dx
        rule(l,y,r,y,'slate',.7)
        for x in [l,r]: rule(x,y-3,x,y+3,'slate',.6)
        symbol(x0+mean(vs)*dx,y,'o',2.8,'deep','white',.35)
        text(x0+149,y,f'{mean(vs):.2f}',8.9,'east')
    xaxis(x0,x0+ticks[-1]*dx,130,[(x0+v*dx,v) for v in ticks])
    panel(x0+63,155,'ab'[j],['全部记录，前 65 席（条）','排除直接关联后，前 39 席（条）'][j])
save('08-source',165)

# 09. Same ordinate on both panels. Retain the original, unrounded totals.
methods=['history','old','relax','protect']
names=['纯历史排序','保守切换','放宽切换','历史保护']
legend(136,8,'主要名称',0)
legend(219,8,'其他名称',1)
for j,(ms,labs) in enumerate([(['random100','outlier100','service100'],['随机查询','离群代理','服务分层']),(methods,names)]):
    x0=[32,215][j]
    dx=[51,51][j]
    yaxis(x0,22,130,[(130-7.3*i,i) for i in range(0,15,3)])
    rule(x0,130,x0+len(ms)*dx,130)
    if not j: text(6,76,'后段平均命中（条）',8.8,rotate=90)
    for i,(m,s) in enumerate(zip(ms,labs)):
        x=x0+dx*(i+.5)
        r=one('queues',scene='may',subset='full',method=m)
        a,b,t=[float(r[k]) for k in ['major','other','hits']]
        assert abs(a+b-t)<1e-9
        if a: rect(x-12,130-7.3*a,24,7.3*a,'deep','ink')
        rect(x-12,130-7.3*t,24,7.3*b,'light','ink')
        text(x,123-7.3*t,f'{t:.2f}',8.8)
        text(x,141,s,8.5)
    panel(x0+len(ms)*dx/2,159,'ab'[j],['查询策略，RF（100 棵树）','排序策略，RF（80 棵树）'][j])
save('09-feedback',169)

# 10. Ties occupy vertical stacks only. Nothing moves along the hits axis.
runs=[[int(r['hits']) for r in select('queue_runs',scene='may',subset='full',method=m)] for m in methods]
high=max(map(max,runs))
dx=294/high
symbol(141,8,'o',1.5,'middle','none')
text(148,8,'单次运行',8.7,'west')
symbol(212,8,'d',3.3,'copper','none')
text(219,8,'30 次均值',8.7,'west')
text(400,8,'均值',8.5)
for i,(s,vs) in enumerate(zip(names,runs)):
    y=[52,111,141,162][i]
    text(54,y,s,8.9,'east')
    assert len(vs)==30
    m=mean(vs)
    for v,n in Counter(vs).items():
        for k in range(n):
            offset=(k-(n-1)/2)*[2.08,2.35,2.95,2.95][i]
            # Leave a symmetric gap when the sample mean coincides with a stack.
            if abs(v-m)<1e-8: offset += 3.9 if offset>0 else -3.9
            symbol(70+dx*v,y+offset,'o',[.93,1.03,1.28,1.28][i],'middle','none')
    assert abs(m-float(one('queues',scene='may',subset='full',method=methods[i])['hits']))<1e-9
    symbol(70+dx*m,y,'d',3.0,'copper','white',.45)
    text(400,y,f'{m:.2f}',9.4)
    if i<3: rule(63,[88.5,132.8,149.5][i],417,[88.5,132.8,149.5][i],'light',.44)
xaxis(65,369,175,[(70+dx*v,v) for v in range(0,high+1,2)])
text(217,200,'RF（80 棵树）后段命中数（条）',9.2)
save('10-distribution',208)

# 11. Early and late allocations are shown on a common baseline per month.
legend(119,8,'前期查询直接命中',0)
legend(236,8,'后期复核命中',1)
for j,(m,x0,dx,ticks) in enumerate([('may',78,10.3,[0,3,6,9,12]),('apr',260,2.55,[0,10,20,30,40,50])]):
    r=one('queues',scene=m,subset='cost',method='protect')
    for i,(s,k) in enumerate(zip(['全留后期','查询后沿用历史','查询后历史保护'],['hold100','no_refit','combined'])):
        v=float(r[k])
        early=float(r['direct']) if i else 0
        y=37+i*31
        if j==0: text(71,y,s,8.8,'east')
        if early: rect(x0,y-5.5,dx*early,11,'deep','ink')
        rect(x0+dx*early,y-5.5,dx*(v-early),11,'light','ink')
        text(x0+153,y,f'{v:.2f}',9,'east')
    rule(x0,22,x0,116)
    xaxis(x0,x0+dx*ticks[-1],116,[(x0+dx*t,t) for t in ticks])
    panel(x0+62,143,'ab'[j],['五月跨日平均命中（条）','四月跨日平均命中（条）'][j])
save('11-budget',152)

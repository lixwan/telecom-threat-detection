"""Audit the typeset document and export vector plates and proof pages."""
from pathlib import Path
import argparse, hashlib, json, re, unicodedata
import fitz

parser=argparse.ArgumentParser()
parser.add_argument('--sync-markdown',action='store_true',help='Export the figures as the report PNGs')
options=parser.parse_args()

def norm(s):
    return re.sub(r'\s|•','',unicodedata.normalize('NFKC',s)).replace('−','-')

def math_text(match):
    # Linear reading order produced by XeTeX and MuPDF for this manuscript.
    s=match[0].strip('$')
    names={'in':'∈','phi':'φ','tau':'τ','hat':'ˆ','ge':'≥','sum':'∑','bar':'̄',
           'Delta':'∆','leq':'≤','sqrt':'√','lfloor':'⌊','rfloor':'⌋',
           'ln':'ln','log':'log','max':'max','mathbf':'','mathrm':'','text':'',
           'qquad':'','left':'','right':'','frac':''}
    s=re.sub(r'\\([A-Za-z]+)',lambda m:names[m[1]],s)
    s=re.sub(r'(?<!\\)[{}_]|\\[,!]','',s)
    return s.replace('\\','')

source=Path('../report.md').read_bytes()
sha=hashlib.sha256(source).hexdigest()
assert Path('content.tex').read_text().splitlines()[1]=='% SHA256: '+sha, 'Run make rebuild after editing report.md'
sections=re.findall(r'^#{2,3} (?:附录 )?([A-C0-9]+(?:\.\d+)?)',source.decode(),re.M)
title,md=source.decode().split('\n',1)
title=title[2:]
images=re.findall(r'^!\[[^\n]*\]\((figures/[^)]+\.png)\)$',md,re.M)
md=re.sub(r'^!\[.*|^\|---.*|^- ','',md,flags=re.M)
md=re.sub(r'^## (\d+)\. ',r'\1',md,flags=re.M)
md=re.sub(r'\$\$[^$]*\$\$|\$[^$]*\$',math_text,md)
md=norm(re.sub(r'[*#|]','',md.replace(chr(96),'')))

doc=fitz.open('../report.pdf')
plates=fitz.open('../figures.pdf')
assert doc.metadata['title']==title and title in norm(doc[0].get_text())
assert len(plates)==len(images)==12
links=[item for p in doc for item in p.get_links()]
assert all(item.get('page',-1) in range(len(doc)) for item in links)
def embedded(document):
    return {font[3].split('+')[-1].replace('-Identity-H','') for p in document for font in p.get_fonts() if font[2]=='Type0'}

fonts=sorted(embedded(doc))
assert {'FandolKai-Regular','FandolHei-Regular','FandolSong-Regular','FandolSong-Bold',
        'TeXGyreTermes-Regular','TeXGyreTermes-Bold'} <= set(fonts)
assert 'TeXGyreTermes-Regular' in embedded(plates)
assert all(not p.get_images() and '??' not in p.get_text() for p in doc)
aux=Path('build/main.aux').read_text()
labels=re.findall(r'\\newlabel\{(fig|tab|sec):([^}]+)\}\{\{([^}]*)\}\{(\d+)\}',aux)
assert all(k==v for _,k,v,_ in labels)
assert [sum(t==kind for t,_,_,_ in labels) for kind in ['fig','tab','sec']]==[11,42,len(sections)]
assert [k for kind,k,_,_ in labels if kind=="sec"]==sections
assert len(re.findall(r'\\bibcite\{ref[1-8]\}',aux))==8
offset=next(p.number for p in doc if norm(p.get_text()).startswith('计算机网络课程研究报告摘要'))
body=[p.get_text().splitlines()[1:-1] for p in list(doc)[offset:]]
pdf=norm(''.join(''.join(lines) for lines in body))
pages={'cover':0,'contents':1}
for tag,anchor in [('recommendations','追求最高精度'),('conclusion','开展前瞻性验证')]:
    pages[tag]=next(p.number for p in doc if anchor in norm(p.get_text()))
def check_plate(p):
    assert not p.get_images()
    spans=[s for b in p.get_text('dict')['blocks'] for l in b.get('lines',[]) for s in l['spans'] if s['text'].strip()]
    for idx,span in enumerate(spans):
        box=fitz.Rect(span['bbox'])
        assert p.rect.contains(box),(p.number,box,span['text'])
        for prev in spans[:idx]:
            prior=fitz.Rect(prev['bbox'])
            inter=prior & box
            assert inter.get_area()<=.15*min(prior.get_area(),box.get_area()), (p.number,prev['text'],span['text'])
for i,p in enumerate(plates):
    check_plate(p)
    fig=norm(p.get_text())
    assert fig in pdf, f'Figure {i} was not found'
    assert not re.search(r'(?<![A-Za-z])F[02]|F1\s*档|PLE32|RF80|RF100',p.get_text())
    pdf=pdf.replace(fig,'',1)
    path,=Path('figures').glob(f'{i:02d}-*.tex')
    assert images[i]==path.with_suffix('.png').as_posix(), (i,images[i])
    if i==0:
        pages['workflow']=next(p.number for p in doc if '端到端研究流程' in norm(p.get_text()))
    else:
        number=offset+int(next(n for kind,k,v,n in labels if kind=='fig' and k==str(i)))-1
        pages[path.stem]=number
if pdf!=md:
    i=next((i for i,(a,b) in enumerate(zip(pdf,md)) if a!=b), min(len(pdf),len(md)))
    raise SystemExit(f'Text differs at {i}\nPDF ...{pdf[i-30:i+50]}\nMD  ...{md[i-30:i+50]}')
for k in ['A3','A15','B1','C2','C8','C12']:
    pages['appendix-'+k]=offset+int(next(n for kind,u,v,n in labels if kind=='tab' and u==k))-1
review=Path('build/review')
review.mkdir(exist_ok=True)
for name,num in pages.items():
    doc[num].get_pixmap(dpi=160).save(review/(name+'.png'))
data=Path('../../experiments/results')
manifest=json.loads((data/'manifest.json').read_text())
for file,meta in manifest.items():
    assert hashlib.sha256((data/file).read_bytes()).hexdigest()==meta['sha256'], file
# Publish only after the document, references, plate order and data have passed.
for page,relative in zip(plates,images):
    png=Path('..')/relative
    rendered=page.get_pixmap(dpi=504,alpha=False)
    if options.sync_markdown:
        png.parent.mkdir(exist_ok=True)
        rendered.save(png)
    saved=fitz.Pixmap(str(png))
    assert saved.irect==rendered.irect and saved.digest==rendered.digest, f'{png} differs from figures.pdf. Run make rebuild.'
summary=[f'原稿 SHA-256  {sha}',f'PDF 共 {len(doc)} 页，图中及正文无栅格图像。',
         f'对照定稿通过。规范化后的正文、表格、题注和文献共 {len(md):,} 个字符，顺序及内容一致。',
         f'核对 42 张表、11 个原图编号、{len(sections)} 个章节标签、8 条参考文献和 1 张无编号流程图。',
         f'实验数据共 {len(manifest)} 份，SHA-256 校验通过。','逐图核验 12 幅矢量图与正文配图的文字一致，西文采用 TeX Gyre Termes。',
         'Markdown 引用的 12 张 PNG 均与矢量图集按 504 dpi 渲染的结果逐像素一致。','',
         f'已检查 {len(links)} 个内部链接。', '已嵌入的中西文字体','、'.join(fonts),'','渲染文件与 PDF 物理页码']+[f'{k}.png  {v+1}' for k,v in pages.items()]
(review/'checks.txt').write_text('\n'.join(summary)+'\n')
print('\n'.join(summary[:7]))

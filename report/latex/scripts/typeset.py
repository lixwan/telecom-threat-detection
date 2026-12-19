"""Lossless markup conversion for the Markdown, including its original numbering."""
from pathlib import Path
import re,hashlib

root=Path(__file__).resolve().parents[1]
source=(root.parent/'report.md').read_bytes()
blocks=source.decode().strip().split('\n\n')
assert blocks.pop(0)[2:] in (root/'cover.tex').read_text()
out=['% Generated from ../report.md by scripts/typeset.py', '% SHA256: ' + hashlib.sha256(source).hexdigest()]
emit=out.append
def plain(s):
    s=s.replace(chr(96),'')
    for k,v in [('√r',r'$\sqrt{r}$'),('→',r'$\rightarrow$'),('≤',r'$\leq$'),('μ',r'$\mu$'),('²',r'$^{2}$'),('±',r'$\pm$'),('×',r'$\times$'),('%',r'\%')]:
        s=s.replace(k,v)
    s=re.sub(r'\[([1-8])\]',r'\\citep{ref\1}',s)
    s=re.sub(r'(?<!原论文)(?<!原文)(表|图) ([A-C]?[0-9]+)',lambda m:m[1]+'~'+r'\ref{'+('tab' if m[1]=='表' else 'fig')+':'+m[2]+'}',s)
    s=re.sub(r'(附录|第) ([A-C0-9](?:\.\d+)?)(?!\d)((?: [章节])?)',lambda m:m[1]+r'~\ref{sec:'+m[2]+'}'+m[3].replace(' ','~'),s)
    return s

def tex(s):
    items=re.split(r'(\$[^$]*\$)',s)
    result=''.join(p if i%2 else plain(p) for i,p in enumerate(items))
    return re.sub(r'\*\*(.*?)\*\*',r'\\textbf{\1}',result)

def figure(name,n,title):
    emit(r'\begin{displayblock}')
    emit(r'\plotfile{'+name+'}')
    if n:
        emit(r'\captionof{figure}{'+tex(title)+r'}\label{fig:'+n+'}')
    else:
        emit(r'\captionof*{figure}{'+title+'}')
    emit(r'\end{displayblock}')

def head(s,n):
    if n in ['5','6'] and ' ' in s:
        s='|'.join(s.rsplit(' ',1))
    if n in ['7','C6'] and '(' in s: s=s.replace('(','|(')
    if n=='C2':
        s=s.replace('标准差','|标准差')
    if n=='C8':
        for a,b in [('全留后期','全留后期|'),('查询直接','查询|直接'),('沿用','|沿用'),('复核命中','复核|命中'),('两段合计','两段|合计')]:
            s=s.replace(a,b)
    if n=='C9': s=s.replace('离群 RF','离群 RF|')
    v=tex(s)
    if '|' in v: v=r'\shortstack{'+v.replace('|',r'\\[1.5pt]')+'}'
    return r'\thcell{'+v+'}'

def table(n,title,raw,note):
    headers,alignment,*rows=[row.strip('|').split('|') for row in raw.splitlines()]
    assert all(len(row)==len(headers) for row in rows)
    cols=''.join('r' if c.endswith(':') else 'l' for c in alignment)
    size,base,sep=10,14,4
    gaps={'5':[4,6],'7':[3],'10':[3],'C1':list(range(4,28,4)),'C2':[6],'C3':[4,8,12,16,20],'C6':[1,4],'C7':[5,10],'C8':[5,10,15]}.get(n,[])
    textcols={'2':'lcL{.785\\linewidth}','3':'lL{.26\\linewidth}L{.55\\linewidth}',
              '4':'llL{.51\\linewidth}','B1':'lL{.305\\linewidth}L{.44\\linewidth}'}
    if n in textcols:
        cols=textcols[n]
        size,base,sep=9.6,13,4
    if n=='A1': size,base,sep=9,16,3
    if n.startswith('A') and int(n[1:])>=3:
        num=int(n[1:])
        if num%2:
            gaps=[6,13]
            if num!=3: emit(r'\clearpage')
        size,base,sep=9.5,16.7,3
    if n in ['5','6','7','C2','C3','C6','C7','C8','C9']:
        size,base,sep=9.6,13.3,3.1
    if n in ['C1','C8']: base=14.4
    if n in ['C2','C3']: base=11.8
    if n in ['8','9','C5']: sep=12
    if n in ['5','6','7','C2','C6','C8','C9']: sep=4.4
    if n in ['C4','C5']: size,base,sep=10.5,18,11
    if n=='B1': gaps=list(range(1,7))
    if n=='3': gaps=list(range(1,5))
    emit(r'\begin{displayblock}')
    if n=='C2': emit(r'\captionsetup{font=footnotesize}')
    emit(r'\captionof{table}{'+tex(title)+r'}\label{tab:'+n+'}')
    emit(fr'\fontsize{{{size}}}{{{base}}}\selectfont\setlength{{\tabcolsep}}{{{sep}pt}}\renewcommand{{\arraystretch}}{{1.03}}')
    emit(r'\begin{adjustbox}{max width=\linewidth}')
    emit(r'\begin{tabular}{@{}'+cols+r'@{}}\toprule')
    emit(' & '.join(head(s,n) for s in headers)+r' \\\midrule')
    for i,row in enumerate(rows):
        if i in gaps: emit(r'\addlinespace[3pt]')
        if n=='3':
            row=[re.sub(r'(\([^)]*\)|\d+ 条)',r'\\mbox{\1}',s) for s in row]
        emit(' & '.join(tex(s) for s in row)+r' \\')
    emit(r'\bottomrule\end{tabular}\end{adjustbox}')
    if note: emit(r'\tabnote{'+tex(note[1:-1])+'}')
    emit(r'\end{displayblock}')

while blocks:
    b=blocks.pop(0).strip()
    if not b: continue
    if b=='## 摘要':
        emit(r'\begin{abstract}')
    elif b.startswith('**关键词**'):
        emit(r'\noindent\textbf{关键词}\quad '+tex(b.split('　')[1]))
        emit(r'\end{abstract}\clearpage')
    elif b=='## 参考文献':
        emit(r'\clearpage\begin{thebibliography}{8}\raggedright')
        for i in range(1,9):
            ref=blocks.pop(0)
            assert ref.startswith(f'[{i}] ')
            emit(fr'\bibitem{{ref{i}}} '+tex(ref[4:]))
        emit(r'\end{thebibliography}')
    elif b.startswith('## 附录'):
        a,t=b[6:].split('　')
        if a=='A':emit(r'\startappendices')
        emit(r'\clearpage\setcounter{table}{0}\section{'+t+r'}\label{sec:'+a+'}')
    elif b.startswith('## '):
        a,t=b[3:].split('. ',1)
        if a=='7': emit(r'\clearpage')
        emit(r'\Needspace{6\baselineskip}\section{'+t+r'}\label{sec:'+a+'}')
    elif b.startswith('### '):
        a,t=b[4:].split(' ',1)
        if a in ['C.2','C.3','C.4','C.5','C.6']: emit(r'\clearpage')
        emit(r'\Needspace{5\baselineskip}\subsection{'+tex(t)+r'}\label{sec:'+a+'}')
    elif b.startswith('**表 '):
        n,title=b[4:-2].split('　')
        raw=blocks.pop(0)
        note=blocks.pop(0) if blocks and blocks[0].startswith('*注') else ''
        table(n,title,raw,note)
    elif b.startswith('!['):
        name=b.split('figures/')[1].split('.')[0]
        caption=blocks.pop(0)
        assert caption.startswith('*') and caption.endswith('*')
        if name=='00-workflow':
            assert blocks[0].startswith('## 2. ')
            n,title=None,caption[1:-1]
        else:
            assert caption.startswith('*图 ')
            n,title=caption[3:-1].split('　')
            assert int(name[:2])==int(n)
        figure(name,n,title)
    elif b.startswith('$$'):
        emit(r'\['+b[2:-2].strip()+r'\]')
    elif re.match(r'(?:[-*]|\d+\.) ',b):
        typ='enumerate' if b[0].isdigit() else 'itemize'
        emit(r'\begin{'+typ+'}')
        for item in b.splitlines():
            emit(r'\item '+tex(item.split(' ',1)[1])+r'\par')
        emit(r'\end{'+typ+'}')
    else:
        assert not b.startswith(('|','#','!','*注','*图'))
        if b.startswith(('为全面检验模型','由于同一会话或重复触发','尽管平均命中')):
            emit(r'\Needspace{7\baselineskip}')
        emit(tex(b)+r'\par')
content='\n'.join(out)+'\n'
assert content.count(r'\plotfile{00-workflow}')==1
assert content.count(r'\label{tab:')==42 and content.count(r'\label{fig:')==11
assert content.count(r'\bibitem')==8 and content.count(r'\subsection{')==source.decode().count("\n### ")
(root/'content.tex').write_text(content)

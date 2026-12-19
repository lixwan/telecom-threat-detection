"""XeLaTeX until references converge. Run inside the project root."""
from pathlib import Path
import os, re, shutil, subprocess

# Keep repeated builds reproducible on the same TeX distribution.
os.environ.setdefault("SOURCE_DATE_EPOCH", "1796083200")
os.environ["FORCE_SOURCE_DATE"] = "1"  # Also fix the timestamp in XeTeX's Creator field.

build = Path('build')
build.mkdir(exist_ok=True)
def run(job):
    cmd = ['xelatex','-halt-on-error','-file-line-error','-interaction=nonstopmode',
           '-output-directory=build',job+'.tex']
    print(' '.join(cmd), flush=True)
    with (build/(job+'.stdout')).open('wb') as f:
        result = subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
    stdout=(build/(job+'.stdout')).read_text(errors='replace')
    if result.returncode:
        raise SystemExit(stdout[-2000:])
    return (build/(job+'.log')).read_text(errors='replace')+'\n'+stdout

def check(log):
    bad=re.findall(r'^.*(?:Warning:|Overfull |Underfull |Missing character:|^! |Error:|xdvipdfmx:warning).*$',log,re.M|re.I)
    if bad: raise SystemExit('\n'.join(dict.fromkeys(bad)))

check(run('plates'))
previous = None
for i in range(5):
    log=run('main')
    current=[(build/('main.'+s)).read_bytes() for s in ['aux','out','toc']]
    if i>=2 and current==previous and 'Rerun to get' not in log:
        break
    previous=current
else:
    raise SystemExit('Cross-references did not converge')
check(log)
for artifact in ('main.pdf','plates.pdf'):
    shutil.copyfile(build/artifact,Path('..')/('report.pdf' if artifact=='main.pdf' else 'figures.pdf'))
print('report.pdf ready. XeLaTeX passes:',i+1)

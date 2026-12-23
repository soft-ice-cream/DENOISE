"""Post-summary sensitivity only, no model, signal generation or identification."""
from pathlib import Path
import numpy as np
import csv,hashlib,json
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
root=Path(__file__).resolve().parent/'artifacts'
dest=root/'robustness'
dest.mkdir()
src=root/'summary'
f=src/'parents.csv'
assert sha(f)==json.loads((src/'OK.json').read_text())['files']['parents.csv']
with f.open() as fh:allrows=list(csv.DictReader(fh))
rows=[a for a in allrows if a['noise']=='DL']
assert len(rows)==512*4
def table(file,rows):
    with (dest/file).open('w',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def get(k,f):
    r=[v for v in rows if v['method']==k]
    assert [v['id'] for v in r]==[f'271701-{s}-{i:03}' for s in range(1,5) for i in range(128)]
    return np.array([float(v[f]) for v in r])
summary=[];pair=[];strata=[]
rng=np.random.default_rng(271704)
w=[rng.multinomial(128,np.ones(128)/128,10000)/128 for _ in range(4)]
for field in ['f1','frf','local','e_all','e_valid_band']:
    v={k:get(k,field) for k in ['raw','P1','CC','F']}
    for k,a in v.items():
        summary.append(dict(method=k,metric=field,mean=a.mean(),median=np.median(a),
            q10=np.quantile(a,.10),q90=np.quantile(a,.90),maximum=a.max(),
            share_top5=np.sort(a)[-5:].sum()/a.sum()))
    for k in ['P1','CC']:
        d=v['F']-v[k]
        u=d if field=='f1' else -d
        pair.append(dict(reference=k,metric=field,delta=d.mean(),paired_median=np.median(d),
                    better=int((u>0).sum()),tie=int((u==0).sum()),worse=int((u<0).sum()),
                    min_leave_one=(d.sum()-d.max())/511,max_leave_one=(d.sum()-d.min())/511))
        for i in range(4):
            a=d[128*i:128*(i+1)];lo,hi=np.quantile(w[i]@a,[.025,.975])
            strata.append(dict(reference=k,metric=field,st=i+1,delta=a.mean(),lo=lo,hi=hi))
table('distribution.csv',summary)
table('sensitivity.csv',pair)
table('tiers.csv',strata)
(dest/'OK.json').write_text(json.dumps(dict(source=sha(f),code=sha(Path(__file__)),files={p.name:sha(p) for p in dest.glob('*.csv')}),indent=1))
print('Done',len(rows))
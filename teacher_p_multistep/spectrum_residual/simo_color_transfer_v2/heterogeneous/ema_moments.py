"""Post-analysis on already frozen probes. Do not select or apply a new gain."""
from crio import rows,verify,write_ok,sha,tab
import numpy as np
from pathlib import Path
import sys
D=Path(__file__).resolve().parent/'artifacts'
src=D/'emarisk'
a=verify(src)
p={(x['metric'],x['spectrum'],x['probe']):x for x in rows(src/'tests.csv')}
output=[]
for met in ('Q','FRF'):
    for sp,name,plus,minus,v in [('W','U','U_longer','U_shorter',1/32),('W','MU','MU_longer','MU_shorter',1/32),
                                  ('R','M','M_longer','M_shorter',1/32),('R','M_orth','extra_more','extra_less',.25)]:
        g,h=p[met,sp,plus],p[met,sp,minus]
        lo=(float(g['lo'])-float(h['hi']))/(4*v)
        hi=(float(g['hi'])-float(h['lo']))/(4*v)
        a0=(float(g['mean'])-float(h['mean']))/(4*v)
        b0=-(float(g['mean'])+float(h['mean']))/(2*v*v)
        blo=-(float(g['hi'])+float(h['hi']))/(2*v*v)
        bhi=-(float(g['lo'])+float(h['lo']))/(2*v*v)
        assert lo<=a0<=hi and 0<blo<=b0<=bhi
        assert abs(a0-float(g['projection']))<1.e-10 and abs(b0-float(h['length2']))<1.e-9
        output.append(dict(metric=met,spectrum=sp,direction=name,moment=a0,a_low=lo,a_high=hi,
            length2=b0,b_low=blo,b_high=bhi,max_gain_descriptive=a0*a0/b0,
            lower=max(0.,lo,-hi)**2/bhi,upper=max(hi*hi,lo*lo)/blo))
q=rows(src/'two_stream.csv')
tables=[]
rng=np.random.default_rng(275074)
# Each parent has two perturbations. Keep mechanical class, impact position and noise level balanced.
indices=np.hstack([rng.choice(np.arange(48)[b::16],(8000,3),replace=True) for b in range(16)])
for metric,spec,first,second in [('Q','W','U','MU'),('FRF','W','U','MU'),('Q','R','MU','M'),('FRF','R','MU','M')]:
    block=[r for r in q if r['metric']==metric and r['spectrum']==spec]
    def take(m,f):
        z={int(r['id']):float(r[f]) for r in block if r['method']==m}
        assert len(z)==48
        return np.array([z[i] for i in range(100,148)])
    parts=[]
    for col in ('risk','bias_cross','noise_variance'):
        delta=take(first,col)-take(second,col);parts.append(delta)
        low,high=np.percentile(delta[indices].mean(axis=1),[2.5,97.5])
        tables.append(dict(metric=metric,spectrum=spec,first=first,second=second,term=col,
                 mean=delta.mean(),low=low,high=high,wins=int((delta>0).sum())))
    assert max(abs(parts[0]-parts[1]-parts[2]))<1.e-10
out=D/sys.argv[1]
tab(out/'moments.csv',output);tab(out/'components.csv',tables)
write_ok(out,nfe=0,updates=0,reference=sha(src/'OK.json'),script=sha(Path(__file__)),posthoc_seed=275074)

"""Verify the frequency operators and the frozen parent before new inference."""
from directions import *
from crio import rows,sha,write_ok,verify,save,tab
from pathlib import Path
from ema_effects import parts
from collections import defaultdict
import sys
base=Path(__file__).resolve().parent
old=base.parent/'artifacts'
out=base/'artifacts'/sys.argv[1]
audit=controls()
prior=verify(old/'emaclose')
assert prior['updates']==0 and prior['paired_count']==10368
verify(old/'emaresults');verify(old/'E00')
seen=[]
with np.load(old/'E00/cases.npz',allow_pickle=False) as q:
    for i in range(4):
        for j in range(2):
            k=f'p{i}q{j}_'
            ix=q[k+'bins']
            H=lambda n:np.fft.rfft(q[k+n])[:,ix]/q[k+'force'][ix]
            U=H('MU');M=H('M');X=H('clean')
            b,e=variants(U,M);terms=score_terms(X,U,M)
            for arm,y in b.items():
                s=geometry(X,y)
                if arm in ('MU','M'):
                    prev=next(r for r in rows(old/'E00/metrics.csv') if int(r['id'])==i and int(r['drive'])==j and r['method']==arm and r['n']=='1' and r['spectrum']=='R' and r['db']=='0')
                    assert abs(s['rel']-float(prev['rel_frf']))<1e-10
                seen.append(dict(id=i,drive=j,method=arm,**s,**terms,**e))
            assert abs(geometry(X,U)['dir_energy']-geometry(X,b['Norm'])['dir_energy'])<1.e-11
tab(out/'sealed.csv',seen)
past=[]
for n in range(6):
    p=old/f'F{n:02d}';verify(p)
    def keep(r):
        return r['layout']=='multi_ref' and r['method'] in ('M','MU') and r['N']=='2' and r['spectrum'] not in ('native','W')
    def key(r):return (r['case'],r['spectrum'],int(r['db']),int(r['holdout']))
    f=defaultdict(dict);g=defaultdict(dict)
    for r in rows(p/'single_pairs.csv'):
        if keep(r):f[key(r)][r['method']]=tuple(int(r[t]) for t in ('refs','reported','matched','joint'))
    for r in rows(p/'links.csv'):
        if keep(r):g[key(r),r['method']][int(r['target'])]=int(float(r['mac'])>=.8)
    for (name,sp,db,h),d in f.items():
        k=(name,sp,db,h)
        w=parts(d['M'],d['MU'],g[k,'M'],g[k,'MU'])
        past.append(dict(case=name,spectrum=sp,db=db,holdout=h,**w))
assert len(past)==108 and sum(v['mac_up'] for v in past)==37 and sum(v['mac_down'] for v in past)==58
assert abs(np.mean([v['total_pp'] for v in past])+2.749159274515985)<1.e-9
tab(out/'old_pairs.csv',past)
save(out/'check.json',audit)
write_ok(out,updates=0,nfe=0,old=sha(old/'emaclose/OK.json'),contract=sha(base/'DESIGN.md'),
         operator=sha(base/'directions.py'),script=sha(Path(__file__)),cached=len(seen),pairs=len(past))

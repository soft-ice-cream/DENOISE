"""Reconcile data identity, numerical checks and accounting. No new inference."""
from crio import rows,verify,tab,sha,write_ok,read,save,TEACHER
from collections import Counter
from pathlib import Path
import csv,sys,numpy as np
A=Path(__file__).resolve().parent
D=A/'artifacts';repo=A.parents[3];out=D/sys.argv[1]
names=['readable','emacheck','emareal','emadelta','emapair','emarisk','emamoments','emaresults','emagallery']
names += [f'{k}{i:02d}' for k,n in [('F',6),('E',12),('O',6)] for i in range(n)]
ledger=[];index=[];obs=[];seen={};head=set();parents=set()
for key in names:
    here=D/key; z=verify(here)
    if isinstance(z.get('source'),dict):
        for path,h in z['source'].items():
            assert sha(repo/path)==h,path
            seen[path]=h
    assert z['updates']==0
    if z['nfe']:
        assert z['teacher']==TEACHER
        head.add(z['bs'])
    if key.startswith('E'):
        for p in rows(here/'data.csv'):
            parents.add(int(p['id']))
            obs.append(p['clean'])
    if key=='emarisk':
        a=rows(here/'cases.csv')
        assert len(set(x['clean'] for x in a))==48
        assert set(range(100,148))==set(int(x['id']) for x in a)
        obs+=sorted(set(x['clean'] for x in a))
    if key in ['emapair','emareal','emaresults']:
        p={'emapair':'O','emareal':'F','emaresults':'E'}[key]
        assert sum(verify(D/n)['nfe'] for n in names if n[0]==p)==z['upstream_nfe']
    for path,h in z['files'].items():
        index.append(dict(file=key+'/'+path,bytes=(here/path).stat().st_size,sha256=h))
    origin=(here/'source.txt').read_text().strip().split()
    ledger.append(dict(group=key,identifier=sha(here/'OK.json'),files=len(z['files']),windows=z['nfe'],
                       triggered=origin[0],run=origin[1],checkout=origin[2]))
assert set(range(48))==parents and len(obs)==len(set(obs))==144
assert head=={'28a6193c4018206eb5432ed5bd81e8ed9801b61b6689f645cf4099c02a88a1d2'}
checks=[('readable','script','readable_gallery'),('emagallery','script','ema_examples'),('emaresults','script','ema_array_stats'),
         ('emamoments','script','ema_moments'),('emareal','source','ema_real_stats'),
         ('emadelta','source','ema_effects'),('emapair','source','ema_gls_stats')]
for n,field,file in checks:
    assert read(D/n/'OK.json')[field]==sha(A/(file+'.py')),n
m=read(D/'emaresults/verification.json')
assert m['scores']==12384 and m['truth_rows']==92880
for row in rows(D/'emaresults/coverage.csv'):
    if row['group']=='all':
        assert [int(row[t]) for t in ('all_poles','weak','strong','veryweak','close','proportional')]==[4320,1002,3276,42,1008,2160]
        assert sum(int(row[t]) for t in ['miss','invalid','usable'])==2160
assert sum(r['windows'] for r in ledger)==474048
def evaluate(array):
    m={(v['group'],v['arm']):v for v in rows(D/'emaresults/summary.csv')}
    v=[]
    for i in range(12):
        for r in rows(D/f'E{i:02d}'/'metrics.csv'):
            if r['spectrum'] not in ('W','native') and r['method']+r['n']==array:v.append(r)
    assert len(v)==576
    for fld in ['joint_f1','f1','drive_frf','rel_frf']:
        val=np.mean([float(r[fld]) for r in v])
        assert abs(val-float(m['all',array][fld]))<1.e-10
    for fld,col,den in [('weak','weak_success','weak_n'),('close','close_both','close_n')]:
        val=sum(int(t[col]) for t in v)/sum(int(t[den]) for t in v)
        assert abs(val-float(m['all',array][fld]))<1.e-10
for a in ['raw1','MU1','M1','S1','SU1','Wjoint1','Wpool1','raw20']:evaluate(a)
assert verify(D/'emagallery')['figures']==128
from ema_recheck import audit
audit(D,out)
for fname in ['ema_verify.py','ema_recheck.py']:
    seen[str((A/fname).relative_to(repo))]=sha(A/fname)
tab(out/'manifest.csv',index);tab(out/'execution.csv',ledger)
save(out/'code.json',seen)
save(out/'counts.json',dict(tasks=len(ledger),files=len(index),sources=len(seen),windows=sum(r['windows'] for r in ledger),
   validated_parent_count=48,diagnostic_only_parents=48,probes_only=4,clean_identity_checks=len(set(obs)),
   network_updates=0,teacher=TEACHER,spectral=sorted(head),graphs=sum(p['file'].endswith('.png') for p in index),
   runs=dict(Counter(r['run'] for r in ledger))))
write_ok(out,nfe=0,updates=0,script=sha(Path(__file__)),paired_seed=275091,paired_count=10368)

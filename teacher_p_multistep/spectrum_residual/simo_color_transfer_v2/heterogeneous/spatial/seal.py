"""Final regression and file ledger, no model inference and no new field acquisition."""
from verify_common import *
from stable_ties import stable_ties, median_member
from tie_audit import choose,readout,verify_legacy,control,FREQ
from ippt_plscf import mac,stable
from fractions import Fraction
from collections import Counter

import platform
def exact(run):
    v=[Fraction.from_float(z.imag) for z,n in run]
    f=sorted(v);med=(f[(len(f)-1)//2]+f[len(f)//2])/2
    return run[min(range(len(v)),key=lambda j:abs(v[j]-med))]
reg=[];rng=np.random.default_rng(276231)
for n in range(3,14):
    for j in range(200):
        f=rng.uniform(160,1200)+rng.normal(size=n)
        if j%4==0:f[::3]=f[0]
        run=[(complex(-1.-a,b),16+4*a) for a,b in enumerate(f)]
        target=exact(run)
        assert target==median_member(run)==choose(run,'ties')
        reg.append((n,int(target!=choose(run,'legacy'))))
assert control()>0
def signal():
    f=FREQ[:,None];s=2j*np.pi*f
    freqs=rng.uniform(210.,1150.,size=8)
    alpha=2*np.pi*freqs*rng.uniform(.003,.019,size=8)
    c=2j*np.pi*freqs-alpha
    mat=rng.normal(size=(8,4,1))*rng.normal(size=(8,1,3))
    x=np.einsum('bk,kio->iob',(1/(s-c)+1/(s-c.conj())),mat)
    return x
def rank_signature(m):
    return [(z['orders'],z['order']) for z in m]
def equal(q,r):
    assert rank_signature(q)==rank_signature(r)
    for a,b in zip(q,r,strict=True):
        for k in ('z','f','fraction','strength'):assert a[k]==b[k]
        np.testing.assert_array_equal(a['shape'],b['shape'])
def test_inputs():
    records=[]
    for i in range(12):
        x=signal()
        e=rng.normal(size=x.shape)+1j*rng.normal(size=x.shape)
        for db in (0,5):
            x0=x+e/norm(e)*norm(x)*10**(-db/20)
            a=readout(x0);ms=a['ties'][0]
            for scale in (1.,2.,1.0000001):
                y=x0*scale;g=readout(y)
                verify_legacy(y,g['legacy'][0])
                f=stable_ties(y.transpose(2,1,0),FREQ)
                equal(f,g['ties'][0])
                records.append(dict(case=i,db=db,scalar=scale,n=len(f),
                          legacy_shift=int(a['legacy'][2]!=g['legacy'][2]),
                          ties_shift=int(a['ties'][2]!=g['ties'][2]),
                          changed_report=int(rank_signature(ms)!=rank_signature(f)),
                          min_mac=min([mac(p['shape'],q['shape']) for p,q in zip(ms,f)]+[1.])))
    for h,f in [(np.zeros((260,3,4)),FREQ),(np.zeros((261,3,4)),FREQ[::-1]),(np.full((261,3,4),np.nan),FREQ)]:
        try:stable_ties(h,f)
        except ValueError:continue
        raise AssertionError('unvalidated grid, size or values')
    return records
cross=test_inputs()
tab(out/'implementation.csv',cross)
summary=[];catalog=[];total=0;contracts={};workflows={}
for p in sorted(D.iterdir()):
    if not p.is_dir() or p==out:continue
    path=p/'OK.json';assert path.exists()
    meta=verify(p)
    assert meta['updates']==0
    total+=int(meta.get('nfe',0))
    src=meta.get('source',{})
    if isinstance(src,dict):
        for name,h in src.items():
            assert sha(repo/name)==h
            contracts[name]=h
    for name,h in meta['files'].items():catalog.append(dict(path=p.name+'/'+name,bytes=(p/name).stat().st_size,sha256=h))
    catalog.append(dict(path=p.name+'/OK.json',bytes=path.stat().st_size,sha256=sha(path)))
    run=(p/'source.txt').read_text().split()
    assert len(run)==3
    summary.append(dict(stage=p.name,source=run[0],run=run[1],checkout=run[2],nfe=meta.get('nfe',0),
           count=len(meta['files']),sha256=sha(path)))
assert total==147456 and len(summary)==30
for f in A.glob('*.py'):contracts[str(f.relative_to(repo))]=sha(f)
for f in (repo/'.github/workflows').glob('audit-spectrum-simoc2-vec*.yml'):
    workflows[f.name]=sha(f)
assert len(workflows)==10,len(workflows)
tab(out/'ledger.csv',catalog)
tab(out/'runs.csv',summary)
save(out/'source.json',contracts);save(out/'workflows.json',workflows)
v=D/'vecstable'
def stats(r):
    return {k:sum(int(x[k]) for x in r) for k in ('n','chain_changed','representative_changed','n_changed','decision_changed','f1_changed','aligned_swaps','other_chain','same_selection')}
res=[]
for method,kind in product(('legacy','ties'),('binary','decimal','probe')):
    labels=[r for r in rows(v/'robustness.csv') if r['phase'] in ('AB','C') and r['rule']==method and r['transform']==kind]
    g=stats(labels);assert g['n']==2160
    res.append(dict(rule=method,transform=kind,**g))
    assert g['f1_changed']==g['aligned_swaps']
    if method=='ties' or kind=='binary':assert g['f1_changed']==0
tab(out/'numbers.csv',res)
comps=[]
for phase in ('A','B','AB','C'):
    for band in ('color','W'):
        if phase in ('A','B') and band=='W':continue
        h=[r for r in rows(v/'by_config.csv') if r['phase']==phase and r['band']==band]
        m={r['method']:{} for r in h}
        for r in h:m[r['method']][r['case']]=r
        for x,y in [('M','MU'),('Norm','M'),('M','Wjoint'),('MU','Wjoint'),('M','raw')]:
            beta=[]
            for mode in ('legacy_legacy','legacy_ties','ties_legacy','ties_ties'):
                t=np.array([num(r[mode])-num(m[y][c][mode]) for c,r in m[x].items()])
                assert len(t)==6
                diff=t.mean()
                check={r['method']:num(r[mode]) for r in rows(v/'f1.csv') if r['phase']==phase and r['band']==band}
                assert abs(diff-(check[x]-check[y]))<1e-9
                comps.append(dict(phase=phase,band=band,rule=mode,first=x,second=y,pp=100*diff,
                           minimum=100*min(t),maximum=100*max(t),**count(t)))
tab(out/'deltas.csv',comps)
account=dict(sample_equivalents=total,updates=0,records=len(catalog),sources=len(contracts),workflows=len(workflows),
             reference_implementations=len(cross),chains=len(reg),legacy_median_disagreements=sum(x[1] for x in reg),
             legacy_swapped=sum(x['legacy_shift'] for x in cross),tied_swapped=sum(x['ties_shift'] for x in cross),
             stable_outputs_changed=sum(x['changed_report'] for x in cross),min_mac=min(x['min_mac'] for x in cross),
             nfe=0,seed=276231,python=platform.python_version(),numpy=np.__version__)
save(out/'audit.json',account)
write_ok(out,**account)

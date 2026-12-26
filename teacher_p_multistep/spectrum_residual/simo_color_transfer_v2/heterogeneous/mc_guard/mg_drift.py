"""P1 only. Estimate the effect of perturbing the calibration, always paired by parent."""
from mg_tables import *
from mg_risks import estimate,contrast,stat,rowcheck
from mg_split import two_sets
CONDS=['L4','L1','Half','Quarter','Cool','Hot','Tilt']

def summary(u,name,dest):
    lookup=estimate(u)
    pairs=[];screen=[];levels=[]
    fields=['panel','kind','db','cal','spectrum','gate']
    assert set(fields)==set(KEYS[:-1])
    for (p,t,d,c,w,g),v in u[u.spectrum.isin(['Color','W'])].groupby(fields):
        assert t=='Added' and c in CONDS and w in ['Color','W'],(p,t,d,c,w,g)
        base=dict(panel=p,kind=t,db=int(d),cal=c,spectrum=w,gate=int(g))
        def arm(m,k=c):return lookup(p,t,d,k,w,g,m)
        for m in sorted(v.method.unique()):
            a=arm(m)
            tag=dict(base,method=m)
            vals=dict(tag)
            for k in ('f1','forecast','weak_recall','risk','wave_nmse','frf'):
                if k in a:vals.update(stat(a[k],k))
            levels.append(vals)
            for n,L in [('raw',c),('Wjoint',c),('MC',c),('A',c),('Guard',c),(m,'L4')]:
                if n==m and L==c:continue
                b=arm(n,L)
                if m in [name,'Guard','A','Wjoint','MC'] or n=='raw':
                    pairs.append(dict(tag,ref=n,ref_cal=L,**contrast(a,b)))
            if g!=3:continue
            if w=='Color' and (d==30 or c!='L4'):
                high=d==30
                ref='raw' if high else m
                cal=c if high else 'L4'
                z=contrast(a,arm(ref,cal))
                bad=rowcheck(z,interval=high,low=not high);pt=rowcheck(z,low=not high)
                screen.append(dict(tag,ref=ref,ref_cal=cal,test='High' if high else 'Low',
                    **z,failed='+'.join(bad),passed=not bad,point_passed=not pt))
    write(dest,'drift_pairs',pairs)
    write(dest,'levels',levels,False)
    gates=write(dest,'screens',screen,False)
    return gates

def consistency(u,dest,parts,tuned):
    prev='mgustats' if tuned else 'mgstats'
    r=csv(OUT/prev/'parents.csv.gz')
    keys=KEYS+UNIT
    sub=u[(u.cal=='L4')&(u.db!=30)].copy()
    # Individual Q shards infer an integer site, panels joined in one CSV infer a string.
    # Count the pre-cast differences, then require the exact same printed identifiers.
    old=sub.merge(r[keys],on=keys,validate='one_to_one')
    print('Overlap before identifier serialization',len(old),len(sub),flush=True)
    for panel in (sub,r):
        print('Site types',panel.groupby('panel').site.apply(lambda c:sorted(set(type(s).__name__ for s in c))).to_dict())
        panel['site']=panel['site'].astype(str)
    v=sub.merge(r,on=keys,suffixes=('','_previous'),validate='one_to_one',how='left',indicator=True)
    missing=v.loc[v['_merge']!='both',keys]
    print('Overlap with identical printed site IDs',len(v)-len(missing),len(sub),flush=True)
    assert len(v)==len(sub) and missing.empty,missing.head().to_dict('records')
    k=['f1','P','J','forecast','frf','modal_frf','wave_nmse']
    gap=(v[k]-v[[c+'_previous' for c in k]].set_axis(k,axis=1)).abs()
    write(dest,'match_gaps',pd.concat([v[keys],gap],axis=1))
    n=load(parts,'calibration')
    keys=['panel','spectrum','cal']
    z=n.groupby(keys,as_index=False).agg(activations=('active','sum'),tests=('active','size'),width=('width','mean'),statistic=('stat','mean'))
    z['rate']=z.activations/z.tests
    write(dest,'activation',z,False)
    dd=two_sets(load(parts,'drive'))
    k0=['panel','db','spectrum','cal']
    ss=grouped(dd,k0,['rms','peak','beta','untouched','protected','active','snr95'])
    write(dest,'exposure',ss,False)
    return dict(maxgap=gap.max().to_dict(),pre_cast_same_type=len(old),cells=len(gap),assignments_changed=int((gap[['P','J']].max(1)>1.e-7).sum()))

def main(task):
    dest=OUT/task
    parts=['S'+p for p in PARTS]
    tuned=verify_stage('mgstats')['needs_head_trial']
    model='Tune' if tuned else 'Guard'
    p0='mgustats' if tuned else 'mgstats'
    checks=verify_stage(p0)
    hashes,led=ledger(parts,dest)
    assert led.inference.eq(140).all() and led.calls.sum()==140*118
    u,s,b=collapse(dest,parts,led)
    print('stress',model,len(led),int(led.scores.sum()),flush=True)
    assert u.cal.nunique()==7 and u.kind.nunique()==1 and u.gate.nunique()==2
    assert u[u.method=='raw'].groupby([k for k in KEYS+UNIT if k!='cal'])[['f1','forecast','frf','wave_nmse']].nunique().max().max()==1
    same=consistency(u,dest,parts,tuned)
    print('replication',same,flush=True)
    gates=summary(u,model,dest)
    z=gates[gates.method==model]
    assert len(z)==3*(7+6*2)
    rpt=dict(model=model,pass_stress=bool(z.passed.all()),failures=int((~z.passed).sum()),
        failures_by_test={k:int((~b.passed).sum()) for k,b in z.groupby('test')},
        primary_tests=len(z),p0=p0,all_p0=read(OUT/p0/'gates.json')['proceed_instrument'],
        opened=False,specimen_requirement='Additional eligibility check; never auto-open based on scores')
    dump(dest/'gates.json',rpt)
    print('P1',rpt,flush=True)
    seal(dest,['mg_stats.py','mg_tables.py','mg_split.py','mg_risks.py','mg_drift.py','DRIFT_PROTOCOL.md'],
        inputs=hashes,p0_sha=sha(OUT/p0/'OK.json'),scores=int(led.scores.sum()),updates=0,conditions=CONDS,
        result=rpt,reproduction=same)
if __name__=='__main__':main(sys.argv[1])

"""Independent input, source, invariance, weak residue, and decision audit. No model calls."""
from statistics_wh import *
def oldrows(pattern,key):
    return pd.concat([load(old/'artifacts'/f'{pattern}{i:02d}',key) for i in range(6)],ignore_index=True)
def identities(t,prev,match,cols):
    a=t.set_index(match)
    b=prev.set_index(match)
    assert a.index.is_unique and b.index.is_unique and len(a)==len(b)
    b=b.loc[a.index]
    assert a.index.equals(b.index)
    res={c:int((a[c]!=b[c]).sum()) for c in cols}
    return dict(observations=len(a),**res)
def matched_rows(t,pr):
    keys='case batch holdout db spectrum method'.split()
    a=t.set_index(keys)
    b=pr.set_index(keys)
    assert a.index.is_unique and b.index.is_unique and len(a)==len(b)
    b=b.loc[a.index]
    assert a.index.equals(b.index)
    return dict(rows=len(a),n_diff=int((a.f1-b.f1).abs().gt(1e-8).sum()),
        max_f1=max(abs(a.f1-b.f1)),max_direct=max(abs(a.direct-b.direct)),max_fc=max(abs(a.forecast-b.forecast)))
def check_sources(x,sc,md):
    checks={}
    old_truss=oldrows('J','keys')
    old_truss=old_truss[old_truss.dataset=='field'].rename(columns={'rep':'hit','identity':'idx'})
    old_frame=load(old/'artifacts'/'xhframe','keys').rename(columns={'rep':'hit','identity':'idx'})
    old_frame['drive']=0
    old_sim=oldrows('H','identity')
    old_sim=old_sim[old_sim.dataset=='sim'].rename(columns={'rep':'hit','identity':'idx'})
    basecols=['Y','K','innovation','raw','Wjoint','MU','M']
    keys='idx drive hit db spectrum'.split()
    for key,t in [('frame',old_frame),('truss',old_truss),('replay',old_sim)]:
        q=identities(x[(x.dataset==key)&(x.domain=='native')],t,keys,basecols)
        print('identity',key,q)
        assert not any(q[u] for u in basecols[:4])
        checks[key]=q
    frame_src=load(old/'artifacts'/'xhframe','source')
    new_src=pd.concat([load(D/f'B{i:02d}','physics') for i in range(4)])
    assert all((new_src.set_index('uid')[a].sort_index()==frame_src.set_index('uid')[b].sort_index()).all()
               for a,b in [('file_sha','file_sha'),('native','response_sha'),('F','force_sha')])
    checks['frame_band']=new_src.band_gap.max()
    for key,pr in [('truss',oldrows('J','scores')),('frame',load(old/'artifacts'/'xhframe','scores'))]:
        t=sc[(sc.dataset==key)&(sc.domain=='native')&sc.method.isin(['raw','Wjoint','MU','M'])]
        q=matched_rows(t,pr[(pr.stage=='base')&(pr.dataset==('field' if key=='truss' else 'frame'))])
        print('old base',key,q)
        checks[key+'_base']=q
    # The old true-pole weak fit used a stacked RHS and a separate solver.
    old_weak=oldrows('H','weak')
    fields='uid mode db spectrum'.split()
    a=md[(md.dataset=='replay')&md.method.isin(['MU','M'])]
    for m in ['MU','M']:
        a0=a[a.method==m].set_index(fields)
        b0=old_weak.set_index(fields).loc[a0.index]
        assert len(a0)==len(b0)==38*8
        checks['max_weak_change_'+m]=abs(1+a0.fixed_bias-b0[m+'_ratio']).max()
        checks['weak_mean_difference_'+m]=(a0.fixed_abs-b0[m+'_abs']).mean()
    assert not set(x[x.dataset=='new'].idx)&set(x[x.dataset=='replay'].idx)
    return checks
def audit_equiv(sc,x):
    checks={}
    assert len(sc)==48*5*2*(10+7*4)+2*16*3*3*(2*12+6*10)+192*84+6*3*3*(30+60)
    assert len(x)==6*3200+6*2336+4*576
    b=x[x.dataset=='boundary']
    f=x[x.dataset=='frame']
    for u,m in [(b,5),(f,2)]:
        G=u.groupby(['uid','tail','idx','drive','hit','db','spectrum'])
        assert G.size().eq(m).all()
        assert G[['noise','innovation','K','base']].nunique().eq(1).all().all()
    for name,v in [('FB','F'),('PB','P'),('PE','F')]:
        def arm(z):return b[b.domain==z].set_index(['uid','tail','drive','hit','db']).nominal
        checks[name+'_db']=abs(arm(name)-arm(v)).max()
        assert checks[name+'_db']<1e-8
    fraw=sc[(sc.method=='raw')&(sc.dataset=='frame')]
    rf=fraw.pivot(index=['uid','batch','holdout','db','spectrum'],columns='domain',values='f1')
    checks['frame_raw_flips']=int((rf.band80-rf.native).abs().gt(1e-9).sum())
    checks['frame_raw_max_gap']=abs(rf.band80-rf.native).max()
    for name in ['frame','truss','replay','new']:
        v=x[x.dataset==name]
        w=v[v.spectrum=='W']
        assert (w.MU==w.M).all() and (w.M==w.G100).all() and (w.G50==w.M).all()
        assert max(abs(v.db-v.nominal))<1.e-8
    assert np.max(abs(b.loc[b.domain.isin(['FB','PE']),'fraction']-.8))<1.e-9
    primary=sc[sc.dataset!='boundary']
    def pick(m):
        return primary[primary.method==m].set_index(rootkeys+['uid','holdout','batch']).sort_index()
    ref=pick('M')
    for key,src in [('M_W','Wjoint'),('M_raw','raw')]:
        q=pick(key);s=pick(src)
        assert q.index.equals(ref.index)
        for j in ['P','R','paired','pole_digest','freq_f1','nom_direct','nom_frf']:
            assert (ref[j]==q[j]).all(),j
        for j in ['direct','direct_frf','fixed_abs','fixed_bias','fixed_repeat_abs']:
            assert q[j].equals(s[j]),j
        checks[key+'_checks']=len(q)
    f=2*sc.J/(sc.R+sc.P)
    assert max(abs(f-sc.f1))<1e-10
    assert np.all(sc.R==sc.miss+sc.J) and np.all(sc.P==sc.unmatched+sc.J+sc.rejected)
    assert not sc.deficiency.any()
    return checks
def audit_decisions():
    root=D/'whstat'
    ff=pd.read_csv(root/'gates.csv')
    out=[]
    for m,u in ff.groupby('method'):
        p0=int((u[u.spectrum.isin(['W','color'])].delta>=0).all())
        p1=int((u.delta>=0).all())
        assert u.primary.eq(p0).all() and u.strict.eq(p1).all() and len(u)==10
        out.append(dict(method=m,passed=p0,strict=p1,worst=float(u.delta.min())))
    return out

def audit(part):
    d=D/part
    assert verify(D/'whstat')['stats_for']==sha(D/'whcollect/OK.json')
    for tag in get(D/'whprep/OK.json')['archives']:checkpast(tag)
    sc,x,md=[pull(k) for k in ['scores','inputs','modes']]
    identities=check_sources(x,sc,md)
    equiv=audit_equiv(sc,x)
    attempts=pd.read_csv(D/'whcollect/shards.csv')
    assert sum(attempts.nfe)==1018368
    report=dict(paired=equiv,history=identities,gate=audit_decisions(),all_heads=attempts.extra_head_views.sum(),
        sec=attempts.seconds.sum(),sample_equivalents=attempts.nfe.sum(),updates=0,nrows=len(sc),
        archive_sha=sha(D/'whcollect/OK.json'),stat_sha=sha(D/'whstat/OK.json'))
    print(report)
    save(d/'checks.json',report)
    finish(d,nfe=0)
if __name__=='__main__':audit(sys.argv[1])

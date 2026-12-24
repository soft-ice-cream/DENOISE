"""Paired independent confirmation sign energy analysis."""
from aggregate import *
def run(tag):
    d=data/tag
    m=assemble(d,'Q',16,10000,extra_sources=['gb_stats.py','gb_effects.py'])
    assert m['parents']==768
    out=defaultdict(lambda:defaultdict(list));highest=0
    for k in m['sources']:
        h=data/k
        assert verify(h)['prior']==sha(data/'orientstats'/'OK.json')
        for r in rows(h/'symmetry.csv'):
            spec='W' if r['spectrum']=='W' else 'DL'
            out[spec,r['method'],r['metric']][int(r['tier']),r['id']].append(r)
            highest=max(highest,float(r['closure']))
    rng=np.random.default_rng(274182)
    W=np.hstack([rng.multinomial(192,np.ones(192)/192,size=10000) for i in range(4)]).astype(float)/768
    brief=[]
    for (sp,a,k),panel in out.items():
        assert len(panel)==768 and all(len(rows)==(2 if sp=='W' else 4) for rows in panel.values())
        ys=dict(spectrum=sp,method=a,metric=k,n=768)
        for col in ['paired','odd','even','change','rotation']:
            v=np.array([np.mean([float(y[col]) for y in panel[r]]) for r in sorted(panel)])
            ys[col]=np.mean(v);ys[col+'_lo'],ys[col+'_hi']=np.quantile(W@v,[.025,.975])
        brief.append(ys)
    tab(d/'sign.csv',brief)
    inputs=read(d/'parents.json');repo=root.parents[2]
    for k,v in m['source'].items():assert sha(repo/k)==v,k
    old=defaultdict(set);meta=[]
    for h in list(sorted((root/'artifacts').glob('*/parents.json')))+[data/n/'parents.json' for n in ('devsummary','simstats')]:
        dt=read(h)
        if not isinstance(dt,list):continue
        meta.append(dict(input=str(h.relative_to(repo)),count=len(dt),sha=sha(h)))
        for p in dt:
            if not isinstance(p,dict):continue
            for k in ('id','first_hash','clean','geometry'):
                if k in p:old[k].add(p[k])
    assert len(meta)>=44
    for k in old:
        assert not {r[k] for r in inputs}&old[k]
    assert not {r['first_hash'] for r in inputs}&old['clean']
    tab(d/'separation.csv',meta)
    table=rows(d/'focus.csv')
    chosen=next(r for r in table if r['group']=='pooled' and r['method']=='GB')
    cond=dict(primary_positive=float(chosen['shape_f1_lo'])>0,weak=float(chosen['weak_delta'])>=0,
        strong=float(chosen['strong_delta'])>=0,frf=float(chosen['frf_delta'])<=0,extras=float(chosen['extras_delta'])<=.01)
    save(d/'decision.json',dict(primary='GB - BS',criteria=cond,retain=all(cond.values()),design=sha(home/'GB_CONFIRM.md'),
                                sign_error=highest,comparison=chosen))
    _,_,_,pan,_,_=get_records('Q',16)
    group=[]
    for (i,b,n),r in pan.items():
        if n=='W':continue
        t=pan[i,b,'W']
        group.append(dict(r,**{'w'+k:t[k] for k in ('U','GU','raw','Wiener')}))
    extra=[]
    for ref,arms in [('GU',['GB','GW','U']),('U',['BS','GU','GB','CE4','raw']),('Wjoint',['GB','BS','GU','Wiener']),
                     ('Wiener',['GB','U']),('CE4',['GB']),('wU',['wGU','wraw','wWiener','GB','GU'])]:
        u,_=compare.paired('pooled',group,[ref,*arms],ref,274151,B=10000)
        extra.extend(r for r in u if r['method']!=ref)
    u,_=compare.paired('pooled',group,['GB','raw','wraw','wGU','GU'],None,274151,B=10000,
       alt={'transfer_added':{'GB':1,'raw':-1,'wGU':-1,'wraw':1},'unadapted_added':{'GU':1,'raw':-1,'wGU':-1,'wraw':1}})
    extra.extend(r for r in u if r['method'].endswith('_added'))
    tab(d/'contrasts.csv',extra)
    from gb_effects import effects
    effects(d)
    write_ok(d,**m)
if __name__=='__main__':run(sys.argv[1])
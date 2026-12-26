"""Join held-out deletion evidence only after all endpoints have been generated."""
from aggregate import *
keys=['case','holdout','method','j']
def gather(path,old,c,ln):
    pole=load(old,'poles')
    u=pole.loc[(pole.db==5)&(pole.cal=='L4')&(pole.spectrum!='W')&pole.method.isin(['Tune0','Tune1'])&(pole.joint==0)].copy()
    groups=load(old,'groups')
    groupkey=keys[:3]+['members']
    u=u.rename(columns={'group':'members'}).merge(groups[groupkey+['rankA','rankB','dim_gap']],on=groupkey,validate='m:1')
    loc=load(path,'locations')
    data=ln[(ln.arm=='end')&ln.method.isin(['Tune0','Tune1'])&(ln.joint==0)]
    chk=data[keys+['trace_id','status','jitter','dz','hz','assigned','length','local','delta']]
    u=u.merge(chk,on=keys,suffixes=('','_now'),validate='1:1')
    assert len(u)==len(data)
    for a in ['hz','length','delta','local']:
        np.testing.assert_allclose(u[a],u[a+'_now'],rtol=1e-5,atol=1e-7)
    assert u.paired.eq(u.assigned).all()
    # Recover the same local peaks for rejected poles from the sealed singular values.
    from scipy.signal import find_peaks
    u=u.merge(loc[keys+['energy','band']],on=keys,how='left',validate='1:1')
    with np.load(path/'roots.npz') as curves, np.load(old/'complex.npz') as shapes:
        freq=np.arange(160,1201,4)
        rec=[]
        for r in u.itertuples():
            prefix=f'{r.case}_{r.holdout}_sv_'
            x=curves[prefix+'raw']
            assert len(x)==len(freq)
            peaks=find_peaks(20*np.log10(np.maximum(x,1e-30)),prominence=3,wlen=17)[0]
            peak=min(abs(freq[peaks]-r.hz),default=np.inf)
            tag=f'{r.case}_{r.holdout}_{r.method}'
            v=shapes[tag+'_v'][r.j]
            d=dict(uid=c.uid.iloc[0],site=c.site.iloc[0],peak=peak,nearpeak=int(peak<=8),
                 edge=int(min(r.hz-160,1200-r.hz)<=8),part=path.parent.name,
                 whole=int(r.delta>0),both=int(r.delta>0 and r.local>0),agree=int((r.delta>0)==(r.local>0)))
            for m in ['raw','Wjoint','MC','A'+r.method[-1],r.method,'two','three']:
                d['peak_'+family(pd.Series([m])).iloc[0]]=curves[prefix+m][abs(freq-r.hz)<=8].max()
            rep=0
            for i,h in enumerate(sorted(set(c.holdout)-{r.holdout})):
                p=f'{r.case}_{h}_{r.method}'
                a=shapes[p+'_p'][:,0]
                cand=np.flatnonzero(abs(a-r.hz)<=8)
                if len(cand):
                    j=cand[np.argmin(abs(a[cand]-r.hz))]
                    w=shapes[p+'_v'][j]
                    mac=abs(np.vdot(v,w))**2/(np.vdot(v,v)*np.vdot(w,w)).real
                    rep+=int(mac>=.8)
                    d.update({f'h{i}':h,f'f{i}':a[j],f'mac{i}':mac})
            rec.append(dict(d,recur=rep))
    return pd.concat([u.reset_index(drop=True),pd.DataFrame(rec)],axis=1)

def cards(r):
    for paired,n,b in [(0,1020,935),(1,348,331)]:
        x=r[r.paired==paired]
        assert len(x)==n and x.both.sum()==b
    save(S,'support_events',r)
    rows=[]
    for (p,s),x in r.groupby(['paired','site']):
        rows.append(dict(site=s,paired=p,n=len(x),both=x.both.sum(),positive=x.whole.sum(),
            agree=x.agree.mean(),peak=x.nearpeak.mean(),edge=x.edge.mean(),recur=x.recur.mean(),rank=x.rankA.mean(),
            res=x.strength.median(),**{k+str(t):x[k].quantile(t/100) for k in ['delta','local'] for t in [10,50,90]}))
    emit('support',pd.DataFrame(rows))
    u=r[r.paired==0].copy()
    u['high']=(u.energy>u.groupby(['uid','band']).energy.transform('median')).astype(int)
    picks=[]
    for _,a in u.groupby(['uid','band','high']):
        a=a.sort_values(keys)
        a=a.assign(distance=abs(a.delta-a.delta.median()))
        ix=a.delta.idxmax()
        picks.append(a.loc[[ix]].assign(selection='max'))
        t=a.drop(index=ix)
        if len(t):picks.append(t.loc[[t.distance.idxmin()]].assign(selection='median'))
    batch=pd.concat(picks)
    assert len(batch)<=72
    emit('cards',batch)
    return len(batch)

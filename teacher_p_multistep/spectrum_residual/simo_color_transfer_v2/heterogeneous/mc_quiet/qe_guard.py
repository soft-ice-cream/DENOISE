"""Secondary diagnostics only. No new inference, thresholds, selection or retuning."""
from qe_tables import *
def drop_check():
    # Reproduce the sign counts from printed values and compare against the old final held-out prediction, not fitting error.
    x=load('roots','T')
    k=['uid','spectrum','batch','holdout','method']
    t=pd.concat([csv(PRE/'artifacts/T'/('scores%d.csv.gz'%j)) for j in range(4)])
    t=t[t.db==5][k+['forecast','modal_frf']].rename(columns={'forecast':'historical'})
    r=x.merge(t,on=k,validate='many_to_one',how='left')
    assert len(r)==len(x) and r.historical.notna().all()
    u=r.forecast_delete-r.forecast
    dv=abs(u-r.delete_delta)
    err=abs(r.historical-r.forecast)
    assert err.max()<1e-7 and dv.max()<3e-11
    a=(r.forecast-r.modal_frf).abs()
    assert a.median()>1e-6
    out=dict(rows=len(r),tasks=len(r[k].drop_duplicates()),historical_max=err.max(),reconstruction_max=dv.max(),
        median_gap_to_fit=a.median(),count_unresolved_by_print=int((abs(u)<=3e-11).sum()),
        extrema=[u.min(),u.max()],counts={})
    for m,b in r.groupby('method'):
        out['counts'][m]=dict(n=len(b),positive=int((b.forecast_delete>b.forecast).sum()),
             negative=int((b.forecast_delete<b.forecast).sum()),zero=int((b.forecast_delete==b.forecast).sum()))
    save('deletion_check.json',out)
def sensitivity():
    # Tighten bounds by summing observation-level triangle bounds before collapsing across seeds and folds.
    s=load('scores')
    s=s[(s.gate==3)&(s.db>=10)&(s.method.isin(['MC','A0','A1','Wjoint']))]
    keys=['uid','panel','holdout','db','cal','batch','spectrum','method']
    measures=['base_energy','noise_energy','err_energy','f1','forecast']
    ds=[s[s.kind==k].set_index(keys)[measures].sort_index() for k in ('Added','Probe')]
    a,p=ds
    assert a.index.equals(p.index) and a.index.is_unique
    assert (a.base_energy==p.base_energy).all() and (p.noise_energy==0).all()
    assert (a.noise_energy>0).all()
    u=a.reset_index()
    u['native_err']=p.err_energy.values
    u['native_f1']=p.f1.values
    u['native_forecast']=p.forecast.values
    u['floor']=(np.sqrt(u.err_energy)-np.sqrt(u.native_err))**2
    u['ceiling']=(np.sqrt(u.err_energy)+np.sqrt(u.native_err))**2
    others=keys[:-1]
    t=u.set_index(others+['method'])
    v=[t.xs(k,level='method').sort_index() for k in ['MC','A0','A1']]
    assert v[0].index.equals(v[1].index) and v[1].index.equals(v[2].index)
    rows=[]
    for k,current in enumerate(v[1:]):
        q=current.copy()
        for i,(field,col) in enumerate([('err_energy','added'),('native_err','probe')]):
            da,dc=q[field],v[0][field]
            q[col+'_MC']=dc
            q[col+'_lower']=(np.sqrt(da)-np.sqrt(dc))**2
            q[col+'_upper']=(np.sqrt(da)+np.sqrt(dc))**2
        q['seed']=k
        rows.append(q.reset_index())
    z=pd.concat(rows,ignore_index=True)
    z=pd.concat([z,z[z.spectrum!='W'].assign(spectrum='Color')],ignore_index=True)
    fields=['panel','db','cal','spectrum']
    table=[]
    for ix,r in z.groupby(fields):
        n=r.noise_energy.sum()
        result=dict(zip(fields,ix),pairs=len(r),base_rms=np.sqrt(r.native_err.sum()/r.base_energy.sum()),
            y_floor=r.floor.sum()/n,y_ceiling=r.ceiling.sum()/n)
        for col,field in [('added','err_energy'),('probe','native_err')]:
            u=r[field].sum()/n;c=r[col+'_MC'].sum()/n
            result.update({col+'_A':u,col+'_MC':c,col+'_net':u-c,
                col+'_lower':r[col+'_lower'].sum()/n,col+'_upper':r[col+'_upper'].sum()/n})
        result['net_perturbation']=result['added_A']-result['probe_A']
        if ix[-1]=='W' and ix[2]=='K':
            for col in ['added','probe']:assert result[col+'_lower']==result[col+'_net']==0
        table.append(result)
    out=write('high_snr_components',table)
    assert len(out)==90
    old=csv(OUT/'distortion.csv')
    c=out[out.spectrum=='Color'].merge(old[old.method=='A'],on=['panel','db','cal'],validate='one_to_one')
    assert len(c)==18 and np.allclose(c.observed,c.added_A,rtol=1e-9)
    assert np.allclose(c.unperturbed_shift,c.probe_A,rtol=1e-9)
    assert (c.propagation_lower<=c.y_floor+1e-9).all() and (c.propagation_upper>=c.y_ceiling-1e-9).all()

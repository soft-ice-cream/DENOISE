"""No selection. Finite-sample sensitivity is measured against the exact smoothed spectrum."""
from qe_tables import *

def sensitivity(m):
    field=m[(m.batch=='OV')&m.method.isin(FINAL)&(m.kind=='Added')&(m.gate==3)&m.db.isin([0,5])]
    summary=[]
    names=['f1','weak_recall','forecast','wave_nmse','P','rejected','paired','frf','modal_frf']
    x=np.array([1/np.sqrt(5*k) for k in [1,4,16,64]])
    for (p,d,s,k),q in field.groupby(['panel','db','spectrum','method']):
        q=q.set_index('cal')
        for c in names:
            y=q.loc[CALS,c].to_numpy()
            if np.isnan(y).all():continue
            assert np.isfinite(y).all()
            scale=100. if c in ['f1','weak_recall'] else 1.
            y=y*scale
            slope,bias=np.polyfit(x,y[2:],1)
            information=dict(panel=p,db=d,spectrum=s,method=k,metric=c,unit='pp' if scale>1 else 'native')
            summary.append(dict(information,**dict(zip(CALS,y)),slope=slope,intercept=bias,max_deviation=max(abs(y[2:]-(bias+x*slope))),
                reg=y[1]-y[0],finite4=y[3]-y[1],change4=y[3]-y[0],change1=y[2]-y[0],change64=y[-1]-y[0]))
    t=write('sensitivity',summary)
    write('sensitivity_main',t[(t.spectrum=='Color')&t.method.isin(['A','Wjoint'])&t.metric.isin(['f1','forecast','weak_recall'])])
    result=[]
    for (p,k,d,s),b in m[(m.batch=='OV')&m.method.isin(FINAL)&(m.spectrum=='Color')&(m.gate==3)].groupby(['panel','kind','db','cal']):
        edges=b.set_index('method')
        for a,r in [('A','MC'),('A_W','A'),('A_W','Wjoint'),('A','Wjoint'),('A','raw')]:
            result.append(dict(panel=p,kind=k,db=d,cal=s,contrast=a+'-'+r,
                 **{c:edges.loc[a,c]-edges.loc[r,c] for c in names+['weak_coverage','near_both','rel_energy']}))
    write('mechanisms',result)
    f=field.set_index(['panel','db','method','cal','spectrum'])
    result=[]
    for idx,vals in field.groupby(['panel','db','method','cal']):
        for a,b in [('X','Mx'),('R','X')]:
            result.append(dict(zip(['panel','db','method','cal'],idx),contrast=a+'-'+b,
              **{c:f.loc[idx+(a,),c]-f.loc[idx+(b,),c] for c in names+['weak_coverage','near_both','rel_energy']}))
    write('color_contrasts',result)
def real_units(u):
    sub=u[(u.panel!='Q')&u.method.isin(['raw','A','Wjoint','MC','A_W'])]
    rows=[]
    for (p,d,s,k,c,g),r in sub[((sub.batch=='OV')&(sub.spectrum=='Color'))|(sub.batch=='Z')].groupby(['panel','db','spectrum','kind','cal','gate']):
        aa={m:b.set_index(['uid','site']).sort_index() for m,b in r.groupby('method')}
        for comp in ['raw','Wjoint','MC']:
            a=aa['A'];v=aa[comp]
            assert a.index.equals(v.index)
            site=a.index.get_level_values('site').to_numpy()
            for split in (['All','M3','M4','nonM4'] if p=='T' else ['All']):
                keep=np.ones(len(a),bool) if split=='All' else (site!='M4' if split=='nonM4' else site==split)
                if not keep.sum():continue
                b=a[keep];w=v[keep];t=b.f1-w.f1
                rows.append(dict(panel=p,db=d,cal=c,gate=g,kind=k,spectrum=s,split=split,n=len(t),reference=comp,
                    A=b.f1.mean(),ref=w.f1.mean(),diff_pp=100*t.mean(),positive=int((t>1e-9).sum()),negative=int((t< -1e-9).sum()),
                    P_A=b.P.mean(),P_ref=w.P.mean(),rej_A=b.rejected.mean(),rej_ref=w.rejected.mean(),
                    paired_A=b.paired.mean(),paired_ref=w.paired.mean(),predict_A=b.forecast.mean(),predict_ref=w.forecast.mean(),
                    wave_A=b.wave_nmse.mean(),wave_ref=w.wave_nmse.mean()))
    write('physical_pairs',rows)
    native=sub[sub.kind=='Native'].copy()
    zero=sub[(sub.kind=='Zero')&(sub.panel=='F')].set_index(['uid','method']).sort_index()
    native=native.set_index(['uid','method']).sort_index()
    assert len(native)==80 and native.index.equals(zero.index)
    for c in ['f1','P','paired','J','forecast','modal_frf','frf','wave_nmse']:
        native['vs_zero_'+c]=native[c]-zero[c]
    write('frame_background',native.reset_index())

def paired_stress(u):
    # Pool physical energies after rotations on the same rows. With no component spectra saved,
    # use triangle bounds instead of asserting an unmeasured signal/noise interaction.
    p=u[(u.db>=10)&(u.batch=='OV')&(u.spectrum=='Color')&u.method.isin(FINAL)&(u.gate==3)]
    rows=[]
    keys=['panel','db','method','cal']
    for ix,z in p.groupby(keys):
        r=z[z.kind=='Added'].set_index('uid').sort_index()
        v=z[z.kind=='Probe'].set_index('uid').sort_index()
        assert r.index.equals(v.index) and (v.noise_energy==0).all()
        assert (r.noise_energy>0).all() and np.allclose(r.base_energy,v.base_energy)
        q=np.sqrt(r.err_energy);d=np.sqrt(v.err_energy);w=r.noise_energy.sum()
        obs=(q**2).sum()/w;dist=(d**2).sum()/w
        rows.append(dict(zip(keys,ix),observed=obs,unperturbed_shift=dist,
            equivalent_base=np.sqrt(v.err_energy.sum()/v.base_energy.sum()),
            propagation_lower=((q-d)**2).sum()/w,propagation_upper=((q+d)**2).sum()/w,
            n_harm=int((r.err_energy>r.noise_energy).sum()),n_distortion=int((v.err_energy>r.noise_energy).sum()),n=len(r),
            probed_f1=v.f1.mean(),added_f1=r.f1.mean(),probed_forecast=v.forecast.mean(),added_forecast=r.forecast.mean()))
    write('distortion',rows)
def paired_calibration(u):
    z=u[(u.batch=='OV')&(u.kind=='Added')&(u.gate==3)&(u.db==5)&u.method.isin(FINAL)&(u.spectrum=='Color')]
    rows=[]
    for (p,m),sub in z.groupby(['panel','method']):
        q={c:x.set_index('uid').sort_index() for c,x in sub.groupby('cal')}
        for c in CALS[1:]:
            assert q[c].index.equals(q['K'].index)
            for metric in ['f1','forecast','frf','wave_nmse','weak_joint']:
                if p!='Q' and metric=='weak_joint':continue
                b=q[c][metric]-q['K'][metric]
                sign=-1 if metric in ['f1','weak_joint'] else 1
                count=sum(sign*b>1e-9);up=sum(sign*b< -1e-9)
                rows.append(dict(panel=p,method=m,cal=c,metric=metric,delta_mean=b.mean(),p10=b.quantile(.1),
                     p50=b.median(),p90=b.quantile(.9),worse=int(count),improved=int(up),same=int(len(b)-up-count),n=len(b)))
    write('parent_changes',rows)

def leakage(m):
    # Only the evaluator knows W. The network was not allowed to infer W from metadata.
    hv=csv(OUT/'head_strength.csv')
    y=m[(m.db.isin([0,5]))&(m.spectrum=='W')&(m.batch=='OV')&(m.gate==3)&(m.kind=='Added')]
    rows=[]
    for ix,t in y.groupby(['panel','db','cal']):
        p,d,c=ix
        tt=t.set_index('method')
        z=hv[(hv.db==d)&(hv.spectrum=='W')&(hv.panel==p)&(hv.cal==c)].iloc[0]
        q=dict(panel=p,db=d,cal=c,shift=z['mean'],shift95=z.p95)
        for metric in ['f1','forecast','frf','wave_nmse','weak_recall','P']:
            q[metric+'_A']=tt.loc['A',metric]
            q[metric+'_MC']=tt.loc['MC',metric]
            q[metric+'_diff']=tt.loc['A',metric]-tt.loc['MC',metric]
        rows.append(q)
    tab=write('white_leakage',rows)
    assert len(tab)==36
    assert tab[tab.cal=='K'][['shift','f1_diff','forecast_diff','frf_diff']].abs().to_numpy().max()==0

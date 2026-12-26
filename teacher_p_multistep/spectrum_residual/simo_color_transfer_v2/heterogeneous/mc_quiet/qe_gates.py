"""Fixed cutoffs. All changes in fractions, ratios or percentage points as named."""
from qe_tables import *
COLS=['f1','weak_joint','weak','forecast','err_energy','noise_energy','base_energy','P','paired','rejected',
      'frf','wave_nmse','near_both','band_nmse','noise_nmse','modal_frf','dz_rel','df_rel']
def calculate(u):
    # Group parent and repeats before resampling the twelve independent force generators.
    src=np.random.default_rng(295021).integers(0,12,(4000,12))
    indices=np.array([np.bincount(t,minlength=12) for t in src],float)/12
    code=COMMON[:];code.remove('spectrum');code.remove('batch')
    pool=u[(u.spectrum=='Color')&(u.batch=='OV')&u.method.isin(FINAL)]
    assert pool.groupby(code).size().eq(pool.groupby(code).first().index.get_level_values(0).map(PANELS).to_numpy()).all()
    group=pool.groupby(code+['cluster'],as_index=False,dropna=False)[COLS].mean()
    tab={}
    for k,m in group.groupby(code):
        q=m.sort_values('cluster')
        v=q[COLS].to_numpy()
        if k[0]=='Q':
            assert q.cluster.tolist()==list(range(80600,80612))
            vals=np.vstack([v.mean(0),indices@v])
        else:vals=v.mean(0,keepdims=True)
        z=dict(zip(COLS,vals.T))
        if k[0]=='Q':
            assert z['weak'].min()>0
            z['weak_recall']=z['weak_joint']/z['weak']
        if k[1]=='Added':
            z['ratio']=z['err_energy']/z['noise_energy']
            z['norm_ratio']=z['band_nmse']/z['noise_nmse']
        tab[k]=z
    def idx(p,d,c,m,g=3,t='Added'):return tab[(p,t,d,c,g,m)]
    rows=[]
    def add(info,name,x):
        assert len(x) in [1,4001]
        if not np.isfinite(x).all():
            assert np.isnan(x).all()
            return {}
        z=dict(info,metric=name,estimate=x[0],unit='force' if len(x)>1 else 'specimen_summary')
        if len(x)>1:z.update(zip(('lo','hi'),np.quantile(x[1:],[.025,.975])))
        rows.append(z)
        return z
    def comparisons(info,q,r):
        out={}
        for k in ['f1','weak_recall','forecast','paired','rejected','P','frf','wave_nmse','near_both','modal_frf']:
            if k not in q:continue
            val=q[k]-r[k];key=k
            if k in ('f1','weak_recall','near_both'):val*=100;key+='_pp'
            out[key]=add(info,key,val)
        out['forecast_relative']=add(info,'forecast_relative',q['forecast']/r['forecast']-1)
        return out
    risks=[];bounds=[];training={}
    for p in PANELS:
        for kind,levels in [('Added',[0,5,10,20,30]),('Probe',[10,20,30])]:
            for d in levels:
                for c in CALS if d in (0,5) else ['K','L16']:
                    def fetch(m,k=c,g=3):return idx(p,d,k,m,g,kind)
                    q=fetch('A');w=fetch('Wjoint')
                    for m in ['A','Wjoint','MC','A_W']:
                        a=fetch(m)
                        info=dict(panel=p,db=d,kind=kind,cal=c,method=m)
                        for k in ['f1','weak_recall','forecast','ratio','norm_ratio','frf','wave_nmse']:
                            if k in a:add(dict(info,comp='level'),k,a[k])
                        raw=comparisons(dict(info,comp='vs_raw'),a,fetch('raw'))
                        if m!='Wjoint':comparisons(dict(info,comp='vs_Wjoint'),a,w)
                        if m=='A':comparisons(dict(info,comp='vs_MC'),a,fetch('MC'))
                        if c!='K':
                            delta=comparisons(dict(info,comp='vs_K'),a,fetch(m,'K'))
                            if kind=='Added' and d==5 and c=='L4' and m=='A':
                                t=dict(info)
                                for k,floor in [('f1_pp',-2.),('weak_recall_pp',-5.),('forecast_relative',.05)]:
                                    if k not in delta:continue
                                    ds=delta[k]
                                    val=ds.get('hi' if k=='forecast_relative' else 'lo',ds['estimate'])
                                    bounds.append(dict(info,criterion=k,value=val,threshold=floor,passed=val<=floor if k=='forecast_relative' else val>=floor))
                        if d in (0,5) and c in ('K','L4'):
                            comparisons(dict(info,comp='chain4_vs_3'),fetch(m,c,4),a)
                        if (d in (10,20,30) and kind=='Added') or (d==30 and kind=='Probe'):
                            gate=dict(info,pass_f1=raw['f1_pp'].get('lo',raw['f1_pp']['estimate'])>=-1,
                                pass_forecast=raw['forecast_relative'].get('hi',raw['forecast_relative']['estimate'])<=.05,
                                pass_weak=True,pass_energy=True)
                            for key in ['f1_pp','forecast_relative','weak_recall_pp']:
                                if key not in raw:continue
                                for x in ['estimate','lo','hi']:gate[key+'_'+x]=raw[key].get(x)
                            if 'weak_recall_pp' in raw:
                                gate['pass_weak']=raw['weak_recall_pp']['lo']>=-2.
                            if kind=='Added':
                                gate['ratio']=a['ratio'][0]
                                gate['ratio_upper']=np.quantile(a['ratio'][1:],.975) if p=='Q' else a['ratio'][0]
                                gate['pass_energy']=gate['ratio_upper']<=1.05
                            gate['passed']=all(gate[k] for k in ['pass_f1','pass_forecast','pass_weak','pass_energy'])
                            risks.append(gate)
                    if c!='K':
                        info=dict(panel=p,db=d,kind=kind,cal=c,method='A')
                        da=100*(fetch('A','K')['f1']-q['f1'])
                        dw=100*(fetch('Wjoint','K')['f1']-w['f1'])
                        a1=add(dict(info,comp='drop_A'),'f1_pp',da)
                        a2=add(dict(info,comp='drop_Wjoint'),'f1_pp',dw)
                        a3=add(dict(info,comp='drop_A_minus_drop_Wjoint'),'f1_pp',da-dw)
                        if p=='Q' and d==5 and c=='L4':
                            training=dict(drop_A=a1,drop_Wjoint=a2,extra=a3,trigger=bool(a1['lo']>0 and a3['lo']>0))
    checks=u[(u.kind=='Added')&(u.db==5)&(u.cal=='L4')&(u.gate==3)&u.batch.isin(['O','V'])&(u.spectrum=='Color')].groupby(['panel','method','batch']).f1.mean()
    for p in PANELS:
        for m in ('A0','A1'):
            for b in 'OV':
                v=100*(checks.loc[p,m,b]-checks.loc[p,'raw',b])
                bounds.append(dict(panel=p,db=5,cal='L4',kind='Added',method=m,criterion='vs_raw_'+b,value=v,threshold=0.,passed=v>=0))
    btab=write('blind_gate',bounds);rtab=write('no_harm',risks)
    ci=write('paired',rows)
    write('key_intervals',ci[(ci.db==5)&(ci.cal.isin(['K','L4']))&ci.comp.isin(['vs_Wjoint','vs_raw','vs_K','drop_A_minus_drop_Wjoint','chain4_vs_3'])&
        (ci.method=='A')&ci.metric.isin(['f1_pp','weak_recall_pp','forecast_relative'])])
    harm=rtab[rtab.method=='A']
    assert len(harm)==24 and len(btab)==19
    return dict(bootstrap=dict(seed=295021,draws=4000,n=12,interval='paired percentile by force source'),
        harm_pass=bool(harm.passed.all()),blind_pass=bool(btab.passed.all()),harm_failed=int((~harm.passed).sum()),
        blind_failed=int((~btab.passed).sum()),training=training)

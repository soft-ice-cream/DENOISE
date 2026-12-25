"""Report supplementary diagnostics of low modal response and damping, never used to choose poles."""
import numpy as np
import pandas as pd
import hashlib
def channel_checks(ph,p,prior,export,bootstrap,byparent,DE,contrasts):
    # Exact RNG advancement for the eigenbasis only; seal each regeneration by archived SHA-256.
    rules=[]
    for j,b in enumerate('TKQ'):
        for i in range(6):
            table=pd.read_csv(prior.parent/f'{b}{i:02d}'/'physics.csv')
            for cell in range(8):
                m=10 if cell%2 else 6
                rng=np.random.default_rng([277101,100*j+i,cell])
                rng.uniform(-8,8,m)
                if cell//4:rng.uniform(5,9)
                rng.uniform(-20,20,12-m)
                rng.uniform(*np.log([.012,.020] if (cell//2)%2 else [.003,.006]),12)
                V,R=np.linalg.qr(rng.normal(size=(12,12)));V*=np.sign(np.diag(R))
                assert hashlib.sha256(V.tobytes()).hexdigest()==table.loc[table.cell.eq(cell),'shape'].item()
                for k in range(m):
                    rel=abs(V[4:7,k])/abs(V[4:7,k]).max()
                    for c in range(3):
                        rules.append(dict(uid=48*j+8*i+cell,mode=k,channel=c,relative=rel[c]))
    v=ph.melt(id_vars=['dataset','uid','mode','db','area','spectrum','method','pivot','pass_joint'],
       value_vars=['phase0','phase1','phase2'],var_name='label',value_name='deg')
    v['channel']=v.label.str[-1].astype(int)
    v=v.merge(pd.DataFrame(rules),on=['uid','mode','channel'],validate='m:1')
    assert len(v)==3*len(ph) and (v['pivot'].eq(v['channel'])==v['relative'].eq(1)).all()
    v=v[v['channel'].ne(v['pivot'])].copy()
    v['region']=np.select([v['relative']<.1,v['relative']<.5],['faint','middle'],default='large')
    v['absolute']=abs(v.deg)
    v['cos']=np.cos(np.deg2rad(v.deg))
    v['quadrature']=np.sin(np.deg2rad(v.deg))
    v['miss90']=np.where(v.deg.notna(),(v.absolute>90).astype(float),np.nan)
    stats=v.groupby(['area','method','region']).agg(n=('uid','size'),valid=('absolute','count'),parents=('uid','nunique'),
           phase_mae=('absolute','mean'),q50=('absolute','median'),q90=('absolute',lambda x:x.quantile(.9)),
           mean_cos=('cos','mean'),mean_sin=('quadrature','mean'),beyond90=('miss90','mean'))
    export(stats.reset_index(),'channel_phase')
    cp=[]
    for region,pool in v.groupby('region'):
        keys=['dataset','area','uid','mode','channel','spectrum','db']
        cols=['absolute','miss90','cos']
        for new,base in contrasts:
            t=pool[pool.method.eq(new)].set_index(keys)[cols]-pool[pool.method.eq(base)].set_index(keys)[cols]
            z=t.reset_index().assign(method=new,base=base)
            cp.append(bootstrap(byparent(z,DE,cols),DE,cols).assign(region=region))
    export(pd.concat(cp),'channel_intervals')
    # Frequency and damping, signed and absolute. A paired set removes the change of denominator.
    f=p[p['fit'].eq('pooled')&p.catalog.eq(p.method)&p['mode'].notna()].copy()
    f['area']=np.where(f.spectrum.eq('W'),'W','color')
    f['df']=f.f-f.fd
    f['df_abs']=abs(f.df)
    f['dz']=100*(f.z-f.zeta)
    f['dz_abs']=abs(f.dz)
    f['df_rel']=f.df/f.fd
    f['dz_rel']=f.z/f.zeta-1
    f['dz_rel_abs']=abs(f.dz_rel)
    f['df_rel_abs']=abs(f.df_rel)
    dims=['df','df_abs','df_rel','df_rel_abs','dz','dz_abs','dz_rel','dz_rel_abs']
    ctrl=['dataset','area','method']
    E=f.groupby(ctrl)[dims].mean()
    E.insert(0,'n',f.groupby(ctrl).size())
    export(E.reset_index(),'free_parameters')
    cp=[];com=[]
    for new,base in contrasts:
        keys=['dataset','area','uid','mode','batch','holdout','spectrum','db']
        data=f[f.method.eq(new)].merge(f[f.method.eq(base)],on=keys,validate='1:1',suffixes=('_a','_b'))
        assert np.allclose(data.fd_a,data.fd_b)
        tab=data[keys].copy().assign(method=new,base=base)
        for k in dims:tab[k]=data[k+'_a']-data[k+'_b']
        cp.append(bootstrap(byparent(tab,DE,dims),DE,dims))
        dt=tab.groupby(DE)[dims].mean()
        dt.insert(0,'n',tab.groupby(DE).size())
        com.append(dt.reset_index())
    export(pd.concat(cp),'parameter_intervals')
    export(pd.concat(com),'paired_parameters')

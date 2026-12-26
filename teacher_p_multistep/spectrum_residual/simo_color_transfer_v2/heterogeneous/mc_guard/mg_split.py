"""Frequency, component, per-impact and nominal white false activation summaries."""
from mg_tables import *
def two_sets(u):
    q=u[u.spectrum.isin(COLOR)].copy();q['spectrum']='Color'
    return pd.concat([u,q],ignore_index=True)
def physical(parts,dest):
    keys=['panel','kind','db','cal','spectrum']
    d=two_sets(load(parts,'drive'))
    d['limited']=(d.cap<1).astype(float)
    d['full']=1-d.protected-d.untouched
    t=d.groupby(keys,as_index=False)[['cap','rms','peak','limited','beta','protected','untouched','active','snr50','snr95']].mean()
    for v in ['peak','rms']:
        q=d.groupby(keys)[v].quantile([.05,.50,.95]).unstack()
        q.columns=[v+'_p05',v+'_p50',v+'_p95']
        t=t.merge(q.reset_index(),on=keys,validate='one_to_one')
    write(dest,'dynamic',t,False)
    n=load(parts,'calibration')
    k=['panel','spectrum','cal']
    m=n.groupby(k,as_index=False).agg(activations=('active','sum'),checks=('active','size'),mean_permutations=('evaluated','mean'),
        adjacent=('stat','mean'),stage=('windows','mean'))
    m['activation_rate']=m.activations/m.checks
    write(dest,'activation',m,False)
    b=two_sets(load(parts,'energy'))
    c=['bins','x','noise','matched','white','head','xw','xh','wh','MC','A','half','halfhead']+[m for m in ('Guard','Cap','Bound','Local','Dead','Tune') if m in b]
    s=b.groupby(keys+['region'],as_index=False)[c].sum()
    den=s[s.region=='all'].set_index(keys)[c].add_prefix('all_')
    s=s.join(den,on=keys,validate='many_to_one')
    for f in ['x','A','MC','Guard','white','head']:
        s[f+'_share']=s[f]/s['all_'+f].replace(0,np.nan)
    for f in c[2:]:
        s[f+'_per_noise']=s[f]/s['all_matched'].replace(0,np.nan)
    s['A_local']=s.A/s.matched.replace(0,np.nan)
    s['d0_net']=s.white+s.xw
    s['d1_net']=s['head']+s.xh+s.wh
    assert ((s.noise+s.d0_net+s.d1_net-s.A).abs()/(s.x+s.matched)).max()<1.e-9
    write(dest,'region_detail',s)
    reg=s[s.spectrum.isin(['Color','Real'])].copy()
    sel=reg[reg.region=='all']
    rz=reg[keys+['region','x_share','A_share','MC_share','Guard_share','white_share','head_share','A_local','A_per_noise','Guard_per_noise']]
    write(dest,'location',rz,False)
    write(dest,'layer_energy',sel[keys+[f+'_per_noise' for f in c[2:]]],False)
    imp=two_sets(load(parts,'impact'))
    imp=imp[imp.kind=='Added'].copy()
    out=[]
    for label,xy in imp.groupby(keys):
        for j in ['white','head']:
            f=xy[j+'_class'].value_counts().to_dict()
            out.append(dict(zip(keys,label),layer=j,n=len(xy),**{k:f.get(k,0) for k in ['benefit','over','wrong','none']}))
    f=write(dest,'direction_counts',out,False)
    assert (f.n==f.benefit+f.over+f.wrong+f['none']).all()
    return dict(impacts=int(d[d.spectrum!='Color'].shape[0]),regions=len(b[b.spectrum!='Color']),quiet_tickets=len(n))

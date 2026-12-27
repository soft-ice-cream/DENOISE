"""Aggregation only. All fold IDs and endpoints are fixed by audit.py."""
from audit import OUT, load, save, FLOW, CATS
import numpy as np
import pandas as pd

def scopes(x):
    yield 'all',x
    if x.panel.iloc[0]=='T':
        yield 'M4',x[x.site=='M4']
        yield 'other5',x[x.site!='M4']
    for site in sorted(x.site.unique()):
        yield 'site_'+str(site),x[x.site==site]
        yield 'omit_'+str(site),x[x.site!=site]

def cuts(z):
    yield 'color',z[z.spectrum!='W']
    yield from z.groupby('spectrum')

def seeds(x):
    yield 'both',x
    yield from x.groupby('seed')

def field(d,r,flows):
    rows=[]
    fields=['baseF','endF','total','hits','size','free']+CATS+['input','table','ambiguous','clear_same',
        'clear_switch','Bunmatched','Uunmatched','BP','UP','BJ','UJ','Bpaired','Upaired','forecastB','forecastU']+FLOW
    for panel,g in d.groupby('panel'):
        for subset,group in scopes(g):
            for spec,a in cuts(group):
                for seed,x in seeds(a):
                    m=x[fields].mean()
                    neg=(-m[['free']+CATS]).clip(lower=0)
                    pct=neg/neg.sum()
                    rows.append(dict(panel=panel,subset=subset,spectrum=spec,seed=seed,n=len(x),
                         **m.to_dict(),**{k+'_share':v for k,v in pct.items()}))
    save('field',rows)
    y=r[r.panel!='Q'].copy()
    y['event']=np.select([y.b.isna()&y.u.notna(),y.b.notna()&y.u.isna(),y.hB>y.hU,y.hB<y.hU,y.hB==1],
                          ['return','lost_ref','loss','gain','pass'],default='no_hit')
    q=flows[flows.panel!='Q'].copy()
    q['category']='free'
    q['event']=q.state
    cols=['panel','site','spectrum','seed','category','event','pp']
    x=pd.concat([y[cols],q[cols]],ignore_index=True)
    x['gain_pp']=x.pp.clip(lower=0)
    x['loss_pp']=x.pp.clip(upper=0)
    x['zero']=(x.pp==0).astype(int)
    keys=cols[:4]
    n=d.groupby(keys).size().rename('folds')
    z=x.groupby(cols[:-1]).agg(count=('pp','size'),zero=('zero','sum'),gain_pp=('gain_pp','sum'),
                loss_pp=('loss_pp','sum'),net_pp=('pp','sum')).reset_index().join(n,on=keys)
    for k in ['gain_pp','loss_pp','net_pp']: z[k]/=z.folds
    save('events',z)

def tail(row,x,nfolds,den):
    a=x.delta.to_numpy()
    if not len(a):return dict(row,n=0,refs=den,missing=den)
    loss=np.maximum(-a,0)
    y=dict(row,n=len(a),refs=den,missing=den-len(a),mean=a.mean(),negative=loss.sum(),
           positive=np.maximum(a,0).sum(),loss=(x.state=='loss').sum(),gain=(x.state=='gain').sum(),
           pp=x.pp.sum()/nfolds,folds=nfolds)
    for p,v in zip([1,5,10,25,50,75,90,95,99],np.quantile(a,[.01,.05,.10,.25,.5,.75,.9,.95,.99])):
        y['p'+str(p)]=v
    for q in [1,5,10]:
        size=len(a)*q/100
        cut=np.partition(a,int(np.ceil(size))-1)[int(np.ceil(size))-1]
        w=(a<cut).astype(float)
        w[a==cut]=(size-w.sum())/(a==cut).sum()
        assert abs(w.sum()-size)<1e-8
        y.update({'tail'+str(q)+'_'+k:v for k,v in dict(share=w@loss/loss.sum() if loss.sum() else np.nan,
           mean=w@a/size,drop=w@(x.state=='loss').to_numpy(),rise=w@(x.state=='gain').to_numpy(),
           pp=w@x.pp.to_numpy()/nfolds,cut=cut).items()})
    return y

def tails(f,r,d):
    rows=[]
    r=r[(r.panel!='Q')&(r.spectrum!='W')]
    for pn,g in d[d.spectrum!='W'].groupby('panel'):
        for sub,z in scopes(g):
            for spec,w in cuts(z):
                if sub.startswith('omit_') and spec!='color':continue
                for seed,y in seeds(w):
                    a=f[f.fid.isin(y.fid)]
                    b=r[r.fid.isin(y.fid)]
                    for scope,ix,count in [('all',a,len(b)),('isolated',a[a.isolated==1],((b.safe==1)&(b.competition==0)).sum())]:
                        for table in ['W','U']:
                            tag=dict(panel=pn,subset=sub,spectrum=spec,seed=seed,scope=scope,table=table)
                            rows.append(tail(tag,ix[ix.table==table],len(y),count))
    save('tails',rows,True)
    t=pd.DataFrame(rows)
    save('tail_main',t[(t.spectrum=='color')&~t.subset.str.startswith('site_')])
    # Reuse the panel/table/seed cut for descriptive covariates. No outcome reselection.
    def weights(s):
        size=len(s)*.05
        cut=s.nsmallest(int(np.ceil(size))).max()
        return (s<cut).astype(float)+(s==cut)*(size-(s<cut).sum())/(s==cut).sum()
    core=['panel','table','seed']
    f['weight5']=f.groupby(core).delta.transform(weights)
    metrics=['node_complex','node_amp','node_phase','peak_complex','peak_amp','peak_phase']
    for k in metrics:f['d_'+k]=f['U_'+k]-f['B_'+k]
    agg=dict(n=('fid','size'),delta=('delta','mean'),tail_mass=('weight5','sum'),sum_pp=('pp','sum'),
             eligible=('eligible','sum'),stable=('valid','sum'),rank_loss=('rank_loss','sum'),
             sigma=('sigma','median'),vif=('vif','median'),gap=('gap','median'))
    for k in metrics:
        for p in ['B_','U_','d_']:agg[p+k]=(p+k,'mean')
        agg[k+'_pairs']=('d_'+k,'count')
    save('shape',f.groupby(core+['isolated','state']).agg(**agg).reset_index())
    save('spacing',f.groupby(core+['isolated','band','state']).agg(**agg).reset_index())
    rows=[]
    for key,x in f.groupby(core+['isolated','state']):
        for label,w in [('bottom',x.weight5),('rest',1-x.weight5)]:
            t=dict(zip(core+['isolated','state'],key))
            t.update(group=label,mass=w.sum(),sum_pp=w@x.pp)
            for k in metrics:
                num=x['d_'+k]
                den=w[num.notna()].sum()
                t[k+'_mass']=den
                t[k]=w@num.fillna(0)/den if den else np.nan
            rows.append(t)
    save('tail_shape',rows)

def simulation(q):
    weights=np.random.default_rng(298021).multinomial(12,[1/12]*12,4000)
    W=np.vstack((np.ones(12),weights))
    fields=['total','free','G','N','GN','GE','baseF','endF','Bextra','Uextra','Bunmatched','Uunmatched','dE',
        'Bweak','Bweak_joint','Uweak_joint','BJ','UJ','BP','UP','common','onlyB','onlyU','forecastB','forecastU']+CATS+FLOW
    rows=[]
    strata=[]
    for (kind,contrast),g in q.groupby(['kind','contrast']):
        for spec,x in cuts(g):
            if spec=='color' and kind!='Probe': continue
            a=x.groupby('cluster')
            assert list(a.groups)==list(range(80700,80712)) and a.size().nunique()==1
            m=a[fields].mean()
            t=pd.DataFrame(W@m.to_numpy()/12,columns=fields)
            t['forecast_rel']=100*(t.forecastU/t.forecastB-1)
            t['weak']=100*(t.Uweak_joint-t.Bweak_joint)/t.Bweak.replace(0,np.nan)
            t['shareB']=t.common/t.Bextra.replace(0,np.nan)
            t['shareU']=t.common/t.Uextra.replace(0,np.nan)
            tag=dict(kind=kind,contrast=contrast,spectrum=spec)
            for k,z in t.items():
                y=z.iloc[1:].dropna()
                rows.append(dict(tag,n=len(x),metric=k,value=z.iloc[0],valid=len(y),
                         lo=y.quantile(.025),hi=y.quantile(.975)))
            for key in [[],['cluster'],['seed'],['cluster','seed']]:
                for idx,v in (x.groupby(key) if key else [((),x)]):
                    d=dict(tag,cluster='all',seed='all',n=len(v))
                    d.update(dict(zip(key,idx)))
                    stats=v[fields].mean()
                    d.update(stats.to_dict())
                    for k in ['common','onlyB','onlyU','Bextra','Uextra','Bunmatched','Uunmatched','Bweak','Bweak_joint','Uweak_joint']+FLOW:
                        d['sum_'+k]=v[k].sum()
                    d['weak']=100*(stats.Uweak_joint-stats.Bweak_joint)/stats.Bweak if stats.Bweak else np.nan
                    for c in 'BU':
                        den=stats[c+'extra']
                        d['share'+c]=stats['common']/den if den else np.nan
                    strata.append(d)
    save('intervals',rows)
    save('simulation',strata)

if __name__=='__main__':
    d,r,f,y=[load(OUT,k) for k in ['folds','references','fixed','flows']]
    physical=d[d.panel!='Q']
    field(physical,r,y)
    tails(f,r,physical)
    simulation(d[d.panel=='Q'])

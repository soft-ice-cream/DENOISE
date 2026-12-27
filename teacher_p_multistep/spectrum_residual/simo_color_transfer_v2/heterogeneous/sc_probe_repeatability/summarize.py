"""Paired cluster resampling of the four source-root outcomes."""
from audit import D, save, SPECTRA, csv
import numpy as np
import pandas as pd
import json

CLUSTERS=list(range(80700,80712))
GROUP=['model','batch','compare']
CELLS=['n11','n10','n01','n00']
VALS=CELLS+['D','toBatch','toMethod','revR','revC']
W=np.vstack([np.ones(12,dtype=int),np.random.default_rng(298021).multinomial(12,[1/12]*12,4000)])

def stats(r,draws):
    for k,y in draws.items():
        r[k]=y[0]
        ok=y[1:][np.isfinite(y[1:])]
        r[k+'_n']=len(ok)
        r[k+'_lo'],r[k+'_hi']=np.quantile(ok,[.025,.975]) if len(ok) else (np.nan,np.nan)
    return r

def estimate(tag,x,intervals,clusters):
    draws=[]
    for w in SPECTRA:
        a=x[x.spectrum==w]
        g=a.groupby('cluster')
        c=g[VALS].sum().reindex(CLUSTERS,fill_value=0)
        c['groups']=g.size().reindex(CLUSTERS,fill_value=0)
        c['nonempty']=a[a.D>0].groupby('cluster').size().reindex(CLUSTERS,fill_value=0)
        clusters.append(c.reset_index().assign(**tag,spectrum=w))
        n=W@c.D.to_numpy()
        def pct(y):
            return np.divide(100*(W@y.to_numpy()),n,out=np.full(len(n),np.nan),where=n>0)
        val=dict(R=pct(c.n11+c.n10),C=pct(c.n11+c.n01),delta=pct(c.n10-c.n01),
                 reverse=pct(c.revR-c.revC),reverseR=pct(c.revR))
        assert np.allclose(val['delta'],val['R']-val['C'],equal_nan=True)
        row=dict(tag,spectrum=w,coverage=g.ngroups,**c.sum().to_dict())
        intervals.append(stats(row,val))
        draws.append(val)
    z={k:np.mean([v[k] for v in draws],axis=0) for k in draws[0]}
    # Summed counts are for exposure only. Rates above have equal spectrum weight.
    row=dict(tag,spectrum='equal',coverage=min(x[x.spectrum==w].cluster.nunique() for w in SPECTRA),
             groups=len(x),nonempty=int((x.D>0).sum()),**x[VALS].sum().to_dict())
    intervals.append(stats(row,z))
    return z

def choice(x,repeated,calibration):
    z=x[(x.spectrum=='equal')&(x.model!='Ws')]
    a=z[z.scope=='main']
    control=z[z.scope=='available']
    assert len(a)==len(control)==4
    n=repeated.groupby('model').exclusive.sum().reindex(['ST0','ST1'],fill_value=0)
    support=bool((a.coverage==12).all() and (a.delta_n>=3800).all() and a.delta.notna().all())
    above=bool((a.delta_lo>5).all() and (n>0).all())
    low=bool((a.R_hi<=15).all() and (a.delta_lo>=-5).all() and (a.delta_hi<=5).all())
    reverse=bool((a.reverse_lo>5).all())
    flip=bool((control.delta.to_numpy()*a.delta.to_numpy()<0).any())
    candidate='unresolved'
    if support and not flip:
        if above and reverse and control.delta.notna().all():candidate='locate'
        if low and (a.reverseR_hi<=15).all() and (a.reverse_lo>=-5).all() and (a.reverse_hi<=5).all():candidate='low'
    return dict(coverage=support,above=above,low=low,reverse_above=reverse,
         control_sign_reversal=flip,branch=candidate,exclusive=n.astype(int).to_dict(),
         calibration=calibration)

def main():
    x=csv(D,'counts')
    x=x[x.valid==1].copy()
    assert not x.duplicated(['uid','spectrum']+GROUP).any()
    assert np.array_equal(x.D,x[CELLS].sum(axis=1))
    intervals,clusters,diffs=[],[],[]
    for key,g in x.groupby(GROUP):
        part=dict(zip(GROUP,key))
        scopes=dict(main=g,available=g[g.available==1],equalS=g[g.calibration=='equal'],
                    changedS=g[g.calibration=='changed'])
        z={k:estimate(dict(part,scope=k),v,intervals,clusters) for k,v in scopes.items()}
        valid=np.isfinite(z['equalS']['R'][1:])&np.isfinite(z['changedS']['R'][1:])
        if valid.sum()>=3800:
            diffs.append(stats(part,{'same_minus_changed':z['equalS']['R']-z['changedS']['R']}))
    x=pd.DataFrame(intervals)
    save('intervals',x)
    save('clusters',pd.concat(clusters,ignore_index=True),True)
    save('calibration_contrast',diffs if diffs else pd.DataFrame(columns=GROUP+['same_minus_changed']))
    rep=pd.read_csv(D/'repeat.csv')
    rep=rep[rep.valid==1]
    save('repeat_summary',rep.groupby(['model','spectrum','wsO','wsV']).agg(
        repeated=('uid','size'),exclusive=('exclusive','sum'),parents=('uid','nunique'),
        clusters=('cluster','nunique')).reset_index())
    ids=pd.read_csv(D/'identity.csv')
    cal=ids[ids.valid==1].calibration.value_counts().to_dict()
    dec=choice(x,rep,cal)
    (D/'decision.json').write_text(json.dumps(dec,sort_keys=True,indent=2)+'\n')
    print('::notice::Screen '+str(dec))
    for row in x[(x.spectrum=='equal')&(x.scope=='main')].itertuples():
        print(f'::notice::{row.model}/{row.batch} vs {row.compare} R {row.R:.4f} C {row.C:.4f} delta {row.delta:.4f} [{row.delta_lo:.4f}, {row.delta_hi:.4f}]')

if __name__=='__main__':main()

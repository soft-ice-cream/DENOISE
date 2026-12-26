"""Reduce sealed paired blocks on Actions only. No solver, teacher or training dependency."""
from pathlib import Path
import numpy as np
import pandas as pd
from collections import defaultdict
from verify import read,main as verify

root=Path(__file__).resolve().parent
dest=root/'summary'
key=['panel','kind','db','cal','spectrum']
index=['uid','site','cluster']
metrics=['f1','paired','J','P','R','rejected','unmatched','weak_joint','weak','near_both','forecast',
         'direct','frf','modal_frf','shape','df','dz','f_bias','z_bias','err_energy','paired_energy']
def save(name,df):
    df.to_csv(dest/(name+'.csv'),index=False,float_format='%.12g')
def method(s):
    return s.str.replace(r'[01]','',regex=True)
def expand(d):
    a=d[d.spectrum!='W'].copy()
    a['spectrum']='Color'
    return pd.concat([d,a],ignore_index=True)
def collect():
    tables=defaultdict(list)
    for path in sorted((root/'artifacts').glob('*/*/ledger.json')):
        info=read(path)
        def load(table):
            return pd.read_csv(path.parent/(table+'.csv.gz'),low_memory=False).assign(**{k:info[k] for k in ['panel',*index]})
        scores=load('scores')
        scores.method=method(scores.method)
        group=key+index+['reference','gate','method']
        tables['unit'].append(expand(scores).groupby(group,as_index=False)[metrics].mean())
        p=load('poles')
        if info['panel']=='Q':
            rid=['case','holdout','method','j']
            truth=p[p.reference=='truth'].copy()
            proxy=p[p.reference=='held']
            both=truth.merge(proxy[rid+['paired','joint']],on=rid,validate='1:1',suffixes=('','_held'))
            assert len(both)==len(truth)==len(proxy)
            both.method=method(both.method)
            tables['identity'].append(both.groupby(key+['method','paired','joint','paired_held','joint_held','positive'],as_index=False).size())
        r=load('reference')
        primary='truth' if info['panel']=='Q' else 'held'
        r=r[r.reference==primary].copy()
        r['level']=np.where(r.weak==1,'weak',np.where(r.near==1,'near','other')) if primary=='truth' else 'held'
        r.method=method(r.method)
        tables['reasons'].append(r.groupby(key+['method','level','reason'],as_index=False).size())
        p.method=method(p.method)
        p['mult']=(p['size']>1).astype(int)
        p['mac_state']=np.where(p.paired==0,'unassigned',np.where(p.joint==0,'rejected','pass'))
        p['local_plus']=(p.local>0).astype(int)
        p['level']=np.where(p.paired==0,'unknown',np.where(p.weak.isna(),'held',np.where(p.weak==1,'weak','regular')))
        tables['support'].append(p.groupby(key+['reference','method','mult','mac_state','level','positive','local_plus'],as_index=False).agg(
             n=('j','size')))
        g=load('groups')
        g=g[g['nA']>1].copy()
        g.method=method(g.method)
        g['rank_match']=(g.rankA==g.rankB).astype(int)
        g['max_angle']=g.angles.astype(str).map(lambda x: max(map(float,x.split('|'))))
        g.loc[(g.saturated>0)|(g.rank_match==0),'max_angle']=np.nan
        tables['groups'].append(g.groupby(key+['reference','method','positive','rank_match','saturated'],as_index=False).agg(
            n=('nA','size'),angles=('max_angle','count'),sum_angle=('max_angle','sum')))
        changes=load('changes')
        for k in ['left','right']:changes[k]=method(changes[k])
        tables['changes'].append(expand(changes).groupby(key+index+['left','right'],as_index=False)[['gained','dropped','add','remove']].mean())
        probe=load('probe')
        probe['kept']=(probe.status=='kept').astype(int)
        counts=probe.groupby(['case','holdout','method','amount']).kept.sum().unstack()
        counts['ulp_flip']=(counts['ulp']!=counts['1']).astype(int)
        counts['small_flip']=(counts['0.01']!=counts['0']).astype(int)
        tables['probe'].append(dict(**{k:info[k] for k in ['panel',*index]},**counts.mean().to_dict()))
        for v in info['replay']: tables['replay'].append(dict(**{k:info[k] for k in ['panel',*index]},**v))
    return {k:pd.DataFrame(v) if isinstance(v[0],dict) else pd.concat(v,ignore_index=True) for k,v in tables.items()}

def rates(d):
    d['ratio']=d.err_energy/d.paired_energy
    d['weak_recall']=d.weak_joint/d.weak
    return d

def contrasts(unit):
    pairs=[('Tune','Wjoint'),('MC','Wjoint'),('Tune','raw'),('Tune','A'),('A','MC'),('MC','raw'),
           ('Guard','Dead'),('Dead','A'),('Norm','Guard'),('Tune','Norm'),('Tune','MC'),
           ('Wjoint@MC','Wjoint'),('MC@Wjoint','MC'),('Wjoint@Tune','Wjoint'),('Tune@Wjoint','Tune')]
    rng=np.random.default_rng(297021)
    weights=rng.multinomial(12,np.ones(12)/12,size=4000)
    out=[]
    for tag,g in unit[(unit.gate==3)&unit.spectrum.isin(['Color','W'])].groupby(key+['reference']):
        sim=tag[0]=='Q'
        g=g.sort_values('uid')
        W=np.vstack([np.ones(12),weights]) if sim else np.ones((1,len(g.uid.unique())))
        arrays={}
        for method0,z in g.groupby('method'):
            assert not z.uid.duplicated().any()
            if sim:
                assert list(z.cluster.unique())==list(range(80700,80712))
                z=z.groupby('cluster')[metrics].mean()
            d=pd.DataFrame(W@z[metrics].values/W.sum(axis=1)[:,None],columns=metrics)
            arrays[method0]=rates(d)
        for a,b in pairs:
            x,y=arrays[a],arrays[b]
            row=dict(zip(key+['reference'],tag),method=a,baseline=b)
            for n,v in [('f1_pp',100*(x.f1-y.f1)),('weak_pp',100*(x.weak_recall-y.weak_recall)),
                        ('forecast_pct',100*(x.forecast/y.forecast-1)),('near_pp',100*(x.near_both-y.near_both))]:
                row[n]=v.iloc[0]
                if sim and np.isfinite(v.iloc[0]):
                    row[n+'_lo'],row[n+'_hi']=np.nanpercentile(v.iloc[1:],[2.5,97.5])
            out.append(row)
    return pd.DataFrame(out)

def main():
    verify()
    dest.mkdir()
    T=collect()
    unit=T['unit']
    headline=rates(unit.groupby(key+['reference','gate','method'],as_index=False)[metrics].mean())
    save('headline',headline)
    save('paired',contrasts(unit))
    for k in ['unit','probe','replay','changes']:save(k,T[k])
    for k,values in [('support',['n']),('identity',['size']),('reasons',['size']),('groups',['n','angles','sum_angle'])]:
        d=expand(T[k])
        d=d.groupby([x for x in d.columns if x not in values],as_index=False)[values].sum()
        save(k,d)
        if k=='support':
            d=d[d.spectrum.isin(['Color','W'])].copy()
            d['s']=d.n*d.positive
            d['ls']=d.n*d.local_plus
            d['joint_s']=d.n*d.positive*d.local_plus
            d['multi']=d.n*d.mult
            group=key+['reference','method','mac_state']
            a=d.groupby(group,as_index=False)[['n','s','ls','joint_s','multi']].sum()
            for c in ['s','ls','joint_s','multi']:a[c+'_pct']=100*a[c]/a.n
            save('shares',a)
    d=unit[(unit.gate==3)&(unit.panel=='T')&unit.spectrum.isin(['W','Color'])]
    save('placements',rates(pd.concat([d,d[d.site!='M4'].groupby(key+['method','reference'],as_index=False)[metrics].mean().assign(site='other5')],ignore_index=True)))
    u=unit[(unit.gate==3)&(unit.panel=='Q')&unit.spectrum.isin(['W','Color'])]
    wide=u.pivot(index=key+index+['method'],columns='reference',values='f1').reset_index()
    wide['gap_pp']=100*(wide.held-wide.truth)
    save('dual',wide)
    deltas=wide.pivot(index=key+index,columns='method',values=['truth','held'])
    rows=[]
    for a,b in [('Tune','Wjoint'),('MC','Wjoint'),('Tune','raw')]:
        dt=deltas.truth[a]-deltas.truth[b]
        dh=deltas.held[a]-deltas.held[b]
        frame=pd.DataFrame(dict(gap_true=dt*100,gap_proxy=dh*100,shift=(dh-dt)*100,
            positive_to_negative=((dt>0)&(dh<0)).astype(int),negative_to_positive=((dt<0)&(dh>0)).astype(int))).reset_index()
        for tags,z in frame.groupby(key):
            v=z.groupby('cluster').mean(numeric_only=True)['shift'].to_numpy()
            assert len(v)==12
            draws=np.random.default_rng(297021).multinomial(12,np.ones(12)/12,size=4000)@v/12
            lo,hi=np.percentile(draws,[2.5,97.5])
            rows.append(dict(zip(key,tags),method=a,baseline=b,true_pp=z.gap_true.mean(),
                proxy_pp=z.gap_proxy.mean(),shift_pp=z['shift'].mean(),lo=lo,hi=hi,
                wins_to_losses=z.positive_to_negative.sum(),losses_to_wins=z.negative_to_positive.sum()))
    save('bias',pd.DataFrame(rows))
    save('change_means',T['changes'].groupby(key+['left','right'],as_index=False)[['gained','dropped','add','remove']].mean())
    save('probe_means',T['probe'].groupby('panel',as_index=False)[['0','0.01','0.1','1','ulp','ulp_flip','small_flip']].mean())
    print('Complete',len(unit),len(headline))
if __name__=='__main__':main()

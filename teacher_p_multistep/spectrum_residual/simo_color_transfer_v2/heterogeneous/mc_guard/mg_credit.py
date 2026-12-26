"""Post-hoc accounting only. No refit, new forward, selection, or change to the predeclared gates."""
from mg_tables import *
IDS=['panel','uid','site','cluster','batch','kind','db','spectrum','cal','gate','holdout']
COUNTS=['R','P','J','paired','unmatched','rejected','f1','forecast','err_energy','matched_energy']
GKEY=['source','panel','method','ref','kind','db','spectrum','cal','gate']
VALUES=['freq_pp','MAC_pp','extra_pp','total_pp','dpaired','drejected','dextra','dJ',
        'pred','base_pred','signal_error','base_error','matched','consistent_j','unchanged_pairs']
def account(a,b,method,ref,source):
    assert a.index.is_unique and b.index.is_unique
    if ref=='matched':
        q=[k for k in IDS if k!='cal']
        f=b.reset_index()
        f=f[f.cal=='L4'].set_index(q)
        assert f.index.is_unique
        g=a.index.droplevel('cal')
        b=f.loc[g,COUNTS].set_axis(a.index,axis=0)
    else:
        b=b.loc[a.index]
    assert len(a)==len(b) and np.array_equal(a.R,b.R)
    s1=1./(a.R+a.P);s0=1./(b.R+b.P)
    k=(s1+s0)*100;v=(a.J+b.J)*s1*s0*100
    r=pd.DataFrame(index=a.index)
    r['freq_pp']=(a.paired-b.paired)*(k-v)
    r['MAC_pp']=-(a.rejected-b.rejected)*k
    r['extra_pp']=-(a.unmatched-b.unmatched)*v
    r['total_pp']=100*(a.f1-b.f1)
    r['dpaired']=a.paired-b.paired
    r['drejected']=a.rejected-b.rejected
    r['dextra']=a.unmatched-b.unmatched
    r['dJ']=a.J-b.J
    r['pred']=a.forecast;r['base_pred']=b.forecast
    r['signal_error']=a.err_energy;r['base_error']=b.err_energy;r['matched']=a.matched_energy
    r['consistent_j']=(a.J==b.J).astype(float)
    r['unchanged_pairs']=(a.paired==b.paired).astype(float)
    gap=(r.freq_pp+r.MAC_pp+r.extra_pp-r.total_pp).abs().max()
    assert gap<1.e-8 and np.isfinite(r.values).all().all()
    z=r.reset_index()
    z['method']=method;z['ref']=ref;z['source']=source
    return z,float(gap)

def collect(source,pre,dest):
    tag='mgustats' if pre=='U' else 'mgdrift'
    stats=verify_stage(tag)
    parts=[pre+k for k in PARTS]
    for k in parts:
        assert stats['inputs'][k]==sha(OUT/k/'OK.json')
        verify_stage(k)
    a=load(parts,'scores')
    assert len(a)==stats['scores']
    s=a[a.spectrum.isin(COLOR)].copy()
    del a
    cache={m:v.set_index(IDS)[COUNTS].sort_index() for m,v in s.groupby('method')}
    del s
    pieces=[];maxg=0.;n=0
    choices=[('Tune','raw'),('Tune','A'),('Tune','Wjoint'),('Tune','Guard')]
    choices+=([('Tune','Norm'),('Guard','raw'),('A','raw')] if pre=='U' else [('Tune','matched')])
    for m,r in choices:
        for i in '01':
            base=cache[m+i] if r=='matched' else cache[r] if r in ('raw','Wjoint') else cache[r+i]
            x,g=account(cache[m+i],base,m,r,source)
            n+=len(x);maxg=max(g,maxg)
            x['spectrum']='Color'
            parts0=grouped(x,GKEY+UNIT,VALUES)
            parts0['seed']=i
            pieces.append(parts0)
    u=grouped(pd.concat(pieces,ignore_index=True),GKEY+UNIT,VALUES)
    assert u.groupby(GKEY).size().eq(u.groupby(GKEY).size().index.get_level_values('panel').map(SIZES)).all()
    h=csv(OUT/tag/'headline.csv')
    h=h[h.spectrum=='Color'].set_index(['panel','kind','db','spectrum','cal','gate','method'])
    agg=grouped(u,GKEY,VALUES)
    for t in agg.itertuples():
        k=(t.panel,t.kind,t.db,t.spectrum,t.cal,t.gate,t.method)
        k2=(t.panel,t.kind,t.db,t.spectrum,'L4' if t.ref=='matched' else t.cal,t.gate,t.method if t.ref=='matched' else t.ref)
        assert abs(t.total_pp-100*(h.loc[k,'f1']-h.loc[k2,'f1']))<1.e-8
    return u,dict(folds=n,cells=len(agg),max_closure=maxg,sha=sha(OUT/tag/'OK.json'))
def main(task):
    dest=OUT/task
    checkprev();verify_stage('mgread')
    u0,d0=collect('P0','U',dest)
    u1,d1=collect('P1','S',dest)
    u=pd.concat([u0,u1],ignore_index=True)
    write(dest,'units',u)
    draws=np.random.default_rng(295021).integers(0,12,(4000,12))
    M=np.array([np.bincount(x,minlength=12) for x in draws])/12.
    rows=[]
    for key,f in u.groupby(GKEY):
        tag=dict(zip(GKEY,key))
        z=[('all',f)]
        if tag['panel']=='T':z+=[('M4',f[f.site=='M4']),('other',f[f.site!='M4'])]
        for name,v in z:
            m=v[VALUES].mean()
            r=dict(tag,group=name,n=len(v),**m.to_dict())
            r['net_relative_prediction']=m.pred/m.base_pred-1.
            r['f1_losses']=int((v.total_pp< -1.e-8).sum())
            r['f1_gains']=int((v.total_pp>1.e-8).sum())
            r['f1_down_pred_up']=int(((v.total_pp< -1.e-8)&(v.pred<v.base_pred)).sum())
            r['energy_increased']=int((v.signal_error>v.base_error).sum())
            if tag['panel']=='Q':
                t=v.groupby('cluster')[['freq_pp','MAC_pp','extra_pp','total_pp']].mean().sort_index()
                assert len(t)==12
                w=M@t.values
                for c,label in enumerate(t.columns):r[label+'_lo'],r[label+'_hi']=np.quantile(w[:,c],[.025,.975])
            rows.append(r)
    s=write(dest,'attribution',rows,False)
    gap=(s.freq_pp+s.MAC_pp+s.extra_pp-s.total_pp).abs().max()
    assert gap<1.e-8
    q=s[(s.source=='P0')&(s.panel=='Q')&(s.db==30)&(s.cal=='L16')&(s.kind=='Probe')&
        (s.gate==3)&(s.method=='Tune')&(s.ref=='raw')]
    assert len(q)==1 and q.iloc[0].consistent_j==1 and q.iloc[0].unchanged_pairs==1
    seal(dest,['mg_tables.py','mg_credit.py','CREDIT_RULE.md'],inputs={k:sha(OUT/k/'OK.json') for k in ['mgread','mgustats','mgdrift']},
        P0=d0,P1=d1,updates=0,nfe=0,rows=len(s),gap=gap)
    print('Scored existing folds',d0,d1,len(s),gap)
if __name__=='__main__':main(sys.argv[1])

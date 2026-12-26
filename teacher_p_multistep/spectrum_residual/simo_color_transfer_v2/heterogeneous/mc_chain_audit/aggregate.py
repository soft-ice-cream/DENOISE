"""Summaries preserve condition pairing. Intervals resample QN centers of excitation."""
from book import *
S=BASE/'summary'
def emit(k,a):
    a.to_csv(S/(k+'.csv'),index=False,float_format='%.12g')
def family(v):
    return v.str.replace(r'[01]$','',regex=True)
def pooled(df,key,fields):
    return df.groupby(key,dropna=False,as_index=False)[fields].mean()
def history(parts):
    changes=[];refs=[];events=[]
    for part in parts:
        for name,out in [('changes',changes),('ref',refs),('events',events)]:
            v=load(OUT/'archive',part+'_'+name)
            v['pair']=family(v.left)+'-'+family(v.right)
            if name=='changes':
                assert abs(v.jpp+v.ppp-v.pp).max()<1e-8
                changes.append(v)
            else:
                out.append(v.loc[(v.kind=='Probe')|((v.db==5)&(v.cal=='L4')&(v.spectrum!='W'))])
    x=pd.concat(changes)
    k=['panel','kind','db','cal','spectrum','pair']
    fields=['pp','jpp','ppp','add','remove','gained','dropped','common','same_count_swap']
    emit('historical',pooled(x,k,fields))
    x=x.loc[(x.kind=='Probe')|((x.db==5)&(x.cal=='L4')&(x.spectrum!='W'))]
    k=['panel','kind','pair']
    a=x.groupby(k).agg(n=('pp','size'),pp=('pp','mean'),numerator=('jpp','mean'),denominator=('ppp','mean'),
            gained=('gained','sum'),lost=('dropped','sum'),added=('add','sum'),removed=('remove','sum'),swap=('same_count_swap','sum'))
    emit('account',a.reset_index())
    emit('by_site',pooled(x,k+['uid','site'],fields))
    for name,arr,cats in [('reference',refs,['reason']),('candidate',events,['paired','joint'])]:
        z=pd.concat(arr)
        for suf,g in [('',k),('_site',k+['uid','site'])]:
            d=z.groupby(g+['sign']+cats,dropna=False).agg(events=('pp','size'),pp=('pp','sum')).reset_index()
            d=d.merge(x.groupby(g).size().reset_index(name='folds'),on=g,validate='m:1')
            d.pp/=d.folds
            emit(name+suf,d)
    t=a.loc['T','Added','Wjoint-Tune']
    assert list(t[['lost','gained','added','removed']])==[210,122,822,516]
    assert abs(t.pp+9.44430525281)<1e-8
    return len(pd.concat(changes))

def balance(q):
    key=['panel','uid','site','cluster','arm','alpha','source','model']
    q['model']=family(q.method);q['source']=family(q.origin)
    q['changed']=(q['add']!=q.remove).astype(int)
    q['certain']=q.seeds+q.merged
    q['possible']=q.certain+q.ambiguous
    q['f1pp']=q.f1*100
    cols=['P','J','unmatched','rejected','weak','f1pp','held','changed','swap','add','remove','extra','seeds','merged',
        'none','ambiguous','kept','certain','possible','rel','jump','coh','rho1','rho2','rho4','base_jump','base_coh','base_rho1','scale']
    p=pooled(q,key,cols)
    emit('by_parent',p)
    ix=['panel','arm','alpha','source','model']
    emit('means',pooled(p,ix,cols))
    r=p[p.panel=='Q'].groupby(['arm','alpha','model','cluster'])[cols].mean()
    rng=np.random.default_rng(298021)
    w=rng.multinomial(12,np.ones(12)/12,4000)
    rows=[];detail=[]
    def estimate(key,v,den=None):
        x=v.to_numpy()
        assert len(x)==12
        if den is None:d=np.ones(len(x))
        else:d=den.to_numpy()
        if not np.isfinite(x).all() or not d.sum():return
        y=w@d
        u=(w@x)[y>0]/y[y>0]
        lo,hi=np.quantile(u,[.025,.975])
        rows.append(dict(test=key,value=x.sum()/d.sum(),low=lo,high=hi,positive=int((x>0).sum()),negative=int((x<0).sum())))
        for g,a,b in zip(v.index,x,d):detail.append(dict(test=key,cluster=g,num=a,den=b))
    base=r.loc['end',1.,'raw']
    fields=cols[:20]
    for a in [.01,1.]:
        for arm in ['dose','equal','common','iid']:
            for m in ['MC','Wjoint','Tune']+(['A'] if arm in ('dose','equal') else []):
                t=r.loc[arm,a,m]
                tag=f'{arm}/{a}/{m}/'
                for c in fields:
                    estimate(tag+c,t[c])
                    if c in ['unmatched','J','weak','held','f1pp']:estimate(tag+'net_'+c,t[c]-base[c])
                for c in ['certain','possible','seeds','none','kept','ambiguous']:
                    estimate(tag+c+'_share',t[c],t.extra)
        for arm in ['dose','common']:
            delta={m:r.loc[arm,a,m]-r.loc['iid',a,m] for m in ['MC','Wjoint','Tune']}
            delta['interaction']=delta['MC']-delta['Wjoint']
            for m,t in delta.items():
                for c in fields:estimate(f'{arm}-iid/{a}/{m}/{c}',t[c])
        for c in fields:
            estimate(f'equal/{a}/MC-Wjoint/{c}',r.loc['equal',a,'MC'][c]-r.loc['equal',a,'Wjoint'][c])
    compare=[]
    for left,right in [('A','Dead'),('Dead','Guard'),('Guard','Norm'),('Norm','Tune'),('Pre','Tune'),
                       ('Dead','FlatGuard'),('Pre','FlatTune'),('FlatGuard','Guard'),('FlatTune','Tune')]:
        t=p[p.arm=='end'].set_index(['model','panel','uid','site','cluster'])
        v=(t.loc[right,fields]-t.loc[left,fields]).reset_index()
        v['pair']=left+'-'+right
        compare.append(v)
        z=v[v.panel=='Q'].groupby('cluster')[fields].mean()
        for c in fields:estimate('gate/'+left+'-'+right+'/'+c,z[c])
    u=pd.concat(compare)
    emit('switch_site',u)
    emit('switch',pooled(u,['panel','pair'],fields))
    emit('interval',pd.DataFrame(rows));emit('clusters',pd.DataFrame(detail))

def exposure(g):
    g['model']=family(g.method)
    g['changed']=(g.event!='stable').astype(int)
    k=['panel','uid','site','model','kind','changed']
    t=g.groupby(k).agg(count=('event','size'),exposure=('exposure','mean'),gradient=('grad','mean'),
         coverage=('coverage','mean'),excess=('excess','mean'),adjacent=('adjacent','mean'),
         transition=('transition','sum'),bins=('n','sum'),energy=('energy','sum'),removed=('removed','sum')).reset_index()
    t['frequency']=t.transition/t.bins
    t['fraction']=t.removed/t.energy
    emit('exposure_site',t)
    emit('exposure',pooled(t,['panel','model','kind','changed'],['count','exposure','gradient','frequency','fraction','coverage','excess','adjacent']))

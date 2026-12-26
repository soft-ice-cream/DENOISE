"""Independent reconstruction from persisted event rows, including attainable count extrema."""
from records import *

def gather(name,N):
    files=sorted(D.glob('*/*/'+name+'.csv.gz'))
    if N:assert len(files)==N,(name,len(files))
    return pd.concat([pd.read_csv(f,low_memory=False) for f in files],ignore_index=True)
def model(g):
    g['model']=g.method.replace({'Tune0':'Tune','Tune1':'Tune'})
    return g
def qn():
    e=model(gather('events',96));x=model(gather('members',None));c=model(gather('cases',96))
    # run.py writes no member file for a parent without any new unassigned proposals.
    assert set(x.uid)==set(e.loc[e.role=='added','uid'])
    assert set(e.uid)==set(c.uid)==set(range(645600,645696))
    key=['uid','trace','j']
    assert len(c)==2304 and not c.duplicated(key[:2]).any()
    assert not e.duplicated(key).any() and not x.duplicated(key+['order']).any()
    t=e[e.role=='added'].copy()
    assert len(t)==c.extra.sum() and len(x)==t.length.sum()
    case_counts=t.groupby(key[:2]).size().reindex(c.set_index(key[:2]).index,fill_value=0)
    assert np.array_equal(case_counts.to_numpy(),c.extra.to_numpy())
    for name,n in [('MC',[576,77,8,72,4,12,56,48]),('Tune',[1152,141,22,126,32,31,63,60])]:
        a=c[c.model==name];b=t[t.model==name]
        assert [len(a),a.changed.sum(),a.swap.sum(),len(b),*(sum(b.status==s) for s in ['short','ambiguous','none']),sum(b.status.eq('none')&b.freq_only.eq('none'))]==n
    for r in x.itertuples():
        direct=json.loads(r.direct);steps=json.loads(r.steps)
        valid=all(v[2] for v in [direct,*steps]) and r.direct_index==r.raw_index
        assert r.strict==valid
        if valid:
            assert r.trajectory.split('|')[-1]=='keep'
            assert (r.cause=='filtered')==(r.raw_reason!='keep')
        for h in [direct,*steps]:
            assert h[2]==int(h[1] and h[3]*2<h[6])
    k=x.groupby(key).agg(n=('order','size'),sure=('strict','sum'),filtered_n=('cause',lambda v:(v=='filtered').sum()))
    a=t.merge(k,on=key,validate='1:1')
    assert a.n.eq(a.length).all() and a.filtered.eq(a.filtered_n).all() and a.sure.eq(a.confirmed).all()
    v=np.select([(a.n!=a.sure)|(a['mask']=='replacement'),a['mask']=='lost'],['uncertain','dependent'],'other')
    assert a.verdict.eq(v).all()
    e['certain']=e.verdict.eq('dependent').astype(int)
    e['possible']=e.verdict.ne('other').astype(int)
    e['complete']=e.confirmed.eq(e.length).astype(int)
    e['any_filtered']=(e.filtered>0).astype(int)
    e['loose_dep']=e.loose.eq('dependent').astype(int)
    e['loose_full']=e.weak.eq(e.length).astype(int)
    e['one_more']=(e.segment_only>0).astype(int)
    e['conflicts']=(e.conflict>0).astype(int)
    e['n']=1
    cols=['n','complete','any_filtered','certain','possible','loose_dep','loose_full','one_more','conflicts']
    save('controls',e.groupby(['model','role'])[cols].sum().reset_index(),True)
    m=x.merge(t[key+['status']],on=key,validate='m:1')
    assert len(m)==len(x)
    save('member_causes',m.groupby(['model','status','cause','raw_reason']).size().reset_index(name='n'),True)
    save('source',e[e.role=='added'].groupby(['model','status'])[cols].sum().reset_index(),True)
    save('per_parent',e.groupby(['uid','cluster','model','role','status'])[cols].sum().reset_index(),True)
    # Same resampled clusters across models and estimands. Zero denominators omitted.
    seed,reps=cfg['bootstrap']
    weights=np.random.default_rng(seed).multinomial(12,[1/12]*12,reps)
    rows=[];clusters=[]
    for name,group in e[e.role=='added'].groupby('model'):
        for scope,y in [('all',group),('none',group[group.status=='none'])]:
            z=y.groupby('cluster')[cols].sum().reindex(range(80700,80712),fill_value=0)
            assert z.n.sum()==len(y)
            clusters.append(z.reset_index().assign(model=name,scope=scope))
            den=weights@z.n.to_numpy()
            for col in cols[1:]:
                num=weights@z[col].to_numpy()
                valid=den>0
                l,h=np.quantile(num[valid]/den[valid],[.025,.975])
                rows.append(dict(model=name,scope=scope,metric=col,n=len(y),count=z[col].sum(),share=z[col].sum()/len(y),
                    low=l,high=h,valid=valid.sum(),clusters_above_half=int((2*z[col]>z.n).sum()),clusters_nonempty=int((z.n>0).sum())))
    save('clusters',pd.concat(clusters),True);save('intervals',rows,True)
    return dict(cases=len(c),proposals=len(e),added=len(t),members=len(x))
def field():
    x=gather('reference',22);b=gather('bounds',22);f=gather('effects',22);d=gather('missing',22)
    key=['panel','uid','case','holdout','seed']
    assert not x.duplicated(key+['ref']).any() and not b.duplicated(key+['category']).any()
    assert not d.duplicated(key).any() and not f.duplicated(key+['metric']).any()
    assert len(f)==3*792 and len(b)==2*792 and len(d)==792
    assert d.R.sum()==len(x)
    assert np.max(abs(f.UU-f.WW-f.nomination-f.fit))<1e-10
    assert np.max(abs(f.nomU-f.nomW-f.interaction))<1e-10
    z=x[x.mac_event==1].copy()
    assert (z.Wj.notna()&z.Uj.notna()).all()
    bk=key+['category']
    sizes=z.groupby(bk).size().to_dict()
    names=['nomination','fit','both','either']
    for r in b.itertuples():
        s=sizes.get(tuple(getattr(r,k) for k in bk),0)
        assert s==r.size
        # Enumerate all 2x2 hit contingency tables within the affected subset.
        if not s:continue
        a=int(r.category=='lost')
        possibilities=[]
        for i in range(s+1):
            if not 0<=r.wu-i<=r.m-s:continue
            for j in range(s+1):
                if not 0<=r.uw-j<=r.n-s:continue
                for h in range(min(i,j)+1):
                    if i+j-h>s:continue
                    one=[i-h,j-h,h,s-i-j+h]
                    possibilities.append(one if a else [one[1],one[0],one[3],one[2]])
        for label,col in zip(names,zip(*possibilities,strict=True),strict=True):
            assert (min(col),max(col))==(getattr(r,label+'_lo'),getattr(r,label+'_hi'))
    for p,expected,score in [('T',[216,210,122,130,51,822,516],-9.44430525),('F',[576,172,1525,104,473,3061,1277],12.83703679)]:
        u=x[x.panel==p];v=d[d.panel==p];q=z[z.panel==p]
        assert [len(v),sum(u.category=='lost'),sum(u.category=='gain'),sum(q.category=='lost'),sum(q.category=='gain'),v['add'].sum(),v.remove.sum()]==expected
        r=f[(f.panel==p)&(f.metric=='f1')]
        assert abs(r.total.mean()-score)<1e-6
        for col in ['WW','WU','UW','UU']:
            assert (r[col].between(0,100)).all()
    bcols=['size']+[n+t for n in names+['wu','uw'] for t in ['_lo','_hi']]
    fcols=['WW','WU','UW','UU','nomW','nomU','fitW','fitU','nomination','fit','interaction','total']
    for label,group in [('site',['panel','site']),('panel',['panel']),('subset',['panel','subset'])]:
        for t in [x,z,f,b]:t['subset']=np.where(t.panel=='T',np.where(t.site=='M4','M4','other5'),'all')
        save('bounds_'+label,b.groupby(group+['category'])[bcols].sum().reset_index(),True)
        save('effects_'+label,f.groupby(group+['metric'])[fcols].mean().reset_index(),True)
        save('diagnostic_'+label,z.groupby(group+['category']).agg(events=('ref','size'),common=('same','sum'),
             competition=('competition','sum'),no_recurrence=('recur',lambda v:sum(v==0)),two_recurring=('recur',lambda v:sum(v==2)),
             exact=('possible',lambda v:sum('|' not in s for s in v)),meanW=('Wmargin','mean'),meanU=('Umargin','mean')).reset_index(),True)
    save('patterns',z.groupby(['panel','category','possible']).size().reset_index(name='n'),True)
    save('reference_states',x.groupby(['panel','category','mac_event','same','competition','recur']).size().reset_index(name='n'),True)
    save('coverage',d.groupby('panel').agg(pairs=('R','size'),references=('R','sum'),WU_missing=('W','sum'),UW_missing=('U','sum')).reset_index(),True)
    return dict(comparisons=len(d),references=len(x),mac_events=len(z),missing_cross_fits=2*len(d))
def main():
    report=dict(**qn(),**field())
    print('::notice::'+str(report))
    put(B/'MANIFEST.json',dict(commit=os.environ['GITHUB_SHA'],run=os.environ['GITHUB_RUN_ID'],input=cfg,totals=report,
        files={f.relative_to(B).as_posix():sha(f) for f in sorted(D.rglob('*')) if f.is_file()},
        code={f.name:sha(f) for f in sorted(B.iterdir()) if f.suffix=='.py' or f.name in ['PROTOCOL.md','INPUTS.json','PLAN.md']}))
if __name__=='__main__':main()

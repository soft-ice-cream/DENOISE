"""Independent reconstruction of frozen denominators, paired intervals and four cells."""
from book import *
from fieldcheck import check_field
from cross import effect,patterns,mac,pair
from trajectory import erase,diagram
import sys

ROOT=Path(__file__).resolve().parent
D=ROOT/'summary'
A=ROOT/'artifacts'
C=read(ROOT/'INPUTS.json')
def collect(pattern,n):
    files=sorted(A.glob(pattern+'/*/'+n+'.csv.gz'))
    return pd.concat([pd.read_csv(f,low_memory=False) for f in files],ignore_index=True)
def table(name,x):
    pd.DataFrame(x).to_csv(D/(name+'.csv'),index=False,float_format='%.12g')
def model(x):
    x['model']=x.method.replace({'Tune0':'Tune','Tune1':'Tune'})
    return x
def simulation():
    e=model(collect('Q*','events'))
    m=model(collect('Q*','members'))
    t=model(collect('Q*','tables'))
    t['rank_change']=t.rank_change.fillna(0)
    h=model(collect('Q*','history'))
    s=model(collect('Q*','sensitivity'))
    assert len(e)==19147 and not e.duplicated(['uid','trace','j']).any()
    assert len(t)==122688 and len(h)==6336 and len(t[t.kind=='path'])==55872
    assert t.groupby(['uid','case']).size().eq(213).all()
    assert set(t.uid)==set(range(645600,645696))
    assert not t.duplicated(['uid','case','method','node','rep','kind']).any()
    # Recount from every retained proposal, including zero-candidate diagrams.
    for r in t.itertuples():
        z=json.loads(r.proposals)
        assert [len(z),sum(v[4] for v in z),sum(v[5] for v in z),sum(v[6] for v in z),sum(v[4]*v[5] for v in z)]==[r.P,r.add,r.unmatched,r.J,r.extra]
    check=[];flip=[]
    for (uid,),g in t.groupby(['uid']):
        d=A/f'Q{uid//8-80700:02d}'/str(uid)
        with np.load(d/'disks.npz') as v:
            rank=v['rank'];disk=v['disk']
            assert disk.shape==(1278,520) and rank.shape==(1278,13,8) and np.isfinite(disk).all()
            assert np.array_equal(np.sum(rank[:,:,0]!=np.arange(16,65,4),axis=1),g.sort_values('id').rank_drop)
            check.append(dict(uid=uid,design=np.nanmax(rank[:,:,6]),eig=np.nanmax(rank[:,:,7]),tables=len(g)))
            for case,part in g.groupby('case'):
                raw=part[(part.method=='raw')&(part.kind=='path')].id.item()
                for r0 in part[part.kind.isin(['floor','random'])].itertuples():
                    t.at[r0.Index,'rank_change']=int(sum(rank[r0.id,:,0]!=rank[raw,:,0]))
                for name,z in part.groupby('method'):
                    base=z[(z.kind=='path')&(z.node==(0 if name=='raw' else 80))].iloc[0]
                    for variant in z[z.kind.isin(['repeat','up','down','quant'])].itertuples():
                        p=json.loads(base.proposals);b=json.loads(variant.proposals)
                        matches=pair([v[2] for v in p],[v[2] for v in b],8)
                        flip.append(dict(uid=uid,case=case,model=variant.model,kind=variant.kind,method=name,
                            identical=int(np.array_equal(disk[base.id],disk[variant.id])),new=len(b)-len(matches),lost=len(p)-len(matches),
                            swap=int(len(b)==len(p) and len(matches)<len(b)),J_change=int(base.J!=variant.J),
                            extra_change=int(base.extra!=variant.extra),rank=int(variant.rank_change>0)))
            for r in g[(g.kind=='path')&(g.node==80)].itertuples():
                b=diagram(disk[r.id])
                assert len(b['kept'])==r.P
                z=e[(e.uid==uid)&(e['case']==r.case)&(e.method==r.method)&(e.role=='added')&(e.linked==1)]
                for o in z.itertuples():
                    l=m[(m.uid==uid)&(m.trace==o.trace)&(m.j==o.j)]
                    assert len(l)==o.length
                    keys={(v.order,v.idx) for v in l.itertuples()}
                    k,=[j for j in b['kept'] if {(a,i) for a,i,*_ in b['chains'][j]}==keys]
                    for field,flag in [('decision','confirmed'),('distance','distance')]:
                        mask={(v.order,v.idx) for v in l.itertuples() if getattr(v,flag) and v.reason!='keep'}
                        result=erase(b,k,mask)
                        outcome='uncertain' if not l[flag].all() or result=='replacement' else 'dependent' if result=='lost' else 'other'
                        assert outcome==getattr(o,field)
    table('fixed_design',check)
    flips=pd.DataFrame(flip)
    table('endpoint_detail',flips)
    table('endpoint_stress',flips.groupby(['model','kind'])[['identical','new','lost','swap','J_change','extra_change','rank']].sum().reset_index())
    table('history',h.groupby(['model','node']).agg(n=('id','size'),exact=('exact','sum'),old=('old','sum'),
          missed=('miss','sum'),fresh=('fresh','sum'),mismatch=('mismatch','sum'),held_error=('held_diff','max')).reset_index())
    table('drift',h[(h.mismatch==1)|(h.miss>0)|(h.fresh>0)])
    seed,reps=C['bootstrap']
    w=np.random.default_rng(seed).multinomial(12,[1/12]*12,reps)
    clusters=list(range(80700,80712))
    def ci(v):return np.quantile(v,[.025,.975]) if len(v) else (np.nan,np.nan)
    for k in ['decision','distance']:
        e[k+'_lo']=e[k].eq('dependent').astype(int)
        e[k+'_hi']=e[k].ne('other').astype(int)
    for k in ['old8','old4','old2','old1','strict8','strict4','strict2','strict1','decision_n','distance_n']:
        e[k]=e[k].eq(e.length).astype(int)
    for k in ['conflict4','conflict2','conflict1','direct_disagree','window','decision_filtered']:
        e[k]=e[k].gt(0).astype(int)
    e['n']=1
    cols=['n','linked','old_conflict','old8','old4','old2','old1','strict8','strict4','strict2','strict1','conflict4','conflict2','conflict1','direct_disagree','decision_n','decision_filtered','window','decision_lo','decision_hi','distance_n','distance_lo','distance_hi']
    table('controls',e.groupby(['model','role'])[cols].sum().reset_index())
    a=e[e.role=='added']
    assert len(a)==281 and [sum(a.model==k) for k in ['MC','Tune','Wjoint']]==[72,126,83]
    table('conflicts',a[a.old_conflict==1])
    table('source',a.groupby(['model','status'])[cols].sum().reset_index())
    rows=[];by=[]
    for name,z in a.groupby('model'):
        for key,v in [('all',z),('none',z[z.status=='none']),('unresolved',z[(z.status=='none')&(z.prior=='uncertain')])]:
            b=v.groupby('cluster')[cols].sum().reindex(clusters,fill_value=0)
            by.append(b.reset_index().assign(model=name,scope=key))
            den=w@b.n.to_numpy()
            for col in cols[1:]:
                num=w@b[col].to_numpy()
                lo,hi=ci(num[den>0]/den[den>0])
                rows.append(dict(model=name,scope=key,metric=col,n=len(v),count=v[col].sum(),low=lo,high=hi,valid=sum(den>0)))
    table('bounds',rows);table('clusters',pd.concat(by))
    members=m[m.role=='added']
    table('member_causes',members.groupby(['model','status','confirmed','cause','reason']).agg(n=('idx','size'),within8=('within8','sum'),within16=('within16','sum')).reset_index())
    old=BASE.parent/'mc_root_trace'/'results'
    hist=pd.concat([pd.read_csv(f) for f in old.glob('Q*/*/members.csv.gz')],ignore_index=True)
    idx=['uid','trace','j','order']
    prev=hist[hist.method.str.startswith('Tune')&(hist.cause=='window')].merge(a[a.status=='none'][idx[:3]],on=idx[:3],validate='m:1')
    assert len(prev)==75
    table('window',prev[idx+['df','raw_index']].merge(members,on=idx,how='left',validate='1:1',suffixes=('_old','')))
    table('added_events',a)
    table('linked_windows',members[(members.cause=='window')&(members.confirmed==1)])
    table('numeric_events',s.groupby(['model','kind']).agg(n=('linked','size'),linked=('linked','sum'),retained=('retained','sum'),
        representative=('representative','sum'),rank=('changed_rank','sum'),spacing=('min_spacing','min')).reset_index())
    table('numeric_flips',s[(s.linked!=1)|(s.retained!=1)|(s.representative==1)])
    t['changed']=t['add'].ne(t.remove).astype(int)
    t['rank_change']=t.rank_change.fillna(0).gt(0).astype(int)
    t['deficient']=t.rank_drop.gt(0).astype(int)
    t['n']=1
    metrics=['extra','unmatched','P','add','remove','changed','swap','J','weak','held','rank_change','deficient']
    table('counts',t.groupby(['model','kind','node'])[['n']+metrics+['repeat_disk']].sum().reset_index())
    table('perturbation',t.groupby(['model','kind','node'])[['rel','change','target','mincut']].agg(['min','mean','max']).reset_index())
    idx=['cluster','uid','case','method','node']
    path=t[(t.kind=='path')&t.node.isin([8,80])].set_index(idx)
    noise=t[t.kind=='random'].groupby(idx)[metrics].mean()
    assert len(path)==len(noise)==4608 and t[t.kind=='random'].groupby(idx).size().eq(8).all()
    diff=model((path[metrics]-noise).reset_index())
    paired=[];groups=[]
    for (name,node),z in diff.groupby(['model','node']):
        avg=z.groupby('cluster')[metrics].mean().reindex(clusters)
        groups.append(avg.reset_index().assign(model=name,node=node))
        for col in metrics:
            lo,hi=ci(w@avg[col].to_numpy()/12)
            paired.append(dict(model=name,node=node,metric=col,delta=z[col].mean(),low=lo,high=hi,
                positive=(avg[col]>0).sum(),negative=(avg[col]<0).sum(),**{'inside'+str(n):int(lo>=-n/100 and hi<=n/100) for n in [1,2,5]}))
    table('paired',paired);table('paired_clusters',pd.concat(groups))
    table('paired_condition',diff)
    # Verify all equal-energy draws against the realized, not nominal, intervention.
    target=t[t.kind=='random'].groupby(idx).agg(requested=('target','mean'),realized=('rel','mean'),
        smallest=('rel','min'),largest=('rel','max')).join(path['rel'].rename('path'))
    assert np.max(abs(target.requested-target.path))<1e-13
    assert np.max(abs(target.realized-target.path))<1e-13
    table('energy',target.reset_index())
    table('seed_counts',t.groupby(['method','kind','node'])[['n']+metrics].sum().reset_index())
    return dict(tables=len(t),orders=len(t)*13,history=len(h),proposals=len(e),added=len(a),replayed=int(e.linked.sum()))

def physical():
    for part in C['parts'][12:]:check_field(part)
    x=collect('[TF]*','references')
    y=collect('[TF]*','fits')
    u=collect('[TF]*','switches')
    candidates=collect('[TF]*','candidates')
    assert len(x)==9228 and len(y)==8316 and len(u)==candidates.planned.sum()
    key=['panel','uid','case','holdout','seed','ref']
    v=x[x.event==1].copy()
    assert len(v)==758 and not x.duplicated(key).any()
    for q in [x,v,u,candidates]:
        q['subset']=np.where(q.panel=='T',np.where(q.site=='M4','M4','other5'),'all')
    names=list(patterns(1))
    for name in names:
        v[name]=(v.mechanism==name).astype(int)
        v[name+'_low']=v[name]*v.safe
        v[name+'_high']=np.where(v.safe==1,v[name],v.possible.str.split('|').map(lambda z:int(name in z)))
    assert v[names].sum(axis=1).eq(1).all()
    for p,n1,n2 in [('T',130,51),('F',104,473)]:
        b=v[v.panel==p]
        assert sum(b.category=='lost')==n1 and sum(b.category=='gain')==n2
    assert len(v[(v.subset=='M4')&(v.category=='lost')])==26
    v['n']=1
    for dim,keys in [('panel',['panel']),('subset',['panel','subset']),('site',['panel','site'])]:
        table('mac_'+dim,v.groupby(keys+['category'])[['n','safe','same','eligible','competition']+names+[k+s for k in names for s in ['_low','_high']]].sum().reset_index())
    # Reconstruct historical fold-wise feasible count intervals independently.
    orig=BASE.parent/'mc_root_trace'/'results'
    prior=pd.concat([pd.read_csv(f) for f in orig.glob('[TF]*/*/bounds.csv.gz')])
    by=key[:-1]+['category']
    joint=prior.merge(v.groupby(by)[names].sum().reset_index(),on=by,how='left',validate='1:1')
    joint[names]=joint[names].fillna(0)
    assert (joint[names].sum(axis=1)==joint['size']).all()
    joint['inside']=np.logical_and.reduce([joint[k].between(joint[k+'_lo'],joint[k+'_hi']) for k in names])
    table('legacy_bounds',joint)
    assert not (v.safe.eq(1)&~v.apply(lambda r:r.mechanism in str(r.possible).split('|'),axis=1)).any()
    table('mac_events',v)
    # More conservative sensitivity restricted to events whose two reconstructed
    # waveform hashes also match the earlier run bit for bit.
    stamps=collect('[TF]*','hashes')
    pairs=stamps.pivot(index=['panel','uid','case'],columns='method',values='match').reset_index()
    cross=v.merge(pairs,on=['panel','uid','case'],how='left',validate='m:1')
    cross['byte_safe']=(cross.safe.eq(1)&cross.Wjoint.eq(1)&np.where(cross.seed.eq(0),cross.Tune0.eq(1),cross.Tune1.eq(1)))
    for name in names:
        cross[name+'_low']=cross[name]*cross.byte_safe
        cross[name+'_high']=np.where(cross.byte_safe,cross[name],cross.possible.str.split('|').map(lambda z:int(name in z)))
    table('byte_sensitivity',cross.groupby(['panel','category'])[['n','byte_safe']+[k+s for k in names for s in ['_low','_high']]].sum().reset_index())
    table('ambiguous',x[x.safe!=1])
    table('candidates',candidates.groupby(['panel','site']).agg(n=('ref','size'),same=('same','sum'),unique=('eligible','sum'),planned=('planned','sum')).reset_index())
    continuous=[]
    for (panel,site),g in list(x.groupby(['panel','subset']))+[((p,'full'),z) for p,z in x.groupby('panel')]:
        for scope,block in [('all',g),('isolated',g[(g.competition==0)&(g.safe==1)]),('common',g[(g.eligible==1)&(g.safe==1)])]:
            for table0,a,b in [('W','WW','WU'),('U','UW','UU')]:
                delta=(block[b]-block[a]).dropna()
                q=delta.quantile([.05,.25,.5,.75,.95])
                continuous.append(dict(panel=panel,subset=site,scope=scope,table=table0,n=len(delta),total=len(block),
                    mean=delta.mean(),q05=q.iloc[0],q25=q.iloc[1],median=q.iloc[2],q75=q.iloc[3],q95=q.iloc[4],
                    losses=((block[a]>=.8)&(block[b]<.8)).sum(),gains=((block[b]>=.8)&(block[a]<.8)).sum()))
    table('continuous',continuous)
    base=y[y.t==0]
    table('fit_check',base.groupby(['panel','cell']).agg(n=('cell','size'),compatible=('compatible','sum'),exact=('exact','sum'),
        max_Rdiff=('Rdiff','max'),max_shape_loss=('shape_loss','max'),max_forecast_diff=('held_diff','max'),min_ratio=('ratio','min')).reset_index())
    table('fit_discrepancies',y[y.compatible==0])
    factors=[]
    for (p,site,uid,case,h),z in base.groupby(['panel','site','uid','case','holdout']):
        cells=z.set_index('cell')
        for seed in [0,1]:
            W='Wjoint';U='Tune'+str(seed)
            for metric in ['f1','held','J']:
                values=cells.loc[[W,W+'@'+U,U+'@'+W,U],metric].to_numpy()*(100 if metric=='f1' else 1)
                factors.append(dict(panel=p,site=site,uid=uid,case=case,h=h,seed=seed,metric=metric,**effect(values)))
    q=pd.DataFrame(factors)
    assert len(q)==2376
    table('effects',q.groupby(['panel','metric'])[list(effect([0]*4))].mean().reset_index())
    table('effects_detail',q)
    u=u.merge(x[key+['event','category','competition','safe']],on=key,validate='m:1')
    u['delta']=u.after-u.before
    u['lost']=(u.flip==-1).astype(int);u['gain']=(u.flip==1).astype(int)
    u['input']=np.where(u.source=='Wjoint','W','U')
    u['pole']=np.where(u.target=='Wjoint','W','U')
    u['group']=np.where(u.event==1,u.category,'non_event')
    for k,group in [('switches',['panel']),('switches_subset',['panel','subset','group'])]:
        table(k,u.groupby(group+['pole','input','valid']).agg(n=('delta','size'),mean=('delta','mean'),
            median=('delta','median'),losses=('lost','sum'),gains=('gain','sum')).reset_index())
    table('switch_events',u[u.event==1])
    # Preserve both input directions for each target. Count robust neighbor-driven
    # threshold crossings only when both inputs agree, using one row per event.
    usable=u[(u.valid==1)&(u.event==1)&(u.safe==1)]
    ix=key+['subset','group','pole']
    wide=usable.pivot(index=ix,columns='input',values='flip').reset_index()
    wide['both']=((wide.W==wide.U)&(wide.W!=0)).astype(int)
    wide['either']=((wide.W.abs()==1)|(wide.U.abs()==1)).astype(int)
    wide['both_valid']=(wide.W.notna()&wide.U.notna()).astype(int)
    table('neighbor_events',wide)
    table('neighbors',wide.groupby(['panel','subset','group','pole'])[['both_valid','both','either']].sum().reset_index())
    return dict(references=len(x),events=len(v),base=len(base),perturbed=len(y)-len(base),hybrid=len(u),stable=int(v.safe.sum()))

def main():
    D.mkdir()
    blocks={}
    size=0
    for part in C['parts']:
        d=A/part
        m=read(d/'OK.json')
        assert m['updates']==0
        for k,v in m['files'].items():
            assert sha(d/k)==v and (d/k).stat().st_size<95000000,k
            size+=(d/k).stat().st_size
        for k,v in m['code'].items():
            if part.startswith('T') and k=='fieldgrid.py' and m['run']=='51972721068':
                assert v=='6aea3eb0ff35021dbf41a8a128076d39bdd1198e9ef1fac7e7cb2cd07618a8eb'
            elif part.startswith('F') and k=='reduce.py' and m['run']=='51973888657':
                assert v=='b3a6234448cb0dd5568bd5231851862c5d350e6c9e78e30840b0a85314cd2832'
            else:assert sha(ROOT/k)==v,k
        blocks[part]=dict(sha256=sha(d/'OK.json'),run=m['run'],commit=m['commit'],rows=m['nfe'])
    assert sum(b['rows'] for b in blocks.values())==148608
    hashes=collect('*','hashes')
    table('fingerprints',hashes.groupby(['panel','method']).agg(n=('output','size'),compared=('match','count'),equal=('match','sum')).reset_index())
    stats=simulation()
    print('::notice::'+str(stats),flush=True)
    stats.update(physical())
    # Small dashboard exported from the same validated rows for human review.
    def read_table(key):return pd.read_csv(D/(key+'.csv'))
    with (D/'overview.txt').open('w') as report:
        def show(k,x=None):
            if x is None:x=read_table(k)
            print(k,file=report)
            x.to_csv(report,index=False,float_format='%.8g')
        for k in ['fingerprints','history','source','mac_panel','mac_subset','neighbors','effects','fit_check','numeric_events','endpoint_stress']:
            show(k)
        show('byte_sensitivity')
        v=read_table('continuous')
        show('continuous',v[(v.scope!='common')&((v.subset=='full')|(v.scope=='all'))])
        v=read_table('paired')
        show('paired',v[((v.node==80)&(v.metric.isin(['extra','unmatched','held','weak','J'])))|((v.node==8)&(v.metric=='extra'))])
        v=read_table('counts')
        show('counts',v[((v.node==80)&v.kind.isin(['path','random']))|v.kind.eq('floor')])
        v=read_table('bounds')
        show('bounds',v[(v.scope=='none')&v.metric.isin(['decision_lo','decision_hi','decision_n','distance_n','conflict1'])])
        v=read_table('conflicts')
        show('conflicts',v.groupby(['model','status','decision']).size().reset_index(name='n'))
        v=read_table('window')
        show('window',v.groupby(['confirmed','cause']).agg(n=('order','size'),within8=('within8','sum'),within16=('within16','sum')).reset_index())
        show('candidates',read_table('candidates').groupby('panel')[['n','same','unique','planned']].sum().reset_index())
        v=read_table('legacy_bounds')
        print('incompatible',sum(~v.inside),'ambiguous',len(read_table('ambiguous')),file=report)
        print('fixed',read_table('fixed_design')[['design','eig']].max().tolist(),file=report)
    print('::notice::'+str(stats),flush=True)
    dump(ROOT/'MANIFEST.json',dict(inputs=C,run=os.environ['GITHUB_RUN_ID'],commit=os.environ['GITHUB_SHA'],
        failed_grid_runs=[51970838080,51971114361],failed_frame_attempt=dict(run=51972721068,
            reason='single-column singular spectrum',extra_teacher_rows_upper=4608,complete_truss_reused=True),
        blocks=blocks,bytes=size,totals=stats,
        code={f.name:sha(f) for f in ROOT.iterdir() if f.suffix=='.py' or f.name in ['INPUTS.json','PROTOCOL.md','PLAN.md']},
        tables={f.name:sha(f) for f in D.iterdir()}))
if __name__=='__main__':main()

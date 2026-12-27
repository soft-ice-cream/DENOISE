"""Independent read-only reduction of the frozen blocks. No torch or new inference."""
from book import *
from cross import pair,mac,patterns
import sys
R=Path(__file__).resolve().parent
A=R/'artifacts';D=R/'summary'
cfg=read(R/'INPUTS.json')
group=['panel','kind','db','cal','spectrum']
modes=['raw','Ws','Wjoint','Wdiag','WhiteFirst','MC','C','A','SA','Tune','Head','ST']
def model(name):
    return name[:-1] if name.endswith(('0','1')) else name
def tab(k,x):
    pd.DataFrame(x).to_csv(D/(k+'.csv'),index=False,float_format='%.12g')
def gather(p,n):
    return pd.concat([pd.read_csv(t,low_memory=False) for t in sorted(A.glob(p+'/*/'+n+'.csv.gz'))],ignore_index=True)

def verify():
    # Recover P and J from all nominated modes, including empty candidate tables.
    check=[];bias=[]
    for part in cfg['parts']:
        for d in sorted((A/part).iterdir()):
            if not d.is_dir():continue
            p=load(d,'poles');ref=load(d,'reference');s=load(d,'scores')
            key=['case','holdout','method']
            s=s[(s.gate==3)&(s.archive==0)].set_index(key)
            counts=p.groupby(key).agg(P=('j','size'),J=('hit','sum'),paired=('ref','count'),add=('new','sum')).reindex(s.index,fill_value=0)
            assert (counts==s[counts.columns]).all().all()
            hits=ref.groupby(key).agg(R=('ref','size'),J=('hit','sum')).reindex(s.index,fill_value=0)
            assert (hits==s[hits.columns]).all().all()
            assert np.array_equal(p.mac.ge(.8),p.hit)
            assert np.array_equal(ref.mac.ge(.8),ref.hit)
            assert not ref.duplicated(key+['ref']).any()
            assert not p.duplicated(key+['j']).any()
            r=ref.merge(s.reset_index()[key+group+['site','batch','uid']],on=key,validate='m:1')
            cols=[k for k in r if k.startswith(('node_','peak_','fixed_'))]+['mac']
            for subset,v in [('paired',r[r.j.notna()]),('hit',r[r.hit==1]),('all',r)]:
                u=v.groupby(group+['method'],dropna=False)
                bias.append(pd.concat([u[cols].sum().add_suffix('_sum'),u[cols].count().add_suffix('_n')],axis=1).reset_index().assign(scope=subset))
            check.append(dict(part=part,uid=d.name,rows=len(s),roots=len(p),references=len(ref),hits=ref.hit.sum()))
    tab('recount',check)
    b=pd.concat(bias,ignore_index=True)
    z=b.groupby(group+['scope','method']).sum(numeric_only=True)
    for c in [k[:-4] for k in z if k.endswith('_sum')]:z[c]=z[c+'_sum']/z[c+'_n'].replace(0,np.nan)
    tab('shape',z.reset_index())

def summary():
    x=gather('*','scores')
    assert len(x[x.gate==3])==len(x[x.gate==4])
    assert not x.duplicated(['panel','uid','case','holdout','method','gate']).any()
    assert np.allclose(2*x.J/(x.P+x.R),x.f1,equal_nan=True)
    assert (x.P==x.J+x.rejected+x.unmatched).all()
    x['model']=x.method.map(model)
    x['f1']*=100
    x['energy']=x.err_energy/x.paired_energy
    x['weak_pct']=100*x.weak_joint/x.weak.replace(0,np.nan)
    x['n']=1.
    metrics=['f1','P','R','J','paired','rejected','unmatched','forecast','modal_frf','energy','near_both','add','remove','extra','swap','direct','df','dz']
    def agg(v,k):
        g=v.groupby(k,dropna=False)
        out=g[metrics].mean()
        out['n']=g.size()
        out['weak_pct']=100*g.weak_joint.sum()/g.weak.sum().replace(0,np.nan)
        out['pooled_energy']=g.err_energy.sum()/g.paired_energy.sum()
        return out.reset_index()
    tab('by_seed',agg(x,group+['gate','method']))
    tab('conditions',agg(x,group+['gate','model']))
    x=x[x.gate==3].copy()
    y=x[x.panel!='Q'].copy()
    y['subset']=np.where(y.panel=='T',np.where(y.site=='M4','M4','other5'),'F')
    tab('sites',agg(y,group+['site','model']))
    tab('field',agg(y[y.spectrum!='W'],['panel','model']))
    tab('subsets',agg(y[y.spectrum!='W'],['panel','subset','model']))
    tab('archive',x[x.old_diff.notna()].groupby(['panel','method']).agg(n=('uid','size'),mismatch=('old_diff','sum')).reset_index())
    q=x[x.panel=='Q'].copy()
    assert len(q)==3840*17,len(q)
    assert q.groupby(['uid','case']).size().eq(17).all()
    clusters=agg(q,group+['cluster','model'])
    tab('clusters',clusters)
    tab('parents',agg(q,group+['uid','model']))
    tab('all_probe',agg(q[q.kind=='Probe'],['model']))
    seed,n=cfg['bootstrap']
    weights=np.random.default_rng(seed).multinomial(12,[1/12]*12,n)
    rows=[];spec={}
    keys=['kind','db','cal','spectrum']
    for cell,g in q.groupby(keys):
        tag=dict(zip(keys,cell))
        stat={}
        for m,part in g.groupby('model'):
            a=part.groupby('cluster')
            assert list(a.groups)==list(range(80700,80712))
            avg=a[['f1','J','unmatched','forecast','energy','extra','modal_frf']].mean()
            reps=pd.DataFrame(weights@avg.to_numpy()/12,columns=avg.columns)
            num=weights@a.weak_joint.sum().to_numpy()
            den=weights@a.weak.sum().to_numpy()
            reps['weak']=np.divide(100*num,den,out=np.full(n,np.nan),where=den>0)
            point=avg.mean()
            point['weak']=100*part.weak_joint.sum()/part.weak.sum() if part.weak.sum() else np.nan
            stat[m]=(point,reps)
        for m in ['ST','SA','C','Head','WhiteFirst','Wjoint','Wdiag','Ws']:
            for b in ['Ws','raw','Wjoint','A','C','SA','MC','Tune']:
                if m==b:continue
                for metric in ['f1','weak','forecast','energy','extra','J','unmatched','modal_frf']:
                    if metric=='energy' and b!='raw':continue
                    def calc(u,v):
                        if metric=='energy':return u
                        if metric=='forecast':return (u/v-1)*100
                        return u-v
                    point=calc(stat[m][0][metric],stat[b][0][metric])
                    t=calc(stat[m][1][metric],stat[b][1][metric]).dropna()
                    lo,hi=np.quantile(t,[.025,.975]) if len(t) else (np.nan,np.nan)
                    rows.append(dict(tag,method=m,baseline=b,metric=metric,delta=point,lo=lo,hi=hi,valid=len(t)))
                    if metric=='f1':spec[cell,m,b]=(point,t)
    t=pd.DataFrame(rows)
    tab('intervals',t)
    limits=dict(f1=-1,weak=-2,energy=1.05,forecast=5)
    risk=t[t.db.ge(20)&t.baseline.eq('raw')&t.metric.isin(limits)&t.method.isin(['ST','SA','C'])].copy()
    risk['pass']=[int((r.lo>=limits[r.metric] if r.metric in ['f1','weak'] else r.hi<=limits[r.metric]) and r.valid>0) for r in risk.itertuples()]
    tab('guard',risk)
    diff=[]
    for (k,m,b),(value,s) in spec.items():
        if k[-1]!='R':continue
        base,z=spec[(*k[:-1],'X'),m,b]
        lo,hi=np.quantile(s-z,[.025,.975])
        diff.append(dict(kind=k[0],db=k[1],cal=k[2],method=m,baseline=b,delta=value-base,lo=lo,hi=hi))
    tab('RX',diff)
    fl=gather('Q*','flat')
    fl['fraction']=fl.flat/fl.total.replace(0,np.nan)
    fl['model']=fl.method.map(model)
    tab('flat',fl.groupby(['spectrum','model'])[['extra','restored','control','fraction','flat','total']].mean().reset_index())
    return dict(scores=2*len(x),folds=len(x[x.method=='raw']))

def field():
    keys=['panel','uid','case','holdout','seed','family']
    ik=keys+['ref']
    t=gather('[TF]*','targets')
    for d in sorted(A.glob('[TF]*/*')):
        if not d.is_dir():continue
        panel=d.parent.name[0]
        tol=8 if panel=='T' else .5
        z=t[t.panel.eq(panel)&t.uid.eq(int(d.name))]
        with np.load(d/'vectors.npz') as v,np.load(OLD/'artifacts'/d.parent.name/d.name/'complex.npz') as old:
            for (case,h,seed,fam),block in z.groupby(['case','holdout','seed','family']):
                prefix=f'{case}_{h}_'
                rf=old[prefix+'held_p'][:,0];V=old[prefix+'held_v']
                assert len(rf)==len(block)
                w='Ws' if fam=='single' else 'Wjoint'
                u=('Tune' if fam=='legacy' else 'ST')+str(seed)
                for cell,table,source in [('WW',w,w),('WU',w,u),('UW',u,w),('UU',u,u)]:
                    bank=old if table=='Wjoint' or table.startswith('Tune') else v
                    ix=pair(rf,bank[prefix+table+'_p'][:,0],tol)
                    vec=v[prefix+table+'@'+source+'_V']
                    scores=[mac(V[i],vec[ix[i]]) if i in ix else np.nan for i in range(len(rf))]
                    np.testing.assert_allclose(block.sort_values('ref')[cell],scores,equal_nan=True,atol=1e-11)
                    assert np.array_equal(block.sort_values('ref')[cell+'hit'],np.asarray(scores)>=.8)
    assert len(t)==3*9228 and not t.duplicated(ik).any()
    x=t[t.family=='legacy']
    assert x.eligible.sum()==3575
    cells=gather('[TF]*','cells')
    assert len(cells)==3*792*4
    for label in ['WW','WU','UW','UU']:
        g=t.groupby(keys)[label+'hit'].sum().sort_index()
        v=cells[cells.cell==label].set_index(keys).sort_index()
        assert np.array_equal(g,v.J)
        assert np.allclose(v.f1,2*g/(v.P+v.R))
    for a in t[t.category!='other'].itertuples():
        assert patterns(a.WWhit)[a.mechanism]==(a.WUhit,a.UWhit)
    tab('cells',cells.groupby(['panel','family','cell'])[['f1','J','P','R','forecast','residual']].mean().reset_index())
    tab('replay',x.groupby('panel').agg(n=('uid','size'),unique=('eligible','sum'),changes=('changed','sum'),drift=('max_drift','max')).reset_index())
    t['subset']=np.where(t.site=='M4','M4',np.where(t.panel=='F','F','other5'))
    v=t[t.category!='other']
    tab('events',v.groupby(['panel','family','category']).mechanism.value_counts().unstack(fill_value=0).reset_index())
    tab('event_sites',v.groupby(['panel','site','family','category']).mechanism.value_counts().unstack(fill_value=0).reset_index())
    continuous=[]
    for (p,family,seed),g in t.groupby(['panel','family','seed']):
        for condition,part in [('all',g),('isolated',g[g.safe.eq(1)&g.competition.eq(0)])]:
            for table,a,b in [('W','WW','WU'),('U','UW','UU')]:
                z=(part[b]-part[a]).dropna()
                continuous.append(dict(panel=p,family=family,seed=seed,scope=condition,table=table,n=len(z),
                    mean=z.mean(),median=z.median(),loss=((part[a]>=.8)&(part[b]<.8)).sum(),gain=((part[b]>=.8)&(part[a]<.8)).sum()))
    tab('continuous',continuous)
    totals=[];details=[];buckets=[];maxima=[];effects=[];old=[]
    for d in sorted(A.glob('[TF]*/*')):
        if not d.is_dir():continue
        obj=t[(t.panel==d.parent.name[0])&(t.uid==int(d.name))&(t.eligible==1)]
        b=load(d,'blocks')
        assert np.array_equal(b.valid,b.valid.astype(bool))
        assert not ((b.valid==1)&((b.mac.ge(.8)!=b.up.ge(.8))|(b.mac.ge(.8)!=b.down.ge(.8)))).any()
        b['panel']=d.parent.name[0];b['uid']=int(d.name)
        b=b.merge(obj[ik+['site','subset','category','safe','spectrum','WW','WU','UW','UU']],on=ik,validate='m:1')
        b['pass']=b.mac.ge(.8).astype(int)
        main=b[~b.op.str.contains(':')].copy()
        assert len(main)==32*len(obj)
        for label in ['W','U']:
            for inp in ['W','U']:
                z=main[main.pole.eq(label)&main.source.eq(inp)&main.op.eq('g000' if label=='U' else 'g111')]
                assert np.allclose(z.mac,z[label+inp],atol=1e-11)
        i=ik+['pole','source']
        def wide(k):return main.pivot(index=i,columns='op',values=k)
        m=wide('mac');ok=wide('valid');passed=m.ge(.8).astype(int)
        meta=main[main.op=='g000'].set_index(i).loc[m.index,['site','subset','category','spectrum','safe']]
        assert len(m)==4*len(obj) and m.notna().all().all()
        valid=ok.min(axis=1).eq(1)&meta.safe.eq(1)
        across=meta.copy()
        across['valid']=valid.astype(int)
        across['shift']=m.g111-m.g000
        across['flip']=passed.g111-passed.g000
        across['A']=m.g100-m.g000;across['B']=m.g010-m.g000;across['D']=m.g001-m.g000
        across['AB']=m.g110-m.g100-m.g010+m.g000
        across['AD']=m.g101-m.g100-m.g001+m.g000
        across['BD']=m.g011-m.g010-m.g001+m.g000
        across['ABD']=across['shift']-across[['A','B','D','AB','AD','BD']].sum(axis=1)
        for op in m.columns:
            across['delta'+op]=m[op]-m.g000
        for col in ['vif','sigma']:
            vals=wide(col)
            for name,op in [('A','g100'),('B','g010'),('D','g001')]:across[name+'_'+col]=vals[op]-vals.g000
        for name,op in [('A','g100'),('B','g010'),('D','g001'),('all','g111')]:
            across[name+'_rec']=((passed.g000==0)&(passed[op]==1)&valid).astype(int)
            across[name+'_harm']=((passed.g000==1)&(passed[op]==0)&valid).astype(int)
        effects.append(across.reset_index())
        z=across.reset_index()
        index=ik+['site','subset','category','pole','spectrum']
        cols=['valid']+[a+b0 for a in ['A','B','D','all'] for b0 in ['_rec','_harm']]
        stable=z.groupby(index)[cols].min().reset_index()
        for what in ['rec','harm']:
            ct=stable[['A_'+what,'B_'+what,'D_'+what]].sum(axis=1)
            stable['overlap_'+what]=(ct>=2).astype(int)
            for letter in 'ABD':
                stable[letter+'_only_'+what]=((ct==1)&(stable[letter+'_'+what]==1)).astype(int)
            stable['interaction_'+what]=((ct==0)&stable['all_'+what].eq(1)).astype(int)
        stable['n']=1
        details.append(stable)
        single=b[b.op.str.contains(':')].copy()
        single=single.join(m.g000.rename('before'),on=i)
        single['jump']=single.mac-single.before
        single['absjump']=single.jump.abs()
        single['factor']=single.op.str[1]
        single['flip']=single.mac.ge(.8)!=single.before.ge(.8)
        single['n']=1
        group0=['panel','family','category','pole','source','band','factor','valid']
        buckets.append(single.groupby(group0)[['n','flip','absjump','jump']].sum().reset_index())
        top=single[single.absjump.eq(single.groupby(i).absjump.transform('max'))].copy()
        top['ties']=top.groupby(i).op.transform('size')
        maxima.append(top[i+['op','jump','valid','ties','distance','band']])
        totals.append(load(d,'cost'))
    z=pd.concat(details)
    valcols=['n','valid','all_rec','all_harm','A_rec','B_rec','D_rec','overlap_rec','A_only_rec','B_only_rec','D_only_rec','interaction_rec','A_harm','B_harm','D_harm']
    for scope,label in [(['panel'],'panel'),(['panel','subset'],'subset'),(['panel','site'],'site')]:
        tab('factor_'+label,z.groupby(scope+['family','category','pole'])[valcols].sum().reset_index())
    tab('factor_targets',z)
    eff=pd.concat(effects)
    save(D,'effects',eff)
    cols=['shift','A','B','D','AB','AD','BD','ABD','A_vif','B_vif','D_vif','A_sigma','B_sigma','D_sigma']
    tab('factor_delta',eff.groupby(['panel','family','category','pole','source','valid'])[cols].mean().reset_index())
    band=pd.concat(buckets).groupby(group0)[['n','flip','absjump','jump']].sum().reset_index()
    band['mean_abs']=band.absjump/band.n
    tab('bands',band)
    save(D,'maxima',pd.concat(maxima))
    costs=pd.concat(totals)
    tab('cost',costs.groupby('panel')[['lsfd','nominal']].sum().reset_index())
    return dict(targets=len(t),eligible=int(t.eligible.sum()),lsfd=int(costs.lsfd.sum()))

def overview():
    def data(k):return pd.read_csv(D/(k+'.csv'))
    with (D/'overview.txt').open('w') as o:
        def show(name,v):
            print(name,file=o);v.to_csv(o,index=False,float_format='%.6g')
        a=data('conditions')
        a=a[(a.gate==3)&a.model.isin(['raw','ST','SA','C','Ws','Wjoint','MC','A','Tune','Head','Wdiag','WhiteFirst'])]
        show('low',a[(a.db==5)&(a.cal=='L4')][['panel','spectrum','model','f1','P','unmatched','rejected','forecast','weak_pct']])
        for key in ['field','subsets','all_probe']:
            b=data(key)
            show(key,b[b.model.isin(modes)][[c for c in ['panel','subset','model','f1','P','unmatched','rejected','forecast','weak_pct','extra','energy'] if c in b]])
        b=data('intervals')
        show('paired',b[(b.db==5)&(b.cal=='L4')&b.method.isin(['ST','SA'])&b.baseline.isin(['Ws','raw','Wjoint'])&b.metric.isin(['f1','weak'])])
        g=data('guard')
        show('guard',g.groupby(['method','metric'])['pass'].agg(['size','sum']).reset_index())
        show('gate failures',g[(g.method=='ST')&g['pass'].eq(0)])
        for key in ['flat','replay','events','continuous','cells','cost','archive']:show(key,data(key))
        y=data('factor_panel')
        show('attribution',y[y.category!='other'])
        z=data('factor_subset')
        show('M4',z[(z.category=='lost')&(z.subset=='M4')])
        vals=data('RX')
        show('Rx',vals[(vals.db==5)&(vals.cal=='L4')&vals.method.isin(['ST','SA'])])
        sh=data('shape')
        show('nodes',sh[(sh.db==5)&(sh.cal=='L4')&(sh.scope=='paired')&(sh.panel=='Q')&sh.method.isin(['Ws','ST0','ST1','Tune0','Tune1'])][['spectrum','method','node_complex','peak_complex','fixed_node_complex','fixed_peak_complex','fixed_mac']])
def main():
    blocks={}
    for part in cfg['parts']:
        d=A/part
        m=read(d/'OK.json')
        assert m['updates']==0
        for k,v in m['code'].items():assert sha(R/k)==v,k
        for k,v in m['files'].items():
            assert sha(d/k)==v and (d/k).stat().st_size<95000000,k
        blocks[part]=dict(run=m['run'],commit=m['commit'],rows=m['nfe'],sha256=sha(d/'OK.json'),bytes=sum((d/k).stat().st_size for k in m['files']))
    assert sum(x['rows'] for x in blocks.values())==235008
    D.mkdir()
    verify()
    print('::notice::Passed all native root recounts',flush=True)
    stats=summary()
    print('::notice::'+str(stats),flush=True)
    stats.update(field())
    print('::notice::'+str(stats),flush=True)
    overview()
    dump(R/'MANIFEST.json',dict(blocks=blocks,commit=os.environ['GITHUB_SHA'],run=os.environ['GITHUB_RUN_ID'],
        plan=cfg,updates=0,formal=235008,controls=18,stats=stats,
        code={f.name:sha(f) for f in R.iterdir() if f.suffix=='.py' or f.name in ['INPUTS.json','PLAN.md','PROTOCOL.md']},
        summary={p.name:sha(p) for p in D.iterdir()}))
if __name__=='__main__':main()

"""Read-only audit of every derived input. No fitting and no threshold selection."""
from summaries_xh import *
def proof(dataset,dd,out):
    # Rebuild every drop mask and the reported macro score from independent candidate logs.
    def read_key(name):
        return shards('J',name) if dd=='J' else load(D/dd,name)
    key=['dataset','case','uid','batch','db','spectrum','method','holdout']
    sc=read_key('scores');p=read_key('pooled');one=read_key('single');ref=read_key('modes')
    z=sc.set_index(key+['stage'])
    assert z.index.is_unique and len(ref)==sc.R.sum()
    orig=z.xs('base',level='stage')
    assert np.allclose(p.groupby(key).size().reindex(orig.index,fill_value=0),orig.P)
    assert np.allclose(p.groupby(key).joint.sum().reindex(orig.index,fill_value=0),orig.J)
    assert np.allclose(ref.groupby(key+['stage']).joint.sum().reindex(z.index,fill_value=0),z.J)
    assert np.allclose(ref.groupby(key+['stage']).size().reindex(z.index,fill_value=0),z.R)
    assert ((p.A.notna().astype(int)+p.B.notna().astype(int))==p.n_dir).all()
    signs=0;gap=0.
    for rule in ['D','DK']:
        ca=p[rule+'_A'];cb=p[rule+'_B']
        assert ca.notna().equals(p.A.notna()) and cb.notna().equals(p.B.notna())
        mask=(ca.fillna(0)<=0)&(cb.fillna(0)<=0)&(ca.notna()|cb.notna())
        kept=p[~mask]
        assert np.allclose(kept.groupby(key).size().reindex(orig.index,fill_value=0),z.xs(rule,level='stage').P)
        assert np.allclose(p[mask].groupby(key).size().reindex(orig.index,fill_value=0),z.xs(rule,level='stage')['drop'])
        for j,s in enumerate(['A','B']):
            g=p[p[s].notna()].copy()
            g['train']=(g.holdout+1+j)%3
            g['valid']=(g.holdout+2-j)%3
            ids=key+['train','valid']
            w=g.merge(one[ids+['proposal',rule]],left_on=ids+[s],right_on=ids+['proposal'],how='left',validate='one_to_one')
            assert w[rule].notna().all()
            gap=max(gap,float((w[rule]-w[rule+'_'+s]).abs().max()))
            signs+=len(w)
    assert gap<1e-10
    assert np.allclose(sc.f1,2*sc.J/(sc.R+sc.P))
    assert ((one.train!=one.holdout)&(one.train!=one.valid)&(one.valid!=one.holdout)).all()
    # Region of a candidate in a stable single-impact list relative to an isolated or crowded reference.
    assert not one.dfull.sum() and not one.domit.sum(),(dataset,int(one.dfull.sum()),int(one.domit.sum()))
    return dict(rows=len(sc),reference_decisions=len(ref),pooled=len(p),single=len(one),checked_associations=signs,max_gap=gap)
def white_check(out):
    h=shards('H','branches')
    domain=shards('H','domain')
    # Aggregate unperturbed energy by deployment rather than by repeated noise record.
    q=domain[(domain['view']==0)&(domain.db==0)].drop_duplicates(['dataset','uid','drive','rep','sensor'])
    assert len(q[q.dataset=='field'])==216 and len(q[q.dataset=='sim'])==3456
    records=[]
    for ds,group in q.groupby('dataset'):
        for label,x in [('all',group),*list(group.groupby('case' if ds=='field' else 'cell'))]:
            e=(x.rms*x.original_sd/.03)**2
            row=dict(dataset=ds,subset=label,n=len(x))
            for t in ['tail10','tail25','first128','crest','inband','peak_index','template']:
                row[t+'_median']=x[t].median()
                row[t+'_mean']=x[t].mean()
                row[t+'_pooled']=np.average(x[t],weights=e)
            records.append(row)
    csvout(out,'unique_windows',records)
    v=h.pivot(index=['dataset','case','batch','uid','holdout','db'],columns='method',values='f1')
    shifts=[]
    for k in ['C','I','U']:
        a=v[k];b=v['O'+k];c=v['G'+k];d=v['M'+k]
        terms=pd.DataFrame(dict(odd=.5*((b-a)+(d-c)),space=.5*((c-a)+(d-b)),
               interaction=d-c-b+a,net=d-a,odd_alone=b-a,space_alone=c-a))
        assert abs(terms.odd+terms.space-terms.net).max()<1.e-10
        for ds,g in terms.reset_index().groupby('dataset'):
            for area,t in [('all',g),*list(g.groupby('case'))]:
                for db,part in [('all',t),*list(t.groupby('db'))]:
                    shifts.append(dict(dataset=ds,area=area,stage=k,level=db,**part[terms.columns].mean().to_dict()))
    csvout(out,'spatial_interaction',shifts)
    old=shards('H','identity');fresh=shards('J','keys');new=shards('J','systems')
    assert not set(old.innovation)&set(fresh.innovation) and not set(old.Y)&set(fresh.Y)
    comparisons=[];issues=[]
    for index in range(6):
        for batch in 'TKQ':
            history=where.parent/'timing/artifacts'/(batch+f'{index:02d}')
            desc=pd.read_csv(history/'physics.csv')
            rec=pd.read_csv(history/'scores.csv')
            rec=rec[(rec.spectrum=='W')&rec.method.isin(['raw','Wjoint','MU'])&
                    (((rec.dataset=='field')&(rec.anchor=='held'))|((rec.dataset=='sim')&(rec.anchor=='physical')))]
            comparisons.append(rec.assign(batch=batch))
            assert not set(new.clean)&set(desc.clean) and not set(new.eigen)&set(desc.eigen)
        k=D/f'H{index:02d}'
        if (k/'mismatches.csv.gz').is_file():issues.append(load(k,'mismatches'))
    mism=pd.concat(issues,ignore_index=True)
    assert mism.key.isin(['MU','M']).all()
    assert len(mism)==get(D/'xhwstat/OK.json')['differences']
    csvout(out,'array_digest_differences',mism.groupby(['case','batch','dataset','spectrum','key']).size().reset_index(name='different'))
    tags=['dataset','batch','case','id','holdout','db','method']
    prev=pd.concat(comparisons,ignore_index=True)
    check=h.merge(prev[tags+['rel','held_frf','digest','P','J','paired','rejected','shape','f1']],on=tags,how='inner',validate='one_to_one',suffixes=('','_old'))
    assert len(check)==len(prev)==1188
    for key in ['P','J','paired','rejected']:assert np.array_equal(check[key],check[key+'_old'])
    check['different']=(check.H!=check.digest).astype(int)
    for k,old_k in [('frf','rel'),('frf_hold','held_frf'),('shape','shape_old'),('f1','f1_old')]:
        assert np.array_equal(check[k].isna(),check[old_k].isna())
        check[k+'_gap']=abs(check[k]-check[old_k])
    prog=check.groupby(['dataset','method'])
    gaps=prog[['frf_gap','frf_hold_gap','shape_gap','f1_gap']].max()
    gaps['count']=prog.size();gaps['different']=prog.different.sum()
    csvout(out,'score_recheck',gaps.reset_index())
    weak=shards('H','weak')
    assert set(weak.uid)<=set(old[old.dataset=='sim'].uid)
    m=weak[weak.spectrum!='W']
    raw=(abs(m.M_amp)-abs(m.MU_amp)).groupby(m.uid).mean()
    assert abs(raw.mean()-.138255534107)<1e-8
    errors={}
    for key in ['head','space','window','direct','in_phase','background']:
        for col in ['abs','amp','mac','phase','signed','ratio']:
            errors[key+'_'+col]=float(abs(weak[key+'_left_'+col]+weak[key+'_right_'+col]-weak['delta_'+col]).max())
    assert max(errors.values())<5.e-8
    return dict(white_rows=len(h),prior=len(old),fresh=len(fresh),distinct_clean=len(new),
        input_overlap=0,old_unique_sim=144,weak_parents=len(raw),recovered_absolute=float(raw.mean()),max_term_closure=max(errors.values()))
def main(name):
    out=D/name
    # Source checks in this clean checkout, from every pipeline's own frozen version.
    meta={}
    for item in [*('H%02d'%i for i in range(6)),*('J%02d'%i for i in range(6)),'xhdomain','xhframe','xhwstat','xhpstat','xhfstat']:
        folder=D/item
        m=get(folder/'OK.json')
        assert m['updates']==0
        for f,h in m['files'].items():assert sha(folder/f)==h,(item,f)
        code,run,same=(folder/'source.txt').read_text().split()
        assert code==same
        meta[item]=dict(sha=sha(folder/'OK.json'),inputs=len(m['files']),commit=code,run=run,
               scripts={f:h for f,h in m['code'].items() if sha(where/f)!=h})
    for a,k in [('xhwstat','inputs'),('xhpstat','matrices')]:
        for key,h in get(D/a/'OK.json')[k].items():assert meta[key]['sha']==h
    assert get(D/'xhfstat/OK.json')['source']==meta['xhframe']['sha']
    proof1=proof('field','J',out)
    proof2=proof('frame','xhframe',out)
    wp=white_check(out)
    g=pd.read_csv(D/'xhpstat/gates5.csv')
    rec=shards('J','scores');rec=rec[(rec.dataset=='field')&(rec.db==5)]
    for u in g[g.area=='all'].itertuples():
        for k in ['W','Mx','R','X','color']:
            grid=rec[rec.spectrum!='W'] if k=='color' else rec[rec.spectrum==k]
            def score(a,b):
                x=grid[(grid.method==a)&(grid.stage==b)]
                return (2*x.J/(x.P+x.R)).groupby(x['case']).mean().mean()
            assert abs(getattr(u,k)-score(u.method,u.stage)+score('raw','base'))<1.e-9
    assert all(not z['scripts'] for z in meta.values()),meta
    print('Validated',proof1,proof2,wp,flush=True)
    finish(out,records=meta,ippt_and_sim=proof1,frame=proof2,white=wp,nfe=0)
if __name__=='__main__':main(sys.argv[1])

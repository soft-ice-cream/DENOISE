"""Prespecified settings and uncertainty, no model imports or tuning."""
from archive_checks import *
eps=1e-10
fields=('f1 freq_f1 P R J paired soft shape df dz direct_frf modal_frf held_frf modal_held direct forecast '
        'fixed_abs fixed_bias fixed_mac fixed_matrix fixed_projection free_abs free_bias free_projection '
        'free_matrix1 free_missed1 all_free_abs all_fixed_abs all_free_missed1').split()
checks=['f1','forecast','free_abs','fixed_abs','free_missed1','freq_f1','all_free_missed1','fixed_matrix','free_matrix1']
contrasts=[('CC_W','CC'),('CC_raw','CC'),('CC_W','Wjoint'),('CC_W','MC_W'),('CC_W','M_W'),
           ('CC_W','raw'),('CC','MC'),('CC','Wjoint'),('W_CC','Wjoint'),('W_CC','CC'),('MC_W','MC'),('M_W','M')]
def contrast(by_site):
    records=[]
    for key,d in by_site.groupby(spl):
        groups={m:g.set_index('uid').sort_index() for m,g in d.groupby('method')}
        for top,base in contrasts:
            s=groups[top];r=groups[base]
            assert s.index.equals(r.index)
            for col in checks:
                x=(s[col]-r[col]).dropna()
                if not len(x):continue
                b=x if col in ('f1','freq_f1') else -x
                keep=(x.sum()-x)/(len(x)-1) if len(x)>1 else pd.Series(dtype=float)
                records.append(dict(zip(spl,key),test=top,base=base,metric=col,n=len(x),change=x.mean(),
                   improved=(b>eps).sum(),worse=(b<-eps).sum(),flat=(abs(b)<=eps).sum(),
                   minimum_delta=x.min(),maximum_delta=x.max(),omit_min=keep.min(),omit_max=keep.max()))
    return table(records,'paired')

def group_tables(s):
    t=pd.concat([s,s.assign(spectrum='ALL')],ignore_index=True)
    ix=spl+['uid','site','method']
    a=t.groupby(ix,as_index=False)[fields].mean()
    a['n']=1
    table(a[a.panel!='S'],'setting')
    table(a[(a.panel=='S')&(a.spectrum=='ALL')],'parent')
    counts=t.groupby(spl+['method']).agg(tables=('group','size'),matched=('paired','sum'),hits=('J','sum'),
              ref_total=('R','sum'),pred_total=('P','sum'),matched_rows=('free_abs','count'))
    stats=a.groupby(spl+['method'])[fields].mean().join(counts).reset_index()
    table(stats,'panel')
    # Compare the same two LSFD sources at each pole list. No additive model is assumed.
    it=[]
    for key,tg in stats.groupby(spl):
        g=tg.set_index('method')
        for col in ['f1','freq_f1','soft','direct','forecast','modal_frf','fixed_abs','free_abs','all_free_missed1']:
            z=g[col]
            dv=z.CC_W-z.CC;dw=z.Wjoint-z.W_CC
            pc=z.CC-z.W_CC;pw=z.CC_W-z.Wjoint
            assert abs((dv-dw)-(pw-pc))<=1e-12 or not np.isfinite(dv-dw-pw+pc)
            it.append(dict(zip(spl,key),metric=col,CC=z.CC,CC_W=z.CC_W,W_CC=z.W_CC,Wjoint=z.Wjoint,
                    use_W_for_CC=dv,use_W_for_W=dw,CC_pole_effect_at_CC=pc,CC_pole_effect_at_W=pw,
                    interaction=dv-dw,average_pole_effect=.5*(pc+pw),average_W_readout_effect=.5*(dv+dw)))
    table(it,'crossed')
    tr=a[a.panel=='T'].copy()
    assert tr.site.nunique()==6 and {'M4','M3-M4'}.issubset(tr.site)
    tr['region']=np.where(tr.site.isin(['M4','M3-M4']),tr.site,'rest4')
    zn=pd.concat([tr,tr[tr.site!='M4'].assign(region='notM4')])
    table(zn.groupby(spl+['region','method'],as_index=False)[fields].mean(),'truss')
    df=contrast(a)
    return stats,df

def simulation(s,m):
    z=s[s.panel=='S'].copy()
    z=pd.concat([z,z.assign(spectrum='ALL')])
    w=z.groupby(spl+['method']).agg(weak_hits=('weak_joint','sum'),weak_n=('weak','sum'),double_hits=('near_both','sum'),
            double_n=('near_both','count'),weak_parents=('fixed_abs','count'),joint=('J','sum'),catalog_size=('P','sum'),
            pair_tables=('group','size')).reset_index()
    w['weak_rate']=w.weak_hits/w.weak_n;w['near_rate']=w.double_hits/w.double_n
    assert (w.weak_n==np.where(w.spectrum=='ALL',42,14)).all()
    assert (w.double_n==np.where(w.spectrum=='ALL',72,24)).all()
    table(w,'counts')
    # Per weak mode, including missed frequency assignments.
    weak=m[m.weak.eq(1)].copy()
    assert set(weak.panel)=={'S'}
    order=spl+['uid','mode']
    detail=weak.sort_values(order+['method'])
    table(detail,'weak_modes')
    v=pd.concat([weak,weak.assign(spectrum='ALL')])
    q=v.groupby(spl+['method']).agg(levels=('fd','count'),freq_hits=('matched','sum'),hits=('joint','sum'),fixed=('fixed_abs','mean'),
          fixed_proj=('fixed_projection','mean'),free_paired=('free_abs','mean'),charged=('missed1','mean'),
          median_charged=('missed1','median'),fixed_bias=('fixed_bias','mean'),mat_abs=('fixed_matrix','mean')).reset_index()
    table(q,'weak_micro')
    t=['uid','db','batch','method']
    cols=['fixed_abs','free_missed1','fixed_projection','fixed_matrix','free_matrix1']
    d=z[z.spectrum.eq('ALL')&z.method.isin(['CC','CC_W'])].dropna(subset=['fixed_abs']).groupby(t)[cols].mean().reset_index()
    assert len(d)==12*4*2
    u=d[d.method=='CC_W'].set_index(t[:-1])[cols]-d[d.method=='CC'].set_index(t[:-1])[cols]
    table(u.reset_index().assign(force=lambda x:x.uid//8),'cluster_input')
    rng=np.random.default_rng(293431)
    draws=rng.integers(0,6,(5000,6))
    table(pd.DataFrame(draws,columns=['source'+str(v) for v in range(6)]),'cluster_draws')
    results=[]
    for db in [5,0]:
        for batch in ['OV','O','V']:
            tt=u.reset_index()
            h=tt[(tt.db==db)&tt.batch.isin(list(batch))].groupby('uid')[cols].mean()
            assert len(h)==12
            g=h.groupby(h.index//8)
            n=g.size().reindex(range(6),fill_value=0).to_numpy()
            den=n[draws].sum(1);ok=den>0
            for c in cols:
                w0=g[c].sum().reindex(range(6),fill_value=0).to_numpy()
                vals=w0[draws].sum(1)[ok]/den[ok]
                lo,hi=np.quantile(vals,[.025,.975])
                delete=(w0.sum()-w0)/(n.sum()-n)
                results.append(dict(db=db,batch=batch,metric=c,n=len(h),clusters=int(sum(n>0)),
                  change=h[c].mean(),low=lo,high=hi,omitted=int((~ok).sum()),draws=int(ok.sum()),
                  low_delete=delete.min(),high_delete=delete.max(),positive=(h[c]>eps).sum(),negative=(h[c]<-eps).sum()))
    boot=table(results,'bootstrap')
    return w,boot

def diagnostic(r,l,t):
    ts=pd.concat([t,t.assign(spectrum='ALL')],ignore_index=True)
    vs=['midpoint2','spread2','error2']
    ts['focus']=np.where(ts.panel.eq('S')&ts.weak.eq(1),'weak',np.where(ts.panel.eq('S'),'nonweak','repeat'))
    z=ts.groupby(['panel','db','spectrum','arm','focus','uid'],as_index=False)[vs].mean()
    mat=z.groupby(['panel','db','spectrum','arm','focus'],as_index=False)[vs].mean()
    check('aggregate_decomposition',mat.midpoint2+mat.spread2,mat.error2)
    table(mat,'two_draws')
    # Reference-item counts and exact change of macro F1 from MAC crossovers.
    rows=[];details=[]
    key=r.merge(l[idx+['P','R']],on=idx,validate='m:1')
    assert len(key)==len(r)
    for label,x in [('all',key),('weak',key[key.weak.eq(1)]),('near',key[key.near.eq(1)])]:
        a=pd.concat([x,x.assign(spectrum='ALL')],ignore_index=True)
        for keys,g in a.groupby(spl):
            u,v=g.CC_joint,g.CC_W_joint
            assert np.array_equal(g.CC_j.fillna(-1),g.CC_W_j.fillna(-1))
            weights=2./(g.P+g.R)
            new=(v>u);lost=(v<u)
            assert (g.CC_state[new]=='mac').all() and (g.CC_W_state[lost]=='mac').all()
            n=g[idx].drop_duplicates().shape[0]
            rows.append(dict(zip(spl,keys),focus=label,n=n,ref=len(g),paired=g.CC_j.count(),
                kept=(v&u).sum(),won=new.sum(),lost=lost.sum(),both_mac=((g.CC_state=='mac')&(g.CC_W_state=='mac')).sum(),
                missed=g.CC_j.isna().sum(),before=u.sum(),after=v.sum(),
                pos_f1=weights[new].sum()/n,neg_f1=weights[lost].sum()/n,change=(weights*(v-u)).sum()/n))
            if label!='all':continue
            for first,second in [('CC_W','M_W'),('M_W','CC_W'),('CC_W','Wjoint'),('Wjoint','CC_W'),
                                 ('MC','CC_W'),('MC','CC'),('CC','CC_W'),('CC_W','CC'),('MC','M_W')]:
                left=g[first+'_state'];right=g[second+'_state']
                reason_counts=left[(left!='joint')&(right=='joint')].value_counts().to_dict()
                details.append(dict(zip(spl,keys),missing=first,recovered=second,
                    n=sum(reason_counts.values()),same=((left=='joint')&(right=='joint')).sum(),
                    **{k:reason_counts.get(k,0) for k in ('mac','assignment','merged','median_out','short','no_roots')}))
    ct=table(details,'catalog_gaps')
    cross=table(rows,'transitions')
    assert (ct.n==ct[['mac','assignment','merged','median_out','short','no_roots']].sum(axis=1)).all()
    table(pd.concat([l,l.assign(spectrum='ALL')]).groupby(spl+['site','uid'],as_index=False).agg(tables=('group','size'),
          won=('won','sum'),lost=('lost','sum'),mean_f1_delta=('df1','mean'),mean_pred_delta=('dforecast','mean')),'site_changes')
    return cross

def linked_changes(m):
    # Same-item comparisons. No post-selection by amplitude, stability or MAC.
    k=by+['uid','site','spectrum','holdout','mode']
    cols=['free_mac','free_abs','free_projection','free_matrix','free_phase','joint','j']
    a=m[m.method=='CC'].set_index(k);b=m[m.method=='CC_W'].set_index(k)
    assert a.index.equals(b.index) and a.index.is_unique
    both=a[cols+['weak','near','fd','assigned','zeta','damping']].join(b[cols],rsuffix='_W',validate='1:1')
    code=np.select([both.j.isna(),both.joint_W.gt(both.joint),both.joint_W.lt(both.joint),both.joint.eq(1)],
                   ['unassigned','won','lost','kept'],default='both_mac')
    both['transition']=code
    u=both[both.j.notna()].reset_index()
    u['delta_amp']=u.free_abs_W-u.free_abs
    u['delta_mac']=u.free_mac_W-u.free_mac
    u['delta_matrix']=u.free_matrix_W-u.free_matrix
    u['delta_projection']=u.free_projection_W-u.free_projection
    u['delta_phase_abs']=u.free_phase_W.abs()-u.free_phase.abs()
    u['amp_gain']=(u.delta_amp< -eps).astype(int)
    u['mac_gain']=(u.delta_mac>eps).astype(int)
    u['matrix_gain']=(u.delta_matrix< -eps).astype(int)
    table(u[u.transition.isin(['won','lost'])],'mac_changes')
    df=pd.concat([u,u[u.weak.eq(1)].assign(panel='weak')],ignore_index=True)
    for_stat=['amp_gain','mac_gain','matrix_gain','free_mac','free_mac_W','delta_mac','free_abs','free_abs_W',
              'delta_amp','delta_matrix','delta_projection','delta_phase_abs']
    base=df.groupby(by+['transition'])
    table(base[for_stat].mean().join(base.size().rename('n')).reset_index(),'linked_effects')
    # A few influential events can dominate mean free amplitude. Report medians without changing gates.
    q=df.groupby(by)
    t=q[['free_abs','free_abs_W','delta_amp','delta_mac','delta_matrix','delta_phase_abs']].median()
    table(t.join(q[['amp_gain','mac_gain','matrix_gain']].mean()).join(q.size().rename('n')).reset_index(),'paired_medians')

def decisions(scores,count,boot,cross):
    passed={}
    log=[]
    for db in [5,0]:
        items=[]
        for p in ['T','F','S']:
            for batch in ['O','V']:
                filt=lambda x:x[(x.db==db)&(x.batch==batch)&(x.panel==p)&(x.spectrum=='ALL')]
                m=filt(scores).set_index('method')
                delta=m.loc['CC_W',fields]-m.loc['CC',fields]
                c=filt(cross)
                assert abs(c[c.focus=='all'].iloc[0].change-delta.f1)<1.e-9
                assert m.loc['Wjoint','fixed_abs']==m.loc['CC_W','fixed_abs']
                z=dict(db=db,panel=p,batch=batch,d_f1=delta.f1,d_forecast=delta.forecast,
                       d_fixed=delta.fixed_abs,d_free=delta.free_abs,d_charged=delta.free_missed1)
                if p!='S':
                    assert m.loc['CC_W','matched_rows']==m.loc['CC','matched_rows']
                    tests=dict(f1=delta.f1>=-eps,held_modal=delta.forecast<=eps,free_abs=delta.free_abs< -eps)
                    if db==5:tests.update(fixed_abs=delta.fixed_abs< -eps)
                    # A missing pair for an entire fold has no matched-only error.
                    z['usable']=m.loc['CC_W','matched_rows']
                else:
                    t=filt(count).set_index('method');a=t.loc['CC_W'];b=t.loc['CC']
                    tests=dict(weak_hits=a.weak_hits>=b.weak_hits,near_hits=a.double_hits>=b.double_hits)
                    z.update(d_weak=a.weak_hits-b.weak_hits,d_near=a.double_hits-b.double_hits)
                    if db==5:tests.update(fixed_abs=delta.fixed_abs< -eps,with_misses=delta.free_missed1< -eps)
                z['fails']='|'.join(k for k,v in tests.items() if not v) or 'none'
                z['passed']=int(all(tests.values()))
                log.append(z)
                items.append(dict(panel=p,batch=batch,tests={k:bool(v) for k,v in tests.items()},passed=bool(z['passed'])))
        if db==5:
            b=boot[(boot.db==db)&(boot.batch=='OV')&boot.metric.isin(['fixed_abs','free_missed1'])]
            assert len(b)==2
            items.append(dict(panel='S',batch='OV',upper={z.metric:z.high for z in b.itertuples()},
                        passed=bool((b.high<0).all())))
        passed[str(db)]=dict(checks=items,passed=all(j['passed'] for j in items))
    passed['primary']=passed['5']['passed']
    passed['both']=passed['primary'] and passed['0']['passed']
    passed['outcome']='BOTH' if passed['both'] else 'FIVE_ONLY' if passed['primary'] else 'STOP'
    table(log,'gate_detail');write('gate',passed)
    print('frozen gate',passed,flush=True)
    return passed

def run():
    assert not (out/'OK.json').exists()
    data=fetch()
    s,m,r,y=[data[k] for k in ['scores','modes','references','inputs']]
    tab0=y.groupby(spl).actual_db.agg(['size','mean','std','min','max']).reset_index()
    table(tab0,'snr')
    panel,pair=group_tables(s)
    linked_changes(m)
    count,boot=simulation(s,m)
    change=diagnostic(r,data['pairs'],data['variance'])
    passed=decisions(panel,count,boot,change)
    from plots_cc import plot
    plot(out,panel,count,boot,change,pair,tab(out/'setting.csv'),tab(out/'two_draws.csv'),m)
    doc=dict(files={k.name:sha(k) for k in sorted(out.iterdir()) if k.name not in ('console.log','OK.json')},
             code={k:sha(root/k) for k in ['PROTOCOL.md','archive_checks.py','statistics_cc.py','plots_cc.py']},
             scores={p:sha(source/p/'OK.json') for p in parts},errors=diffs,
             status=passed['outcome'],updates=0,inference=0)
    write('OK',doc)
    for k,h in doc['files'].items():assert sha(out/k)==h
    print('summary verified',passed['outcome'],len(doc['files']))
if __name__=='__main__':run()

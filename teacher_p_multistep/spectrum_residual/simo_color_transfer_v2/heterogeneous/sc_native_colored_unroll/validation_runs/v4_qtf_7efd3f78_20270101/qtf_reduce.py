"""Use archived scores for the historical ledger. Keep native Windows paths auditable and separate."""
from qtf_access import *
import gzip
import pandas as pd
import full25k as fp

OBS=fp.OBS+['gate','holdout']
MET=['f1','matched','unmatched','loh_err']
SCORES=OBS+['method',*MET,'weak','weak_hit','energy']
HIST='B11.avg'
REPORTING=[*BOTH,HIST]
KEY=['panel','spectrum','gate','method']
GUARD=['kind','db','cal','spectrum','gate','method','metric']
ALIASES=dict(raw='raw',Ws='Wsingle',C='SC-MC',SA0='SC-A.s0',SA1='SC-A.s1',ST0='SC-Tune.s0',ST1='SC-Tune.s1')


def dump(name,data,missing=False):
    if not isinstance(data,pd.DataFrame):
        data=pd.DataFrame(data)
    need(len(data) and (missing or not data.isna().any().any()),'empty or missing',name)
    nums=data.select_dtypes(include=np.number)
    need(not np.isinf(nums.to_numpy(float)).any(),'nonfinite',name)
    write(A/(name+'.csv'),data.to_csv(index=False,lineterminator='\n',na_rep='').encode())


def load(p):
    return pd.read_csv(p,float_precision='round_trip')


def allmean(x,prefixes):
    z=[x]
    for k in prefixes:
        sub=x.loc[x.method.isin([k+'.s0',k+'.s1'])].copy()
        sizes=sub.groupby(OBS).size()
        need(len(sub)>0 and sizes.eq(2).all(),'paired seeds',k)
        sub['method']=k+'.avg'
        z.append(sub)
    return pd.concat(z,ignore_index=True)


def cat_stats(x,keys):
    u=x.groupby(keys)
    t=u[MET].mean()
    t['n_score_rows']=u.size()
    t['weak_pct']=100*u.weak_hit.sum()/u.weak.sum().replace(0,np.nan)
    return t.reset_index()


def archives():
    t0=time.monotonic()
    base=[]
    width=[]
    old=[]
    stress=[]
    keys=fp.SHARDS
    for part in keys:
        base.append(load(RUN/f'base-{part}.csv.gz'))
        width.append(load(RUN/f'width-{part}-scores.csv.gz'))
        with zipfile.ZipFile(FX/'52772652208'/('ebcalib-live-'+part+'.zip')) as arc:
            stress.append(load(io.BytesIO(gzip.decompress(arc.read('live-'+part+'-scores.csv.gz')))))
        for p in fp.sources(part,False):
            v=load(p/'scores.csv.gz')
            v=v[v.method.isin(ALIASES)&v.db.eq(5)&v.cal.eq('L4')&v.kind.eq('Added')].copy()
            v['method']=v.method.map(ALIASES)
            v['energy']=v.err_energy/v.paired_energy
            # Legacy joint CSV rounded its fractional F1 at text export. Keep it
            # unchanged and also carry the exact count-derived comparison value.
            v['f1_from_archive_counts']=100*(2*v.J/(v.P+v.R))
            v['f1']*=100.
            old.append(v.rename(columns={'J':'matched','forecast':'loh_err','weak_joint':'weak_hit'})[
                       SCORES+['f1_from_archive_counts']])
            if len(old)==1:
                print('Archive pilot, one site',time.monotonic()-t0,'seconds')
    b=pd.concat(base,ignore_index=True)
    w=pd.concat(width,ignore_index=True)
    j=pd.concat(old,ignore_index=True)
    rs=pd.concat(stress,ignore_index=True)
    need(len(w)==38544 and len(b)==3888 and len(keys)==14,'replay coverage')
    ax=fp.align(b[b.gate==3])
    need(len(ax)==18 and max(ax.values())<.05,'18 baseline comparisons')
    keep=w[w.method.isin(W1)].copy()
    keep['method']=keep.method.map(W1)
    eb=rs[(rs.db==5)&(rs.cal=='L4')&(rs.spectrum=='R')&rs.method.isin(W1)&rs.method.ne('raw')].copy()
    eb['method']=eb.method.map(W1)
    need(set(eb.method)==set(BOTH),'R source',eb.method.unique())
    r=pd.concat([eb[SCORES],j[j.spectrum=='R']],ignore_index=True)
    extra=j[j.spectrum.isin(MAIN)&~j.method.isin(['Wsingle','SC-MC'])]
    # Q has energy in the live replay. The baseline alignment folds only carry modal scores.
    orig=pd.concat([keep[SCORES],b.reindex(columns=SCORES),extra],ignore_index=True)
    need(set(orig.spectrum)==set(MAIN) and not orig.duplicated(OBS+['method']).any(),'canonical keys')
    need(not r.duplicated(OBS+['method']).any(),'R exposure keys')
    rr=cat_stats(allmean(r,['SC-A','SC-Tune','B11']),KEY)
    need(len(rr)==3*2*12 and set(rr.spectrum)=={'R'},'appendix size',len(rr))
    dump('appendix_R',rr,True)
    group=allmean(orig[orig.db==5],['SC-A','SC-Tune','B11','B01'])
    summary=cat_stats(group,KEY)
    need(len(summary)==3*3*2*15,'main ledger coverage',len(summary))
    dump('archived_main',summary,True)
    return orig,summary,ax


def consume():
    z=read(A/'budget_actual.json')
    out,trace,refs,units=[],[],[],[]
    start=time.monotonic()
    for rec in z['shards']:
        i=rec['id']
        need(rec==lookup('native',i),'shard identity',i)
        v=json.loads(gzip.decompress((CACHE/next(iter(rec['files']))).read_bytes()))
        need((v['panel'],v['idx'])==TASKS[i],'parent',i)
        out.extend(v['scores'])
        trace.extend(v['movements'])
        refs.extend(v['refs'])
        for a in v['exposures']:
            g=a.pop('gamma')
            need(len(g)==a['row_count'] and all(0<=k<=1 for k in g),'EB',i)
            units.append(dict(**a,median=float(np.median(g)),zero=g.count(0),one=g.count(1)))
        if not i:
            print('Reduction pilot',time.monotonic()-start,'s')
    x=pd.DataFrame(out)
    need(len(x)==29088 and not x.duplicated(OBS+['method']).any(),'native fold count')
    dump('input_receipts',units)
    return x,pd.DataFrame(refs),trace


def crosscheck(x,orig):
    merged=x.copy()
    merged.loc[merged.method=='Raw','method']='raw'
    u=merged.merge(orig,on=OBS+['method'],suffixes=('','_archive'),how='inner',validate='one_to_one')
    need(len(u)>10000 and u.spectrum.isin(MAIN).all(),'CPU links')
    fields=[*MET,'weak_hit']
    out=[]
    for k,g in u.groupby(['panel','method','gate']):
        d=dict(zip(['panel','method','gate'],k))
        for field in fields:
            err=(g[field]-g[field+'_archive']).abs()
            need(np.isfinite(err).all(),'cpu comparison')
            out.append(dict(**d,metric=field,n=len(err),max_abs=err.max(),mean_abs=err.mean(),
                            unequal_above_1e_8=int((err>1e-8).sum())))
    dump('native_archive_bridge',out)
    # Ownership is attached to the derived arrays, not assumed from a shared event name.
    hashes=['raw','force','Y','S']
    inputs=fp.OBS
    hist=pd.concat([load(RUN/f'width-{tag}-scores.csv.gz')[inputs+hashes] for tag in fp.SHARDS]).drop_duplicates()
    local=load(A/'input_receipts.csv')[inputs+hashes]
    pairs=local.merge(hist,on=inputs,suffixes=('_local','_archive'),validate='one_to_one')
    need(len(pairs)==len(local)==2628,'condition provenance')
    for h in hashes:
        pairs[h+'_same']=pairs[h+'_local'].eq(pairs[h+'_archive'])
    pairs['all_same']=pairs[[h+'_same' for h in hashes]].all(axis=1)
    dump('cpu_input_rollup',pairs.groupby('panel').agg(n=('case','size'),all_same=('all_same','sum'),
         **{h+'_same':(h+'_same','sum') for h in hashes}).reset_index())
    discrete=['f1','matched','unmatched','weak_hit']
    for f in fields:
        u['delta_'+f]=u[f]-u[f+'_archive']
    changed=(u[['delta_'+k for k in discrete]]!=0).any(axis=1)
    u['discrete_changed']=changed
    u['archive_text_only']=changed&u['f1_from_archive_counts'].eq(u.f1)&(
           u[['delta_'+k for k in discrete[1:]]]==0).all(axis=1)
    u['abs_loh_gap']=u.delta_loh_err.abs()
    tops=u.groupby(['panel','method','gate']).abs_loh_gap.idxmax()
    keys=OBS+['method','discrete_changed','archive_text_only','f1_from_archive_counts']
    h=u.loc[changed|u.index.isin(tops),keys+[k+post for k in fields for post in ('','_archive')]+
        ['delta_'+k for k in fields]].merge(pairs,on=inputs,validate='many_to_one')
    need(len(h)>0 and h.discrete_changed.sum()==changed.sum(),'bridge cases')
    dump('native_archive_cases',h,True)
    print('Matched by exposure keys',len(u),'any discrete change',int(changed.sum()),'same inputs',
          int(h.loc[h.discrete_changed,'all_same'].sum()))
    return out


def margins(frame):
    specs=[('T','Mx+X','f1','>'),('T','W','f1','>='),('Q','W+Mx+X','f1','>='),
           ('F','W+Mx+X','f1','>='),('T','W+Mx+X','unmatched','<='),('Q','W+Mx+X','unmatched','<=')]
    records=[]
    for method in REPORTING:
        for gate_id in (3,4):
            for panel,sp,metric,rule in specs:
                def mean(m):
                    g=frame[(frame.panel==panel)&(frame.gate==gate_id)&(frame.method==m)&
                            frame.spectrum.isin(sp.split('+'))]
                    need(len(g)==len(sp.split('+')),'equal spectral weights')
                    return float(g[metric].mean())
                a,v=mean(method),mean('Wsingle')
                threshold=v+.3 if rule=='<=' else v
                val=threshold-a if rule=='<=' else a-threshold
                records.append(dict(method=method,gate=gate_id,panel=panel,spectra=sp,metric=metric,
                   candidate=a,Wsingle=v,rule=rule,limit=threshold,signed_margin=val,
                   passed=bool(val>0 if rule=='>' else val>=0)))
    q=pd.DataFrame(records)
    old=load(B/'research_review_20261231/results/b2_margins.csv')
    c=q[(q.method==HIST)&(q.gate==3)].merge(old,on=['panel','spectra','metric','rule'],
                                              suffixes=('','_old'),validate='1:1')
    need(len(c)==6 and (c.passed==c.passed_old).all() and
         (c.signed_margin-c.signed_margin_old).abs().max()<1e-8,'frozen inequalities')
    dump('frozen_6_inequalities',q)
    return records


def guards(orig,native):
    lab=orig[(orig.db>=20)&orig.gate.eq(3)]
    lab=allmean(lab,['B11'])
    need(len(lab)==1920*7,'replay guard census',len(lab))
    result=fp.intervals(lab,True,REPORTING)
    aliases={'B2-TimeOnly+EB+Protect':HIST,**W1}
    old=load(B/'eb_calib/results/eb_guard.csv')
    old['method']=old.method.map(aliases)
    old=old[old.method.isin(REPORTING)]
    check0=result.merge(old,on=GUARD,how='inner',suffixes=('','_old'),validate='one_to_one')
    need(len(check0)==120 and check0['pass'].eq(check0.pass_old).all() and
         check0.valid.eq(check0.valid_old).all(),'sealed guard decisions')
    dump('q_guard_40_by_seed',result)
    joints=[]
    for key,w in lab[lab.method.isin([*BOTH,'raw'])].groupby(['spectrum','kind','cal','db','method','cluster']):
        need(len(w)==16,'paired high SNR cluster')
        joints.append(dict(zip(['spectrum','kind','cal','db','method','cluster'],key),
                  f1=w.f1.mean(),weak_hit=int(w.weak_hit.sum()),weak=int(w.weak.sum()),
                  energy=w.energy.mean(),forecast=w.loh_err.mean(),n=len(w)))
    dump('q_guard_clusters',joints)
    subs=native[(native.db>=20)&(native.gate==3)]
    native_cells=[]
    for key,w in subs.groupby(['spectrum','kind','cal','db','method','cluster']):
        need(len(w)==16,'native paired high SNR cluster')
        native_cells.append(dict(zip(['spectrum','kind','cal','db','method','cluster'],key),
                 f1=w.f1.mean(),weak_hit=int(w.weak_hit.sum()),weak=int(w.weak.sum()),
                 energy=w.energy.mean(),forecast=w.loh_err.mean(),n=len(w)))
    dump('q_native_guard_clusters',native_cells)
    paired=fp.intervals(allmean(subs,['B11']),True,[*B4,HIST])
    rows0=paired[paired.method.isin(B4)]
    need(len(rows0)==320,'native guards')
    dump('q_native_branch_guard',rows0)
    repeat=paired[paired.method.isin(REPORTING)]
    dump('q_native_guard_40_by_seed',repeat)
    bridge=result.merge(repeat,on=GUARD,how='inner',suffixes=('_archive','_native'),
                                                    validate='one_to_one')
    need(len(bridge)==120,'both seeds and mean guard bridge')
    for col in ('delta','lo','hi'):
        bridge['gap_'+col]=bridge[col+'_native']-bridge[col+'_archive']
    bridge['flip']=bridge.pass_native!=bridge.pass_archive
    dump('q_guard_bridge',bridge)
    return result,repeat


def q_overview(w):
    key=['kind','db','cal','spectrum','gate','method']
    fields=[*MET,'energy','direct','modal_frf','P','rejected','near_both','gamma_mean','gamma_zero',
            'psd_mean','direct_sq','peak_bins']
    fields+=[r+'_'+x for r in ('peak','bg') for x in ('direct_sq','amp_rel','amp_bias','phase_deg',
             'phase_valid_power','amp_sq','phase_sq')]
    need(np.isfinite(w[[k for k in fields if k!='near_both']].values).all(),'Q decomposition')
    m=w.groupby(key)
    r=m[fields].mean()
    r['weak_pct']=100*m.weak_hit.sum()/m.weak.sum()
    r['n']=m.size()
    r=r.reset_index()
    need(len(r)==144 and r.n.eq(192).all(),'FRF cells')
    dump('q_4branch_frf',r)
    # Per parent at 5 dB, explicit factorial contrasts before 12-cluster averaging.
    wt=w[(w.db==5)&(w.gate==3)&w.method.isin(B4)]
    fx=[]
    for seed in (0,1):
        for sp in MAIN:
            c=wt[(wt.spectrum==sp)&wt.method.str.endswith('.s'+str(seed))]
            for field in ['f1','matched','unmatched','loh_err','direct','modal_frf']:
                t=c.groupby(['cluster','method'])[field].mean().unstack()
                p,q,r0,s=(t[k+'.s'+str(seed)].values for k in ('B00','B01','B10','B11'))
                for label,a in [('EB_noP',r0-p),('EB_P',s-q),('P_noEB',q-p),('P_EB',s-r0),
                                ('interaction',(s-q)-(r0-p))]:
                    lo,hi=np.quantile(fp.WEIGHTS@a/12,[.025,.975])
                    fx.append(dict(seed=seed,spectrum=sp,gate=3,metric=field,effect=label,delta=a.mean(),lo=lo,hi=hi))
    dump('q_factorial',fx)
    return r


def tail_risk(w,orig,guard,repeated):
    """For the nine X30 cells re-evaluate paired forecast ratios after leaving out the influential clusters.
    This is a sensitivity audit only. The original pass column never changes.
    """
    mask=lambda a: a.db.eq(30)&a.kind.eq('Added')&a.spectrum.eq('X')&a.gate.eq(3)
    r=orig[mask(orig)]
    t=w[mask(w)]
    pair_keys=['cluster','uid','case','batch']
    aux=['direct','peak_amp_bias','peak_amp_rel','peak_phase_deg','bg_phase_deg','modal_frf','gamma_mean',
         'peak_direct_sq','bg_direct_sq']
    out=[]
    summary=[]
    worst=[]
    events=[]
    buckets=[]
    for cal in ['L4','L16','Hot']:
        for method in REPORTING:
            names=BOTH if method==HIST else [method]
            def paired(source,names,metrics):
                v=source[(source.cal==cal)&source.method.isin(names)].groupby(pair_keys)[metrics].mean()
                need(len(v)==192,'X slots')
                return v
            fields=['loh_err','weak_hit','matched','unmatched','f1']
            hist_x,hist_y=paired(r,names,fields),paired(r,['raw'],fields)
            x,y=paired(t,names,fields+aux),paired(t,['raw'],fields+aux)
            need(x.index.equals(y.index) and hist_x.index.equals(hist_y.index) and
                 x.index.equals(hist_x.index),'case identity')
            d=x-y
            d['lost_weak']=(y.weak_hit-x.weak_hit).clip(lower=0)
            d['gained_weak']=(x.weak_hit-y.weak_hit).clip(lower=0)
            a=hist_x.groupby(level=0).mean()
            b=hist_y.groupby(level=0).mean()
            diff=a-b
            native_diff=d.groupby(level=0).mean()
            label=dict(cal=cal,method=method)
            ref_row=guard[(guard.spectrum=='X')&guard.db.eq(30)&guard.cal.eq(cal)&guard.kind.eq('Added')&
                        guard.method.eq(method)&guard.metric.eq('forecast')].iloc[0]
            ratio=100*(a.loh_err.mean()/b.loh_err.mean()-1)
            need(abs(ref_row.delta-ratio)<1e-9,'ratio identity')
            local_row=repeated[(repeated.spectrum=='X')&repeated.db.eq(30)&repeated.cal.eq(cal)&
                repeated.kind.eq('Added')&repeated.method.eq(method)&repeated.metric.eq('forecast')].iloc[0]
            local_ratio=100*(x.loh_err.mean()/y.loh_err.mean()-1)
            need(abs(local_row.delta-local_ratio)<1e-9,'native ratio identity')
            # Mutually exclusive descriptors of the same paired folds. Within a
            # descriptor decompose the signed ratio, not a mean of fold ratios.
            block=np.select([d.weak_hit<0,d.matched<0,d.unmatched>0],
                            ['weak_loss','other_J_loss','U_up'],default='remaining')
            per=d.assign(block=block,raw=y.loh_err,candidate=x.loh_err,
                          positive=d.loh_err.clip(lower=0),
                          contribution_pp=100*d.loh_err/y.loh_err.sum())
            for j,r0 in per.iterrows():
                kw={k:float(r0[k]) for k in ('raw','candidate','contribution_pp')}
                events.append(dict(**label,**dict(zip(pair_keys,j)),block=r0.block,**kw,
                    **{'delta_'+k:float(r0[k]) for k in d.columns}))
            by_group=[]
            for tag,cut in per.groupby('block'):
                by_group.append(dict(**label,block=tag,n=len(cut),worse=int(cut.loh_err.gt(0).sum()),
                      contribution_pp=float(cut.contribution_pp.sum()),
                      positive_pp=float(100*cut.positive.sum()/y.loh_err.sum()),
                      d_peak_bias=float(cut.peak_amp_bias.mean()),d_peak_error=float(cut.peak_amp_rel.mean()),
                      d_direct=float(cut.direct.mean()),d_modal=float(cut.modal_frf.mean()),
                      d_U=float(cut.unmatched.mean()),d_J=float(cut.matched.mean())))
            need(sum(v['n'] for v in by_group)==192 and
                 abs(sum(v['contribution_pp'] for v in by_group)-local_ratio)<1e-9,'additive X30 attribution')
            buckets.extend(by_group)
            order=diff.loh_err.sort_values(ascending=False).index.tolist()
            def minus(ids):
                rm=a.drop(index=ids)
                base=b.drop(index=ids)
                n=len(rm)
                weights=np.random.default_rng(298021).multinomial(n,[1/n]*n,4000)
                return float(np.quantile(100*((weights@rm.loh_err.values)/(weights@base.loh_err.values)-1),.975))
            for c in a.index:
                out.append(dict(**label,cluster=int(c),rank=order.index(c)+1,
                        raw=b.loc[c,'loh_err'],candidate=a.loc[c,'loh_err'],
                        contribution_pp=100*diff.loc[c,'loh_err']/b.loh_err.sum(),
                        leave1_upper=minus([c]),**{'archive_delta_'+k:v for k,v in diff.loc[c].items()},
                        **{'native_delta_'+k:v for k,v in native_diff.loc[c].items()}))
            pos=diff.loh_err.clip(lower=0)
            top2=pos.loc[order[:2]].sum()/pos.sum() if pos.sum()>0 else 0.
            summary.append(dict(**label,delta_pp=ratio,hi=float(ref_row.hi),passed=bool(ref_row['pass']),
                       native_delta_pp=local_ratio,native_hi=float(local_row.hi),native_passed=bool(local_row['pass']),
                       top1=int(order[0]),top2=int(order[1]),without_1_hi=minus(order[:1]),
                       without_2_hi=minus(order[:2]),positive_mass_top2=top2,
                       impact_peak_bias=float(d.peak_amp_bias.mean()),amp_change=float(d.peak_amp_rel.mean()),
                       weak_lost_count=float(d.lost_weak.sum()),weak_gain_count=float(d.gained_weak.sum()),
                       raw_peak_bias=float(y.peak_amp_bias.mean()),candidate_peak_bias=float(x.peak_amp_bias.mean()),
                       delta_direct=float(d.direct.mean()),delta_modal=float(d.modal_frf.mean()),
                       delta_weak_hits=float(d.weak_hit.sum()),delta_matched=float(d.matched.mean()),
                       delta_unmatched=float(d.unmatched.mean()),n_worse=int((d.loh_err>0).sum())))
            for j in d.loh_err.nlargest(8).index:
                worst.append(dict(**label,**dict(zip(pair_keys,j)),raw=y.loc[j,'loh_err'],candidate=x.loc[j,'loh_err'],
                                  **{'delta_'+k:v for k,v in d.loc[j].items()}))
    dump('q_x30_influence',out)
    dump('q_x30_risk',summary)
    dump('q_x30_cases',worst)
    dump('q_x30_events',events)
    dump('q_x30_partition',buckets)
    return summary


BUCKETS=['U_competition','U_representative_boundary','U_short3','U_unsupported_long','U_supported_long']
TRACE=['P','R','rejected','candidates','high48','chains','short','dedup_merged','accepted3','accepted_exact3',
       'accepted4','leader_change','U_leader_change','U_exact3','U_high','U_rotate','U_replicate','U_neither',
       'U_near_duplicate','new_U','lost_U','new_pred','lost_pred',*BUCKETS]


def t_table(trace):
    x=pd.DataFrame([{k:v for k,v in z.items() if k!='predictions'} for z in trace])
    need(len(x)==864 and x[BUCKETS].sum(axis=1).eq(x.unmatched).all() and
         (x.accepted3==x.accepted4+x.accepted_exact3).all(),'T partition')
    dump('t_folds',x)
    tcols=['gate','method','spectrum','batch','holdout','uid','site']
    events=[]
    for r in trace:
        for e in r['predictions']:
            if e['unmatched']:
                events.append({**{k:r[k] for k in tcols},**{k:v for k,v in e.items() if k!='ref'}})
    need(len(events)==x.unmatched.sum(),'U events')
    dump('t_unassigned',events)
    stats=[]
    for spectral in ['W','Mx','X','Mx+X','W+Mx+X']:
        q=x[x.spectrum.isin(spectral.split('+'))]
        for label,data in [('all',q),*list(q.groupby('site'))]:
            z=data.groupby(['gate','method'])[MET+TRACE].mean()
            for (g,m),r in z.iterrows():
                gap=r-z.loc[(g,'Wsingle')]
                need(abs(gap.unmatched-(r.new_U-r.lost_U))<1e-10 and
                     abs(gap[BUCKETS].sum()-gap.unmatched)<1e-10,'T contrast')
                stats.append(dict(gate=g,method=m,spectra=spectral,site=label,**r.to_dict(),
                               **{'delta_'+k:v for k,v in gap.items()},excess_over_Ws_plus_0_3=gap.unmatched-.3))
    dump('t_u_decomposition',stats)
    return pd.DataFrame(stats)


def field_sensitivity(orig):
    z=orig[(orig.db==5)&orig.panel.isin(['T','F'])]
    z=allmean(z,['B11','SC-Tune'])
    stats=[]
    for (pn,g),v in z.groupby(['panel','gate']):
        units=sorted(v.uid.unique())
        for sp in ['W','Mx','X','Mx+X','W+Mx+X']:
            b=v[v.spectrum.isin(sp.split('+'))]
            for m in REPORTING:
                for ref in (['Wsingle'] if pn=='T' else ['Wsingle','SC-Tune.s0','SC-Tune.avg']):
                    def means(k):
                        return b[b.method==k].groupby('uid')[MET].mean()
                    mixed=means(m)-means(ref)
                    need(len(mixed)==UNITS[pn] and np.isfinite(mixed.values).all(),'sites')
                    for u in units:
                        d=mixed.loc[u]
                        drop=mixed.drop(index=u).mean()
                        stats.append(dict(panel=pn,gate=g,spectra=sp,method=m,baseline=ref,uid=u,
                            site=TAGS[u] if pn=='T' else mandi_rows()[u]['source'].split('/')[-1],
                            **{'delta_'+k:val for k,val in d.items()},
                            **{'without_'+k:val for k,val in drop.items()},
                            **{'all_'+k:val for k,val in mixed.mean().items()}))
    dump('field_leave_one',stats)
    return pd.DataFrame(stats)


def f_ledger(orig,refs):
    """Attribute F1 on exactly the archived scoring rows, symmetrical in the two methods."""
    keys=['uid','case','holdout','spectrum','batch']
    frozen=orig[(orig.panel=='F')&orig.gate.eq(3)&orig.db.eq(5)].copy()
    labels=refs[refs.panel=='F'].groupby(keys).size().rename('R')
    need(len(labels)==288,'frame denominators')
    def choose(name):
        t=frozen[frozen.method.eq(name)].set_index(keys).sort_index().join(labels)
        need(len(t)==288 and t.R.gt(0).all() and t.matched.gt(0).all() and
             t.f1.gt(0).all(),'positive F denominators',name)
        # All five archived F series have positive J. Invert the reported
        # F1 fraction to an integer, then check it against each original row.
        n=200*t.matched/t.f1
        t['D']=n.round().astype(int)
        t['P']=t.D-t.R
        t['reject']=t.P-t.matched-t.unmatched
        need(t.reject.ge(0).all() and np.max(abs(t.f1-200*t.matched/t.D))<1.e-9,'F reconstruction',name)
        return t
    events=[]
    for method in BOTH:
        m=choose(method)
        for baseline in ('Wsingle','SC-Tune.s0','SC-Tune.s1'):
            y=choose(baseline)
            need(m.index.equals(y.index) and m.R.eq(y.R).all(),'archived F ID')
            dJ=m.matched-y.matched
            num=100*dJ*(1/m.D+1/y.D)
            den=100*(m.matched+y.matched)*(1/m.D-1/y.D)
            need(np.max(abs(num+den-(m.f1-y.f1)))<1e-9,'F numerator plus denominator')
            x=pd.DataFrame(dict(J_delta=dJ,P_delta=m.P-y.P,U_delta=m.unmatched-y.unmatched,
                rejected_delta=m.reject-y.reject,numerator_pp=num,denominator_pp=den,delta_f1=m.f1-y.f1))
            x['method']=method
            x['baseline']=baseline
            events.append(x.reset_index())
    records=pd.concat(events,ignore_index=True)
    dump('f_archive_folds',records)
    out=[]
    fields=['J_delta','P_delta','U_delta','rejected_delta','numerator_pp','denominator_pp','delta_f1']
    for sp in ['W','Mx','X','all']:
        t=records if sp=='all' else records[records.spectrum.eq(sp)]
        for (m,b),q in t.groupby(['method','baseline']):
            out.append(dict(spectrum=sp,method=m,baseline=b,n=len(q),**q[fields].mean().to_dict()))
        for b in ('Wsingle','SC-Tune.avg'):
            v=t[t.baseline.eq('Wsingle')] if b=='Wsingle' else t[
                t.baseline.ne('Wsingle') & t.baseline.str[-1].eq(t.method.str[-1])]
            need(v.groupby(keys).size().eq(2).all(),'F two-score average')
            out.append(dict(spectrum=sp,method=HIST,baseline=b,n=len(v)//2,**v[fields].mean().to_dict()))
    dump('f_archive_f1_split',out)
    return [r for r in out if r['spectrum']=='all']


def f_table(x):
    z=x[x.panel=='F'].copy()
    fields=['uid','site','case','spectrum','batch','holdout','ref','hz','zeta','gap_hz','bw_bins','gain0',
            'Ws','ST0','ST1',*BOTH,'B11.s0_mac','B11.s1_mac']
    z=z[fields]
    z['frequency']=pd.cut(z.hz,[-np.inf,7.68,20,60,np.inf],labels=['<7.68','7.68-20','20-60','>60'],
                          right=False).astype(str)
    z.loc[z.hz==60,'frequency']='20-60'
    z['width']=np.where(z.bw_bins<1.5,'<1.5',np.where(z.bw_bins<=3,'1.5-3','>3'))
    z['spacing']=np.where(z.gap_hz.isna(),'singleton',np.where(z.gap_hz<=1.5,'dense','other'))
    need(not z.duplicated(['uid','case','holdout','ref']).any() and
         z.groupby(['uid','case','holdout']).ngroups==288,'F opportunities')
    dump('f_reference_events',z,True)
    out=[]
    for m in BOTH:
        for known,base in [('Ws','Wsingle'),('ST0','SC-Tune.s0'),('ST1','SC-Tune.s1')]:
            hit=z[m].eq('hit')
            benchmark=z[known].eq('hit')
            loss=benchmark&~hit
            gain=~benchmark&hit
            def cell(axis,key,t):
                a=loss&t
                b=gain&t
                def avg(v):
                    return z.loc[v,'gain0'].mean() if v.any() else None
                n=int(t.sum())
                out.append(dict(method=m,baseline=base,axis=axis,bucket=key,n=n,
                    baseline_hits=int((benchmark&t).sum()),hits=int((hit&t).sum()),
                    lost=int(a.sum()),gained=int(b.sum()),net=int(b.sum()-a.sum()),
                    lost_unpaired=int((a&z[m].eq('unpaired')).sum()),
                    lost_rejected=int((a&z[m].eq('rejected')).sum()),
                    gained_unpaired=int((b&z[known].eq('unpaired')).sum()),
                    gained_rejected=int((b&z[known].eq('rejected')).sum()),
                    lost_opportunity_pct=100*a.sum()/n if n else None,
                    recovered_opportunity_pct=100*b.sum()/n if n else None,
                    lost_composition_pct=100*a.sum()/loss.sum() if loss.any() else None,
                    mean_gain0_lost=avg(a),mean_gain0_retained=avg(hit&benchmark&t)))
            cell('all','all',z.uid.ge(0))
            for k,levels in [('frequency',['<7.68','7.68-20','20-60','>60']),
                             ('width',['<1.5','1.5-3','>3']),('spacing',['dense','other','singleton']),
                             ('spectrum',list(MAIN)),('uid',list(range(16)))]:
                for v in levels:
                    cell(k,str(v),z[k]==v)
            for fr in ('<7.68','7.68-20','20-60','>60'):
                for dist in ('dense','other'):
                    cell('freq_spacing',fr+' / '+dist,(z.frequency==fr)&(z.spacing==dist))
    out=pd.DataFrame(out)
    need((out.lost==out.lost_unpaired+out.lost_rejected).all() and
         (out.gained==out.gained_rejected+out.gained_unpaired).all(),'F partition')
    dump('f_mode_attribution',out,True)
    return out


def q_truth(x):
    z=x[x.panel=='Q'].copy()
    z['n_modes']=z.groupby(['uid','case','holdout']).ref.transform('size')
    need(len(z)==4608 and z.groupby(['uid','case']).ngroups==576,'Q opportunities')
    fields=['uid','cluster','case','spectrum','batch','holdout','ref','hz','zeta','weak','near','n_modes',
            'SA0','SA1',*B4,'raw']
    dump('q_truth_events',z[fields])
    out=[]
    for m in BOTH:
        for base in ['SA0','SA1']:
            for sp in (*MAIN,'all'):
                a=z[z.spectrum==sp] if sp!='all' else z
                for name,r in [('all',a),('weak',a[a.weak.eq(1)]),('near',a[a.near.eq(1)]),
                              ('6 modes',a[a.n_modes==6]),('10 modes',a[a.n_modes==10])]:
                    cand=r[m]=='hit'
                    old=r[base]=='hit'
                    out.append(dict(method=m,baseline=base,spectrum=sp,layer=name,n=len(r),
                        lost=int((old&~cand).sum()),lost_rejected=int((old&r[m].eq('rejected')).sum()),
                        gained=int((cand&~old).sum()),gained_rejected=int((cand&r[base].eq('rejected')).sum()),
                        net=int(cand.sum()-old.sum())))
    dump('q_mode_transitions',out)
    return out


def table_md(data,cols):
    def disp(x):
        if pd.isna(x):return '—'
        if isinstance(x,(float,np.floating)):return f'{x:.4f}'
        return str(x)
    head='| '+' | '.join(cols.values())+' |\n|'+'|'.join(['---']*len(cols))+'|'
    return head+'\n'+'\n'.join('| '+' | '.join(disp(x[k]) for k in cols)+' |' for x in data.to_dict('records'))


def verdict(six,gu,tail,tt,ff,replay,match):
    cases=load(A/'native_archive_cases.csv')
    preview=read(A/'preview_tooling_HOLD.json')
    need(preview['stage']=='V4.live_diagnostic' and 'energy' in preview['error'] and '<stdin>' in preview['trace'],
         'optional preview issue')
    only=cases[cases.discrete_changed&~cases.archive_text_only]
    passes={m:int(gu[gu.method==m]['pass'].sum()) for m in REPORTING}
    orig={m:int(sum(q['passed'] for q in six if q['method']==m and q['gate']==3)) for m in REPORTING}
    f=ff[(ff.axis=='all')&(ff.method=='B11.s0')].fillna('').to_dict('records')
    t=tt[(tt.method=='B11.s0')&(tt.site=='all')&(tt.gate==3)&(tt.spectra=='W+Mx+X')].iloc[0]
    return dict(**SCOPE,status='completed',stage='V3a/V3c/V4',endpoint='outZ',primary='B11.s0',
            gate=3,diagnostic_gate=4,R='appendix_R only',passed_guard=passes,passed_six=orig,
            eligible=bool(passes['B11.s0']==40 and orig['B11.s0']==6),reuse_run='52968759314',
            guards_failed=[r for r in gu.to_dict('records') if not r['pass']],
            native_guard_flips=int(load(A/'q_guard_bridge.csv').flip.sum()),
            native_guard_pass={str(k):int(v) for k,v in load(A/'q_native_guard_40_by_seed.csv').groupby('method')['pass'].sum().items()},
            preview=dict(stage=preview['stage'],original_sha256=sha(A/'preview_tooling_HOLD.json'),
                         replayed_on_common_columns=True,archive_decision_affected=False),
            platform_rows=sum(r['n'] for r in replay if r['metric']=='f1'),
            platform_input_agreement=load(A/'cpu_input_rollup.csv').to_dict('records'),
            discrete_cross_platform=len(only),discrete_same_input=int(only.all_same.sum()),
            text_only_rows=int(cases.archive_text_only.sum()),
            discrete_affected=only[OBS+['method','delta_f1','delta_unmatched',
                                      'delta_matched','delta_weak_hit','delta_loh_err']].to_dict('records'),
            x30_partition=load(A/'q_x30_partition.csv').to_dict('records'),
            failed_margins=[r for r in six if r['gate']==3 and not r['passed']],
            x30=tail,frame=f,T_delta_U={k:t['delta_'+k] for k in [*BUCKETS,'unmatched']},
            archive_alignment=match,CPU_audit=replay,numerical_scope='Separate native FRF and trajectory sensitivities; archived decisions are not replaced',
            checkpoint_3k_selectable=False,standalone_specimens={'F':1,'T':1},fixed_weights=True)


def report(d,summary,guard,tail,tt,ff,field,qq,budget):
    out=['# V3a、V3c、V4 ｜跨结构误差归因',
         '冻结主候选为 B11.s0，25k EMA，outZ，EB 与 Protect。主判定只用 gate=3 和 W/Mx/X。单位为每折极点数、F1 百分数及其百分点差。']
    out.append('主候选通过 **%d / 6** 条原立项要求和 **%d / 40** 项 Q 高信噪保护门禁。双种子等权评分均值分别为 %d / 6、%d / 40。未通过的单种子门禁保留在结论中。'%
       (d['passed_six']['B11.s0'],d['passed_guard']['B11.s0'],d['passed_six'][HIST],d['passed_guard'][HIST]))
    out.append('## 1　先核对原六条判据')
    six=load(A/'frozen_6_inequalities.csv')
    out.append(table_md(six[six.gate==3],dict(method='方法',panel='面板',spectra='谱',metric='量',candidate='结果',rule='关系',limit='界值',signed_margin='带符号余量',passed='通过')))
    out.append('U 的预算为 Wsingle 加 0.3。正余量有利。原性能边界不扣除任何复现容差。平均的是两种子的评分，未融合波形。[gate=4](frozen_6_inequalities.csv) 仅作诊断。[R 压力附录](appendix_R.csv) 逐项复用历史评分，不参与以上均值。')
    out.append('## 2　Q 的保护与幅相')
    out.append('各方法通过数为 '+ '，'.join(m+' '+str(n)+'/40' for m,n in d['passed_guard'].items())+'。采用 12 个力簇、4,000 次配对多项抽样，seed=298021。F1、弱阶召回取下界，弱阶以命中总数除以机会总数。能量用归一化绝对量，预测用均值比减一，二者取上界。以下是全部失守项。')
    out.append(table_md(guard[guard['pass']==0],dict(method='方法',spectrum='谱',db='dB',cal='估谱',metric='量',delta='点值',lo='下界',hi='上界',limit='门槛')))
    t=pd.DataFrame(tail)
    out.append('### X 30 dB 的敏感性')
    out.append('完整上界、删簇上界和贡献排名只用冻结云端分片。幅相、逐折计数与误差分解只在本机同一批输入内配对。本机与历史预测的两个点值及上界见[双口径对照](q_x30_risk.csv)，不在不同平台间相减来估计模块作用。')
    out.append(table_md(t,dict(method='方法',cal='估谱',hi='预测增幅上界 %',top1='贡献第一簇',top2='第二簇',without_1_hi='删一上界',without_2_hi='删二上界',positive_mass_top2='前二正贡献占比',
         weak_lost_count='弱阶净少折内计数',impact_peak_bias='峰顶有符号偏差变化',delta_direct='Δ直接',delta_modal='Δ拟合')))
    for r in tail:
        if r['passed']:continue
        desc=('删去最大贡献簇后上界回到 5% 以内' if r['without_1_hi']<=5 else
              '删去前两簇后上界回到 5% 以内' if r['without_2_hi']<=5 else '删去前两簇后上界仍超过 5%')
        out.append(f"{r['method']} {r['cal']} 有 {r['n_worse']}/192 折预测误差增大。{desc}。峰顶有符号偏差从 {100*r['raw_peak_bias']:+.4f}% 到 {100*r['candidate_peak_bias']:+.4f}%，弱阶命中总数变化 {r['delta_weak_hits']:+.1f}。")
    out.append('按各簇对平均 LOH 差的有符号贡献排序。删一、删二各在剩余簇上独立重抽 4,000 次，仅诊断集中度。局部弱阶计数为每折候选少于 Raw 的正差总和，未通过 ID 匹配解释单个高信噪弱阶。削峰、极点选择与留锤误差在同折的共现不能单独识别因果。')
    out.append('### 失守条件的逐折分解')
    cuts=pd.DataFrame(d['x30_partition'])
    shown=cuts.merge(t.loc[~t.passed,['cal','method']],on=['cal','method'],validate='many_to_one')
    out.append(table_md(shown,dict(method='方法',cal='估谱',block='顺序分组',n='折数',worse='变差折',
            contribution_pp='对预测点值贡献 pp',positive_pp='其中正贡献',d_peak_bias='Δ峰顶幅偏',
            d_direct='Δ直接',d_modal='Δ拟合')))
    out.append('按顺序分为弱阶净命中数减少、其余 J 减少、其余 U 增加及剩余折。每折只归一组。各组有符号贡献之和还原预测增幅点值，不能把区间上界作线性拆分。正贡献只累加变差折。分类是共现描述，不能把组内全部变化单独归因给该计数。[全部 1,728 个配对记录](q_x30_events.csv)')
    out.append('### 同机四分支，s0 的 5 dB 均值')
    sub=qq[(qq.gate==3)&(qq.db==5)&(qq.method.str.endswith('.s0')|qq.method.eq('raw'))]
    out.append(table_md(sub,dict(spectrum='谱',method='分支',f1='F1 %',weak_pct='弱召回 %',direct='直接',peak_amp_bias='峰顶幅偏',peak_phase_deg='峰顶相位 °',
                     bg_amp_rel='背景幅误差',modal_frf='拟合',loh_err='预测')))
    out.append('B00、B01、B10、B11 中两位依次代表 EB 与 Protect。原始峰区为真频率 ±2 个本地频点，背景取带内补集。幅相按 diag25k_bias._errors 分解复误差，零相位系数只计幅值。峰区与背景平方项均对全频真值能量归一。[全分解](q_4branch_frf.csv) · [四分支门禁](q_native_branch_guard.csv) · [固定档案 120 行](q_guard_40_by_seed.csv) · [因子效应](q_factorial.csv) · [SC-A 弱阶迁移](q_mode_transitions.csv) · [预测尾部](q_x30_cases.csv)')
    out.append('## 3　T 的未配频提名')
    u=tt[(tt.gate==3)&(tt.site=='all')&tt.spectra.isin(['W','Mx+X','W+Mx+X'])]
    out.append(table_md(u,dict(spectra='谱',method='读出',f1='F1 %',matched='J',unmatched='U',high48='≥48 阶候选',short='不足三阶',dedup_merged='已合并',U_exact3='三阶 U',U_neither='双无支持 U',U_leader_change='代表阶变动 U')))
    detail=tt[(tt.gate==3)&(tt.method=='B11.s0')&tt.spectra.eq('W+Mx+X')]
    out.append('下表逐项相对 Wsingle，在同一门内按顺序给每个 U 分配一个类别。前五列差值之和严格等于 ΔU。')
    names=['竞争','代表根边界','其余恰三阶','无支持长轨迹','有支持长轨迹']
    out.append(table_md(detail,{'site':'位置',**dict(zip(['delta_'+k for k in BUCKETS],names)),
                                'delta_unmatched':'ΔU','excess_over_Ws_plus_0_3':'超预算'}))
    largest=max(d['T_delta_U'],key=lambda x:d['T_delta_U'][x] if x!='unmatched' else -1e10)
    out.append(f"相对 Wsingle，s0 的 ΔU 为 {d['T_delta_U']['unmatched']:+.4f}，增量最大的类别为{names[BUCKETS.index(largest)]}，贡献 {d['T_delta_U'][largest]:+.4f}。竞争表示 8 Hz 内已有被占用的参考，代表根边界表示同轨另一个根靠近空闲参考。跨锤支持使用其余两种轮换，含部分共用输入，跨复本支持使用相同留锤的另一份 O/V。均做 8 Hz 一对一配频。")
    out.append('候选数、相对 Wsingle 配频后代表阶次变化、相距不超过两倍合并半径的 U 另列，可能重叠。轨迹合并或竞争不证明算法去重错误。未配频不等于物理假模态。3k 仅展示训练历程，两阶段学习率历程不同，不能回选。gate=4 重新配对，不由两门相减计算三阶极点。')
    out.append('## 4　F 的漏检与找回')
    denom=pd.DataFrame(d['frame_archive'])
    out.append('### 锁定归档的 F1 分解')
    out.append(table_md(denom,dict(method='方法',baseline='对照',J_delta='ΔJ',P_delta='Δ提名',
         U_delta='ΔU',rejected_delta='Δ拒判',numerator_pp='命中项 pp',denominator_pp='分母项 pp',delta_f1='ΔF1 pp')))
    out.append('以 D=参考阶数+提名数，F1=200J/D。两端 J 都大于零，从归档逐折反推整数 D 后逐行复核。命中项为 100 ΔJ × (1/D候选 + 1/D对照)，分母项为 100 (J候选 + J对照) × (1/D候选 − 1/D对照)。两项之和还原原表 F1 差值。双种子行先对同编号种子比较，再平均评分。提名增多时即使命中增加，F1 也可能下降。[按谱分解](f_archive_f1_split.csv) · [完整逐折账](f_archive_folds.csv)')
    out.append('### 同一参考编号上的命中转移')
    zz=ff[(ff.method=='B11.s0')&ff.baseline.isin(['Wsingle','SC-Tune.s0'])&ff.axis.isin(['all','frequency','width','spacing'])]
    out.append(table_md(zz,dict(baseline='对照',axis='分层',bucket='桶',n='机会',lost='丢失',lost_unpaired='未配',lost_rejected='MAC 拒判',gained='找回',net='净增',lost_opportunity_pct='丢失率 %',mean_gain0_lost='丢失处入口增益')))
    for base in ('Wsingle','SC-Tune.s0'):
        a=zz[zz.baseline.eq(base)]
        v=a[a.axis.eq('all')].iloc[0]
        freq=a[a.axis.eq('frequency')&a.n.gt(0)].sort_values(['net','lost'],ascending=[True,False]).iloc[0]
        out.append(f"相对 {base}，s0 丢失 {int(v.lost)}、找回 {int(v.gained)}。按净增从低到高排序，首个频段为 {freq.bucket} Hz，净增 {int(freq.net):+d}。机会数未按极点稀少的工况放大。频率、带宽与邻距非独立，分层变化是关联证据。")
    out.append('丢失按同参考编号从命中转为未配频或配频但 MAC < 0.8。丢失率分母为桶内全部机会，空桶不报比例。带宽以 2ζf/0.25 计，密模态间距 ≤ 1.5 Hz。入口增益按拟合锤与响应平均。')
    out.append('### T/F 范围与删一')
    parts=[]
    for (pn,ref,sp),v in field[(field.method=='B11.s0')&(field.gate==3)&field.spectra.isin(['W','W+Mx+X'])].groupby(['panel','baseline','spectra']):
        parts.append(dict(panel=pn,reference=ref,spectra=sp,full=v.all_f1.iloc[0],
           low=v.delta_f1.min(),high=v.delta_f1.max(),min_drop=v.without_f1.min(),max_drop=v.without_f1.max(),
           min_U=v.without_unmatched.min(),max_U=v.without_unmatched.max()))
    out.append(table_md(pd.DataFrame(parts),dict(panel='板',reference='对照',spectra='谱',full='ΔF1',low='单点最小',high='单点最大',min_drop='删一最小',max_drop='删一最大',min_U='删一 ΔU 最小',max_U='删一 ΔU 最大')))
    out.append('6 个桁架位置与 16 个框架工况各来自一件结构。未用轮换折构造跨结构区间。[逐点删一](field_leave_one.csv) · [轨迹](t_u_decomposition.csv) · [同阶转移](f_mode_attribution.csv)')
    out.append('## 5　来源、复现与调用账')
    physical=budget['physical']
    out.append('原六项、Q 40 项使用 Run 52968759314 的 width=1 与原联合评测冻结分片。18 个基线重放最大偏差 %.3g pp。历史 R 单列，复用 Run 52772652208。新增计算复用公开源文件与原有种子，Windows 重新生成中间数组，所有同机分支共用同一输入。T/F 去噪只读标量响应与同通道谱，评分复用逐折归档参考。F 的 Ws、ST0/1 及 Q 的 SA0/1 直接读取已核验的参考编号。'%max(d['archive_alignment'].values()))
    audit=d['CPU_audit']
    out.append('### 跨系统逐折敏感性')
    out.append('已在预登记中分开旧分片判定与同机四分支对照。同源的测点、锤次和随机键不保证派生浮点数组跨平台逐字节相等。本次按条件键配对 '+str(d['platform_rows'])+' 行，F1、J、U 或弱阶命中数有别的共 '+str(d['discrete_cross_platform'])+' 行。其中原波形、锤力、观测与估谱四个数组都字节相同的有 '+str(d['discrete_same_input'])+' 行。未把任一异常折删掉，未用跨系统对照替代本机配对，未改归档判定或门槛。')
    out.append('另有 '+str(d['text_only_rows'])+' 行仅因早期联合 CSV 对 F1 的小数位截取而不等。从归档整数重算后这些行的 F1、J、U 与弱阶命中逐项完全相等。原 CSV 差值、计数复算值及原因标志同时保留在明细，未引入舍入容差。')
    if d['discrete_affected']:
        out.append(table_md(pd.DataFrame(d['discrete_affected']),
            dict(panel='板',uid='母体',spectrum='谱',db='dB',kind='输入',cal='估谱',batch='复本',
                 method='分支',gate='门',holdout='留锤',delta_f1='ΔF1',delta_matched='ΔJ',
                 delta_unmatched='ΔU',delta_weak_hit='Δ弱阶',delta_loh_err='ΔLOH')))
    out.append('上表方向为本机减归档。归档没有保存每一阶的极点轨迹，无法仅凭这张表断定哪个数值内核造成转移。[完整指纹与差异](native_archive_cases.csv) · [派生输入统计](cpu_input_rollup.csv)。额外的终端预览曾在合并前请求 T/F 不提供的 Q 专属 energy 列。[预览错误记录](preview_tooling_HOLD.json)保留原文。仅对共有列的检查已完成，正式汇总先合并分片，能量只用于 Q。')
    out.append('两种子及评分均值的 120 项保护门禁与同机分解评分对账，' + str(d['native_guard_flips']) + ' 项判定不同。本机通过数为 '+
               '，'.join(k+' '+str(v)+'/40' for k,v in d['native_guard_pass'].items())+'。各项区间差见[门禁对账](q_guard_bridge.csv)。')
    out.append('归档与本机的逐折差异按量列在[对账表](native_archive_bridge.csv)。'+
               '；'.join(k+' 最大 '+format(max(r['max_abs'] for r in audit if r['metric']==k),'.6g') for k in (*MET,'weak_hit'))+'。原始记录及历史表按封存 SHA-256 检查；不同操作系统的派生浮点中间数组分别登记。')
    out.append('新建 %(H1)d 个 H1。按母体、留出与完全相同频响去重后，新增 %(pLSCF)d 次 pLSCF 和 %(LSFD)d 次常规 LSFD，复用了 %(reuse_plscf)d 次相同提名与 %(reuse_lsfd)d 次评分。未重建参考。八个 CPU 单线程进程，宽度一。训练与更新均为零，未访问第三件实物。'%physical)
    out.append('独立摘要复核第一次在 F 归档表索引时中断。局部表变量被门禁抽样向量覆盖，尚未执行该项数值比较。已保留[原始记录](audit_index_HOLD.json)，独立命名归档表后重做全部审计。原始 30 张 CSV 和裁决的字节摘要未变，未增加模型或识别调用。')
    out.append('[裁决](decision.json) · [算量](budget_actual.json) · [输入校验](resources.json) · [封存](SEAL.json)')
    return '\n\n'.join(out)+'\n'


def main():
    s=lock()
    need(read(A/'flightcheck.json')['passed'],'preflight')
    orig,summary,ax=archives()
    x,refs,trace=consume()
    comp=crosscheck(x,orig)
    six=margins(summary)
    w=x[x.panel=='Q'].copy()
    gu,repeat=guards(orig,w)
    qq=q_overview(w)
    tail=tail_risk(w,orig,gu,repeat)
    tt=t_table(trace)
    field=field_sensitivity(orig)
    ff=f_table(refs)
    q_truth(refs)
    d=verdict(six,gu,tail,tt,ff,comp,ax)
    d['frame_archive']=f_ledger(orig,refs)
    save(A/'decision.json',d)
    budget=read(A/'budget_actual.json')
    write(A/'REPORT.md',report(d,summary,gu,tail,tt,ff,field,qq,budget).encode())
    from qtf_audit import verify
    verify(A)
    c=budget['physical']
    counts={k:c[k] for k in ('pLSCF','LSFD','reuse_plscf','reuse_lsfd','H1')}
    expected=dict(pLSCF=s['logical_H1']-c['reuse_plscf'],LSFD=s['logical_LSFD']-c['reuse_lsfd'],
                  reuse_plscf=c['reuse_plscf'],reuse_lsfd=c['reuse_lsfd'],H1=s['logical_H1'])
    finish('V3a/V3c/V4',expected,counts,dict(sealed_3k=read(A/'snapshot.json')['weights'],
        physical=budget['network'],prior_run='52968759314',archive_hashes=sha(A/'resources.json')))
    print(d['passed_guard'],d['passed_six'])


if __name__=='__main__':
    gate('V4.reduce',main)

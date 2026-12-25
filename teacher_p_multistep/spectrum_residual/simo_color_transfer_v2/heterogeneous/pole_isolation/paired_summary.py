"""Paired factorial summaries, signed LSFD bias and observational controls."""
from evidence_checks import *

L=['res_err','cpx','pair_err','own_err','rmat','local','frf','forecast','nb_res','nb_matrix']
extra=['res','own','pair','mac','projection','neighbor_drift','cond','min_spacing']
parts=['self','rest','foh','window','noise','process']
components=[p+'_'+k for p in parts for k in ['proj','norm']]
def summarize(a,t):
    parents=[];eff=[];pool=[];cells=[];missing=[];term=[];byitem=[]
    common=['uid','group','mode','batch','db','spectrum','part','piece']
    tracks=t[t.method.eq('CC')]
    for (db,batch,readout),g in a.groupby(['db','batch','readout']):
        q=tracks[(tracks.db==db)&(tracks.batch==batch)]
        for (focus,u),(_,z) in zip(split(g),split(q)):
            if not len(u):continue
            ident=dict(db=db,batch=batch,readout=readout,focus=focus)
            one=u[u.cell.eq('base')]
            costs=L+extra+components
            assert len(one)==z.paired.sum()
            counts=dict(n=len(one),parents=one.uid.nunique(),modes=len(one.drop_duplicates(['uid','mode'])),
                        ref=len(z),n_parents=z.uid.nunique())
            for stage,m in u.groupby('cell'):
                p=m.groupby('uid')[costs].mean()
                cells.append(dict(ident,**counts,cell=stage,**p.mean().to_dict()))
                if focus=='weak':
                    byitem.append(dict(ident,cell=stage,n=len(m),**m[costs].mean().to_dict()))
                for k,row in p.iterrows():
                    parents.append(dict(ident,cell=stage,uid=k,n=int((m.uid==k).sum()),**row.to_dict()))
                # Missed references retain the original unit penalty. Even the
                # complete-table control is here evaluated on the same subset.
                fill=z[['uid','mode','group','paired']].merge(m[keys+L[:5]],on=keys,how='left',validate='1:1')
                assert fill.res_err.isna().equals(fill.paired.eq(0))
                r=fill[L[:5]].fillna(1).groupby(fill.uid).mean()
                missing.append(dict(ident,cell=stage,**counts,**r.mean().to_dict()))
            p={k:m.set_index(common)[L].sort_index() for k,m in u.groupby('cell')}
            A,B,C,D,T=(p[k] for k in variants)
            contrasts={'D0':A-C,'D1':B-D,'F0':A-B,'F1':C-D,'DxF':A-B-C+D,
                'decay':.5*(A-C+B-D),'freq':.5*(A-B+C-D),'both':A-D,'others':D-T,'total':A-T}
            close('factor sum',contrasts['decay']+contrasts['freq']+contrasts['others'],A-T)
            large=pd.concat(contrasts,axis=1)
            large.columns=[':'.join(k) for k in large]
            p0=large.groupby(level='uid').mean()
            if focus=='weak':
                q0=large.reset_index()
                q0['readout']=readout
                term.append(q0)
            for col in p0:
                change,metric=col.split(':')
                item=large[col].dropna();v=p0[col].dropna()
                if not len(item):continue
                eff.append(dict(ident,metric=metric,effect=change,n=len(item),improved=int((item>0).sum()),
                    item=item.mean(),mean=v.mean(),median=v.median(),favorable=int((v>0).sum()),
                    parents=len(v),mode_n=counts['modes'],worse=int((v<0).sum())))
            p0=p0.dropna(axis=1,how='all')
            if focus in ['weak','near','all','other']:
                sub=p0[[i for i in p0 if i.split(':')[1] in ('res_err','cpx','pair_err','forecast','local','nb_res')]]
                for k,v in paired(sub).iterrows():
                    change,metric=k.split(':')
                    pool.append(dict(ident,metric=metric,effect=change,**v.to_dict()))
    put('parent_cells',parents);put('weak_items',byitem);put('weak_contrasts',pd.concat(term))
    put('charged',missing);put('cells',cells);effects=put('effects',eff)
    put('intervals',pool)
    gate=effects.query("focus=='weak' and db==5 and effect=='D0' and readout in ['CC','Wjoint'] and metric in ['res_err','cpx','forecast']").copy()
    assert len(gate)==12
    gate['satisfies']=np.where(gate.metric.eq('forecast'),gate['mean']>=0,gate['mean']>0)
    put('decay_gate',gate)
    weak=a[a.weak.eq(1)]
    put('weak_fits',weak)
    return bool(gate.satisfies.all())

def controls(t,c):
    # Controls are unique per parent; no inflation of n across noise cells.
    output=[];matched=[];common=[];site=[];contrasts=[]
    cols=['width','zratio','df','res','own','pair','cpx','mac']
    for z in (t,c):
        z['abs_z']=abs(z.zratio-1);z['abs_df']=abs(z.df)
        z['abs_pair']=abs(z.pair-1);z['abs_res']=abs(z.res-1)
    cols+=['abs_z','abs_df','abs_pair','abs_res']
    def measure(g,tag):
        rec=g[g.paired.eq(1)]
        a=dict(tag,N=len(g),P=int(g.paired.sum()),J=int(g.joint.sum()),bias_high=int((rec.zratio>1).sum()),
               present=rec.uid.nunique(),modes=len(rec.drop_duplicates(['uid','mode'])),all_parents=g.uid.nunique())
        for k in cols:
            r=rec[k]
            a[k+'_med']=r.median()
            a[k]=r.groupby(rec.uid).mean().mean()
            if k in ['width','zratio','pair','res']:
                a[k+'_lo']=r.quantile(.1);a[k+'_hi']=r.quantile(.9)
        a['charged_abs_res']=g.abs_res.fillna(1).groupby(g.uid).mean().mean()
        output.append(a)
    for focus,m in split(c):
        for method,y in m.groupby('method'):
            measure(y,dict(db=-1,batch='clean',spectrum='none',focus=focus,method=method))
    for (db,batch),r in t.groupby(['db','batch']):
        sub=r[r.method.eq('CC')][['uid','mode','batch','db','spectrum','group']]
        cc=pd.concat([r,sub.merge(c,on=['uid','mode'],validate='m:m')],ignore_index=True)
        assert not cc.duplicated(keys+['method']).any()
        for focus,v in split(cc):
            for method,mm in v.groupby('method'):
                if method not in c.method.unique():
                    measure(mm,dict(db=db,batch=batch,spectrum='ALL',focus=focus,method=method))
                    for sp,x in mm.groupby('spectrum'):
                        measure(x,dict(db=db,batch=batch,spectrum=sp,focus=focus,method=method))
            contrasts0=[('raw','MC'),('raw','CC'),('MC','CC'),('CC','M'),('Wjoint','CC'),
                        ('raw','Wjoint'),('clean','raw'),('clean','CC'),('MC','M'),('MU','M'),('MI','MU'),
                        ('MC','MI'),('clean','Wjoint'),('clean','MC'),('clean','M'),('raw','M')]
            masks={k:m[m.paired.eq(1)].set_index(['uid','mode','group']) for k,m in v.groupby('method')}
            for idx,methods in enumerate([('raw','MC','CC','M','Wjoint'),('MC','CC','M','Wjoint'),('clean','raw','MC','CC','M','Wjoint')]+contrasts0):
                index=masks[methods[0]].index
                for k in methods[1:]:index=index.intersection(masks[k].index)
                if not len(index):continue
                tag=dict(db=db,batch=batch,focus=focus,same='+'.join(methods),
                         items=len(index),parents=index.get_level_values('uid').nunique(),
                         modes=len(index.droplevel('group').unique()))
                for method in methods:
                    s=masks[method].loc[index]
                    m=s[cols].groupby(level='uid').mean().mean()
                    common.append(dict(tag,method=method,**m.to_dict(),
                          med_z=s.zratio.median(),med_r=s.res.median(),med_h=s.pair.median(),high=int(s.zratio.gt(1).sum())))
                if len(methods)!=2:continue
                first,last=[masks[k].loc[index,cols] for k in methods]
                changes=last-first
                pg=changes.groupby(level='uid').mean()
                for k in cols:
                    matched.append(dict(tag,metric=k,first=first[k].median(),last=last[k].median(),mean=pg[k].mean(),
                      item=changes[k].mean(),lower=int(changes[k].lt(0).sum()),p_lower=int(pg[k].lt(0).sum())))
                if focus in ['weak','all'] and methods in [('MC','CC'),('raw','CC'),('CC','M'),('Wjoint','CC')]:
                    for k,q in paired(pg).iterrows():
                        contrasts.append(dict(db=db,batch=batch,focus=focus,same=tag['same'],metric=k,**q.to_dict()))
        site.append(cc)
    put('controls',output);put('common_support',common);put('common_deltas',matched);put('matched_ci',contrasts)
    put('matched_weak',pd.concat(site).query('weak==1'))
    put('clean_profiles',c)

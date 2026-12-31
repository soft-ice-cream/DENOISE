"""Test-level paired resampling, inversion on log2 K and nine-impact contrasts."""
from eth_tables import ref, CACHE, collect, summarize, MAIN, PANELS, CELL, np, pd

CORE=['f1','dz','mac','loh']
MORE=['df','df_p90','mac_p10','J','U','rejected','std_zeta_pp','amp_db','phase_deg',
      'mac1','mac2','mac3','mac4','loo7']


def intervals(d,table):
    cols=CORE+MORE
    ix=table.set_index(['panel']+CELL)
    ci=[]
    for panel,ids in PANELS.items():
        rng=np.random.default_rng(298021)
        picks=rng.integers(0,len(ids),size=(4000,len(ids)))
        w=np.stack([np.bincount(row,minlength=len(ids)) for row in picks]).astype(float)
        sub=d[(d.offset==0)&d.test.isin(ids)]
        frames={k:v.sort_values('test')[cols].to_numpy() for k,v in sub.groupby(CELL)}
        for key,x in frames.items():
            y=frames[key[:-1]+('Raw',)]
            row=dict(panel=panel,**dict(zip(CELL,key)))
            for pre,z in [('',x),('delta_',x-y)]:
                n=np.isfinite(z)
                denom=w@n.astype(float)
                dist=np.divide(w@np.nan_to_num(z),denom,out=np.full(denom.shape,np.nan),where=denom>0)
                for j,c in enumerate(cols):
                    v=z[n[:,j],j]
                    if not len(v):continue
                    if pre:row[pre+c]=float(v.mean())
                    else:assert np.isclose(v.mean(),ix.at[(panel,)+key,c])
                    row[pre+c+'_lo'],row[pre+c+'_hi']=np.nanquantile(dist[:,j],[.025,.975])
                    if pre:row[pre+c+'_n']=len(v)
            ci.append(row)
    return table.merge(pd.DataFrame(ci),on=['panel']+CELL,validate='one_to_one')


def invert(ks,values,target):
    # All values passed in higher-is-better orientation.
    if not np.isfinite([target,*values]).all():return 'insufficient',''
    turns=np.any(np.diff(values)<=0)
    flag='non-monotone' if turns else 'monotone'
    if target>max(values):return flag,'>'+str(float(ks[-1]))
    if target<min(values):return flag,'<1.0'
    points=[]
    for a,b,lo,hi in zip(ks,ks[1:],values,values[1:]):
        if min(lo,hi)<=target<=max(lo,hi):
            if lo==hi:points.extend([a,b])
            else:points.append(a*(b/a)**((target-lo)/(hi-lo)))
    assert points
    if turns:return flag,f'[{min(points):.4f},{max(points):.4f}]'
    return flag,f'{points[0]:.4f}'


def equivalent(table):
    rows=[]
    for key,x in table.groupby(['panel','db','spectrum','gate']):
        raw=x[x.method=='Raw'].sort_values('K')
        assert raw.K.tolist()==[1,2,4,8]
        for r in x[x.method!='Raw'].to_dict('records'):
            for metric in CORE:
                ks=[1,2,4,8]
                vals=raw[metric].tolist()
                if metric=='loh':
                    # All eight original hits are used for K8. No held-out observation exists.
                    ks[-1]=7
                    vals[-1]=raw.loo7.iloc[-1]
                sign=-1 if metric in ('dz','loh') else 1
                flag,value=invert(ks,np.array(vals)*sign,r[metric]*sign)
                # A second axis counts acquired impacts, explicitly labeling eight-fold CV.
                _,cv=invert([1,2,4,8],np.array(vals)*sign,r[metric]*sign)
                rows.append({**{k:r[k] for k in ['panel']+CELL},'metric':metric,
                    'target':r[metric],**{f'Raw{k}':v for k,v in zip(ks,vals)},
                    'raw_min':min(vals),'raw_max':max(vals),'status':flag,'K_eff':value,
                    'K_eff_LOH_acquired8_CV':cv if metric=='loh' else ''})
    return pd.DataFrame(rows)


def sensitivity(native,stress):
    both=pd.concat([native,stress],ignore_index=True)
    keys=['test']+CELL
    a=both[both.offset==1].set_index(keys).sort_index()
    b=both[both.offset==0].set_index(keys).loc[a.index]
    assert set(a.index.get_level_values('test'))==set(ref.EXTRA)
    cols=CORE+['df','J','U','phase_deg','amp_db','loo7']
    delta=a[cols]-b[cols]
    def records(frame):
        return frame.reset_index().astype(object).where(frame.reset_index().notna(),None).to_dict('records')
    return dict(sign='last8 minus first8',tests=list(ref.EXTRA),
        by_test=records(pd.concat([b[cols].add_prefix('first_'),a[cols].add_prefix('last_'),
                                   delta.add_prefix('delta_')],axis=1)),
        mean_delta=records(delta.groupby(level=CELL).mean()))


def main():
    n,_,_,_=collect('native')
    data,_,counts,noise=collect('stress')
    assert len(noise)==196 and counts['input_rows']==9408
    assert max(t['max_db_error'] for t in noise)<1e-10
    curve=intervals(data,summarize(data))
    keff=equivalent(curve)
    assert len(curve)==576 and len(keff)==1920
    assert curve[~curve.K.eq(8)].loh.notna().all()
    assert curve[curve.K.eq(8)].loh.isna().all() and curve[curve.K.eq(8)].loo7.notna().all()
    curve.to_csv(ref.RES/'eth_khit_curve.csv',index=False,lineterminator='\n')
    keff.to_csv(ref.RES/'eth_keff_summary.csv',index=False,lineterminator='\n')
    ref.save(ref.RES/'eth_9hit_sensitivity.json',sensitivity(n,data))
    print(counts,keff.status.value_counts())

if __name__=='__main__':main()

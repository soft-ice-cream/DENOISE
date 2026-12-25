"""Readout-only. Only balanced comparisons, retain unfavorable or numerically different scores."""
from scoring import *
from itertools import product
from scipy.signal import find_peaks
from collections import Counter

dev=result/'hcdev'
hold=result/'hchold'
dst=result/'hcstat'

def tag(t):
    c=np.select([t.panel=='S',t.batch=='H',t.batch.isin(['N0','N5']),t.spectrum=='W'],
                ['sim','H',t.batch,'W'+t.db.astype(str)],default=t.spectrum)
    return t.assign(test=c)
def pool(name,both=True):
    z=union(dev,name)
    if both:z=pd.concat([z,union(hold,name)],ignore_index=True)
    return tag(z)

def combined(t):
    return pd.concat([t,t[t.test.isin(['Mx','X','R'])].assign(test='color'),
            t[(t.panel=='T')&t.test.isin(['W0','W5'])].assign(test='both')],ignore_index=True)
def per_site(t):
    return np.where(t.site.str.replace(' ','').eq('M4'),'M4',np.where(t.site.str.contains('M4'),'M3-M4','rest'))
group=['panel','test']
ids=group+['uid','site','method']
occs=['group','holdout']
def emit(name,r):csvfile(dst,name,r)
def groupmean(t,k,v):
    q=t.groupby(k,sort=True)[v].mean()
    return q.join(t.groupby(k).size().rename('N')).reset_index()

def main_tables(t):
    metrics='R P paired J miss unmatched rejected f1 freq_f1 shape df dz direct_frf modal_frf direct forecast held_frf modal_held fixed_repeat_abs fixed_repeat_bias fixed_abs fixed_bias weak weak_joint weak_matched weak_miss near_both'.split()
    assert t['deficiency'].eq(0).all()
    assert abs(2*t.J/(t.R+t.P)-t.f1).max()<1e-10
    assert (t.P==t.J+t.unmatched+t.rejected).all()
    m=combined(t)
    units=groupmean(m,ids,metrics)
    emit('by_site.gz',units)
    totals=groupmean(units,group+['method'],metrics)
    emit('by_panel',totals)
    v=units[units.panel=='T'].copy()
    v['area']=per_site(v)
    assert set(v.area)=={'M4','M3-M4','rest'},v.site.unique()
    emit('truss_areas',groupmean(v,['test','area','method'],metrics))
    emit('truss_sites',v[~v.test.isin(['Mx','X','R'])])
    contrasts=[]
    for (pn,lab),g in units.groupby(group):
        for new,old in [('MI','MC'),('MI','raw'),('CC','MC'),('IC','MI'),('M','MU'),('M_W','M'),('CC','Transfer'),
                        ('CC','Wjoint'),('CC','raw'),('CC','M'),('MC','Wjoint'),('MC','raw'),('MC','MI'),
                        ('S','MC'),('D','MC'),('Dctx','D'),('Z0','MC'),('A25','MC'),('A50','MC'),('A75','MC'),
                        ('A25','raw'),('A50','raw'),('A75','raw'),('D','raw'),('S','raw'),
                        ('A25','MI'),('A50','MI'),('A75','MI'),('D','MI'),('S','MI'),('A50','Wjoint'),('Dctx','MC')]:
            if new not in set(g.method) or old not in set(g.method):continue
            left=g[g.method==new].set_index('uid')
            right=g[g.method==old].set_index('uid')
            delta=left[metrics]-right[metrics];f=delta.f1
            r=f.to_numpy()
            o=dict(panel=pn,test=lab,new=new,base=old,n=len(r),win=sum(r>1e-11),loss=sum(r< -1e-11),lo=r.min(),hi=r.max(),
                omitmin=((r.sum()-r)/(len(r)-1)).min(),omitmax=((r.sum()-r)/(len(r)-1)).max(),**delta.mean().to_dict())
            if pn=='S':
                v=f.sort_index().values.reshape(6,8).mean(1)
                ix=np.random.default_rng(292271).integers(6,size=(5000,6))
                o['boot_low'],o['boot_high']=np.quantile(v[ix].mean(1),[.025,.975])
            contrasts.append(o)
    emit('paired',contrasts)
    weak=t[t.panel=='S'].groupby('method').agg(n=('uid','size'),opportunities=('weak','sum'),weak_hit=('weak_joint','sum'),
            parents_with_weak=('weak',lambda x:sum(x>0)),near_n=('near_both','count'),near_hit=('near_both','sum'),
            known_abs=('fixed_abs','mean'),known_signed=('fixed_bias','mean'),free_abs=('weak_matched','mean'),miss_as_one=('weak_miss','mean')).reset_index()
    emit('weak',weak)
    return totals

def shifts(t):
    out=[];unit=[]
    for (a,b),v in combined(t[t.spectrum.eq('W')&t.test.ne('H')]).groupby(group):
        for field in ['P','J','unmatched','f1','direct_frf','forecast','fixed_repeat_abs' if a!='S' else 'fixed_abs']:
            x=v.pivot(index=['uid','group','holdout'],columns='method',values=field)
            ds=x.S-x.Z0;dd=x.D-x.Z0;inter=x.MI-x.S-x.D+x.Z0
            u=pd.DataFrame(dict(full=x.MI-x.MC,s_only=ds,d_only=dd,interaction=inter,
                add_s=x.MI-x.D,add_d=x.MI-x.S,s_symmetric=ds+inter*.5,d_symmetric=dd+inter*.5,
                ctx=x.Dctx-x.D,zero=x.Z0-x.MC))
            assert abs(u.full-u.s_symmetric-u.d_symmetric-u.zero).max()<1e-9
            z=u.groupby('uid').mean()
            out.append(dict(panel=a,test=b,metric=field,n=z.shape[0],**z.mean().to_dict(),
                abs_interaction=u.interaction.abs().mean(),max_abs_zero=u.zero.abs().max()))
            for i,row in z.iterrows():unit.append(dict(panel=a,test=b,metric=field,uid=i,**row.to_dict()))
    emit('streams',out);emit('streams_by_site.gz',unit)
    r=pool('response')
    emit('delta_norm',groupmean(combined(r),group+['method'],['full_change','rel_change','projection','rel_delta']))
    emit('color_residual',groupmean(combined(pool('color',False)),group,['transfer_l2','cc_l2','gap','rel_gap']))

def crossings():
    u=pool('transitions')
    n=pool('nominations')
    z=pool('reference')
    labels=['peak','valley','mixed','flat','slope']
    z['mc_wins']=z.MC_joint&~z.MI_joint
    z['mi_wins']=z.MI_joint&~z.MC_joint
    z['both']=z.MC_joint&z.MI_joint
    z['neither']=~(z.MC_joint|z.MI_joint)
    emit('ref_balance',combined(z).groupby(group)[['mc_wins','mi_wins','both','neither']].sum().reset_index())
    q=combined(z)
    tab=q.groupby(group+['MC_reason','MI_reason']).size().rename('count').reset_index()
    emit('ref_flow',tab)
    s=q.groupby(group+['MC_reason'])[['mi_wins','mc_wins','both','neither','MC_paths','MC_stable','MI_stable','MI_paths']].sum()
    emit('ref_deficits',s.reset_index())
    u['area']=per_site(u)
    emit('pole_flow',groupmean(combined(u),group,['mc','mi','common','add','drop','net']))
    emit('pole_flow_region',groupmean(combined(u[u.panel=='T']),['test','area'],['mc','mi','common','add','drop','net']))
    n['area']=per_site(n)
    n['change']=np.where(n.common.eq(1),'common',np.where(n.method.eq('MI'),'added','lost'))
    n['crossing']=np.select([n.joint.eq(1),n.paired.eq(1),n.near_ref.eq(1)],['joint','mac_fail','conflict'],default='outside')
    n['repeated']=n.repeat.ge(1)
    n['shortest']=n.orders.eq(3)
    n['abs_angle']=abs(n.mi_phase)
    n['delta_peak']=abs(n.hz-n.top_hi)
    w=combined(n)
    facets=[]
    for names,v in w.groupby(group+['method','change']):
        d=dict(zip(group+['method','change'],names))
        d.update(count=len(v),**{k:int(sum(v.crossing==k)) for k in ['joint','mac_fail','conflict','outside']})
        for key in ['top','frob']:
            for reg in labels:d[key+'_'+reg]=int(sum(v[key]==reg))
        for key in ['other_close','multiple','repeated','shortest']:d[key]=int(v[key].sum())
        for key in ['hz','zeta','orders','other_dist','other_mac','nearest_dr','mpc','abs_angle','mi_coherence','delta_peak','nearest_alignment']:
            d['med_'+key]=v[key].median()
        d['phase90']=np.quantile(v.abs_angle,.9)
        facets.append(d)
    emit('pole_class',facets)
    extra=w[w.change=='added'].copy()
    emit('pole_evidence',extra.groupby(group+['top','crossing']).size().rename('count').reset_index())
    emit('extra_region',extra[extra.panel=='T'].groupby(['test','area','crossing']).size().rename('count').reset_index())
    detail=n[(n.panel=='T')&(n.change=='added')].copy()
    # Recurrence across J/L/N holds both trial and reference rotation fixed.
    def count(row):
        if row.batch not in ['J','L','N'] or row.spectrum!='W':return None
        a=bursts[(row.uid,row.db,row.holdout)]
        others=a[(a.batch!=row.batch)&((a.hz-row.hz).abs()<=8)]
        return others.batch.nunique()
    h=detail[detail.batch.isin(['J','L','N'])&(detail.spectrum=='W')]
    bursts={k:v for k,v in h.groupby(['uid','db','holdout'])}
    detail['other_draws']=[count(r) for r in detail.itertuples()]
    detail['band']=pd.cut(detail.hz,[159.99,400,640,880,1200],labels=['160-400','400-640','640-880','880-1200'])
    emit('truss_added.gz',detail)
    detail['draws2']=detail.other_draws.eq(2)
    detail['prev']=detail.repeat.gt(0)
    emit('by_band',combined(detail).groupby(['test','band'],observed=True).agg(count=('hz','size'),joint=('joint','sum'),
            outside=('crossing',lambda s:sum(s=='outside')),repeat=('prev','sum'),two_others=('draws2','sum'),
            zeta=('zeta','median'),mpc=('mpc','median'),hz=('hz','median')).reset_index())
    return u,n,z,detail

def exact(t):
    # F1 = 2*J/(P+R), split symmetrically between numerator and list length.
    pq=t[t.method.isin(['MI','MC'])].pivot(index=['panel','test','uid','site','group','holdout','spectrum'],columns='method',values=['R','P','J','f1'])
    assert (pq.R.MI==pq.R.MC).all()
    dn=pq.J.MI-pq.J.MC; s0=pq.R.MC+pq.P.MC;s1=pq.R.MI+pq.P.MI
    z=pd.DataFrame(dict(nom=pq.P.MI-pq.P.MC,joint=dn,delta=pq.f1.MI-pq.f1.MC,
       hit_term=dn*(1./s0+1./s1),length_term=(pq.J.MI+pq.J.MC)*(1./s1-1./s0))).reset_index()
    assert abs(z.delta-z.hit_term-z.length_term).max()<1e-10
    emit('f1_parts',groupmean(combined(z),group,['nom','joint','delta','hit_term','length_term']))
    ctrl=pool('scores')
    part=combined(ctrl[(ctrl.panel=='F')&ctrl.method.isin(['raw','MC','MI','CC','M','Wjoint'])]).copy()
    part['state']=part.site.str.split('_').str[0]
    emit('frame_state',groupmean(part,['test','method','state'],['R','P','J','f1','direct_frf','forecast']))


def overlap(n,detail):
    from ippt_plscf import pair,mac
    rec=pool('recurrence',False)
    z=n[(n.test!='H')&n.spectrum.eq('W')&n.change.eq('added')]
    k=['group','holdout','id']
    assert len(rec)==len(z)==len(rec.merge(z[k],on=k,validate='1:1'))
    assert (rec.freq_MI==1).all() and (rec.shape_MI==1).all()
    rows=[]
    for cols,v in combined(rec).groupby(group):
        for typ in ['freq','shape']:
            a=v[typ+'_S'].eq(1);b=v[typ+'_D'].eq(1)
            m=dict(panel=cols[0],test=cols[1],match=typ,total=len(v),only_s=sum(a&~b),
                    only_d=sum(b&~a),both=sum(a&b),neither=sum(~a&~b))
            for key in ['raw','Wjoint','S','D','Dctx','Z0','A25','A50','A75','MU']:
                m[key]=v[typ+'_'+key].sum()
            rows.append(m)
    emit('recurrence',rows)
    # Match individual MI-only candidates to the two native-scale conditions and other draws.
    sub=detail[detail.spectrum.eq('W')]
    data=[]
    for (uid,h),v in sub.groupby(['uid','holdout']):
        def bank(code):
            seq=[]
            for row in v[v.test==code].itertuples():
                seq.append(dict(f=row.hz,shape=np.array([row.re0+1j*row.im0,row.re1+1j*row.im1,row.re2+1j*row.im2]),batch=row.batch))
            return seq
        for left,right in [('N5','W5'),('N0','W0'),('N5','N0'),('N5','H')]:
            a=bank(left);r=bank(right)
            for b in ('JLN' if right.startswith('W') else [None]):
                z=[q for q in r if b is None or q['batch']==b]
                u=pair(a,z,8)
                data.append(dict(uid=uid,holdout=h,left=left,right=right,batch=b,n=len(a),m=len(z),freq=len(u),
                       shape=sum(mac(a[i]['shape'],z[j]['shape'])>=.8 for i,j in u.items())))
    emit('native_recurrence',pd.DataFrame(data).groupby(['left','right'])[['n','m','freq','shape']].sum().reset_index())
    extra=combined(detail)
    emit('support',extra.groupby(['test','crossing','top']).agg(n=('hz','size'),rotate=('prev','sum'),
         other_two=('draws2','sum'),crowded=('multiple','sum'),mpc=('mpc','median'),zeta=('zeta','median')).reset_index())
    # Counterfactual residence probability on a uniform native grid. No inference of physical truth.
    from chains import anchor
    baseline=[]
    for (pn,i),v in union(dev,'native').groupby(['panel','uid']):
        if pn!='T':continue
        g=v.hz.values
        for j,f in enumerate(g):
            baseline.append(dict(uid=i,hz=f,**anchor(f,j,g,8.,dict(top=v.top.values,frob=v.frob.values))))
    grid=pd.DataFrame(baseline)
    r=[]
    for test,u in extra.groupby('test'):
        b=u.groupby('uid').size()/len(u)
        for key in ['top','frob']:
            for z in ['mixed','peak','valley','flat','slope']:
                reg=grid[key].eq(z).groupby(grid.uid).mean()
                r.append(dict(test=test,spectrum=key,kind=z,total=len(u),n=sum(u[key]==z),
                   observed=u[key].eq(z).mean(),grid_baseline=reg.reindex(b.index)@b))
    emit('anchor_exposure',r)

def spectral():
    b=pool('bands')
    assert abs(b.mi**2-b.mc**2-b.cross-b.sq).max()<1e-8
    assert abs(b.groupby(['group','holdout']).fraction.sum()-1).max()<1e-8
    b['full_cross']=b.level*b.cross;b['full_sq']=b.level*b.sq
    b['worse']=b.mi>b.mc
    emit('h1_parts',groupmean(combined(b),group+['zone','start','end'],
        ['mc','mi','head','fraction','level','cross','sq','full_cross','full_sq','worse']))
    r=pool('reference')
    r=r[r.panel=='F'].copy()
    r['zone']=np.where(r.f<10,'below',np.where(r.f<=75,'common','upper'))
    r['rescued']=~r.MC_joint&r.MI_joint;r['lost']=r.MC_joint&~r.MI_joint
    emit('frame_band_hits',combined(r).groupby(['test','zone']).agg(reference=('k','size'),mc=('MC_joint','sum'),
        mi=('MI_joint','sum'),lost=('lost','sum'),rescued=('rescued','sum')).reset_index())

def controls():
    z=pool('nulls')
    g=z.assign(changed=z.df1.ne(0),flag=z.dP.ne(0),paired=z.dpair.ne(0),max_delta=z.df1.abs())
    emit('numerics',g.groupby(['method','op']).agg(n=('rel','size'),step=('rel','max'),max_frequency_gap=('max_df','max'),
        changes=('changed','sum'),order=('order_flip','sum'),P=('flag','sum'),paired=('paired','sum'),
        pair_map=('pair_flip','sum'),joint_map=('joint_flip','sum'),max_delta=('max_delta','max')).reset_index())
    # Verify coefficients, path membership, and exact matched labels from retained T tensors.
    from ippt_plscf import pair,mac
    from cross_validation import solve,grade
    errs=Counter()
    for root in [dev,hold]:
        paths=union(root,'paths')
        paths=paths[paths.panel=='T']
        got={(g,h,m):v for (g,h,m),v in paths.groupby(['group','holdout','method'])}
        scores=union(root,'scores').set_index(['group','holdout','method'])
        f=p.bins*4.
        for path in root.glob('polebank*.npz'):
            with np.load(path,allow_pickle=False) as z:
                for k in z.files:
                    if not k.endswith('_ref'):continue
                    g,h=k[:-4].rsplit('_',1);h=int(h)
                    ref=[dict(f=v[0].real,z=v[1].real,shape=v[2:]) for v in z[k]]
                    for m in ['MC','MI']:
                        v=k[:-3]+m
                        h1=z[v+'_h1'];R=z[v+'_residues']
                        poles0=z[v+'_poles'];target=scores.loc[(g,h,m)]
                        a=got[g,h,m]
                        keep=a[(a.status=='kept')&(a.representative==1)]
                        assert len(keep)==len(poles0)==target.P
                        assert set(keep.chain)==set(poles0[:,2].real.astype(int)) if len(poles0) else len(keep)==0
                        cat=[dict(f=t[0].real,z=t[1].real,shape=t[5:]) for t in poles0]
                        _,t,rk=solve(h1,f,cat)
                        assert not rk and norm(R-t)<1e-9*max(norm(R),1e-25)
                        row,ix,mm,j=grade(ref,cat,8.)
                        assert all(row[u]==target[u] for u in ('P','J','paired','R'))
                        errs['truss_reads']+=1;errs['complex_modes']+=len(cat)
        assert len(got)==(6 if root==hold else 66)*3*2
    assert errs['truss_reads']==432
    return dict(errs)

def run():
    st=time.time();archives={}
    for folder in [old,dev,hold]:
        verify(folder);archives[folder.name]=sha(folder/'OK.json')
    lock=get(dev/'lock.json');confirm=get(hold/'recheck.json')
    assert lock['top']==confirm['top'] and verify(hold)['lock']==sha(dev/'lock.json')
    t=pool('scores')
    a=main_tables(t)
    spectral()
    shifts(t)
    exact(t)
    u,n,z,detail=crossings()
    overlap(n,detail)
    checks=controls()
    metrics=a.set_index(['panel','test','method'])
    gates=[]
    for pn in ['T','F']:
        for z in ['Mx','X','R','color']:
            v=metrics.loc[(pn,z)].f1
            for m in v.index:
                gates.append(dict(panel=pn,test=z,method=m,f1=v[m],raw=v[m]-v.raw,mc=v[m]-v.MC,
                    mi=v[m]-v.MI,wiener=v[m]-v.Wjoint,whole=v[m]-v.M))
    emit('gates',gates)
    q=pd.DataFrame(gates)
    color=q[(q['method']=='CC')&(q.test=='color')]
    minimum=bool((color.raw>=0).all())
    assert len(color)==2
    ans=dict(inputs=archives,selection=lock['top'],branch=confirm['branch'],gate=minimum,checks=checks,
         observations=len(u),proposals=len(n),seconds=time.time()-st)
    save(dst/'diagnosis.json',ans)
    print(ans)
    finish(dst,['audit_heads.py'],nfe=0,**ans)
if __name__=='__main__':run()

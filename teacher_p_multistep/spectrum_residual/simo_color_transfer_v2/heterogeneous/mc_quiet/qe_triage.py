"""Diagnostics on the original assignment. No additional scoring parameter is selected."""
from qe_tables import *
from scipy.optimize import linear_sum_assignment
def breaks():
    h=csv(PRE/'artifacts/mfmatch/weak_joined.csv')
    r=load('breaks','Q')
    key=['panel','uid','db','spectrum','batch','holdout','mode','seed']
    assert len(h)==420 and not h.duplicated(key).any()
    a=h[h.B_status=='short'].merge(r,on=key,how='outer',indicator=True,validate='one_to_one',suffixes=('','_run'))
    assert len(a)==197 and (a._merge=='both').all()
    np.testing.assert_allclose(a.fd,a.ref_hz,rtol=1e-9,atol=1e-8)
    b=a[a.A_status=='joint'].copy()
    assert b.groupby('spectrum').size().to_dict()=={'Mx':6,'X':31,'R':32}
    write('breaks_join',b.drop(columns=['edges_json','_merge']))
    s=[]
    for sub in ['All','Mx','X','R']:
        q=b if sub=='All' else b[b.spectrum==sub]
        for name in ['boundary','empty','no_near','freq_only','damp_only','both_fail','competition']:
            s.append(dict(spectrum=sub,group='any',cause=name,n=int(q['any_'+name].sum()),total=len(q)))
        for side in ['left','right']:
            for k,n in q[side+'_cause'].value_counts().items():s.append(dict(spectrum=sub,group=side,cause=k,n=n,total=len(q)))
        for k,n in pd.concat([q.left_cause,q.right_cause]).value_counts().items():s.append(dict(spectrum=sub,group='lead_ends',cause=k,n=n,total=2*len(q)))
    write('breaks_summary',s)
    return dict(events=len(b),parents=int(b.uid.nunique()),clusters=int(b.uid.nunique() if 'cluster' not in b else b.cluster.nunique()),
                n_short=len(a),length=b.longest.value_counts().to_dict())
def split_truss():
    sh=load('share','T');rr=load('refs','T')
    keys=['uid','site','spectrum','batch','holdout']
    perf={m:x.set_index(keys).sort_index() for m,x in sh.groupby('method')}
    ref={m:x.set_index(keys+['mode']).sort_index() for m,x in rr.groupby('method')}
    data=[]
    for seed in [0,1]:
        a,w=perf['A'+str(seed)],perf['Wjoint']
        r,s=ref['A'+str(seed)],ref['Wjoint']
        assert a.index.equals(w.index) and r.index.equals(s.index)
        assert np.allclose(r.fd,s.fd)
        u=1/(a.P+a.R);v=1/(w.P+w.R)
        d=pd.DataFrame(index=a.index)
        for k in ['P','R','near','away','J','paired','rejected','D0','dN','dF','harmN','helpN','harmF','helpF','forecast']:
            d[k]=a[k]-w[k]
        d['F1']=200*(a.J*u-w.J*v)
        d['freq_pp']=100*(u+v)*d.paired
        for k in ['D0','dN','dF','rejected']:d[k+'_pp']=-100*(u+v)*d[k]
        d['den_pp']=100*(a.J+w.J)*(u-v)
        assert abs(d.F1-d.freq_pp-d.den_pp-d.rejected_pp).max()<1.e-9
        assert abs(d.rejected_pp-d.D0_pp-d.dN_pp-d.dF_pp).max()<1.e-9
        for k in ['paired','joint']:
            for a0,b0,k0 in [(1,0,'new'),(0,1,'lost'),(1,1,'common')]:
                d[k+'_'+k0]=((r[k]==a0)&(s[k]==b0)).groupby(level=keys).sum()
        both=(r.paired==1)&(s.paired==1)
        d['up']=((r.joint>s.joint)&both).groupby(level=keys).sum()
        d['down']=((r.joint<s.joint)&both).groupby(level=keys).sum()
        assert (d.paired_new-d.paired_lost==d.paired).all() and (d.joint_new-d.joint_lost==d.J).all()
        d['seed']=seed;data.append(d.reset_index())
    out=write('assignment_changes',pd.concat(data))
    cols=[k for k in out if k not in keys+['seed']]
    detail=pd.concat([out,out.assign(site='All')]).groupby('site',as_index=False)[cols].mean()
    write('truss_split',detail)
    v=detail[detail.site=='All'].iloc[0]
    assert abs(v.F1+8.43)<.03 and abs(v.rejected_pp+4.32)<.03
    s=sh.copy();s['method']=s.method.str.replace(r'[01]','',regex=True)
    write('truss_counts',pd.concat([s,s.assign(site='All')]).groupby(['site','method'],as_index=False)[
          ['P','R','J','paired','near','away','D0','DN','DF','DNF','dN','dF','harmN','helpN','harmF','helpF','forecast']].mean())
    return sh

def match(x,y):
    if not len(x) or not len(y):return {}
    df=abs(x[:,None]-y[None,:])
    i,j=linear_sum_assignment(np.where(df<=8,df,1e6))
    return {int(a):int(b) for a,b in zip(i,j) if df[a,b]<=8}
def coherence(x,y,m):
    def get(x,i):
        z=x.iloc[i]
        return np.array([z['re'+str(k)]+1j*z['im'+str(k)] for k in range(3)])
    v={}
    for i,j in m.items():
        a=get(x,i);b=get(y,j)
        v[i]=min(1.,float(abs(np.vdot(a,b))**2/max(1e-30,np.vdot(a,a).real*np.vdot(b,b).real)))
    return v
def audit_roots(share):
    roots=load('roots','T')
    keys=['uid','site','spectrum','holdout','method']
    assert not roots.duplicated(keys+['batch','candidate']).any()
    roots['joint_peak']=roots.native_top_peak*roots.held_top_peak
    roots['frob_joint']=roots.native_frob_peak*roots.held_frob_peak
    roots['mpc_net']=roots.mpc-roots.mpc_null
    roots['helpful']=(roots.delete_delta>0).astype(int)
    roots['short']=(roots.length==3).astype(int)
    roots['delta_within12']=(roots.nearest_dr<=12).astype(int)
    roots['low_z']=(roots.zeta<.001).astype(int)
    roots['high_z']=(roots.zeta>=.08).astype(int)
    roots['ov_freq']=0;roots['ov_joint']=0;roots['ov_mac']=np.nan;roots['partner']=np.nan
    subsets=[];controls=[]
    ix=share[keys].drop_duplicates()
    assert len(ix)==6*3*3*7
    lookup=roots.groupby(keys+['batch','kind']).groups
    def sub(k):return roots.loc[list(lookup.get(k,[]))]
    offsets=np.arange(24,1040-23,16)
    for row in ix.to_dict('records'):
        key=tuple(row[k] for k in keys)
        for kind in ['away','near','matched']:
            x,y=(sub(key+(b,kind)) for b in 'OV')
            f,g=x.fd.to_numpy(),y.fd.to_numpy()
            matchmap=match(f,g)
            cc=coherence(x,y,matchmap)
            for i,j in matchmap.items():
                for a,b in [(x.index[i],y.index[j]),(y.index[j],x.index[i])]:
                    roots.loc[a,['ov_freq','ov_joint','ov_mac','partner']]=[1,int(cc[i]>=.8),cc[i],roots.at[b,'candidate']]
            if kind=='away':
                # Translating whole V lists along the measured band keeps count and relative spacing.
                # No exchangeability assumed. This is a descriptive collision rate, never a p-value.
                null=np.array([len(match(f,160+np.mod(g-160+s,1040))) for s in offsets])
                controls.append(dict(row,count=.5*(len(x)+len(y)),actual=len(matchmap),offset=null.mean(),
                    shape=sum(v>=.8 for v in cc.values()),both_peak=sum(x.iloc[i].joint_peak*y.iloc[j].joint_peak for i,j in matchmap.items()),
                    both_peak_shape=sum(x.iloc[i].joint_peak*y.iloc[j].joint_peak*(cc[i]>=.8) for i,j in matchmap.items()),
                    both_help=sum(x.iloc[i].helpful*y.iloc[j].helpful for i,j in matchmap.items())))
    write('roots_joined',roots,True)
    w=write('replica_counts',controls)
    for df in (roots,w):df['method']=df.method.str.replace(r'[01]','',regex=True)
    q=pd.concat([w,w.assign(site='All')]).groupby(['site','method'],as_index=False)[
        ['count','actual','offset','shape','both_peak','both_peak_shape','both_help']].mean()
    write('replica_summary',q)
    for m,target in [('A',2.120),('Wjoint',1.296)]:
        assert abs(q[(q.site=='All')&(q.method==m)].actual.item()-target)<.002
    kept=roots[(roots.kind=='away')&(roots.ov_freq==1)].copy();kept.kind='repeated'
    solo=roots[(roots.kind=='away')&(roots.ov_freq==0)].copy();solo.kind='single'
    v=pd.concat([roots,kept,solo],ignore_index=True)
    v=pd.concat([v,v.assign(site='All')])
    g=v.groupby(['site','method','kind'])
    f=g[['joint_peak','frob_joint','native_top_peak','held_top_peak','native_frob_peak','held_frob_peak',
         'ov_freq','ov_joint','helpful','delete_delta','low_z','high_z','short','fraction','delta_within12']].mean()
    f['n']=g.size()
    for col in ['length','zeta','mpc','mpc_null','mpc_net','fraction','nearest_dr','ov_mac','delete_delta']:
        for frac,label in [(.1,'p10'),(.5,'p50'),(.9,'p90')]:
            f[col+'_'+label]=g[col].quantile(frac)
    write('root_profile',f.reset_index())

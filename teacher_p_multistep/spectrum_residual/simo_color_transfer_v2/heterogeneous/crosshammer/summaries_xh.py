"""Paired summaries. Each simulated parent appears in just one stratum."""
from verify_shards import *
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as tick
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':125,'savefig.dpi':175,'font.family':'DejaVu Sans'})
colors=['#667987','#008786','#344d9c','#d35123']
arms=['raw','Wjoint','MU','M']
stages=['base','D','DK']
def load(d,key):
    return pd.read_csv(d/(key+'.csv.gz'),keep_default_na=False,na_values=[''],low_memory=False)
def csvout(d,name,t):
    if not isinstance(t,pd.DataFrame):t=pd.DataFrame(t)
    assert len(t)>0 and not np.isinf(t.select_dtypes('number').values).any(),name
    t.to_csv(d/(name+'.csv'),index=False,float_format='%.11g')
def shards(prefix,key):
    return pd.concat([load(D/(prefix+f'{i:02d}'),key) for i in range(6)],ignore_index=True)
def manifest(prefix):
    ps=[D/(prefix+f'{i:02d}') for i in range(6)]
    st=[checked(t) for t in ps]
    return {t.name:sha(t/'OK.json') for t in ps},st
def groups(t,all_db=True,all_spec=True):
    # Return each original record with the group it will contribute to.
    m=t.assign(level=t.db.astype(str),band=t.spectrum)
    if all_db:m=pd.concat([m,m.assign(level='all')],ignore_index=True)
    if all_spec:m=pd.concat([m,m[m.spectrum!='W'].assign(band='color')],ignore_index=True)
    return m
def blocks(t):
    yield 'all',t
    if t.dataset.iloc[0]=='field':
        yield 'nonM4',t[t['case']!='M4']
        yield 'mass4',t[t['case'].str.contains('M4')]
        yield 'no_mass4',t[~t['case'].str.contains('M4')]
        for k,w in t.groupby('case'):yield k,w
    elif t.dataset.iloc[0]=='frame':
        for k,w in t.groupby('state'):yield k,w
        for k,w in t.groupby('case'):yield k,w
    else:
        yield 'separated',t[t.cell<4]
        yield 'near',t[t.cell>=4]
        yield 'n6',t[t.cell%2==0]
        yield 'n10',t[t.cell%2==1]
        yield 'low_damping',t[t.cell//2%2==0]
        yield 'high_damping',t[t.cell//2%2!=0]
def scores_table(t):
    t=t.copy()
    if 'stage' not in t:t['stage']='base'
    keys=['dataset','area','level','band','method','stage']
    vals=[x for x in ('f1','soft','freq_f1','R','P','paired','unmatched','rejected','J','miss','df','dz','shape',
          'weak','weak_joint','near_both','isolated','extra','amp_matched','amp_missed1','n_amp','lost','won',
          'drop','n_link','agree','raw_frf','fit_frf','forecast','direct','frf','frf_hold','pred','peak') if x in t]
    rows=[]
    for _,s in t.groupby('dataset'):
        for k,u in blocks(s):
            v=groups(u.assign(area=k))
            per=v.groupby(keys+['uid'])[vals].mean()
            mean=per.groupby(keys).mean()
            status=v.groupby(keys)
            mean['n']=status.uid.nunique();mean['records']=status.size();mean['f1_n']=status.f1.count()
            for name in ('R','P','J','paired','rejected','weak','weak_joint','extra','miss','lost','won','drop','n_link','agree','isolated'):
                if name in t:mean[name+'_sum']=status[name].sum(min_count=1)
            mean['micro']=2*mean.J_sum/(mean.R_sum+mean.P_sum)
            if 'weak' in t:mean['weak_recall']=mean.weak_joint_sum/mean.weak_sum.replace(0,np.nan)
            rows.append(mean.reset_index())
    return pd.concat(rows,ignore_index=True)
def stratified(labels,seed=281401):
    rng=np.random.default_rng(seed)
    return np.hstack([rng.choice(idx,(4000,len(idx))) for v in sorted(set(labels)) if len(idx:=np.flatnonzero(labels==v))])
def diffs(array,cols,labels,seed=281401):
    # Bootstrap paired parent means. Undefined fields never enter with zero values.
    res=[]
    for key in cols:
        z=array[key].to_numpy(dtype=float)
        ok=np.isfinite(z)
        if not ok.sum():continue
        y=z[ok];ix=stratified(labels[ok],seed)
        lo,hi=np.percentile(y[ix].mean(1),[2.5,97.5])
        res.append(dict(metric=key,n=len(y),mean=y.mean(),lo=lo,hi=hi,positive=int((y>0).sum()),negative=int((y<0).sum())))
    return res
def saveplot(out,name,fig):
    fig.savefig(out/(name+'.png'),facecolor='white',bbox_inches='tight');plt.close(fig)

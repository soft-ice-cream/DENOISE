"""Descriptive second check only. No data acquisition, estimators, retraining or model selection."""
import hashlib,json,os
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
import matplotlib.pyplot as plt

here=Path(__file__).resolve().parent
root=here/'artifacts'
dst=root/'hcexact'
dev=root/'hcdev'
stats=root/'hcstat'
proof=root/'hcseal'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def get(p):return json.loads(p.read_text())
def check(d):
    p=root/d
    ok=get(p/'OK.json')
    assert ok['updates']==0
    for k,v in ok['files'].items():assert sha(p/k)==v
    for k,v in ok['code'].items():assert sha(here/k)==v
    return sha(p/'OK.json')
def load(path):return pd.read_csv(path,keep_default_na=False,na_values=[''])
def merge(k):return pd.concat([load(x) for x in dev.glob(k+'?.csv.gz')],ignore_index=True)
def emit(name,x):x.to_csv(dst/(name+'.csv'),index=False,float_format='%.12g')
def mac(v,w):
    return np.abs(w.conj()@v)**2/(np.linalg.norm(v)**2*np.linalg.norm(w,axis=1)**2)
def summary(rows):
    return pd.concat([rows,rows[rows.test.isin(['W0','W5'])].assign(test='both'),
                     rows[rows.test.isin(['X','R','Mx'])].assign(test='color')],ignore_index=True)
def reference():
    ref={}
    for path in (root/'hcdev').glob('polebank*.npz'):
        with np.load(path,allow_pickle=False) as dat:
            for k in dat.files:
                if k.endswith('_ref'):
                    ident=int(k[1:3]),int(k[-5])
                    z=dat[k]
                    if ident in ref:assert np.array_equal(ref[ident],z)
                    ref[ident]=z
    assert len(ref)==18
    return ref

def exposure():
    a=load(stats/'truss_added.csv.gz')
    u=merge('native');ref=reference()
    spec={};base=[];detail=[]
    for i in range(6):
        v=u[(u.panel=='T')&(u.uid==i)].sort_values('hz')
        x=v.hz.to_numpy();assert np.array_equal(x,np.arange(160.,1201.,4.))
        for y in ['top','frob']:
            z=v[y].to_numpy()
            high=x[find_peaks(z,prominence=3,wlen=17)[0]];low=x[find_peaks(-z,prominence=3,wlen=17)[0]]
            def locate(t,z=z,x=x,high=high,low=low):
                j=np.argmin(abs(x-t))
                hi=high[np.argmin(abs(high-t))];lo=low[np.argmin(abs(low-t))]
                yes=abs(hi-t)<=8;below=abs(lo-t)<=8
                span=np.ptp(z[max(0,j-2):j+3])
                g='mixed' if yes and below else 'peak' if yes else 'valley' if below else 'flat' if span<3 else 'slope'
                return g,hi-t,lo-t
            spec[i,y]=locate
            # This exact partition contains all event endpoints f_k +/- 8 and grid Voronoi boundaries.
            e=np.unique(np.r_[x,(x[:-1]+x[1:])/2])
            m=Counter()
            for l,r in zip(e,e[1:]):m[locate((l+r)/2)[0]]+=(r-l)/1040
            assert abs(sum(m.values())-1)<1e-10
            for reg in ['peak','valley','mixed','slope','flat']:base.append(dict(uid=i,spectrum=y,zone=reg,measure=m[reg]))
    for t in a.itertuples():
        prop=np.array([t.re0+1j*t.im0,t.re1+1j*t.im1,t.re2+1j*t.im2])
        hits=[];strength=[]
        for h in range(3):
            bank=ref[t.uid,h]
            match=bank[abs(bank[:,0].real-t.hz)<=8,2:]
            hits.append(len(match)>0)
            strength.append(max(mac(prop,match),default=0.))
        assert hits[t.holdout]==bool(t.near_ref)
        assert not t.joint or strength[t.holdout]>.8-1e-9
        row=dict(group=t.group,site=t.site,uid=t.uid,holdout=t.holdout,id=t.id,test=t.test,hz=t.hz,
            primary=t.crossing,ref_freq_count=sum(hits),ref_joint_count=sum(x>=.8 for x in strength),
            max_mac=max(strength),joint=t.joint,other_draws=t.other_draws,
            no_ref=int(not any(hits)),no_shape=int(max(strength)<.8),all_refs=int(all(hits)))
        for s in ['top','frob']:
            z,d1,d2=spec[t.uid,s](t.hz)
            row.update({s:z,s+'_change':int(z!=getattr(t,s)),s+'_peak_minus_pole':d1,s+'_valley_minus_pole':d2})
        detail.append(row)
    q=pd.DataFrame(detail)
    emit('exact_events',q);b=pd.DataFrame(base)
    emit('continuous_measure',b)
    ex=summary(q)
    rows=[]
    for t,r in ex.groupby('test'):
        mass=r.uid.value_counts(normalize=True)
        for (y,g),v in b.groupby(['spectrum','zone']):
            z=r[r[y]==g]
            rows.append(dict(test=t,spectrum=y,zone=g,total=len(r),n=len(z),share=len(z)/len(r),
                exposure=mass@v.set_index('uid').measure.reindex(mass.index),
                single_ref_outside=sum(z.primary=='outside'),absent_from_all=z.no_ref.sum(),
                joint=z.joint.sum(),changed=z[y+'_change'].sum()))
    emit('exact_distribution',pd.DataFrame(rows))
    geo=ex.groupby(['test','primary']).agg(n=('id','size'),no_ref=('no_ref','sum'),all_ref=('all_refs','sum'),
          no_shape=('no_shape','sum'),two_more=('other_draws',lambda a:sum(a==2))).reset_index()
    emit('reference_union',geo)
    assert geo[geo.test=='both'].n.sum()==569
    m=ex[(ex.test=='both')&(ex.primary=='outside')].copy()
    m['band']=pd.cut(m.hz,[159.99,400,640,880,1200],labels=['160-400','400-640','640-880','880-1200'])
    emit('outside_by_band',m.groupby('band',observed=True).agg(n=('hz','size'),absent=('no_ref','sum'),
            absent_mac=('no_shape','sum'),median_f=('hz','median'),distinct_settings=('uid','nunique')).reset_index())
    return len(q)

def impact():
    r=merge('scores')
    r=r[r.spectrum.ne('W')&r.method.isin(['MC','CC','Wjoint','raw'])]
    v=r.pivot(index=['panel','site','uid','spectrum','group','holdout'],columns='method',
         values=['J','R','P','paired','f1','forecast','direct_frf','fixed_repeat_abs','fixed_repeat_bias'])
    assert (v.R.CC==v.R.MC).all()
    den=v.R+v.P
    z=(v.J.CC-v.J.MC)*(1/den.CC+1/den.MC)
    other=(v.J.CC+v.J.MC)*(1/den.CC-1/den.MC)
    delta=v.f1.CC-v.f1.MC
    assert max(abs(z+other-delta))<1e-9
    a=pd.DataFrame(dict(delta=delta,hit=z,length=other,dP=v.P.CC-v.P.MC,dJ=v.J.CC-v.J.MC,
             dpair=v.paired.CC-v.paired.MC,dreject=(v.paired.CC-v.J.CC)-(v.paired.MC-v.J.MC),
             dF=v.forecast.CC-v.forecast.MC,dH=v.direct_frf.CC-v.direct_frf.MC,
             amp0=v.fixed_repeat_abs.MC,amp1=v.fixed_repeat_abs.CC,signed0=v.fixed_repeat_bias.MC,
             signed1=v.fixed_repeat_bias.CC)).reset_index()
    val=list(a.columns[6:])
    group=pd.concat([a,a.assign(spectrum='mean')]).groupby(['panel','spectrum','site'])[val].mean().reset_index()
    emit('color_sites',group)
    totals=group.groupby(['panel','spectrum'])[val].mean()
    totals['worse_amp']=group.amp1.gt(group.amp0).groupby([group.panel,group.spectrum]).sum()
    totals['worse_H']=group.dH.gt(0).groupby([group.panel,group.spectrum]).sum()
    totals['better_forecast']=group.dF.lt(0).groupby([group.panel,group.spectrum]).sum()
    emit('color_parts',totals.reset_index())

def figure():
    d=get(dev/'lock.json');c=get(root/'hchold/recheck.json')
    fig,axs=plt.subplots(1,2,figsize=(12,5.65),sharex=True,sharey=True)
    colors={'pass':'#007870','fail':'#ae4328'}
    fig.subplots_adjust(top=.76,bottom=.20,left=.095,right=.97,wspace=.12)
    fig.text(.035,.93,'Two conditions, one locked candidate',fontsize=17,color='#172e42',weight='bold')
    fig.text(.035,.865,'White 5 dB. The upper-right region clears both original gates. Positive margins favor the candidate.',fontsize=11,color='#475569')
    for j,(ax,g) in enumerate(zip(axs,[d,c])):
        ax.set_xlim(-9,14);ax.set_ylim(-6.3,4.7)
        ax.fill_between([0,14],0,4.7,color='#def3eb')
        ax.axvline(0,color='#455661',lw=1);ax.axhline(0,color='#455661',lw=1)
        ax.tick_params(length=0,color='white',pad=7)
        ax.spines[:].set_visible(False);ax.grid(alpha=.18)
        ax.set_title(['Selection  /  J, L, N','New noise  /  H'][j],loc='left',fontsize=12,weight='bold')
        ax.set_xlabel('Truss F1 minus raw (pp)',labelpad=9)
        if not j:ax.set_ylabel('Frame F1 minus required F1 (pp)',labelpad=10)
        for row in g['alternatives']:
            x=row['truss_raw_margin']*100;y=min(row['frame_raw_margin'],row['frame_retention_margin'])*100
            name=row['method'];col=colors['pass' if row['passed'] else 'fail']
            ax.scatter(x,y,s=85 if name=='A50' else 50,c=col,zorder=4)
            dx,dy={'S':(-5,-17),'A25':(6,-14),'D':(-14,10),'A75':(6,-2),'A50':(7,1) if j==0 else (-38,6)}[name]
            ax.annotate(name,(x,y),xytext=(dx,dy),textcoords='offset points',fontsize=11,color=col,weight='bold')
            if j:ax.annotate(f'Truss {x:+.2f} pp\nFrame {y:+.2f} pp',xy=(x,y),xytext=(-7,-3.35),fontsize=11,
                    arrowprops=dict(arrowstyle='->',color=col),color=col)
    fig.text(.035,.035,'Frame requirement = max(raw, MC + 2/3 of positive MI gain). Same specimens and impacts, different noise.',color='#475569')
    fig.savefig(dst/'decision.png',dpi=170,bbox_inches='tight');plt.close(fig)

if __name__=='__main__':
    hashes={p:check(p) for p in ['hcinputs','hcdev','hchold','hcstat','hcplots','hcseal']}
    n=exposure();impact();figure()
    assert get(proof/'verified.json')['branch']=='B'
    meta=dict(files={p.name:sha(p) for p in dst.iterdir() if p.name!='console.log'},code={'sensitivity.py':sha(Path(__file__))},
        source=hashes,updates=0,nfe=0,added_events=n,decision_change=False)
    (dst/'OK.json').write_text(json.dumps(meta,indent=1,sort_keys=True)+'\n')
    print('PASS',n)

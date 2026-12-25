"""Secondary, post-gate check on all reference modes. No fit and no inference."""
from evidence_checks import root,arc,art,sha,check_archive,read,close,deltas,read_tables,tab,paired,norm
import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
base=root/'artifacts/pistats'
dst=root/'artifacts/pifixed'
def put(k,t):
    a=pd.DataFrame(t)
    assert len(a) and not np.isinf(a.select_dtypes('number')).any().any()
    a.to_csv(dst/(k+'.csv'),index=False,float_format='%.11g')
    return a
def gfrf(r,fd,z,f):
    a=2*np.pi*fd*z/np.sqrt(1-z*z)
    l=(-a+2j*np.pi*fd)[:,None,None];s=(2j*np.pi*f)[:,None,None]
    return r/(s-l)+r.conj()/(s-l.conj())
def mag(a):return np.linalg.svd(a,compute_uv=False)[:,0]
def vec(a):return np.linalg.svd(a,full_matrices=False)[0][:,:,0]
def square(a):return np.sum(abs(a)**2,axis=(1,2))
def ip(x,y):return np.sum(x.conj()*y,axis=(1,2)).real
def metrics(y,g,r,R):
    u=ip(g,y)/square(g)
    a=square(y-u[:,None,None]*g)/square(g)
    v=(u-1)**2
    total=square(y-g)/square(g)
    close('Pythagoras',a+v,total,2e-12)
    gain=mag(y)/mag(g)
    mac=abs(np.sum(vec(r).conj()*vec(R),axis=1))**2
    return pd.DataFrame(dict(proj=u,along=v,orth=a,total=total,cpx=np.sqrt(total),amp=gain,
                             abs_amp=abs(gain-1),res_err=abs(mag(r)/mag(R)-1),mac=mac))
def annotate(h,i):
    s=tab(h/f'references{i}.csv.gz')
    n=12 if h.name=='F' else 3
    fd=s.fd.to_numpy();z=s.zeta.to_numpy();nr=len(s)
    assert np.array_equal(s.vector_idx,np.arange(nr))
    logs=[]
    with np.load(h/f'matrices{i}.npz',allow_pickle=False) as w:
        r0=w['ref'].reshape(nr,n,12//n);g=gfrf(r0,fd,z,fd)
        for method in ['MC','CC','M','Wjoint','raw']:
            r=w['fixed_'+method].reshape(nr,n,12//n)
            values=metrics(gfrf(r,fd,z,fd),g,r,r0)
            m=s[['panel','batch','db','spectrum','group','uid','site','mode','holdout','weak','near','CC_j','M_W_j']].copy()
            m['method']=method
            logs.append(pd.concat([m,values],axis=1))
    return pd.concat(logs,ignore_index=True)
cols=['proj','along','orth','total','cpx','amp','abs_amp','res_err','mac']
def snapshot(x):
    res=[];diff=[];census=[];parent=[]
    for (p,b,d),a in x.groupby(['panel','batch','db']):
        panels=[('all',a)]
        if p=='S':
            v=a[a.weak.eq(1)]
            panels.extend([('weak',v),('CC_hit_freq',v[v.CC_j.notna()]),('CC_miss',v[v.CC_j.isna()]),
                           ('other',a[a.weak.eq(0)]),('near',a[a.near.eq(1)])])
        for focus,y in panels:
            meta=dict(panel=p,db=d,batch=b,focus=focus)
            by={}
            for k,f in y.groupby('method'):
                # Simulation: a fixed list within each parent. Field:
                # equal weight per table first; varying holdout mode counts.
                q=f.groupby('uid')[cols].mean() if p=='S' else (
                    f.groupby(['uid','group','holdout'])[cols].mean().groupby(level='uid').mean())
                by[k]=q
                res.append(dict(meta,method=k,items=len(f),parents=len(q),**q.mean().to_dict()))
                for u,row in q.iterrows():
                    parent.append(dict(meta,method=k,uid=u,**row.to_dict()))
            for first,last in [('MC','CC'),('Wjoint','CC'),('CC','M'),('raw','Wjoint')]:
                da=by[last]-by[first]
                close('loss split',da.along+da.orth,da.total,1e-11)
                r=paired(da) if p=='S' else None
                for col in cols:
                    v=da[col]
                    more=(r.loc[col].to_dict() if p=='S' else dict(mean=v.mean(),positive=int((v>0).sum()),
                                                                     negative=int((v<0).sum()),parents=len(v)))
                    diff.append(dict(meta,test=last,base=first,metric=col,**more))
    r=put('fixed_all',res)
    put('fixed_delta',diff);put('fixed_parents',parent)
    old=tab(arc/'crsummary/panel.csv')
    q=r[((r.panel=='S')&(r.focus=='weak'))|((r.panel!='S')&(r.focus=='all'))]
    z=q.merge(old[old.spectrum=='ALL'],on=['panel','batch','db','method'],validate='1:1',suffixes=['','_old'])
    assert len(z)==len(q)==60
    z['abs_difference']=(z.res_err-z.fixed_abs).abs()
    z['mac_difference']=(z.mac-z.fixed_mac).abs()
    put('old_comparison',z[['panel','batch','db','method','res_err','fixed_abs','abs_difference','mac','fixed_mac','mac_difference']])
    close('all ref amp',z.res_err,z.fixed_abs)
    close('all ref mac',z.mac,z.fixed_mac)
    put('fixed_weak_rows',x[x.weak.eq(1)])
    return r
def align():
    r=tab(arc/'crlines/matched_weak.csv')
    diffs=[];counts=[]
    for (b,d),q in r.groupby(['batch','db']):
        key=['uid','mode','spectrum']
        by={k:t.set_index(key) for k,t in q.groupby('method')}
        for base0,end in [('CC','CC_W'),('CC_W','M_W'),('CC_W','Wjoint'),('MC_W','CC_W')]:
            z,y=by[base0],by[end]
            common=z.index.intersection(y.index)
            assert len(common)
            vals={}
            for side,m in [('a',z),('b',y)]:
                x=m.loc[common]
                vals[side+'_joint_shared']=int(x.joint.sum())
                vals[side+'_joint_own']=int(m.joint.sum()-x.joint.sum())
                vals[side+'_joint']=int(m.joint.sum())
                vals[side+'_pairs']=len(m)
            counts.append(dict(batch=b,db=d,base=base0,test=end,common=len(common),
              parents=common.get_level_values('uid').nunique(),**vals))
            for metric in ['pair_at_ref','pair_complex','pair_amp_error','free_mac','free_abs','zeta_ratio']:
                va=z.loc[common,metric];vb=y.loc[common,metric]
                ar=va.groupby('uid').mean();br=vb.groupby('uid').mean()
                diffs.append(dict(batch=b,db=d,base=base0,test=end,metric=metric,common=len(common),
                        parents=len(ar),a=ar.mean(),b=br.mean(),delta=(br-ar).mean(),lower=int((vb<va).sum()),
                        higher=int((vb>va).sum()),same=int((vb==va).sum())))
    put('shared',diffs);put('funnel',counts)
def drawfig(r):
    fig,ax=plt.subplots(1,2,figsize=(10.7,4.7),sharey=True)
    for col,b in zip(ax,['O','V']):
        p=r[(r.panel=='S')&(r.focus=='weak')&(r.batch==b)&(r.db==5)].set_index('method').loc[['raw','MC','CC','M','Wjoint']]
        col.bar(p.index,p.along,color='#cf6731',label='Along true matrix')
        col.bar(p.index,p.orth,bottom=p.along,color='#1d6c91',label='Orthogonal component')
        col.spines[['right','top']].set_visible(False);col.set_title('Noise '+b)
        for j,w in enumerate(p.proj):
            col.text(j,p.total.iloc[j]+.005,f'{100*w:.0f}%',ha='center',size=9)
    ax[0].set_ylabel('Normalized squared complex error')
    ax[0].set_ylim(0,ax[0].get_ylim()[1]*1.15)
    fig.suptitle('All 14 weak modes at fixed true poles   /   5 dB',fontweight='bold',fontsize=14)
    fig.legend(loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,.058))
    fig.text(.035,.029,'Bar labels are mean projections onto the true matrix. Values near 100% can coexist with high orthogonal error.',fontsize=9)
    fig.tight_layout(rect=(0,.14,1,.94))
    fig.savefig(dst/'full_truth.png',dpi=155);plt.close(fig)
def run():
    prior=read(base/'OK.json')
    assert prior['gate']==False and prior['updates']==prior['inference']==0
    assert prior['code']['evidence_checks.py']==sha(root/'evidence_checks.py')
    assert prior['files']['integrity.json']==sha(base/'integrity.json')
    assert check_archive()==read(base/'integrity.json')['scores']
    x=pd.concat([annotate(arc/'crscores'/part,i) for part in ['T','F','SL','SR'] for i in range(4)],ignore_index=True)
    assert len(x)==5*(1356+7872+4608)
    assert x[x.panel.eq('S')&x.weak.eq(1)].groupby(['batch','method','db']).size().eq(42).all()
    r=snapshot(x);align();drawfig(r)
    manifest=dict(source=sha(base/'OK.json'),program=sha(root/'full_reference.py'),note=sha(root/'POSTCHECK.md'),
           files={q.name:sha(q) for q in dst.iterdir() if q.name not in ['OK.json','console.log']},
           nfe=0,updates=0,new_fits=0,reference_rows=len(x)//5,checks=deltas)
    (dst/'OK.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    print('Verified',len(x),deltas)
if __name__=='__main__':run()

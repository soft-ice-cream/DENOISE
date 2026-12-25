"""Post-gate read-only attribution. Re-express archived residues in FRF units without a fit."""
from archive_checks import read,root,sha,source,out as stats,parts,tab,arms,idx,rowkey,by,check,diffs,norm
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json

out=root/'artifacts/crlines'
def table(frame,name):
    pd.DataFrame(frame).to_csv(out/(name+'.csv'),index=False,float_format='%.13g')

def alpha(f,z):
    assert (z>0).all() and (z<1).all()
    return 2*np.pi*f*z/np.sqrt(1-z*z)
def mat(r,f,al,y):
    # Paired positive and negative imaginary poles evaluated at y Hz.
    return r/(al+2j*np.pi*(y-f))[:,None,None]+r.conj()/(al+2j*np.pi*(y+f))[:,None,None]
def s1(m):
    return np.linalg.svd(m,compute_uv=False)[:,0]
def energy(m):return norm(m,axis=(1,2))

def process(h,i):
    r=tab(h/f'references{i}.csv.gz')
    m=tab(h/f'modes{i}.csv.gz')
    fdfile=h/f'matrices{i}.npz'
    result=[]
    with np.load(fdfile,allow_pickle=False) as pack:
        for arm in arms:
            t=m[m.method==arm].set_index(rowkey).loc[r.set_index(rowkey).index].reset_index()
            assert len(t)==len(r)
            u=t.matched==1
            ids=r.loc[u,'vector_idx'].to_numpy()
            y=t[u].copy()
            if not len(y):continue
            n=12 if h.name=='F' else 3
            ref=pack['ref'][ids].reshape(-1,n,12//n)
            R=pack['free_'+arm][ids].reshape(ref.shape)
            f,z,g,d=[y[col].to_numpy() for col in ['fd','zeta','assigned','damping']]
            a0=alpha(f,z);a=alpha(g,d)
            x=s1(R)/s1(ref);q=a/a0;off=2*np.pi*(g-f)/a0
            check('residue',x-1,y.free_bias)
            y['alpha_ref']=a0;y['alpha_hat']=a;y['width_ratio']=q;y['zeta_ratio']=d/z
            y['offset_in_widths']=off;y['res_ratio']=x
            y['positive_at_own']=x/q
            y['positive_at_ref']=x/np.hypot(q,off)
            own=s1(R/a[:,None,None])/s1(ref/a0[:,None,None])
            exact=s1(R/(a+2j*np.pi*(f-g))[:,None,None])/s1(ref/a0[:,None,None])
            check('own',own,x/q,1.e-12);check('common',exact,x/np.hypot(q,off),1.e-12)
            known=mat(ref,f,a0,f)
            read=mat(R,g,a,f)
            y['pair_at_ref']=s1(read)/s1(known)
            y['pair_at_own']=s1(mat(R,g,a,g))/s1(known)
            y['pair_complex']=energy(read-known)/energy(known)
            y['pair_project']=np.sum(read*known.conj(),axis=(1,2)).real/energy(known)**2
            y['pair_amp_error']=abs(y.pair_at_ref-1)
            y['same_raw_ref']=np.where(y.panel=='S','physics','held_strike')
            for k in ['free','fixed']:
                y[k+'_over']=np.maximum(y[k+'_bias'],0)
                y[k+'_under']=np.maximum(-y[k+'_bias'],0)
            y['focus']=np.where(y.panel.ne('S'),'real',np.where(y.weak.eq(1),'weak','other'))
            result.append(y)
    return pd.concat(result,ignore_index=True)
keys=by+['focus','method']
def summarize(t):
    # Item summaries are descriptive. Perform the same-parent weighting separately.
    b=t.assign(wide=t.width_ratio.gt(1),high=t.res_ratio.gt(1),higher=t.pair_at_ref.gt(1),
        both=t.res_ratio.gt(1)&t.pair_at_ref.lt(1),high_z=t.zeta_ratio.gt(1),
        low_fix=t.fixed_bias.lt(0),id0=t.uid.astype(str)+'_'+t['mode'].astype(str))
    a=b.groupby(keys)
    u=a.agg(n=('fd','size'),sites=('uid','nunique'),n_joint=('joint','sum'),high_z=('high_z','sum'),
            wider=('wide','sum'),res_over=('high','sum'),amp_over=('higher','sum'),
            res_over_amp_under=('both','sum'),fixed_under=('low_fix','sum'),
            min_z=('zeta_ratio','min'),max_z=('zeta_ratio','max'),
            n_unique_sim_modes=('id0','nunique')).reset_index()
    u.loc[u.panel.ne('S'),'n_unique_sim_modes']=np.nan
    cols=['zeta_ratio','width_ratio','res_ratio','positive_at_own','positive_at_ref','pair_at_own','pair_at_ref',
          'pair_amp_error','pair_complex','pair_project','free_abs','fixed_abs','free_mac']
    med=a[cols].median().add_prefix('median_').reset_index()
    base=u.merge(med,on=keys,validate='1:1')
    table(base,'conditional_items')
    # Same reference rows on each side of the comparison and same-table, then parent weighting.
    vars0=['free_abs','fixed_abs','free_under','free_over','fixed_over','fixed_under','pair_amp_error',
           'pair_at_ref','pair_complex','pair_project','res_ratio','free_projection']
    macro=b.groupby(keys+['uid','holdout','spectrum'])[vars0].mean().groupby(keys+['uid']).mean().groupby(keys).mean()
    check('overshoot',macro.free_abs,macro.free_over+macro.free_under)
    table(macro.reset_index(),'conditional_macro')
    for v in ['CC','CC_W']:
        old=tab(stats/'panel.csv')
        sel=old[(old.spectrum=='ALL')&old.method.eq(v)]
        ans=macro.reset_index().merge(sel,on=by+['method'],suffixes=('','_old'))
        use=ans.focus!='other'
        check('same_rows',ans.free_abs[use],ans.free_abs_old[use],1.e-9)
    weak=t[(t.panel=='S')&t.weak.eq(1)]
    table(weak,'matched_weak')
    ix=['panel','db','batch','spectrum','uid','holdout','mode']
    x=t[t.method=='CC'].set_index(ix);y=t[t.method=='CC_W'].set_index(ix)
    assert x.index.equals(y.index)
    for col in ['assigned','damping','j','width_ratio','zeta_ratio']:check('immutable',x[col],y[col],0)
    g=x[['focus','fd','zeta','assigned','damping','width_ratio']].copy()
    for m in ['free_abs','fixed_abs','pair_amp_error','pair_complex','free_matrix','free_mac']:
        g['delta_'+m]=y[m]-x[m]
        g['wins_'+m]=(g['delta_'+m]< -1.e-10) if m!='free_mac' else (g['delta_'+m]>1.e-10)
    g['flip']=g.delta_fixed_abs.lt(0)&g.delta_free_abs.gt(0)
    g['up_but_worse']=g.delta_pair_amp_error.lt(0)&g.delta_free_abs.gt(0)
    t2=g.reset_index().groupby(by+['focus'])
    win=t2[[c for c in g.columns if c.startswith('wins_')]+['flip','up_but_worse']].sum()
    win['matched']=t2.size()
    table(win.reset_index(),'paired_counts')
    # Complementary all-reference loss. Charge a missed assignment 1 on both sides.
    s=tab(stats/'weak_modes.csv')
    joined=s.merge(weak[ix+['method','pair_amp_error','pair_complex','width_ratio']],on=ix+['method'],how='left',validate='1:1')
    assert joined.pair_amp_error.notna().eq(joined.matched.eq(1)).all()
    for c in ['pair_amp_error','pair_complex']:joined[c]=joined[c].fillna(1.)
    allcols=['missed1','pair_amp_error','pair_complex']
    u=joined.groupby(by+['method','uid','spectrum'])[allcols].mean().groupby(by+['method','uid']).mean().groupby(by+['method']).mean()
    z=tab(stats/'panel.csv')
    ref=z[z.panel.eq('S')&z.spectrum.eq('ALL')].set_index(by+['method'])
    check('all_weak',u.missed1,ref.loc[u.index,'free_missed1'])
    table(u.reset_index(),'weak_all')
    table(joined.groupby(by+['method','uid'])[allcols].mean().reset_index(),'weak_by_parent')
    return weak

def plot(weak):
    plt.rcParams.update({'font.size':10.5,'text.color':'#122f47','axes.titleweight':'bold',
                          'axes.spines.top':False,'axes.spines.right':False})
    fig,aa=plt.subplots(1,2,figsize=(10.8,5.3),sharey=True)
    fig.subplots_adjust(left=.09,right=.98,wspace=.07,top=.79,bottom=.21)
    for j,k in enumerate(['O','V']):
        a=aa[j]
        u=weak[(weak.db==5)&weak.batch.eq(k)&weak.method.isin(['CC','CC_W'])]
        q=u.pivot(index=['uid','mode','spectrum'],columns='method',values=['res_ratio','pair_at_ref','width_ratio'])
        a.axvline(1,color='#374e65',ls='--',lw=1)
        a.axhline(1,color='#374e65',ls='--',lw=1)
        top=max(2.,q.width_ratio.CC.max()*1.08)
        a.plot([0,top],[0,top],lw=1,color='#8395a7',ls=':')
        a.grid(color='#e9eef2',alpha=.9,lw=.6)
        for _,r in q.iterrows():
            a.plot([r.width_ratio.CC]*2,[r.res_ratio.CC,r.res_ratio.CC_W],color='#9eabb7',lw=1.6,zorder=2)
        for name,color,sym in [('CC','#2462a5','o'),('CC_W','#c54d24','D')]:
            a.scatter(q.width_ratio[name],q.res_ratio[name],label=name,c=color,marker=sym,s=30,zorder=3)
        a.set_xlim(0,top)
        a.set_title(('Original noise O' if not j else 'New noise V')+f'    {len(q)} matches',fontsize=11)
        a.set_xlabel('Estimated / true decay rate')
        a.set_ylim(0,max(4.,weak[(weak.db==5)&weak.method.isin(['CC','CC_W'])].res_ratio.max()*1.1))
    aa[0].set_ylabel('Estimated / true residue amplitude')
    fig.legend(*aa[0].get_legend_handles_labels(),ncol=2,loc='upper right',frameon=False,bbox_to_anchor=(1,.997))
    fig.suptitle('Weak modes at 5 dB: larger residues with broader poles',x=.02,y=.98,ha='left',weight='bold',size=14)
    fig.text(.02,.04,'Pairs share the pole. Below the dotted line, the isolated positive-pole height at its own center is low. Only frequency matches are shown.',size=9.2)
    fig.savefig(out/'width.png',dpi=160,bbox_inches='tight')
    plt.close(fig)

def run():
    assert not (out/'OK.json').exists()
    rep=read(stats/'OK.json')
    assert rep['status']=='STOP'
    for key,h in rep['files'].items():assert sha(stats/key)==h
    for key,h in rep['code'].items():assert sha(root/key)==h
    for p,h in rep['scores'].items():
        assert sha(source/p/'OK.json')==h
        for file,s in read(source/p/'OK.json')['files'].items():assert sha(source/p/file)==s
    a=pd.concat([process(source/p,i) for p in parts for i in range(4)],ignore_index=True)
    w=summarize(a)
    plot(w)
    d=dict(prior=sha(stats/'OK.json'),program=sha(root/'attribution_cc.py'),scale_checks=diffs,
        files={p.name:sha(p) for p in out.iterdir() if p.name not in ['OK.json','console.log']},
        post_hoc=True,decisions_unchanged=True,inference=0,fitting=0,updates=0,prior_outcome=rep['status'])
    (out/'OK.json').write_text(json.dumps(d,allow_nan=False,indent=2)+'\n')
    print('post-gate audit',len(w),d)
if __name__=='__main__':run()

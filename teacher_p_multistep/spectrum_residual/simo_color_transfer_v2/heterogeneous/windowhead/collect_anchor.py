"""Common-reference audit and separate weak comparison with the same amplitude definition."""
from statistics_wh import *
import shutil
from verify_wh import oldrows
def assemble(run,h):
    base=Path(os.environ['RUNNER_TEMP'])/'prepared'
    assert len(list(base.iterdir()))==4
    reg={}
    for i in range(4):
        part=f'R{i:02d}';d=base/f'simoc2-whanchor-{part}'
        v=verify(d)
        assert v['source']==sha(D/f'B{i:02d}/OK.json') and v['nfe']==27648
        assert (d/'source.txt').read_text().split()==[h,run,h]
        assert not (D/part).exists()
        shutil.copytree(d,D/part)
        reg[part]=sha(d/'OK.json')
        print(part,reg[part],v['inputs'],v['scores'] if 'scores' in v else len(load(d,'scores')))
    return reg

def getrows(code,s):
    return pd.concat([load(D/f'{code}{i:02d}',s) for i in range(4)],ignore_index=True)

def weak_agreement(out):
    a=oldrows('H','weak')
    w=pull('modes')
    yy=['uid','mode','db','spectrum']
    rows=[]
    for k in ['MU','M']:
        r=w[(w.dataset=='replay')&(w.method==k)].set_index(yy)
        hist=a.set_index(yy).loc[r.index]
        assert len(r)==len(hist)==304 and r.index.is_unique
        for definition,metric,oldmetric in [('s1_ratio_minus_one','fixed_bias','amp'),
                ('absolute_error','fixed_abs','abs'),('relative_inner_product','fixed_signed','signed'),
                ('NOT_equivalent_s1_vs_Frobenius','fixed_bias','ratio')]:
            z=hist[k+'_'+oldmetric]-(1 if oldmetric=='ratio' else 0)
            delta=r[metric]-z
            rows.append(dict(method=k,comparison=definition,n=len(delta),mean=delta.mean(),avg_abs=delta.abs().mean(),
                rms=np.sqrt(np.mean(delta**2)),max_abs=delta.abs().max()))
    csvout(out,'weak_identity',rows)
    print('same SVD amplitude check',rows[:3],rows[4:7])

from plots_wh import plt,title,grid,at,name
def corrected_chart(d):
    fig,axs=plt.subplots(1,2,figsize=(14.3,5.8))
    title(fig,'Four seconds retained. Only out-of-band response energy changes.',
          'IIT Mandi   /   16 settings, each with 12 sensors   /   Mean of 0 and 5 dB   /   Same held-out reference',.91)
    s=pd.read_csv(d/'frame.csv')
    for a,kind in zip(axs,['W','color']):
        grid(a)
        methods=['raw','Wjoint','C','I','MC','MI','MU'] if kind=='W' else ['raw','Wjoint','MC','MI','MU','M','M_W']
        x=np.arange(len(methods))
        for delta,arm,col,k in [(-.18,'native','#335e86','Original response'),(.18,'band80','#d47d3f','80% in band')]:
            y=100*at(s,'frame',arm,s=kind).loc[methods].f1.to_numpy()
            b=a.bar(x+delta,y,width=.34,color=col,label=k)
            a.bar_label(b,fmt='%.1f',padding=3,fontsize=7.5)
        a.set_title('White' if kind=='W' else 'Colored   |   Mx, X, R')
        a.set_xticks(x,[name(m).replace(' + ',' +\n') for m in methods],fontsize=9)
        a.set_ylim(0,75)
    axs[0].set_ylabel('Joint F1 (%)')
    fig.subplots_adjust(top=.77,bottom=.21,wspace=.17)
    fig.legend(*axs[0].get_legend_handles_labels(),loc='center',bbox_to_anchor=(.5,.035),ncols=2,frameon=False)
    fig.savefig(d/'common_frame.png',facecolor='white',bbox_inches='tight',pad_inches=.18);plt.close(fig)

def run(part,run,h):
    d=D/part;hashes=assemble(run,h)
    weak_agreement(d)
    a=getrows('B','inputs')
    b=getrows('R','inputs')
    cols=['uid','batch','hit','db','spectrum']
    prev=a[a.domain=='band80'].set_index(cols);re=b.set_index(cols)
    assert len(prev)==len(re)==1152
    counts={k:int((prev.loc[re.index,k]!=re[k]).sum()) for k in ['base','Y','K','Wjoint','M','MU','MC','MI','G100','G50']}
    assert not any(counts[k] for k in ['base','Y','K'])
    n=getrows('B','scores')
    # A frame-only panel has no synthetic true weak modes or near-pair labels.
    # Keep the cross-panel columns missing, never fill them with zeros.
    for key in ('weak','weak_joint','near_both'):
        if key not in n:n[key]=np.nan
        assert n[key].isna().all()
    n0=n[n.domain=='native'];n1=n[n.domain=='band80']
    r0=getrows('R','scores');r1=getrows('R','original_rule')
    assert len(r0)==len(r1)==len(n0)==len(n1)==12096
    keys=['uid','db','spectrum','batch','holdout','method']
    def col(t,m='f1'):return t.set_index(keys)[m].sort_index()
    def compare(a,b):
        x=col(a);y=col(b)
        assert x.index.equals(y.index) and x.index.is_unique
        return (x-y).reset_index()
    hw=compare(r1,n1);noise=compare(r1,r0);change=compare(r0,n0)
    assert hw[hw.method=='raw'].f1.abs().max()<1e-10
    assert (col(r0,'R')==col(n0,'R')).all()
    assert change[change.method=='raw'].f1.abs().max()<1e-10
    assert (col(r0,'P')==col(r1,'P')).all() or (col(r0,'P')-col(r1,'P')).loc[lambda z:z.index.get_level_values('method')!='raw'].abs().max()==0
    def tabulate(t,c):
        e=expand(t)
        e['changed']=e.f1.abs()>1.e-9;e['absolute']=e.f1.abs()
        m=e.groupby(['method','db','spectrum']).agg(n=('f1','size'),different=('changed','sum'),
              avg=('f1','mean'),abs_mean=('absolute','mean'),peak=('absolute','max')).reset_index()
        m['case']=c
        return m
    csvout(d,'paired_numerics',pd.concat([tabulate(hw,'new_replay_minus_original'),tabulate(noise,'changed_reference_minus_fixed'),
                                                        tabulate(change,'band80_minus_native_fixed_ref')],ignore_index=True))
    raw=getrows('R','roundoff')
    assert len(raw)==1152
    pairs=[]
    for j in ['01','10','11']:
        difference=raw['f1'+j]-raw.f100
        pairs.append(dict(reference=int(j[0]),measurement=int(j[1]),rows=len(raw),
           changed=(abs(difference)>1.e-9).sum(),mean=difference.mean(),abs_mean=abs(difference).mean(),max_abs=abs(difference).max()))
    csvout(d,'null',pairs)
    rows=raw.drop_duplicates(['uid','holdout'])
    assert len(rows)==48
    csvout(d,'anchors',rows[['uid','case','holdout','R0','R1','ref_error']])
    t=units(pd.concat([n0,r0],ignore_index=True))
    csvout(d,'frame',report(t));csvout(d,'interactions',interventions(t))
    csvout(d,'by_setting',t[t.spectrum.isin(['W','color'])])
    csvout(d,'original',report(units(n)))
    corrected_chart(d)
    check=get(D/'R00/OK.json')
    print('roundoff',pairs,'max',raw.obs_error.max(),raw.ref_error.max(),counts)
    print('basis conditions',check['real_basis_condition'])
    finish(d,shards=hashes,run=run,commit=h,changed_hashes=counts,max_relative_observation=raw.obs_error.max(),
       max_relative_reference=raw.ref_error.max(),size_change=(rows.R0!=rows.R1).sum(),nfe=110592,
       condition=check['real_basis_condition'],scores=len(r0),fixed_anchor=True)
if __name__=='__main__':run(*sys.argv[1:])

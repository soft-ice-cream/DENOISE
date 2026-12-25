"""Session-paired summary for the pLSCF numerical control; no fresh inference."""
from verify_common import *
import os, matplotlib.pyplot as plt
z=checks('U',6,6912,os.environ['UPSTREAM'])
base=verify(D/'vecrepeat')
keys=['case','seed','spectrum','db','holdout','method']
def key(r):return tuple(r[k] for k in keys)
runs={};ties={};metrics={};tall=[];source=[];casewise=[];reading=[];controls=[];inputs=[]
for i in range(6):
    p=D/f'U{i:02d}';prev=D/f'J{i:02d}'
    v=verify(p)
    assert v['history']==sha(prev/'OK.json')
    assert v['seeds']==[276101,276102,276201] and v['count']==2880
    controls.append(dict(case=v['case'],test=v['controls'],even=v['example']))
    inputs+=rows(p/'identity.csv')
    for r in rows(p/'stress.csv'):
        x=(key(r),r['rule'],r['transform'])
        assert x not in runs and int(r['joint'])<=int(r['matched'])<=int(r['reported'])
        runs[x]=r
    for r in rows(p/'reference_switch.csv'):
        assert key(r) not in ties
        ties[key(r)]=r
    for r in rows(prev/'results.csv'):
        if r['N']=='2' and r['method'] in ('MU','M','Norm','raw','Wjoint') and r['seed'] in ('276101','276102'):
            metrics[key(r)]=r
assert len(ties)==2160 and len(runs)==len(ties)*8 and len(metrics)==1440
assert len(inputs)==len({r['Y'] for r in inputs})==1728
assert len({r['innovation'] for r in inputs})==432
arms=('raw','Wjoint','MU','M','Norm')
cases=list(dict.fromkeys(x[0] for x in ties))
assert len(cases)==6
for k,v in ties.items():
    for mode in ('legacy','ties'):
        ref=runs[k,mode,'base'];f=num(ref['joint_f1'])
        assert f==num(v[mode+'_'+mode])
        for how in ['base','decimal','binary','probe']:
            r=runs[k,mode,how]
            assert int(r['f1_changed'])==int(abs(num(r['joint_f1'])-f)>1e-10)
            assert abs(num(r['delta_pp'])-100*(num(r['joint_f1'])-f))<1e-8
            if how=='base':assert not any(int(r[z]) for z in ('chain_changed','representative_changed','f1_changed'))
    if k in metrics:
        old0=metrics[k]
        a=runs[k,'legacy','base'];same=int(v['digest']==old0['digest'])
        delta=num(a['joint_f1'])-num(old0['joint_f1'])
        if same:assert abs(delta)<1.e-9
        source.append(dict(zip(keys,k),identical=same,delta_pp=100*delta,changed=int(abs(delta)>1e-10)))
    if k[2]=='W':
        prior=ties[k[:-1]+('MU',)]
        if k[-1] in ('M','Norm'):assert v['digest']==prior['digest']
save(out/'controls.json',controls)
tab(out/'previous.csv',source)
for phase,seeds in [('A',['276101']),('B',['276102']),('AB',['276101','276102']),('C',['276201'])]:
    for band in ['color','W']:
        if phase in ('A','B') and band=='W':continue
        for arm in arms:
            g=[k for k in ties if k[1] in seeds and (k[2]=='W')==(band=='W') and k[-1]==arm]
            assert len(g)==len(seeds)*6*3*2*(1 if band=='W' else 3)
            p=dict(phase=phase,band=band,method=arm,n=len(g))
            cols=['legacy_legacy','legacy_ties','ties_legacy','ties_ties']
            tmp=means([ties[k] for k in g],cols)
            row=dict(p,**tmp)
            row.update(n_changed=sum(abs(num(ties[k]['legacy_legacy'])-num(ties[k]['ties_ties']))>1e-10 for k in g),
                      even=sum(int(ties[k]['even']) for k in g),different=sum(int(ties[k]['unequal_count']) for k in g),
                      ref_changed=sum(int(ties[k]['different_ref']) for k in g))
            for mode in ('legacy','ties'):
                a=[runs[k,mode,'base'] for k in g]
                row.update({mode+'_'+s:z for s,z in means(a,['soft_f1','extra','reported','f1','joint','refs','mac','dzpp']).items()})
                for transform in ('binary','decimal','probe'):
                    r=[runs[k,mode,transform] for k in g]
                    flags=('chain_changed','representative_changed','chosen_changed','reported_order_changed','n_changed','decision_changed','f1_changed')
                    c={s:sum(int(t[s]) for t in r) for s in flags}
                    def altered(x):return int(x['f1_changed'])
                    denom=[x for x in r if altered(x)]
                    tall.append(dict(p,rule=mode,transform=transform,**c,
                         aligned_swaps=sum(int(x['representative_changed']) for x in denom),
                         other_chain=sum(int(x['chain_changed']) for x in denom),
                         same_selection=sum(not int(x['chain_changed']) and not int(x['representative_changed']) for x in denom),
                         measured=max(num(x['measured']) for x in r),mean_abs=float(np.mean([abs(num(x['delta_pp'])) for x in r])),
                         max_abs=max(abs(num(x['delta_pp'])) for x in r)))
            if phase=='AB':
                ss=[x for x in source if x['method']==arm and (x['spectrum']=='W')==(band=='W')]
                assert len(ss)==len(g)
                row['same_hash']=sum(x['identical'] for x in ss);row['replay_events']=sum(x['changed'] for x in ss)
            else:row.update(same_hash=None,replay_events=None)
            # Balanced leave-out and added-noise strata; no independent specimen claim.
            for cs in cases:
                h=[k for k in g if k[0]==cs]
                assert len(h)*6==len(g)
                source0=dict(p,case=cs,**means([ties[k] for k in h],cols))
                source0['n']=len(h)
                source0.update(means([runs[k,'ties','base'] for k in h],['extra','joint','soft_f1']))
                casewise.append(source0)
            reading.append(row)
tab(out/'robustness.csv',tall);tab(out/'f1.csv',reading);tab(out/'by_config.csv',casewise)
# Plot one locked secondary dataset, no counting of the same records across phases.
fig,axes=plt.subplots(1,2,figsize=(11.5,4.65),sharey=True)
for ax,t,name in zip(axes,('decimal','probe'),('Uniform scaling by 1.0000001','Complex perturbation at 1e-7')):
    for p,mode,c,l in [(-1,'legacy','#aa542c','Original'),(1,'ties','#176783','Explicit tie handling')]:
        block=[r for r in tall if r['phase']=='C' and r['band']=='color' and r['transform']==t and r['rule']==mode]
        bars=ax.bar(np.arange(5)+p*.184,[r['f1_changed'] for r in block],width=.36,label=l,color=c)
        ax.bar_label(bars,padding=3,fontsize=9)
    ax.set_title(name,loc='left',weight='bold');ax.set_xticks(np.arange(5),['Raw','Wiener','MU','M','Norm'])
    ax.set_axisbelow(True);ax.grid(axis='y',alpha=.2)
    ax.spines[['right','top']].set_visible(False)
axes[0].set_ylabel('Folds with a change in joint F1 (out of 108)')
axes[0].set_ylim(0,1.25*max([5]+[r['f1_changed'] for r in tall if r['phase']=='C' and r['band']=='color']))
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',frameon=False,ncol=2)
fig.tight_layout(rect=[0,.1,1,.99]);fig.savefig(out/'sensitivity.png',dpi=150);plt.close(fig)
z.update(legacy_checks=len(ties),stress=len(runs),replay=len(source),program=sha(Path(__file__)),
          additional=sha(D/'vecrepeat/OK.json'),tally=len(tall),seed_C=276201)
write_ok(out,**z)

"""Aggregate D diagnostics. No predictor selection or fitting in this program."""
from summaries_xh import *
from scipy.stats import rankdata

def contrasts(t,out):
    z=groups(t[t.dataset=='sim'])
    cols=['f1','freq_f1','soft','weak_joint','near_both','extra','amp_missed1','P','J','shape','df','dz','forecast','fit_frf']
    deltas=[]
    for (band,level),u in z.groupby(['band','level']):
        parents=u.groupby(['batch','cell','uid','method','stage'])[cols].mean().unstack(['method','stage'])
        labels=(parents.index.get_level_values('cell').to_numpy()+100*(parents.index.get_level_values('batch')=='L'))
        assert len(labels)==96 and len(set(labels))==16
        for a in arms:
            for stage in stages:
                pa=parents.xs((a,stage),level=['method','stage'],axis=1)
                for b,ref in sorted(set([(a,'base'),('raw','base'),('Wjoint','base'),('MU',stage)])):
                    if a==b and stage==ref:continue
                    pb=parents.xs((b,ref),level=['method','stage'],axis=1)
                    for s in diffs(pa-pb,cols,labels):
                        deltas.append(dict(band=band,level=level,method=a,stage=stage,other=b,control=ref,**s))
    csvout(out,'paired_sim',deltas)

def diagnostic(single,pool,out):
    # Totals describe repeated decisions. AUC is descriptive and conditioned on nominations.
    att=[];more=[]
    for data,t in single.groupby('dataset'):
        for band,u in [('W',t[t.spectrum=='W']),('color',t[t.spectrum!='W'])]:
            for (method,level),ss in groups(u,all_spec=False).groupby(['method','level']):
                for rule in ['D','DK','locD','locDK']:
                    h=ss[rule].to_numpy()
                    good=ss.joint.to_numpy().astype(bool)
                    paired=ss.matched.to_numpy().astype(bool)
                    row=dict(dataset=data,band=band,level=level,method=method,rule=rule,n=len(h))
                    for typ,g in [('joint',good),('paired',paired)]:
                        n=g.sum()
                        if 0<n<len(h):
                            row['auc_'+typ]=(rankdata(h)[g].sum()-n*(n+1)/2)/(n*(len(h)-n))
                    for key,sel in [('right',good),('wrong',~good),('shape_fail',paired&~good),('unpaired',~paired),('weak',ss.weak==1)]:
                        row[key+'_n']=int(sel.sum())
                        row[key+'_yes']=int(np.sum(h[sel]>0))
                        row[key+'_rate']=float(np.mean(h[sel]>0)) if sel.sum() else None
                    att.append(row)
    for data,t in pool.groupby('dataset'):
        for band,u in [('W',t[t.spectrum=='W']),('color',t[t.spectrum!='W'])]:
            for (method,level),s in groups(u,all_spec=False).groupby(['method','level']):
                for change in ['D','DK']:
                    eligible=s.n_dir>0
                    keep=s[change+'_support']>0
                    remove=eligible&~keep
                    both=s.n_dir==2
                    j=s.joint>0
                    more.append(dict(dataset=data,method=method,level=level,band=band,stage=change,n=len(s),
                         no_link=int((~eligible).sum()),two_links=int(both.sum()),one_link=int((s.n_dir==1).sum()),
                         opposed=int((both&(s[change+'_support']==1)).sum()),joint=int(j.sum()),
                         cut=int(remove.sum()),cut_good=int((remove&j).sum()),cut_bad=int((remove&~j).sum()),
                         held_bad=int((~remove&~j).sum()),no_link_bad=int((~eligible&~j).sum()),two_pos=int((s[change+'_support']==2).sum()),
                         linked_neg_rate=remove.sum()/eligible.sum() if eligible.sum() else None))
    csvout(out,'single_support',att)
    csvout(out,'removal',more)
def gates(t,out):
    d=t[(t.dataset=='field')&(t.level=='5')].copy()
    ref=d[(d.method=='raw')&(d.stage=='base')].set_index(['area','band']).f1
    d['delta_raw']=d.f1-[ref.loc[ar,b] for ar,b in zip(d.area,d.band)]
    d['ge_raw']=d.delta_raw>=0
    w=d.pivot(index=['area','method','stage'],columns='band',values='delta_raw').reset_index()
    w['necessary_both']=(w.W>=0)&(w.color>=0)
    w['all_spectra']=(w[['W','Mx','R','X']]>=0).all(axis=1)
    csvout(out,'gates5',w)
def by_view(s,out):
    # Compare changes at the level of the same parent and measurement, not post-selection groups.
    keys=['dataset','case','uid','batch','holdout','db','spectrum','method']
    idx=s.set_index(keys+['stage']).sort_index()
    assert idx.index.is_unique
    b=idx.xs('base',level='stage')
    zz=[]
    for k in ['D','DK']:
        e=idx.xs(k,level='stage')
        assert e.index.equals(b.index)
        q=e[['drop','lost','won','n_link','P','R']].copy()
        q['f1_change']=e.f1-b.f1
        q['predict_change']=e.forecast-b.forecast
        q['no_support']=b.P-b.n_link
        q['prune_and_gain']=((q['drop']>0)&(q.f1_change>0)).astype(int)
        q['prune_and_loss']=((q['drop']>0)&(q.f1_change<0)).astype(int)
        q['mismatch']=((q.f1_change<0)&(q.predict_change<0)).astype(int)
        q['pruned']=(q['drop']>0).astype(int)
        q['mask_moved']=((e.lost+e.won)>0).astype(int)
        assert (b.P-e.P==e['drop']).all() and (e.J-b.J==e.won-e.lost).all()
        zz.append(q.assign(stage=k).reset_index())
    a=groups(pd.concat(zz))
    v=a.groupby(['dataset','level','band','method','stage'])
    agg=v[['pruned','prune_and_gain','prune_and_loss','mismatch','mask_moved','drop','lost','won','R']].sum()
    agg['n']=v.size()
    agg['mean_delta_f1']=v.f1_change.mean()
    agg['mean_delta_forecast']=v.predict_change.mean()
    csvout(out,'change',agg.reset_index())
def figures(t,s,out):
    a=t[(t.area=='all')&(t.band=='color')].set_index(['dataset','level','method','stage'])
    fig,axes=plt.subplots(2,2,figsize=(10,6.4),layout='constrained')
    for ax,data,db in zip(axes.flat,['sim','sim','field','field'],['0','5','0','5']):
        u=a.xs((data,db),level=['dataset','level'])
        x=np.arange(4)
        for k,stage in enumerate(stages):
            xx=x+.22*(k-1)
            yy=[u.loc[(m,stage),'f1']*100 for m in arms]
            bars=ax.bar(xx,yy,.205,color=['#376299','#17958e','#e69042'][k],label=['No pruning','D','D (inverse CSD)'][k])
        ax.axhline(u.loc[('raw','base'),'f1']*100,color='#333333',ls='--',lw=1)
        ax.set(xticks=x,xticklabels=arms,ylim=(0,100 if data=='sim' else 61),ylabel='Joint F1 (%)')
        ax.set_title(('Known system' if data=='sim' else 'Truss repeatability')+' / '+db+' dB',loc='left',weight='bold')
    axes[0,0].legend(fontsize=8,frameon=False,ncol=3,loc='upper left')
    fig.suptitle('Cross-hit selection on the same two fitting impacts  |  colored noise',weight='bold')
    saveplot(out,'cross_impact',fig)
    fam=['M1','M3','M4','M2-M5','M3-M4','M3-M5','nonM4','all']
    fig,axs=plt.subplots(1,2,figsize=(12,5.1),layout='constrained',sharey=True)
    for ax,band in zip(axs,['W','color']):
        data=t[(t.dataset=='field')&(t.band==band)&(t.level=='5')].set_index(['area','method','stage'])
        y=np.arange(len(fam))
        for j,m in enumerate(arms):
            base=np.array([data.loc[(k,m,'base'),'f1'] for k in fam])*100
            revised=np.array([data.loc[(k,m,'D'),'f1'] for k in fam])*100
            yy=y+.16*(j-1.5)
            ax.hlines(yy,base,revised,colors[j],lw=1.5)
            ax.scatter(base,yy,s=21,color=colors[j],label=m)
            ax.scatter(revised,yy,s=29,facecolors='none',edgecolors=colors[j])
        ax.grid(axis='x',alpha=.16)
        ax.set(xlabel='Joint F1 (%)',yticks=y,yticklabels=fam)
        ax.set_title('White' if band=='W' else 'Three colored spectra',weight='bold')
    axs[0].invert_yaxis()
    axs[0].legend(ncol=4,loc='lower center',bbox_to_anchor=(.5,-.27),frameon=False)
    fig.suptitle('Truss at 5 dB  |  filled = original table, open = cross-hit D',weight='bold')
    saveplot(out,'conditions5',fig)
def run(part):
    out=D/part
    source,meta=manifest('J')
    t=shards('J','scores');s=shards('J','single');u=shards('J','pooled')
    ids=shards('J','keys');phy=shards('J','systems')
    assert len(t)==14400 and phy.clean.nunique()==phy.eigen.nunique()==96 and ids.innovation.nunique()*4==len(ids)
    assert len(set(ids.Y))==len(ids)
    assert not s.dfull.sum() and not s.domit.sum()
    assert t.f1.notna().all()
    assert t['defect'].max()==0 and max(abs(t.f1-2*t.J/(t.R+t.P)))<1e-9
    mask=t.spectrum=='W'
    left=t[mask&(t.method=='M')].reset_index(drop=True)
    right=t[mask&(t.method=='MU')].reset_index(drop=True)
    for k in ['J','P','drop','f1','forecast']:assert np.allclose(left[k],right[k])
    z=scores_table(t)
    csvout(out,'scores',z)
    csvout(out,'overview',z[(z.area.isin(['all','M4','nonM4']))&z.band.isin(['W','color'])])
    print('validated',len(t),len(s),len(u),len(ids),flush=True)
    diagnostic(s,u,out);contrasts(t,out);by_view(t,out);gates(z,out)
    figures(z,s,out)
    finish(out,matrices=source,sim_parents=96,field_setups=6,scores=len(t),single=len(s),pooled=len(u),
           nfe=sum(g['nfe'] for g in meta),stimuli=len(ids),bootstrap=4000,seed=281401,
           max_regression_diff=max(z['controls']['regr'] for z in meta),max_D_noise_test=max(z['controls']['noise_closure'] for z in meta))
if __name__=='__main__':run(sys.argv[1])

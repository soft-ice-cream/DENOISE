"""Post hoc explanatory summaries. No estimation of model parameters, thresholds or new signals."""
from summaries_xh import *
from scipy.stats import spearmanr
def main(name):
    out=D/name
    meta=get(D/'xhwstat/OK.json')
    hashes,old=manifest('H')
    assert all(meta['inputs'][k]==v for k,v in hashes.items())
    x=shards('H','domain');x=x[x['view']==0].copy()
    z=shards('H','branches')
    axes=['dataset','uid','case','cell']
    variables=['tail10','tail25','first128','peak_index','inband','crest','xrms03','input_max03']
    covariates=x.groupby(axes+['db'])[variables].median()
    y=z.groupby(axes+['db','method'])[['f1','P','J','pred','frf','rejected']].mean().unstack('method')
    assert y.index.equals(covariates.index)
    terms=covariates.copy()
    for end,start in [('I','C'),('MI','MC'),('MU','U'),('MU','Wjoint')]:
        for val in ['f1','P','J','pred','frf','rejected']:
            terms[end+'_'+start+'_'+val]=y[val][end]-y[val][start]
    for t in ['raw','Wjoint','C','MC','MI','U','MU']:terms[t]=y['f1'][t]
    csvout(out,'parent_db',terms.reset_index())
    both=terms.groupby(level=axes).mean().reset_index()
    csvout(out,'parent',both)
    a=both[both.dataset=='sim'];b=both[both.dataset=='field']
    assert len(b)==6 and len(a)==144 and (a.groupby('cell').size()==18).all()
    rows=[];items=[]
    cols=['MI_MC_f1','MI_MC_P','MI_MC_J','MI_MC_rejected','MI_MC_pred','MI_MC_frf','I_C_f1','MU_U_f1','MU_Wjoint_f1']
    def cube(table,k,cat):
        pts=table.sort_values([k,'uid']);n=len(pts)//2
        w=dict(key=k,cell=cat,n=len(table),xlo=pts.iloc[:n][k].mean(),xhi=pts.iloc[n:][k].mean(),
               boundary_tie=int(pts.iloc[n-1][k]==pts.iloc[n][k]))
        for c in cols:
            w['lo_'+c]=pts.iloc[:n][c].mean()
            w['hi_'+c]=pts.iloc[n:][c].mean()
            w['diff_'+c]=w['hi_'+c]-w['lo_'+c]
            w['r_'+c]=spearmanr(pts[k],pts[c]).statistic if pts[c].nunique()>1 else None
        rows.append(w)
    for k in variables:
        low,high=b[k].min(),b[k].max()
        u=a[k].between(low,high)
        row=dict(key=k,min_field=low,max_field=high,min_sim=a[k].min(),max_sim=a[k].max(),
            median_sim=a[k].median(),median_field=b[k].median(),in_range=int(u.sum()),
            below_field=int((a[k]<low).sum()),above_field=int((a[k]>high).sum()))
        for name,t in [('same_range',a[u]),('sim',a),('field',b)]:
            for c in cols:row[name+'_'+c]=t[c].mean() if len(t)>0 else None
        items.append(row)
        cube(a,k,'pooled')
        for j,sub in a.groupby('cell'):cube(sub,k,str(j))
    csvout(out,'range',items)
    cross=pd.DataFrame(rows)
    csvout(out,'split_by_cell',cross)
    q=cross[cross.cell!='pooled']
    summ=q.groupby('key').mean(numeric_only=True)
    summ['negative_cells']=q.groupby('key').diff_MI_MC_f1.agg(lambda s:(s<0).sum())
    csvout(out,'split',summ.reset_index())
    # Static within/outside window comparison. Identical parents, spectra and recorded observations.
    f=D/'xhwstat/local_snr_power.csv'
    assert sha(f)==meta['files'][f.name]
    t=pd.read_csv(f)
    u=t[(t.band=='color')&(t.level=='all')&(t['view']=='all')]
    key=['power_group','snr_group']
    p=u.set_index(key+['weak'])[['n','gain_real','q_gain','a_gain','err_ratio','phase','signal_gain_mu','signal_gain_m']]
    inside=p.xs(1,level='weak').add_prefix('in_')
    outside=p.xs(0,level='weak').add_prefix('out_')
    t=inside.join(outside,how='outer');assert len(t)==12 and not t.isna().any().any()
    t['diff']=t.in_gain_real-t.out_gain_real
    csvout(out,'windows',t.reset_index())
    fig,ax=plt.subplots(1,2,figsize=(12.3,4.7),layout='constrained',sharey=True)
    for i,(k,lab) in enumerate([('tail10','Energy in last 10% of window (%)'),('input_max03','Absolute noisy peak at 0.03')]):
        fac=100 if i==0 else 1
        for g,label,col,size,marker in [(a,'12-DOF, per system','#127b83',18,'o'),(b,'IPPT, per configuration','#c24e27',54,'D')]:
            ax[i].scatter(g[k]*fac,100*g.MI_MC_f1,s=size,c=col,alpha=.78,marker=marker,label=label)
        if not i:ax[i].set_xscale('log')
        ax[i].axhline(0,lw=1,color='#495966')
        ax[i].grid(axis='y',lw=.6,alpha=.25)
        ax[i].set_xlabel(lab)
    ax[0].set_ylabel('Change in joint F1, MI minus MC (pp)')
    ax[0].legend(loc='upper left',fontsize=9,frameon=False)
    fig.suptitle('White noise  |  Median input descriptors and the physical input head',weight='bold')
    saveplot(out,'overlap',fig)
    finish(out,nfe=0,source=sha(D/'xhwstat/OK.json'),parents=len(a),settings=len(b),H=hashes)
if __name__=='__main__':main(sys.argv[1])

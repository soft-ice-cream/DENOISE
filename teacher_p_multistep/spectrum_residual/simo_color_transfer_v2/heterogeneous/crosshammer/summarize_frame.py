from summarize_pairs import *
def main(name):
    d=D/'xhframe';meta=checked(d)
    h=load(d,'scores');u=load(d,'single');pool=load(d,'pooled');baseline=load(d,'branches');x=load(d,'domain')
    src=load(d,'source')
    out=D/name
    assert len(src)==meta['cases'] and h['defect'].max()==0
    assert (h.R>0).all() and h.f1.notna().all()
    for arm in ('Wjoint','raw','MU'):
        ix=['case','batch','db','holdout']
        ab=h[(h.spectrum=='W')&(h.stage=='base')&(h.method==arm)].set_index(ix).sort_index()
        ac=baseline[baseline.method==arm].set_index(ix).sort_index()
        assert ab.index.equals(ac.index) and (ab.J==ac.J).all() and (ab.P==ac.P).all()
    m=scores_table(h)
    csvout(out,'scores',m)
    csvout(out,'overview',m[m.area.isin(['all','D1','D2','D3','U'])&m.band.isin(['W','color'])])
    white=baseline[baseline.spectrum=='W']
    b=scores_table(white)
    csvout(out,'white',b[(b.area.isin(['all','D1','D2','D3','U']))])
    z=baseline[baseline.spectrum=='native']
    csvout(out,'replication',z)
    csvout(out,'native_summary',z.groupby(['state'])[['f1','R','P','J','df','dz','shape','frf']].mean().reset_index())
    diagnostic(u,pool,out);by_view(h,out)
    grp=['state','position']
    q=[]
    metrics=['tail10','tail25','peak_index','xrms03','xmax03','input_max03','sig_db','inband','crest','spike','first32']
    for key,t in [('all',x),*list(x.groupby('state'))]:
        for db,sub in [('all',t),*list(t.groupby('db'))]:
            for k in metrics:
                r=sub[k]
                q.append(dict(area=key,db=db,metric=k,median=r.median(),mean=r.mean(),p10=r.quantile(.1),p90=r.quantile(.9)))
    csvout(out,'profile',q)
    values=h[(h.spectrum!='W')&(h.stage=='base')].groupby(grp+['db','method']).f1.mean().unstack('method')
    fig,axs=plt.subplots(1,2,figsize=(12.8,6),layout='constrained',sharey=True)
    for ax,db in zip(axs,[0,5]):
        for i,arm in enumerate(arms):
            s=values.xs(db,level='db')
            y=np.arange(len(s))
            ax.scatter(s[arm]*100,y+.15*(i-1.5),label=arm,color=colors[i],s=24)
        ax.set(yticks=y,yticklabels=[f'{g}  /  {n}' for g,n in s.index],xlabel='12-output joint F1 (%)',xlim=(0,100))
        ax.set_title(f'{db} dB added noise',weight='bold',loc='left')
        ax.grid(alpha=.2)
    axs[0].invert_yaxis();axs[1].legend(ncol=4,fontsize=9,loc='lower center',bbox_to_anchor=(.5,-.21),frameon=False)
    fig.suptitle('IIT Mandi frame  |  4 s, colored noise, original pole selection',weight='bold')
    saveplot(out,'frame',fig)
    finish(out,source=sha(d/'OK.json'),cases=len(src),nfe=0,scores=len(h),full_deficient=int(u.dfull.sum()),omit_deficient=int(u.domit.sum()),
           native=float(z.f1.mean()),native_chains=int(z.R.sum()))
if __name__=='__main__':main(sys.argv[1])

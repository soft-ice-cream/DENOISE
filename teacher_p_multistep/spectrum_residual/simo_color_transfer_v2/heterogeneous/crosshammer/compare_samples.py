"""Published results only. Compare the two native records without fitting to either specimen."""
from summaries_xh import *
def main(name):
    out=D/name
    proof=checked(D/'xhverify')
    deps={k:sha(D/k/'OK.json') for k in ['xhverify','xhoverlap','xhtail']}
    for item,row in proof['records'].items():
        assert sha(D/item/'OK.json')==row['sha']
        checked(D/item)
    for x in ['xhoverlap','xhtail']:checked(D/x)
    assert get(D/'xhoverlap/OK.json')['source']==proof['records']['xhwstat']['sha']
    f=D/'xhframe'
    fields=shards('J','modes')
    frames=load(f,'modes')
    r=shards('H','domain')
    truss=r[(r.dataset=='field')&(r['view']==0)].copy()
    other=load(f,'domain');other['drive']=other.position
    units=[];cond=[];impulse=[]
    def describe(kind,group,k,data):
        x=np.asarray(data)
        assert np.isfinite(x).all()
        lo,med,hi=np.quantile(x,[.1,.5,.9])
        cond.append(dict(dataset=kind,area=group,field=k,n=len(data),q10=lo,med=med,q90=hi,mean=x.mean()))
    masks=load(f,'source').set_index('uid')
    for ds,s,a,length in [('field',fields[fields.dataset=='field'],truss,.25),('frame',frames,other,4)]:
        # Each reference table is independent of variants and added noise by construction.
        ix=['uid','case','holdout','ref']
        check=s.groupby(ix)[['fd','zeta']].nunique()
        assert (check==1).all().all()
        clean=s.drop_duplicates(ix)[ix+['fd','zeta']].copy()
        clean['dataset']=ds
        clean['decay']=2*np.pi*clean.fd*clean.zeta/np.sqrt(1-clean.zeta**2)
        clean['alphaT']=length*clean.decay
        clean['time_constant']=1/clean.decay
        units.append(clean)
        bits=a[(a.db==0)&(a.batch==('T' if ds=='field' else 'J'))].copy()
        orig=bits.rms*bits.original_sd/.03
        bits['energy']=2048*orig**2
        assert len(bits)==(216 if ds=='field' else 576)
        for k,w in bits.groupby(['case','uid','drive','rep']):
            weight=w.energy.to_numpy()
            nc=3 if ds=='field' else 12
            assert len(w)==nc
            nb=261 if ds=='field' else int(masks.loc[k[1],'bins'])
            # At 0 dB under flat added PSD the signal energy on the selected
            # positive bins equals 2 * n_bins * n_sensors * SD**2 by definition.
            assert w.original_sd.nunique()==1
            share=2*nb*nc*w.original_sd.iloc[0]**2/weight.sum()
            assert 0<share<=1.0000001
            if ds=='field':assert abs(share-np.average(w.inband,weights=weight))<1.e-8
            impulse.append(dict(dataset=ds,case=k[0],uid=k[1],drive=k[2],rep=k[3],channels=nc,bins=nb,
                share=share,energy=weight.sum(),tail10=np.average(w.tail10,weights=weight),tail25=np.average(w.tail25,weights=weight)))
        for label,q in [('all',clean),*list(clean.groupby('case'))]:
            for v in ['fd','zeta','decay','alphaT','time_constant']:describe(ds,label,v,q[v])
            t=bits if label=='all' else bits[bits['case']==label]
            for v in ['tail10','tail25','crest','peak_index']:describe(ds,label,v,t[v])
    csvout(out,'pole_table',pd.concat(units,ignore_index=True))
    pulse=pd.DataFrame(impulse);csvout(out,'hit',pulse)
    for ds,s in pulse.groupby('dataset'):
        for nm,q in [('all',s),*list(s.groupby('case'))]:
            for v in ['tail10','tail25','share','bins']:
                describe(ds,nm,'hit_'+v,q[v])
                w=np.average(q[v],weights=q.energy)
                cond[-1].update(by_energy=w)
    csvout(out,'observed',cond)
    # Summarize actual band SNR only when the field is provided in the existing record.
    ns=[]
    for q in [shards('J','keys'),load(f,'keys')]:
        for (k,j,sk),g in q.groupby(['dataset','db','spectrum']):
            row=dict(dataset=k,level=j,spectrum=sk,n=len(g))
            if 'band' in g and g.band.notna().all():
                nums=np.quantile(g.band,[.1,.5,.9])
                row.update(q10=nums[0],med=nums[1],q90=nums[2])
            ns.append(row)
    csvout(out,'noise',ns)
    contrasts=[];cases=[]
    for task in ['xhpstat','xhfstat']:
        t=pd.read_csv(D/task/'scores.csv')
        z=t[t.area=='all']
        for (ds,level,band),rows in z.groupby(['dataset','level','band']):
            def one(method,stage):
                q=rows[(rows.method==method)&(rows.stage==stage)]
                assert len(q)==1
                return q.iloc[0]
            rec=dict(dataset=ds,band=band,level=level)
            for method,stage in [('raw','base'),('Wjoint','base'),('MU','base'),('M','base'),('M','D'),('M','DK')]:
                row=one(method,stage);key=method if stage=='base' else method+'_'+stage
                rec[key]=row.f1
                rec[key+'_hits']=row.J_sum;rec[key+'_reports']=row.P_sum
                rec[key+'_frf']=row.raw_frf;rec[key+'_forecast']=row.forecast
            rec.update(M_less_MU=rec['M']-rec['MU'],M_less_Wjoint=rec['M']-rec['Wjoint'],
               M_less_raw=rec['M']-rec['raw'],D_less_M=rec['M_D']-rec['M'])
            contrasts.append(rec)
    csvout(out,'spectrum',contrasts)
    for s in [shards('J','scores'),load(f,'scores')]:
        ds=groups(s[s.dataset!='sim'])
        values=ds.groupby(['dataset','case','band','level','method','stage']).f1.mean().unstack(['method','stage'])
        for idx,q in values.iterrows():
            w=dict(zip(['dataset','case','band','level'],idx))
            a=q[('M','base')]
            cases.append(dict(w,M=a,MU=q[('MU','base')],raw=q[('raw','base')],Wjoint=q[('Wjoint','base')],M_D=q[('M','D')],
                M_less_MU=a-q[('MU','base')],M_less_raw=a-q[('raw','base')],M_less_Wjoint=a-q[('Wjoint','base')],
                D_less_M=q[('M','D')]-a))
    by=pd.DataFrame(cases);csvout(out,'layout',by)
    t=by.groupby(['dataset','band','level'])[['raw','Wjoint','MU','M','M_D']].mean()
    for d in contrasts:
        if d['dataset']!='sim':
            row=t.loc[d['dataset'],d['band'],str(d['level'])]
            assert all(abs(row[k]-d[k])<1e-8 for k in row.index)
    fig,axes=plt.subplots(1,2,layout='constrained',figsize=(10.8,4.7))
    for ax,db in zip(axes,['0','5']):
        z=by[(by.band=='color')&(by.level==db)]
        for label,color,key in [('Truss','#ae411d','field'),('Frame','#277491','frame')]:
            sel=z[z.dataset==key]
            ax.scatter(sel.M_less_raw*100,sel.M_less_Wjoint*100,c=color,label=label,s=39,alpha=.9)
        ax.axhline(0,color='#777',lw=.9);ax.axvline(0,color='#777',lw=.9)
        ax.set(xlabel='M minus raw (pp)',xlim=(-30,45),ylim=(-35,37))
        ax.set_title(db+' dB added colored noise',weight='bold',loc='left')
        ax.grid(alpha=.18)
    axes[0].set_ylabel('M minus Wjoint (pp)');axes[1].legend(loc='upper left',frameon=False)
    fig.suptitle('Joint F1 difference by configuration or frame state and impact location',weight='bold')
    saveplot(out,'spatial_cases',fig)
    finish(out,manifests=deps,nfe=0,before=len(pulse),native_poles=len(pd.concat(units)),groups=len(by))
if __name__=='__main__':main(sys.argv[1])

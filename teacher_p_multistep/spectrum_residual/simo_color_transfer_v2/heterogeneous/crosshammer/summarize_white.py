"""Reconstruct the earlier score gaps. Separate table changes, waveform effects and paired weak-pole increments."""
from summaries_xh import *

def prof(out,signals):
    actual=load(D/'xhdomain','training_profile')
    metrics=['tail10','tail25','first32','first128','peak_index','crest','inband','template','low','high','centroid','xrms03','xmax03',
           'input_rms','input_max','input_max03','input_q50','input_q95','input_q99','input_q999','spike','peak_vs_body','max_vs_signal','sig_db']
    rows=[];bycase=[]
    ref=actual[actual.source=='P_law']
    thresholds={k:np.quantile(ref[k],[.01,.1,.9,.99]) for k in metrics}
    def one(key,x,li):
        for k in metrics:
            a=x[k].to_numpy()
            if not len(a):continue
            q=np.quantile(a,[.01,.1,.5,.9,.99])
            lo,qu,qw,hi=thresholds[k]
            li.append(dict(key,n=len(a),metric=k,mean=a.mean(),p01=q[0],p10=q[1],median=q[2],p90=q[3],p99=q[4],
                     below1=np.mean(a<lo),below10=np.mean(a<qu),above90=np.mean(a>qw),above99=np.mean(a>hi)))
    for k,t in actual.groupby('source'):
        one(dict(source=k,view='native',level='all'),t,rows)
        one(dict(source=k,view='native',level='near03'),t[(t.sd>=.024)&(t.sd<=.0375)],rows)
    for k,t in signals.groupby('dataset'):
        for typ,a in [('native',t[t["view"]==0]),('rotated',t[t["view"]!=0])]:
            for db,u in [('all',a),('0',a[a.db==0]),('5',a[a.db==5])]:
                one(dict(source=k,view=typ,level=db),u,rows)
                if typ=='native' and k=='field':
                    for case,sel in u.groupby('case'):one(dict(case=case,level=db),sel,bycase)
    csvout(out,'domain_summary',rows);csvout(out,'tail_by_case',bycase)
    fig,axs=plt.subplots(1,3,figsize=(12.7,3.8),layout='constrained')
    for ax,metric,title in zip(axs,['tail10','xrms03','input_max03'],['Fraction in final 10%','Reference RMS at 0.03','Noisy maximum at 0.03']):
        for src,t,col in [('White training proxy',ref,'#738494'),('Correction training',actual[actual.source=='B_actual'],'#7f5a93'),
                           ('12-DOF',signals[(signals["view"]==0)&(signals.dataset=='sim')],'#147d79'),
                           ('Truss',signals[(signals["view"]==0)&(signals.dataset=='field')],'#d05627')]:
            z=np.sort(t[metric]);ax.plot(z,(1+np.arange(len(z)))/len(z),label=src,color=col,lw=1.85)
        ax.set_xscale('log');ax.set_ylim(0,1.02);ax.grid(axis='y',alpha=.17)
        if metric=='tail10':ax.set_xlim(1e-10,1)
        ax.set_title(title,loc='left',weight='bold')
    axs[0].set_ylabel('Cumulative fraction')
    axs[1].legend(frameon=False,fontsize=8,loc='upper left')
    saveplot(out,'domain',fig)
def white(out,t):
    assert len(t)==14*396 and all(x==396 for x in t.method.value_counts())
    gr=scores_table(t)
    csvout(out,'white_scores',gr)
    csvout(out,'white_main',gr[(gr.area.isin(['all','M4','nonM4']))])
    sums=t[t.dataset=='field'].groupby('method').f1.mean()
    assert abs(sums.MU-sums.Wjoint+.1821)<.00012 and abs(sums.MU-sums.raw+.053)<.0002
    root=where.parent/'residue'/'artifacts'
    crossed=[];hist={}
    for i in range(6):
        a=root/f'F{i:02d}';meta=get(a/'OK.json')
        hist[a.name]=sha(a/'OK.json')
        for b in 'TKQ':
            key=b+'_cross.csv.gz'
            assert sha(a/key)==meta['files'][key]
            u=pd.read_csv(a/key)
            crossed.append(u[(u.spectrum=='W')&(((u.method=='MU')&(u.base=='Wjoint'))|((u.method=='M')&(u.base=='raw')))])
    c=pd.concat(crossed,ignore_index=True)
    assert len(c)==396*2
    c['method']='MU'
    keys=['dataset','case','batch','uid','db','holdout']
    e=t.set_index(keys+['method']).sort_index()
    assert e.index.is_unique
    contrast=[]
    for a,b in [('MU','Wjoint'),('MU','raw'),('C','raw'),('I','C'),('U','I'),('U','raw'),('OU','U'),('MU','OU'),('MU','U'),
                ('GU','U'),('MU','GU'),('MC','C'),('MI','I'),('MU','MI'),('MI','MC'),('MC','raw'),('raw','Wjoint')]:
        u=e.xs(a,level='method');v=e.xs(b,level='method')
        assert u.index.equals(v.index) and (u.R==v.R).all()
        q=(u[['f1','soft','freq_f1','frf','pred','direct','J','P','paired','rejected','miss','unmatched','shape','df','dz']]-v[['f1','soft','freq_f1','frf','pred','direct','J','P','paired','rejected','miss','unmatched','shape','df','dz']])
        du=1/(u.P+u.R);dv=1/(v.P+v.R)
        q['denominator']=(u.J+v.J)*(du-dv)
        q['pair_count']=(du+dv)*q.paired
        q['mac_rejection']=-(du+dv)*q.rejected
        assert abs(q.f1-q.denominator-q.pair_count-q.mac_rejection).max()<1e-9
        if a=='MU' and b in ('Wjoint','raw'):
            z=c[c.base==b].set_index(keys).reindex(q.index)
            assert not z.f1_delta.isna().any() and abs(q.f1-z.f1_delta).max()<1e-8
            q['swap_table']=z.f1_catalog;q['swap_signal']=z.f1_response
            q['swap_soft_table']=z.soft_catalog;q['swap_soft_signal']=z.soft_response
        contrast.append(q.reset_index().assign(method=a,base=b))
    d=pd.concat(contrast,ignore_index=True);csvout(out,'white_paired',d)
    report=[]
    for ds,s in d.groupby('dataset'):
        for key,v in blocks(s.assign(cell=s.uid%8)):
            x=v.assign(level=v.db.astype(str))
            x=pd.concat([x,x.assign(level='all')])
            idx=['dataset','level','method','base']
            report.append(x.groupby(idx).mean(numeric_only=True).reset_index().assign(area=key))
    agg=pd.concat(report,ignore_index=True)
    csvout(out,'white_steps',agg)
    fig,ax=plt.subplots(1,2,figsize=(11,4.25),layout='constrained')
    order=['raw','Wjoint','C','I','U','OU','MU']
    for panel,group,title in zip(ax,['sim','field'],['Known systems','Truss repeatability']):
        for j,db in enumerate(['0','5']):
            z=gr[(gr.area=='all')&(gr.level==db)&(gr.dataset==group)].set_index('method')
            yy=z.loc[order,'f1']*100
            panel.bar(np.arange(len(order))-.18+.36*j,yy,.34,color=['#3f5d90','#13877b'][j],label=f'{db} dB')
        panel.grid(axis='y',alpha=.15)
        panel.set(xticks=np.arange(len(order)),xticklabels=order,ylim=(0,100 if group=='sim' else 66),ylabel='Joint F1 (%)')
        panel.set_title(title,weight='bold',loc='left')
    ax[1].legend(frameon=False,ncol=2)
    fig.suptitle('Fixed white-noise inputs  |  per sensor, odd symmetry, four orientations',weight='bold')
    saveplot(out,'white_stages',fig)
    return hist
def weak_poles(out,w):
    assert w.uid.nunique()==35
    assert w.q_round.max()<.0001
    assert max(w[w.spectrum=='W'].delta_abs.abs())==0
    # Equal weighting across modes within each parent and across noise conditions.
    summary=[];paired=[]
    ids=['uid','mode','fd','zeta','level','case','holdout','dataset','id','cell','near','db','spectrum','batch']
    cols=[k for k in w if k not in ids]
    w['compression_u']=np.maximum(-w.MU_amp,0.)
    w['compression_m']=np.maximum(-w.M_amp,0.)
    w['exaggeration_u']=np.maximum(w.MU_amp,0.)
    w['exaggeration_m']=np.maximum(w.M_amp,0.)
    w['neg_delta']=(w.delta_amp<0).astype(int)
    w['delta_neg']=w.compression_m-w.compression_u
    w['delta_pos']=w.exaggeration_m-w.exaggeration_u
    w['delta_increment']=w.M_inc-w.MU_inc
    w['delta_loc_inc']=w.M_local_inc-w.MU_local_inc
    w['delta_inc_phys']=w.M_inc_physical-w.MU_inc_physical
    w['delta_bkg']=w.M_background-w.MU_background
    assert (w.delta_abs-w.delta_pos-w.delta_neg).abs().max()<1e-9
    assert (w.delta_signed-w.delta_bkg-w.delta_inc_phys).abs().max()<1e-8
    cols+=[k for k in w if k not in cols and k not in ids]
    # Avoid the existing 'level' (peak strength dB) in the grouping function.
    for (band,lev),t in groups(w.rename(columns={'level':'weak_strength'})).groupby(['band','level']):
        mean=t.groupby(['batch','cell','uid'])[cols].mean()
        strata=(mean.index.get_level_values('batch')+mean.index.get_level_values('cell').astype(str)).to_numpy()
        rec=dict(band=band,level=lev,n=len(mean),modes=len(t[['uid','mode']].drop_duplicates()),
             orth_delta=t.orth_e.sum()/max(1.e-35,(t.local_delta**2).sum()),quad_delta=(t.common_e-t.common_inphase).sum()/max(1.e-35,(t.local_delta**2).sum()),
             orth_nominal=t.orth_e.sum()/t.nominal_e.sum(),mac_bin_weighted=t.mac_local.mean(),
             positive=int((mean.delta_abs>0).sum()),shrinking=int((mean.delta_amp<0).sum()),**mean.mean().to_dict())
        summary.append(rec)
        for z in diffs(mean,[u for u in cols if u.startswith('delta_') or '_left_' in u or '_right_' in u or u in ['M_inc','MU_inc','M_amp','MU_amp']],strata,281402):
            paired.append(dict(band=band,level=lev,**z))
    t=pd.DataFrame(summary)
    row=t.query("band=='color' and level=='all'").iloc[0]
    print('replayed weak abs',row.delta_abs,row.positive,flush=True)
    assert abs(row.delta_abs-.138255534107)<1e-8 and row.positive==34
    csvout(out,'weak_summary',summary);csvout(out,'weak_paired',paired)
    csvout(out,'weak_detail',w)
    fig,axs=plt.subplots(1,2,figsize=(11.5,4.5),layout='constrained')
    q=w[w.spectrum!='W'].groupby('uid')[['MU_amp','M_amp']].mean()
    bounds=[min(0,q.min().min())-.04,max(0,q.max().max())+.04]
    axs[0].plot(bounds,bounds,color='#81929e',ls='--')
    axs[0].axhline(0,color='grey',lw=.6);axs[0].axvline(0,color='grey',lw=.6)
    axs[0].scatter(q.MU_amp,q.M_amp,color='#006e80',s=28,alpha=.8)
    axs[0].set(xlabel='MU signed relative error',ylabel='M signed relative error')
    axs[0].set_title('One point per weak-bearing system',weight='bold',loc='left')
    key=['head','space','background','window','direct']
    labels=['Residual multiplier','Common gain','Off-target record','Local bins','Identity view']
    yy=np.arange(len(labels))
    for sign,j,title,col in [('left',-.18,'Named component','#006e80'),('right',.18,'Complement','#e07f36')]:
        axs[1].barh(yy+j,[100*row[k+'_'+sign+'_abs'] for k in key],.32,label=title,color=col)
    axs[1].axvline(0,color='black',lw=.7);axs[1].set_yticks(yy,labels);axs[1].invert_yaxis()
    axs[1].set_xlabel('Change in absolute relative error (pp)')
    axs[1].set_title('Five separate two-term decompositions',weight='bold',loc='left')
    axs[1].legend(frameon=False,fontsize=8)
    saveplot(out,'weak_terms',fig)
    return dict(n=int(len(w)),modes=int(row.modes),max_round=float(w.q_round.max()),error=float(row.delta_abs))

def curves(out,x):
    x=x.copy()
    key=['db','spectrum','view','tier','weak','power_group','snr_group','frequency']
    vals=[k for k in x if k not in key]
    # With identical per-projection units the same quadratic forms pool exactly.
    t=groups(x)
    t=pd.concat([t,t.assign(view='all')],ignore_index=True)
    h=t.groupby(['band','level','view','weak','tier','power_group','snr_group','frequency'],dropna=False)[vals].sum().reset_index()
    h['gain_real']=h.real/h.mu;h['gain_imag']=h.imag/h.mu
    h['gain']=np.hypot(h.real,h.imag)/h.mu
    h['power_transfer']=np.sqrt(h.m/h.mu)
    h['orthogonal']=np.maximum(0,(h.m-(h.real**2+h.imag**2)/h.mu)/h.mu)
    h['phase']=h.dphi/h.cross
    h['q_gain']=h.qreal/h.mu;h['a_gain']=h.areal/h.mu
    h['err_ratio']=h.err_m/h.err_u
    h['delta_relative']=np.sqrt(h.delta/h.mu)
    h['signal_gain_mu']=h.mu_coh/h.sig;h['signal_gain_m']=h.m_coh/h.sig
    h['psd']=h.noise/h.n
    h['true_dB']=10*np.log10(h.sig/h.noise)
    assert np.max(abs(h.gain_real-1-h.q_gain-h.a_gain))<5e-5
    assert np.max(abs(h[h.band=='W'].gain-1))<1e-8
    full=h[h.tier=='frequency'].copy()
    cells=h[h.tier=='stratum']
    csvout(out,'frequency_curves',full);csvout(out,'local_snr_power',cells)
    c=cells[(cells.level=='all')&(cells['view']=='all')]
    csvout(out,'strata',c)
    r=full[(full.level=='all')&(full['view']=='all')&(full.band=='color')].groupby('frequency')[vals].sum()
    fig,axs=plt.subplots(2,2,figsize=(12.3,7),layout='constrained')
    ax=axs[0,0]
    ax.plot(r.index,r.real/r.mu,color='#047e77',label='Re M / MU')
    ax.plot(r.index,r.qreal/r.mu+1,color='#ab5527',alpha=.86,label='1 + multiplier term')
    ax.plot(r.index,r.areal/r.mu+1,color='#5372b7',alpha=.85,label='1 + additive term')
    ax.axhline(1,color='#222',ls='--',lw=.7)
    ax.set(xlabel='Truss-grid frequency (Hz)',ylabel='In-phase gain')
    ax.set_title('All band bins in weak-bearing parents',loc='left',weight='bold')
    ax.legend(frameon=False,fontsize=8)
    ax=axs[0,1]
    ax.plot(r.index,r.dphi/r.cross,color='#813653')
    ax.set(ylabel='Power-product weighted |phase| (deg)',xlabel='Truss-grid frequency (Hz)')
    ax.set_title('Phase change in network views',weight='bold',loc='left')
    for j,metric in enumerate(['gain_real','err_ratio']):
        ax=axs[1,j]
        g=c[(c.weak==1)&(c.band=='color')].pivot(index='power_group',columns='snr_group',values=metric).reindex(index=range(3),columns=range(4))
        lo=np.nanmax(abs(g.to_numpy()-1))
        ax.imshow(g,cmap='RdBu_r',aspect='auto',vmin=1-lo,vmax=1+lo)
        for i in range(3):
            for q in range(4):
                v=g.iloc[i,q]
                ax.text(q,i,f'{v:.3f}' if np.isfinite(v) else 'n/a',ha='center',va='center',
                        color='white' if abs(v-1)>.64*lo else '#16222e')
        ax.set(yticks=range(3),yticklabels=['<0.5','0.5 to 2','>=2'],xticks=range(4),
               xticklabels=['<-10','-10 to 0','0 to 10','>=10'],ylabel='Normalized PSD',xlabel='Projected total signal / noise power (dB)')
        ax.set_title(['Weak windows: in-phase gain','Weak windows: M / MU spectral MSE'][j],weight='bold',loc='left')
    saveplot(out,'spectral_response',fig)
def main(name):
    out=D/name
    ins,v=manifest('H')
    dom=checked(D/'xhdomain')
    ins['xhdomain']=sha(D/'xhdomain/OK.json')
    rows=shards('H','branches')
    white_in=white(out,rows)
    prof(out,shards('H','domain'))
    st=weak_poles(out,shards('H','weak'))
    curves(out,shards('H','curves'))
    finish(out,inputs=ins,reference=white_in,weak=st,nfe=sum(t['bill'] for t in v),
         digests=sum(t['checked'] for t in v),differences=sum(t['mismatches'] for t in v),
         modal_repeats=sum(t['white_checked'] for t in v),
         max_closure={k:max(x['errors'].get(k,0) for x in v) for k in v[0]['errors']})
if __name__=='__main__':main(sys.argv[1])

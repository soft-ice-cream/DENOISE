from core import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.17,'figure.dpi':120})
def rows(file):return list(csv.DictReader((out/(file+'.csv')).open(encoding='utf8')))
fig=out/'FIGURES'
fig.mkdir(exist_ok=True)
def finish(name):
    plt.tight_layout()
    plt.savefig(fig/(name+'.png'),dpi=135,bbox_inches='tight')
    plt.close()
color={'clean':'#21736a','raw':'#6b788e','P1':'#874892','P4':'#2263af','C':'#d64821','est':'#028474','perm':'#82652b'}
def main():
    ds,_,_=templates()
    f,axes=plt.subplots(1,2,figsize=(10,3.6))
    for name,c in zip(['W','D-PSD','L-PSD','L-LF'],['#64748b','#bd541f','#167486','#8358a4']):
        ax=axes[0];ax.semilogx(freq[1:],10*np.log10(ds[name][1:]),label=name,color=c)
    ax.set(xlabel='Frequency (Hz)',ylabel='Normalized noise power (dB)',title='Noise profiles at equal total power')
    ax.legend(frameon=False)
    data=rows('SUMMARY')
    snrs=[0,5,10,15]
    def vals(arm,spec,k):
        return [float(next(r[k] for r in data if r['spec']==spec and r['arm']==arm and r['db']==str(s))) for s in snrs]
    for name,c in [('D-PSD','#bd541f'),('L-PSD','#167486')]:
        axes[1].plot(snrs,np.array(vals('C',name,'n_four'))/128,'o-',label=name,color=c)
    axes[1].set(xticks=snrs,xlabel='Nominal SNR (dB)',title='Fraction using all four steps',ylim=(0,1.05))
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].legend(frameon=False)
    finish('SPECTRA')
    f,axes=plt.subplots(2,3,figsize=(11,5.6),sharex=True)
    for i,name in enumerate(['D-PSD','L-PSD']):
        for ax,k,title in zip(axes[i],['f1','extras','frf'],['Modal F1','Extra poles per record','Relative complex FRF error']):
            for a in ['raw','P1','P4','C']:
                ax.plot(snrs,vals(a,name,k),'.-',color=color[a],label=a,lw=1.7)
            ax.set(title=title if i==0 else '',xticks=snrs,xlabel='SNR (dB)' if i else '')
            if k!='extras':ax.yaxis.set_major_formatter(PercentFormatter(1))
            if k=='f1':ax.set_ylabel(name)
    axes[0,1].legend(frameon=False,ncol=2)
    finish('PERFORMANCE')
    f,axes=plt.subplots(1,2,figsize=(10,3.7))
    hit=rows('PAIRED_HITS')
    for h,sg,c,label in [('01',1,'#007974','Gained'),('10',-1,'#ca502e','Lost')]:
        ar=[sg*sum(x['hit']==h and x['pid'].split('-')[1]==str(st) for x in hit) for st in range(1,5)]
        axes[0].barh(['Simple','Separated','Close','High count'],ar,color=c,label=label,height=.58)
    axes[0].axvline(0,color='#333',lw=.8);axes[0].set(title='P4-C vs P4 at 10 dB',xlabel='Matched mode events across four views per parent')
    axes[0].legend(frameon=False,ncol=2,loc='lower center',bbox_to_anchor=(.5,.97))
    axes[0].set_title('')
    for a in ['P4','C','est','perm']:
        v=next(r for r in rows('PRIMARY') if r['arm']==a)
        axes[1].scatter(100*float(v['frf']),100*float(v['f1']),color=color[a],s=45)
        axes[1].annotate(a,(100*float(v['frf']),100*float(v['f1'])),xytext=(5,2),textcoords='offset points')
    axes[1].margins(.2,.2);axes[1].set(xlabel='Complex FRF error (%)',ylabel='Modal F1 (%)',title='Known, estimated and reversed spectra')
    finish('MATCHES')
    from score import info_for,rd
    parents=read(out/'parents.json')
    eligible=[r for r in rows('PAIRED_RECORDS') if r['db']=='10' and r['spec'] in ('D-PSD','L-PSD')]
    worst=min(eligible,key=lambda r:float(r['f1diff']))
    chosen=[i for i in rows('OBSERVATIONS_INDEX') if i['db']=='10' and i['spec'] in ('D-PSD','L-PSD') and i['st']!='5' and
            ((i['pid'].endswith('-00') and i['rep']=='0') or all(i[k]==worst[k] for k in ['pid','spec','rep']))]
    save(out/'SELECTED.json',dict(worst=worst,shown=chosen))
    for r in chosen:
        pid=r['pid'];name=pid+'_'+r['spec']+'_'+r['rep']
        bundle=np.load(out/'waves'/r['file']);p=parents[pid];info=info_for(p['impulse']);mask=info['mask']
        waves={a:bundle[a][int(r['index'])] for a in ['clean','raw','P1','P4','C']}
        H={a:20*np.log10(abs(rd.conform(x,info)[mask])*69332.40595134764+1e-18) for a,x in waves.items()}
        lim=max(abs(y).max() for y in waves.values())*1.05
        for a in waves:
            f,ax=plt.subplots(figsize=(8.5,3.2))
            ax.plot(freq[mask],H[a],color=color[a],lw=.85)
            for fd in p['conditions']['nominal']['fd_hz']:ax.axvline(fd,color='#69777c',lw=.7,ls='--')
            ax.set(xlim=(10,220),ylim=(min(x.min() for x in H.values())-2,max(x.max() for x in H.values())+2),
                   ylabel='Accelerance (dB re 1 physical unit)',xlabel='Frequency (Hz)    |    dashed lines: true damped frequencies',title=name+'    /    10 dB    /    '+a)
            finish(name+'_'+a+'_FRF')
            f,ax=plt.subplots(figsize=(8.5,3.2))
            ax.plot(np.arange(N)/512,waves[a],color=color[a],lw=.65)
            ax.set(xlim=(0,4),ylim=(-lim,lim),xlabel='Time (s)',ylabel='Normalized acceleration',title=name+'    /    10 dB    /    '+a)
            finish(name+'_'+a+'_TIME')
if __name__=='__main__':main()

"""Recreate engineering figures from sealed means. Solid=finite window, flat thin lines=known K."""
from qe_tables import *
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
TITLE={'Q':'Simulation · 96 structures','T':'Truss · 6 layouts','F':'Frame · 16 configurations'}
INK={'A':'#006f73','raw':'#525b66','MC':'#a76613','Wjoint':'#5e4da9','A_W':'#237cbc'}
def prepare():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':10,
         'axes.titlesize':12,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#a5afba',
         'text.color':'#17293b','axes.labelcolor':'#17293b','xtick.color':'#495d70','ytick.color':'#495d70',
         'lines.linewidth':2,'axes.titleweight':'bold','savefig.dpi':170,'axes.titlepad':11})
def end(fig,name,title,subtitle,handles=None):
    fig.text(.048,.946,title,fontsize=17,fontweight='bold',va='top')
    fig.text(.048,.891,subtitle,fontsize=10,color='#43596c',va='top')
    if handles:
        fig.legend(handles=handles,loc='lower center',ncol=len(handles),frameon=False,fontsize=10,bbox_to_anchor=(.5,.005))
    fig.savefig(OUT/(name+'.png'),facecolor='white')
    plt.close(fig)
def legend(names):return [Line2D([],[],label=m,c=INK[m],marker='o',ms=4.5) for m in names]
def plot_calibration(z):
    fig,ax=plt.subplots(2,3,figsize=(13,7.8))
    fig.subplots_adjust(top=.77,bottom=.12,left=.072,right=.978,wspace=.29,hspace=.38)
    models=['raw','Wjoint','MC','A','A_W']
    for i,p in enumerate(['Q','T','F']):
        for j,(k,unit) in enumerate([('f1',100.),('forecast',1.)]):
            a=ax[j,i]
            if j==0:a.set_title(TITLE[p])
            if i==0:a.set_ylabel('Joint F1 (%)' if j==0 else 'Held hammer relative L2')
            a.grid(axis='y',alpha=.2)
            q=z[(z.db==5)&(z.panel==p)&(z.kind=='Added')&(z.gate==3)]
            for name in models:
                v=q[q.method==name].set_index('cal')[k]*unit
                a.plot([1,2,3,4],v.loc[['L1','L4','L16','L64']],marker='o',ms=4,color=INK[name],zorder=6 if name=='A' else 3)
                a.scatter([0,5],v.loc[['K','Inf']],s=28,color=INK[name],marker='D' if name=='A' else 'o',zorder=6 if name=='A' else 3)
            a.set_xticks(range(6),['True','1','4','16','64','Limit'])
            a.axvspan(1.88,2.12,color='#dceaea',alpha=.7,zorder=0)
            if j==1:a.set_xlabel('Independent quiet windows')
    end(fig,'quiet_length','How much calibration does each method need?',
        '5 dB, mean of three colored spectra. True uses the added-noise CSD. Limit keeps smoothing and shrinkage with infinite data. Highlight shows four windows.',legend(models))
def plot_risk(z):
    fig,ax=plt.subplots(2,3,figsize=(13,7.8))
    fig.subplots_adjust(top=.78,bottom=.125,left=.08,right=.978,wspace=.30,hspace=.37)
    models=['Wjoint','MC','A']
    for i,p in enumerate(['Q','T','F']):
        q=z[(z.db>=10)&(z.panel==p)&(z.kind=='Added')&(z.gate==3)]
        ax[0,i].set_title(TITLE[p]);d=[10,20,30]
        for j in range(2):
            a=ax[j,i];a.grid(axis='y',alpha=.2)
            a.set_xticks(d)
            if i==0:a.set_ylabel('F1 difference to raw (pp)' if not j else 'Error energy / added energy')
            if j:
                a.set_yscale('log');a.set_xlabel('Added-noise SNR (dB)')
            a.axhline(1 if j else 0,color='#848484',ls=':',lw=1.3)
            for m in models:
                for c in ['K','L16']:
                    v=q[q.cal==c].set_index(['method','db'])
                    t=v.loc[m].reindex(d)
                    y=t.rel_energy if j else (t.f1-v.loc['raw'].reindex(d).f1)*100
                    a.plot(d,y,marker='o' if c=='L16' else 'x',ms=5,color=INK[m],ls='-' if c=='L16' else '--',lw=2.0 if c=='L16' else 1.3)
    end(fig,'no_harm','Does the denoiser leave a clean response intact?',
        'Colored additions, rotation-balanced estimates. Below zero at top or above one at bottom means worse than raw. The bottom row uses log scale.',
        legend(models)+[Line2D([],[],color='#697786',ls='--',label='True CSD'),Line2D([],[],color='#697786',label='16 windows')])
def plot_truss():
    v=csv(OUT/'truss_split.csv').set_index('site').loc[['M1','M3','M4','M2-M5','M3-M4','M3-M5','All']]
    fig,axs=plt.subplots(1,2,figsize=(13,6.6))
    fig.subplots_adjust(top=.75,bottom=.18,left=.101,right=.974,wspace=.32)
    y=np.arange(len(v))
    labels=['Frequency pairing','Count penalty','Base MAC','Nearby extras','Distant extras']
    colors=['#057578','#ce5b51','#7954ae','#ad7916','#217bb0']
    pos=np.zeros(len(v));neg=pos.copy()
    for key,c,name in zip(['freq_pp','den_pp','D0_pp','dN_pp','dF_pp'],colors,labels):
        x=v[key].to_numpy()
        axs[0].barh(y,x,left=np.where(x>0,pos,neg),height=.57,color=c,label=name)
        pos+=x.clip(min=0);neg+=x.clip(max=0)
    axs[0].scatter(v.F1,y,c='#132e42',s=33,marker='D',label='Net difference',zorder=6)
    axs[0].axvline(0,lw=1,c='#27384a')
    axs[0].set_xlabel('A minus Wjoint · joint F1 (pp)')
    axs[0].set_title('What contributes to the gap?')
    axs[1].barh(y-.17,v.paired_new,height=.31,color='#057578')
    axs[1].barh(y+.17,-v.paired_lost,height=.31,color='#ce5b51')
    axs[1].set_xlabel('Frequency pairs per evaluation · lost (−), added (+)')
    axs[1].axvline(0,lw=1,c='#27384a');axs[1].set_title('Which reference frequencies changed?')
    for a in axs:
        a.set_yticks(y,v.index);a.invert_yaxis();a.grid(axis='x',zorder=0,alpha=.15)
    h,l=axs[0].get_legend_handles_labels()
    fig.legend(h,l,ncol=6,frameon=False,loc='lower center',bbox_to_anchor=(.5,.02))
    end(fig,'truss_gap','Truss · matched frequency counts can hide different modes',
        '5 dB, known colored CSD. Left uses fixed assignments and two-order marginal effects of unpaired poles. Diamonds show the exact total.')
def main():
    prepare()
    z=csv(OUT/'headline.csv')
    plot_calibration(z);plot_risk(z);plot_truss()

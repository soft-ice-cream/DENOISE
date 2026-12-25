"""English figure keys for headless replay. Definitions and interpretation are in the report."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

navy='#112f46';blue='#2462a5';green='#008374';orange='#cb552c';lt='#c8d4dc';gray='#697b88'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
 'axes.spines.bottom':False,'axes.labelcolor':navy,'text.color':navy,'xtick.color':navy,'ytick.color':navy,
 'xtick.major.size':0,'ytick.major.size':0,'axes.titleweight':'bold','axes.titlecolor':navy,'figure.facecolor':'white'})
def style(ax):
    ax.grid(axis='x',color='#e7ecef',zorder=0)
    ax.set_axisbelow(True)
    ax.margins(x=.14)
def finish(fig,dst,title,foot):
    fig.suptitle(title,x=.02,y=.98,ha='left',weight='bold',size=16)
    fig.text(.02,.02,foot,fontsize=9.3,color='#40586b')
    fig.savefig(dst,dpi=158,bbox_inches='tight',metadata={'Software':'paired-readout'})
    plt.close(fig)
def plot(out,panel,count,boot,change,pair,sites,dev,modes):
    labels={'T':'Truss','F':'Frame','S':'Physics'}
    keys=[(s,b,d) for d in [5,0] for s in ['T','F'] for b in ['O','V']]
    rows=panel[panel.spectrum=='ALL'].set_index(['panel','batch','db','method']).sort_index()
    fig,axs=plt.subplots(1,3,figsize=(12,4.9))
    fig.subplots_adjust(top=.80,bottom=.20,wspace=.22,left=.165,right=.98)
    for i,(ax,col,title,mul) in enumerate(zip(axs,['f1','free_abs','forecast'],
              ['Joint F1 (%)   higher','Free-pole amplitude error (%)   lower','Prediction error   lower'],[100,100,1])):
        style(ax)
        arr=np.array([[rows.loc[k+(m,),col]*mul for m in ['CC','CC_W','Wjoint']] for k in keys])
        for j,(x,y,w) in enumerate(arr):
            ax.plot([x,y],[j,j],lw=2.5,c=lt,zorder=1)
            for n,(val,sym,hue) in enumerate(zip((x,y,w),('o','D','|'),(blue,orange,gray))):
                ax.scatter(val,j,marker=sym,c=hue,s=42 if n!=2 else 150,linewidths=1.7,zorder=n+3)
        ax.set_title(title,fontsize=10.5,pad=12)
        ax.set_yticks(range(8),[f'{labels[k]}  {d} dB   {b}' for k,b,d in keys] if not i else [])
        ax.set_ylim(7.5,-.5);ax.axhline(3.5,c=lt,lw=.9)
        ax.locator_params(axis='x',nbins=5)
    fig.legend([Line2D([],[],c=c,marker=s,ls='',ms=9) for c,s in [(blue,'o'),(orange,'D'),(gray,'|')]],
        ['CC','CC_W','Wjoint'],frameon=False,loc='upper right',ncol=3,bbox_to_anchor=(1,.998))
    finish(fig,out/'specimens.png','Only the residue source changes from CC to CC_W',
           'O = original noise draw.   V = new noise draw.   Both use the same specimens.   Amplitude error uses frequency pairs.   Prediction uses the held-out strike.')
    fig,axs=plt.subplots(1,3,figsize=(11.4,7.1))
    fig.subplots_adjust(top=.86,bottom=.12,wspace=.20,left=.18,right=.985)
    t=sites[(sites.spectrum=='ALL')&(sites.db==5)&sites.method.isin(['CC','CC_W'])]
    ki=['panel','uid','site']
    use=t[ki].drop_duplicates().sort_values(ki,ascending=[False,True,True])
    for ix,(ax,col,name,scale) in enumerate(zip(axs,['f1','free_abs','forecast'],
                      ['Joint F1 (pp)','Amplitude error (pp)','Prediction error'],[100,-100,-1])):
        style(ax);ax.axvline(0,c=gray,ls='--',lw=.9)
        for b,mark,color,off in [('O','o',blue,-.11),('V','D',orange,.11)]:
            z=t[t.batch==b].pivot(index=ki,columns='method',values=col)
            r=use.merge(((z.CC_W-z.CC)*scale).rename('value').reset_index(),on=ki,validate='1:1')
            ax.scatter(r.value,np.arange(len(r))+off,c=color,s=22,marker=mark,zorder=3)
        ax.set_ylim(len(use)-.5,-.5);ax.axhline(5.5,c=lt,lw=1)
        ax.set_yticks(np.arange(len(use)),[str(q.site) if q.panel=='T' else 'F'+str(q.uid).zfill(2) for q in use.itertuples()] if not ix else [])
        ax.set_title(name,pad=10,fontsize=11);ax.locator_params(axis='x',nbins=6)
    fig.legend([Line2D([],[],c=c,marker=s,ls='',ms=7) for c,s in [(blue,'o'),(orange,'D')]],['Original O','New V'],
               frameon=False,ncol=2,loc='upper right',bbox_to_anchor=(1,.993))
    finish(fig,out/'settings.png','CC_W improvement over CC at 5 dB',
       'Right of zero favors CC_W for all three metrics.   Top six rows show truss layouts.   F00 to F15 are frame settings, not independent structures.')
    fig,axs=plt.subplots(1,3,figsize=(11.7,5.1))
    fig.subplots_adjust(top=.8,bottom=.2,wspace=.18,left=.14,right=.99)
    q=count[count.spectrum.eq('ALL')].set_index(['batch','db','method']).sort_index()
    order=[(b,d) for d in [5,0] for b in ['O','V']]
    for i,(ax,col,name,scale) in enumerate(zip(axs,['free_missed1','weak_hits','double_hits'],
                      ['Weak amplitude error (%)','Weak joint hits / 42','Near double hits / 72'],[100,1,1])):
        style(ax)
        for j,(b,d) in enumerate(order):
            for k,(method,color) in enumerate([('CC',blue),('CC_W',orange),('Wjoint',green)]):
                val=(q.loc[b,d,method][col] if i else rows.loc['S',b,d,method][col])*scale
                yy=j+(k-1)*.24
                ax.barh(yy,val,height=.21,color=color,zorder=3)
                ax.annotate(f'{val:.1f}' if not i else f'{val:.0f}',(val,yy),xytext=(4,0),textcoords='offset points',va='center',fontsize=9)
        ax.set_ylim(3.5,-.5)
        ax.set_yticks(range(4),[f'{d} dB   {b}' for b,d in order] if not i else [])
        ax.set_title(name,pad=9,fontsize=10.5)
        ax.set_xlim(0,ax.get_xlim()[1]*1.12)
    fig.legend([Line2D([],[],color=c,lw=6) for c in [blue,orange,green]],['CC','CC_W','Wjoint'],
               ncol=3,frameon=False,loc='upper right',bbox_to_anchor=(.99,.998))
    finish(fig,out/'known_modes.png','Known modes in 48 simulated structures',
       'Missed weak modes incur 100% amplitude error.   Counts repeat 14 weak modes and 24 pairs under three spectra.   The spectra share innovations.')
    fig,axs=plt.subplots(1,3,figsize=(11.2,4.85))
    fig.subplots_adjust(top=.80,bottom=.19,left=.1,right=.98,wspace=.32)
    for i,(ax,p) in enumerate(zip(axs,['T','F','S'])):
        style(ax)
        focus='weak' if p=='S' else 'repeat'
        grp=dev[(dev.panel==p)&(dev.spectrum=='ALL')&(dev.focus==focus)&(dev.db==5)].set_index('arm')
        for j,k in enumerate(['fixed_CC','fixed_Wjoint','free_CC','free_CC_W','free_Wjoint']):
            r=grp.loc[k]
            ax.barh(j,r.midpoint2,color=blue,height=.56)
            ax.barh(j,r.spread2,left=r.midpoint2,color='#e5aa50',height=.56)
        ax.set_yticks(range(5),['Fix CC','Fix W','CC','CC_W','Wjoint'])
        ax.set_ylim(4.55,-.55);ax.axhline(1.5,color=lt)
        ax.set_title(labels[p]+(' weak' if i==2 else ''),pad=11);ax.locator_params(axis='x',nbins=5)
    fig.legend([Line2D([],[],color=c,lw=7) for c in [blue,'#e5aa50']],['Midpoint error','Half-difference'],frameon=False,ncol=2,loc='upper right')
    finish(fig,out/'two_draws.png','Complex residue error at 5 dB',
           'Squared Frobenius error relative to each reference.   Free-pole misses use a zero matrix.   Two noise draws do not identify population bias and variance.')

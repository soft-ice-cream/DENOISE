"""Diagnostic figures. The only two training seeds are shown as separate point estimates."""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
C=dict(raw='#756a62',MC='#364b65',CC='#a674c3',Wjoint='#12836e',A='#2475bd',B='#dc5428',M='#9b814a')
names=list(C)[:-1]
titles={'Q':'New simulations','T':'Physical truss','F':'Physical frame'}
def plots(path):
    folder=path/'figures';folder.mkdir()
    plt.rcParams.update({'font.size':10,'axes.labelcolor':'#24384a','xtick.color':'#405462','ytick.color':'#405462',
            'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#adc1c7','axes.titleweight':'bold',
            'axes.titlecolor':'#1b3241','axes.titlepad':12,'axes.labelpad':8,'savefig.dpi':160})
    def save(fig,stem,title,subtitle,foot):
        fig.text(.052,.954,title,weight='bold',color='#132d40',fontsize=17,va='top')
        fig.text(.052,.886,subtitle,color='#405962',fontsize=10,va='top')
        fig.text(.052,.034,foot,color='#405962',fontsize=9,va='bottom')
        fig.savefig(folder/(stem+'.png'),facecolor='white');plt.close(fig)
    def style(ax,axis='x'):
        ax.set_axisbelow(True);ax.grid(axis=axis,color='#e2e9eb',lw=.8);ax.tick_params(length=0,pad=6)
    def key(fig,methods):
        a=[Line2D([0],[0],color=C[v],lw=2.5,marker='o',ms=4,label=v) for v in methods]
        fig.legend(handles=a,ncol=len(a),loc='upper center',bbox_to_anchor=(.5,.849),frameon=False)
    t=pd.read_csv(path/'blind.csv')
    def panel(name,db=5):
        return t[t.db.eq(db)&t.panel.eq(name)&t.batch.eq('OV')].set_index(['spectrum','method'])
    for db in [5,0]:
        fig,axs=plt.subplots(1,3,figsize=(12.8,5.9))
        fig.subplots_adjust(left=.12,right=.975,bottom=.207,top=.74,wspace=.54)
        for ax,p in zip(axs,titles,strict=True):
            sub=panel(p,db).loc['Color'];ax.set_title(titles[p])
            for i,m in enumerate(names):
                v=100*sub.loc[m,'f1']
                if m in 'AB':
                    q=[100*sub.loc[m+str(j),'f1'] for j in [0,1]]
                    ax.plot(q,[i,i],color=C[m],lw=1.7)
                    ax.scatter(q,[i,i],color='white',edgecolor=C[m],s=63,zorder=3)
                ax.scatter(v,i,s=45,facecolor=C[m],zorder=4)
                ax.annotate(f'{v:.1f}',(v,i),xytext=(12,7),textcoords='offset points',va='center',color=C[m],weight='bold')
            lo,hi=np.array([min(sub.loc[names,'f1']),max(sub.loc[names,'f1'])])*100
            gap=max(7.,hi-lo)
            ax.axvline(sub.loc['Wjoint','f1']*100,ls='--',color=C['Wjoint'],alpha=.62)
            ax.set(xlim=(max(0,lo-.19*gap),min(110,hi+.35*gap)),ylim=(5.6,-.8),xlabel='Joint F1 (%)')
            ax.set_yticks(range(len(names)),names);style(ax)
        save(fig,'blind_'+str(db),f'Blind modal identification at {db} dB',
             'Each panel averages three colored spectra and two independent perturbations. Filled dots show means. Thin lines span the two head seeds.',
             'Separate x scales. The green dashed line marks Wjoint. Field data use held-impact consistency, with known added noise and unknown native noise.')
    a=pd.read_csv(path/'fixed.csv')
    a=a[a.panel.eq('Q')&a.db.eq(5)&a.spectrum.eq('Color')&a.target.eq('reference')].set_index(['focus','method'])
    fig,axs=plt.subplots(1,3,figsize=(12.8,6.1));fig.subplots_adjust(top=.735,bottom=.2,left=.065,right=.979,wspace=.32)
    for ax,metric,label in zip(axs,['Cpar','Sperp','E'],['Parallel error product','Orthogonal spread','Total squared error'],strict=True):
        for i,m in enumerate(names):
            v=a.loc[('all',m),metric];w=a.loc[('weak',m),metric]
            ax.plot([i,i],[v,w],color=C[m],lw=1.5)
            ax.scatter(i,v,color=C[m],s=48,zorder=3)
            ax.scatter(i,w,facecolor='white',edgecolor=C[m],lw=1.75,s=64,zorder=3)
        ax.set_xticks(range(6),names,rotation=35,ha='right')
        ax.margins(x=.12,y=.15);ax.set_title(label)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5));style(ax,'y')
        if ax.get_ylim()[0]<0:ax.axhline(0,color='#516975',lw=1)
    save(fig,'geometry','What changes when the poles are held fixed?',
          'New simulations, colored 5 dB. Filled circles average all modes. Open circles average weak modes within each eligible parent.',
          'E = C + S. The first two panels show selected components only. A two-repeat product can be negative. Each error is normalized by reference energy.')
    f=pd.read_csv(path/'field_influence.csv')
    f=f[f.batch.eq('OV')&f['slice'].eq('only')]
    fig,axs=plt.subplots(1,2,figsize=(12,5.7),gridspec_kw={'width_ratios':[.85,1.85]})
    fig.subplots_adjust(top=.70,bottom=.20,wspace=.17,left=.09,right=.97)
    for ax,p in zip(axs,'TF'):
        a=f[f.panel.eq(p)].sort_values('uid')
        for j,m in enumerate(['raw','CC','A','B']):
            z=a[m] if m in a else (a[m+'0']+a[m+'1'])/2
            ax.scatter(a.uid+(j-1.5)*.16,100*(z-a.Wjoint),s=28,color=C[m])
        ax.axhline(0,lw=1.1,color=C['Wjoint']);ax.set_xticks(a.uid)
        ax.set(xlabel='Configuration index',title=titles[p]);style(ax,'y')
    axs[0].set_ylabel('Joint F1 minus Wjoint (pp)')
    key(fig,['raw','CC','A','B'])
    save(fig,'field','Configuration-level differences at 5 dB','Average across colored spectra, both perturbations and three holdout folds. Higher values favor the method.',
         'The six truss layouts and sixteen frame cases are repeated observations of two specimens. They are not 22 independent structures.')
    fig,axs=plt.subplots(1,3,figsize=(12.8,6));fig.subplots_adjust(top=.69,bottom=.21,left=.083,right=.98,wspace=.37)
    for ax,p in zip(axs,titles):
        h=panel(p);ds=['Mx','X','R']
        for m in ['MC','CC','A','B']:
            pts=[100*(h.loc[(k,m),'f1']-h.loc[(k,'Wjoint'),'f1']) for k in ds]
            ax.plot(range(3),pts,marker='o',ms=5,lw=1.7,color=C[m])
        ax.set_xticks(range(3),ds);ax.axhline(0,color=C['Wjoint'],ls='--')
        style(ax,'y');ax.set_title(titles[p]);ax.set_xlabel('Added spectrum')
    axs[0].set_ylabel('Joint F1 minus Wjoint (pp)')
    key(fig,['MC','CC','A','B'])
    save(fig,'spectra','Spectrum and cross-channel delay stress test',
         'At 5 dB, Mx uses sensor templates. X changes the spectral shape. R preserves the X marginals and adds delayed shared noise.',
         'X in new simulations has two peaks and a low-frequency floor. Physical panels retain their archived X. Lines connect categories, not interpolations.')
    fit=pd.read_csv(path/'train_bins.csv')
    fig,axs=plt.subplots(1,3,figsize=(12.8,5.7));fig.subplots_adjust(left=.075,right=.98,top=.70,bottom=.18,wspace=.34)
    for ax,metric,label in zip(axs,['LA','Lm','grad'],['Normalized MSE','Paired mechanical penalty','Pre-clip gradient norm']):
        for m,q in fit.groupby('arm'):
            ax.plot(q.end,q[metric],color=C[m[0]],ls='-' if m[1]=='0' else '--',lw=1.7)
        ax.set_title(label);ax.set(xlabel='Optimizer updates',xticks=[32,128,256,384,512])
        style(ax,'y')
    key(fig,['A','B'])
    save(fig,'training','Paired optimization records','Each point averages 32 updates. Solid and dashed lines show seeds 294101 and 294102.',
         'A only optimizes normalized MSE. B adds the paired penalty. All four final checkpoints are evaluated at step 512.')

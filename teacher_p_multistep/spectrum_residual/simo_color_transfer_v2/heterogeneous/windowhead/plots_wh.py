"""Charts use only parent-balanced CSVs produced after the held-out comparisons."""
from statistics_wh import *
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator,PercentFormatter
import matplotlib as mpl
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
    'axes.spines.left':False,'axes.edgecolor':'#ced7d8','axes.labelcolor':'#294352','text.color':'#193348',
    'axes.titlelocation':'left','axes.titleweight':'bold','axes.titlepad':10,'axes.labelpad':8,
    'xtick.color':'#40576b','ytick.color':'#40576b','axes.axisbelow':True,'figure.facecolor':'white','savefig.dpi':165})
colors=dict(raw='#808D98',Wjoint='#131e3c',MC='#057e7e',MI='#ce4c2a',MU='#5b70be',M='#b44e25',
    G50='#0a8f92',G100='#795ab6',M_W='#287a43',M_raw='#458abd',C='#66a995',I='#d5952e',
    both='#6f51ad',dictOnly='#b64e8e',specOnly='#137fa6')
names=dict(M_W='M + Wjoint',M_raw='M + raw',G50='Gate 50%',G100='Gate 100%',both='Both inputs',dictOnly='Templates only',specOnly='Spectrum only')
def name(v):return names.get(v,v)
def grid(a):
    a.grid(axis='y',color='#e2e9ed',linewidth=.8);a.tick_params(axis='y',length=0)
    a.yaxis.set_major_locator(MaxNLocator(nbins=6))
def title(fig,t,desc,y=.93):
    fig.text(.06,.986,t,va='top',fontsize=16,weight='bold')
    fig.text(.06,y,desc,va='top',color='#4c6676',fontsize=10)
def write(fig,k):
    fig.savefig(out/(k+'.png'),facecolor='white',bbox_inches='tight',pad_inches=.18)
    plt.close(fig)
def tab(k,folder='whstat'):
    return pd.read_csv(D/folder/(k+'.csv'))
def count(q):assert len(q)==1;return q.iloc[0]
def at(t,sys,domain='native',db=-1,s='color'):
    t=t[(t.dataset==sys)&(t.spectrum==s)&(t.db==db)&(t.domain==domain)]
    assert len(t)>0
    return t.set_index('method')
def plot_tail():
    t=tab('boundary')
    fig,ax=plt.subplots(2,2,figsize=(12,8.6),sharex=True)
    title(fig,'Does the physical input head lose its advantage as the tail grows?',
          '48 simulated parents per level   /   Actual hammer forces   /   White noise   /   Shaded intervals use the same parents',.943)
    pos=np.arange(5);labels=['0.01','0.1','0.5','1','3']
    u=tab('interactions')
    for j,db in enumerate([0,5]):
        a=ax[0,j];grid(a)
        t0=t[(t.db==db)&(t.domain=='F')]
        for m in ['raw','Wjoint','C','I','MC','MI']:
            row=t0[t0.method==m].sort_values('tail')
            a.plot(pos,100*row.f1,lw=1.7 if m not in ('C','I') else 1.3,
                  marker='o',ms=4.5,ls='--' if m in ('I','C') else '-',color=colors[m],label=name(m))
        a.set_title(f'{db} dB   |   Zero initial state')
        if j==0:a.set_ylabel('Joint F1 (%)')
        b=ax[1,j];grid(b)
        b.axhline(0,color='#526778',lw=1)
        pick=u[(u.dataset=='boundary')&(u.db==db)&(u.metric=='f1')&(u.stage=='MI')&(u.control=='MC')]
        for m,n,c,title0 in [('F','P','#a0a8b0','Native spectra'),('FB','PB','#1f7397','Same out-of-band'),
                             ('FB','PE','#ca592e','Also energy matched')]:
            r=pick[(pick['first']==m)&(pick.second==n)].sort_values('tail')
            assert len(r)==5
            b.plot(pos,100*r['mean'].to_numpy(),lw=1.8,marker='o',ms=4.7,label=title0,color=c)
            if n=='PB':b.fill_between(pos,100*r.lo.to_numpy(),100*r.hi.to_numpy(),color=c,alpha=.15)
        b.set_title('Change in (MI minus MC), finite minus periodic')
        if j==0:b.set_ylabel('Paired difference (pp)')
        b.set_xticks(pos,labels);b.set_xlabel('Target energy in the last 10% of the window (%)')
    for row in ax:
        a,b=row
        lo=min(q.get_ylim()[0] for q in row);hi=max(q.get_ylim()[1] for q in row)
        a.set_ylim(lo,hi);b.set_ylim(lo,hi)
    fig.subplots_adjust(top=.848,wspace=.18,hspace=.4,bottom=.145)
    for a,k,num in [(ax[0,0],.49,6),(ax[1,0],.024,3)]:
        h,l=a.get_legend_handles_labels()
        fig.legend(h,l,loc='center',bbox_to_anchor=(.505,k),ncols=num,frameon=False,fontsize=9.5)
    write(fig,'tail')
def frame():
    fig,axs=plt.subplots(1,2,figsize=(12.2,5.2))
    title(fig,'Four seconds retained. Only out-of-band response energy changes.',
          'IIT Mandi   /   16 settings, each with 12 sensors   /   Mean of 0 and 5 dB   /   Reference is a held-out impact',.91)
    s=tab('specimens')
    for a,kind in zip(axs,['W','color']):
        grid(a)
        methods=['raw','Wjoint','C','I','MC','MI','MU'] if kind=='W' else ['raw','Wjoint','MC','MI','MU','M','M_W']
        x=np.arange(len(methods))
        for delta,arm,col,k in [(-.18,'native','#335e86','Original response'),(.18,'band80','#d47d3f','80% in band')]:
            y=100*at(s,'frame',arm,s=kind).loc[methods].f1.to_numpy()
            b=a.bar(x+delta,y,width=.34,color=col,label=k)
            a.bar_label(b,fmt='%.1f',padding=3,fontsize=8)
        a.set_title('White' if kind=='W' else 'Colored   |   Mx, X, R')
        a.set_xticks(x,[name(m).replace(' + ',' +\n') for m in methods],fontsize=9)
        a.set_ylim(0,75)
    axs[0].set_ylabel('Joint F1 (%)')
    fig.subplots_adjust(top=.77,bottom=.21,wspace=.17)
    fig.legend(*axs[0].get_legend_handles_labels(),loc='center',bbox_to_anchor=(.5,.035),ncols=2,frameon=False)
    write(fig,'frame')
def leakage():
    fig,axs=plt.subplots(1,2,figsize=(12.4,5.3))
    title(fig,'Intervene only on the two inputs of the frozen head',
          'Change versus MI, with MC unchanged   /   Both noise levels   /   The artificial noise itself is never tapered',.91)
    t=tab('settings');u=tab('boundary')
    for j,a in enumerate(axs):
        if j==0:
            q=t[(t.dataset=='truss')&(t.spectrum=='W')&(t.db==-1)]
            x=q.pivot(index='case',columns='method',values='f1').loc[['M1','M3','M4','M2-M5','M3-M4','M3-M5']]
            desc='IPPT   |   Six configurations'
        else:
            x=u[(u.db==-1)&(u.domain=='F')].pivot(index='tail',columns='method',values='f1')
            x.index=['0.01%','0.1%','0.5%','1%','3%']
            desc='Simulation   |   Target tail energy'
        grid(a);a.axhline(0,color='#405366',lw=1)
        for m,offset in [('dictOnly',-.24),('specOnly',0),('both',.24)]:
            a.bar(np.arange(len(x))+offset,100*(x[m]-x.MI).values,width=.22,label=name(m),color=colors[m])
        a.plot(np.arange(len(x)),100*(x.MC-x.MI).values,marker='D',ls='None',color=colors['MC'],ms=5,label='Remove head')
        a.set_xticks(np.arange(len(x)),x.index)
        a.set_title(desc)
    axs[0].set_ylabel('Change in joint F1 (pp)')
    fig.subplots_adjust(top=.77,bottom=.18,wspace=.2)
    fig.legend(*axs[0].get_legend_handles_labels(),loc='center',bbox_to_anchor=(.5,.04),ncols=4,frameon=False)
    write(fig,'head')
def triple():
    t=tab('all')
    methods=['raw','Wjoint','MC','MU','M','M_W','M_raw','G50','G100']
    fig,axes=plt.subplots(2,3,figsize=(14,8.6))
    title(fig,'Pole nomination, residue amplitude and prediction do not measure the same thing',
       'Colored noise, 0 and 5 dB   /   Left and right use every parent   /   Middle uses parents with a known weak mode',.94)
    for j,k in enumerate(['replay','new']):
        m=at(t,k).loc[methods];idx=np.arange(len(m))
        for i,(a,col,desc) in enumerate(zip(axes[j],['f1','fixed_bias','forecast'],
                ['Joint F1 (%)','Weak amplitude bias (%)','Modal forecast error'])):
            y=m[col].to_numpy()*(100 if i<2 else 1)
            a.axvline(0,lw=.8,color='#47586b')
            a.grid(axis='x',color='#e2e9ed')
            for h,value in enumerate(y):
                a.plot([0,value],[h,h],color=colors[methods[h]],lw=2)
                a.scatter(value,h,s=36,facecolor=colors[methods[h]],zorder=4)
                a.annotate(f'{value:.1f}' if i<2 else f'{value:.3f}',xy=(value,h),
                    xytext=(7 if value>=0 else -7,0),textcoords='offset points',va='center',
                    ha='left' if value>=0 else 'right',fontsize=8.5)
            a.set_yticks(idx,[name(q) if i==0 else '' for q in methods])
            a.invert_yaxis();a.tick_params(axis='y',length=0)
            span=max(.1,np.ptp(np.r_[0,y]))
            a.set_xlim(min(0,y.min())-.21*span,max(0,y.max())+.23*span)
            pre=('Replay' if j==0 else 'New')+'   |   '+str(int(m.nweak.iloc[0] if i==1 else m.n.iloc[0]))+' parents'
            a.set_title(pre+' \n'+desc,fontsize=11)
    fig.subplots_adjust(top=.82,wspace=.12,hspace=.40)
    write(fig,'triad')
def gate():
    t=tab('gates');fig,axs=plt.subplots(1,2,figsize=(12.4,5.9))
    title(fig,'5 dB check   /   Does each method keep up with raw?',
            'Joint F1 differences in percentage points   /   Red cells fall below the unprocessed reference',.92)
    order=['Wjoint','MC','MI','MU','M','M_W','M_raw','G50','G100']
    for a,k in zip(axs,['truss','frame']):
        z=t[t.dataset==k].pivot(index='method',columns='spectrum',values='delta').loc[order,['W','color','Mx','X','R']]
        a.imshow(100*z,cmap='RdBu',vmin=-25,vmax=25,aspect='auto')
        for i in range(len(z)):
            for j,w in enumerate(z.values[i]):
                a.text(j,i,f'{100*w:+.1f}',color='white' if abs(w)>.155 else '#162d41',ha='center',va='center',weight='bold' if j<2 else 'normal')
        a.set_yticks(range(len(z)),[name(m) for m in order]);a.set_xticks(range(5),['White','Colored','Mx','X','R'])
        a.set_title('Truss   |   6 settings' if k=='truss' else 'Frame   |   16 settings')
        a.tick_params(length=0);a.axvline(1.5,color='white',lw=3)
    fig.subplots_adjust(top=.795,wspace=.32)
    write(fig,'gate')
def physical():
    t=tab('specimens');fig,axs=plt.subplots(2,2,figsize=(12.6,8))
    title(fig,'Two-stage readout   /   Same M poles, different residue data',
       'Original records, colored group   /   Direct uses the fit source   /   Modal uses the fitted FRF   /   Lower errors are better',.94)
    methods=['raw','Wjoint','MC','MU','M','M_W','M_raw','G50','G100']
    for i,src in enumerate(['truss','frame']):
        m=at(t,src).loc[methods]
        for j,(cols,desc) in enumerate([(('direct_frf','modal_frf'),'Same impacts   /   FRF'),(('direct','forecast'),'Held-out impact   /   Acceleration')]):
            a=axs[i,j];grid(a)
            x=np.arange(len(methods))
            for h,(col,label,c) in enumerate(zip(cols,['Direct','Modal'],['#39768b','#d57a35'])):
                a.bar(x+(-.19 if h==0 else .19),m[col],color=c,label=label,width=.37)
            a.set_title(src.capitalize()+'   |   '+desc,fontsize=11)
            a.set_xticks(x,[name(m).replace(' + ',' +\n').replace('Gate ','Gate\n') for m in methods],fontsize=9)
            if j==0:a.set_ylabel('Relative L2')
    fig.subplots_adjust(top=.84,bottom=.15,hspace=.4,wspace=.2)
    fig.legend(*axs[0,0].get_legend_handles_labels(),ncols=2,loc='center',bbox_to_anchor=(.5,.02),frameon=False)
    write(fig,'readout')
if __name__=='__main__':
    out=D/sys.argv[1]
    verify(D/'whstat')
    for fn in [plot_tail,frame,leakage,triple,gate,physical]:
        fn();print('Rendered',fn.__name__,flush=True)
    finish(out,nfe=0,sources=sha(D/'whstat/OK.json'))

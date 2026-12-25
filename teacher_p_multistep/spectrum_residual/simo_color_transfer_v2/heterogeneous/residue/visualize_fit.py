"""Produce plot panels directly from verified scores."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                    'axes.titlelocation':'left','axes.titleweight':'bold','axes.labelcolor':'#1f3548','axes.edgecolor':'#adbdca',
                    'text.color':'#142739','xtick.color':'#203447','ytick.color':'#203447','figure.facecolor':'white',
                    'axes.facecolor':'#fbfcfd','grid.color':'#e4e9ec','grid.alpha':.95,'axes.axisbelow':True})
T='#007875';O='#b95227';B='#204871';G='#868c98'
colors=[G,B,O,T]
def done(fig,d,name):
    fig.savefig(d/(name+'.png'),dpi=168,bbox_inches='tight')
    plt.close(fig)
def plot(out,g,r,ci,dc):
    def get(df,dt,area,m,b,key,kind=None):
        t=df[(df.dataset==dt)&(df.area==area)&(df.method==m)&(df.base==b)&(df.metric==key)]
        if kind is not None:t=t[t.kind==kind]
        assert len(t)==1
        return t.iloc[0]
    # Contribution panel is horizontal; non-additive CIs computed per contrast.
    fig,ax=plt.subplots(1,2,figsize=(12.5,5.3),layout='constrained')
    for i,dt in enumerate(['sim','field']):
        a=ax[i]
        a.axvline(0,color='#526777',lw=1)
        labs=[]
        for j,(area,m,b) in enumerate([('color','M','MU'),('color','M','Wjoint'),('W','MU','Wjoint')]):
            labs.append(('Colored' if area=='color' else 'White')+'   '+m+' − '+b)
            for n,(suffix,color,legend) in enumerate([('delta',B,'Free Δ'),('response',T,'Response'),('catalog',O,'Pole list')]):
                row=get(dc,dt,area,m,b,'f1_'+suffix)
                y=2-j-(n-1)*.23
                val=row['mean']*100
                a.barh(y,val,.19,color=color,label=legend if j==0 else None)
                width=val
                if dt=='sim':
                    a.plot([row.lo*100,row.hi*100],[y,y],lw=1.2,c='#192b34')
                    width=row.hi*100 if val>=0 else row.lo*100
                a.annotate(f'{val:+.2f}',(width,y),ha='left' if val>=0 else 'right',va='center',
                    xytext=(5 if val>=0 else -5,0),textcoords='offset points',fontsize=9)
        a.set_yticks([2,1,0],labs);a.grid(axis='x')
        a.margins(x=.25,y=.14)
        a.set_title('Physical modes  ·  144 simulated systems' if i==0 else 'Held impact  ·  one truss, six layouts')
        a.set_xlabel('Change in joint F1  (percentage points)')
        if i==0:a.legend(loc='upper center',ncol=3,bbox_to_anchor=(.5,-.15),frameon=False)
    fig.suptitle('Two-impact spectra  |  Change the response and pole list separately',fontsize=15,fontweight='bold')
    done(fig,out,'overview')
    fig,axes=plt.subplots(2,2,figsize=(11.5,7.5),layout='constrained')
    for j,dt in enumerate(['sim','field']):
        seq=['free','fixraw','split','force']+(['known'] if dt=='sim' else [])
        labels=['Free','Raw list','Swap','Swap + F']+(['True list*'] if dt=='sim' else [])
        for t,key in enumerate(['f1','forecast']):
            a=axes[t,j]
            for k,m in enumerate(['raw','Wjoint','MU','M']):
                vals=[g[(g.dataset==dt)&(g.area=='color')&(g.method==m)&(g.kind==q)][key].mean() for q in seq]
                a.bar(np.arange(len(seq))+.2*(k-1.5),vals,width=.19,color=colors[k],label=m)
            a.set_xticks(np.arange(len(seq)),labels)
            a.set_title(('Simulated systems' if dt=='sim' else 'Truss layouts')+'   /   '+('joint F1 ↑' if t==0 else 'held-response error ↓'))
            a.grid(axis='y')
            if t==0:a.yaxis.set_major_formatter(PercentFormatter(1,0))
            else:a.set_ylabel('Relative squared error')
    axes[0,0].legend(ncol=4,loc='upper center',frameon=False,fontsize=9,columnspacing=1)
    axes[0,0].set_ylim(0,1.28);axes[0,1].set_ylim(0,axes[0,1].get_ylim()[1]*1.08)
    fig.suptitle('Colored noise  |  Fixed poles constrain which modes can be matched',fontsize=15,fontweight='bold')
    fig.supxlabel('* Physical poles supplied for diagnosis only. Swap uses one hit for the list and one for fitting. + F weights by the fitting force.',fontsize=10)
    done(fig,out,'comparisons')
    # Read only pre-identified examples, unpaired is blank.
    fig,axes=plt.subplots(1,2,figsize=(10.4,5.5),layout='constrained')
    for ix,b in enumerate(['K','Q']):
        a=axes[ix];t=r[r.batch.eq(b)].sort_values(['holdout','db','spectrum','mode'])
        data=t[['bb_mac','ab_mac','ba_mac','aa_mac']].values
        pic=a.imshow(data,cmap='viridis',aspect='auto',vmin=0,vmax=1)
        for i,row in enumerate(data):
            for k,num in enumerate(row):
                a.text(k,i,'—' if np.isnan(num) else f'{num:.3f}',ha='center',va='center',
                       color='#162933' if (num>.48 or np.isnan(num)) else 'white',weight='bold' if num>=.8 else 'normal',fontsize=10)
        a.set_xticks(range(4),['MU | MU','M | MU','MU | M','M | M'])
        a.set_yticks(np.arange(len(t)),[f'{int(z.holdout)+1}    {int(z.db)}    {z.spectrum}    {z.fd:.1f}' for z in t.itertuples()])
        a.set_title('Noise batch '+b+'   /   response | pole list')
        a.set_ylabel('Held hit   /   dB   /   spectrum   /   Hz')
        a.axvline(1.5,c='white',lw=2)
    fig.suptitle('M4  |  Shape MAC on the eight repeated losses',fontsize=14,fontweight='bold')
    fig.supxlabel('Bold values pass MAC ≥ 0.80. A dash means no frequency match within ±8 Hz. These are selected examples.',fontsize=10)
    done(fig,out,'m4')

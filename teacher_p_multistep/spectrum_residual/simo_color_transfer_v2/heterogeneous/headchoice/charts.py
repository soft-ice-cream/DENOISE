"""Figures are derived from immutable tables, with matched axes and no manual data edits."""
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
from scoring import result,union,finish,verify,sha,get
root=result/'hcstat'
dst=result/'hcplots'
dev=result/'hcdev'
marine='#086E78';blue='#3565A6';dark='#142D40';red='#AC432F';gold='#D79228';ash='#536876';pale='#E2E9ED'
mpl.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','figure.facecolor':'white',
 'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,
 'axes.labelcolor':ash,'text.color':dark,'xtick.color':ash,'ytick.color':ash,'xtick.major.size':0,'ytick.major.size':0,
 'axes.titleweight':'bold','axes.titlelocation':'left','axes.titlepad':12,'axes.axisbelow':True})
def table(s):return pd.read_csv(root/(s+'.csv'+('.gz' if s=='truss_added' else '')))
def finishplot(fig,name):
    fig.savefig(dst/(name+'.png'),bbox_inches='tight',pad_inches=.21,dpi=170)
    plt.close(fig)
def head(fig,a,b):
    fig.text(.025,.967,a,ha='left',va='top',fontsize=16,fontweight='bold')
    fig.text(.025,.922,b,ha='left',va='top',fontsize=10,color=ash)
def gateplot():
    base=table('by_panel')
    x=base.set_index(['panel','test','method'])
    fig,ax=plt.subplots(2,2,figsize=(12,8.4))
    fig.subplots_adjust(top=.82,left=.12,right=.94,hspace=.44,wspace=.35)
    head(fig,'Can one intervention protect both structures?', 'White spectrum, expected 5 dB in band. Two impacts for H1, a third for scoring. Horizontal position is mean joint F1 (%).')
    y=['raw','Wjoint','MC','Z0','D','Dctx','S','A25','A50','A75','MI','MU']
    for j,panel in enumerate(['T','F']):
        for i,lab in enumerate(['W5','H']):
            a=ax[i,j]
            m=x.loc[(panel,lab)].f1
            names=[n for n in y if n in m.index]
            a.grid(axis='x',color=pale)
            a.axvline(100*m.raw,ls='--',color=ash,lw=1.2)
            if panel=='F':a.axvline(100*(m.MC+max(m.MI-m.MC,0)*2/3),color=red,lw=1,ls=':')
            for k,n in enumerate(names):
                v=m[n]*100
                co=marine if n in ['MC','S','D','A25','A50','A75'] else red if n=='MI' else ash
                a.plot([100*m.raw,v],[k,k],c=co,lw=2,alpha=.55)
                a.scatter(v,k,c=co,s=31,zorder=3)
                a.text(v+.65,k,f'{v:.2f}',va='center',fontsize=8)
            a.set_yticks(range(len(names)),names)
            a.set_ylim(len(names)-.45,-.65)
            a.set_xlim(max(0,m.min()*100-3),m.max()*100+5.5)
            a.set_title(('Truss' if j==0 else 'Frame')+('  /  J, L, N' if i==0 else '  /  held noise H'))
    fig.text(.06,.027,'Gray dashed: raw     Red dotted: MC + 2/3 of the positive MI gain.     The H row includes only the locked candidate and controls.',color=ash)
    finishplot(fig,'gate')
def native():
    ref=union(dev,'native')
    q=table('truss_added')
    fig,ax=plt.subplots(3,2,figsize=(13,9.7))
    fig.subplots_adjust(top=.815,hspace=.52,left=.065,right=.976,wspace=.15,bottom=.08)
    head(fig,'Where are the added truss poles?', 'Original three-impact H1, largest singular value in dB relative to each layout maximum. All J/L/N rotations shown, white 5 dB.')
    for i,a in enumerate(ax.flat):
        t=ref[(ref.panel=='T')&(ref.uid==i)]
        b=q[(q.uid==i)&(q.test=='W5')]
        y=t.top.to_numpy()-t.top.max()
        a.plot(t.hz,y,color=dark,lw=1)
        for cond,c,mark in [('joint',marine,'o'),('mac_fail',gold,'s'),('conflict',blue,'x'),('outside',red,'|')]:
            z=b[b.crossing==cond]
            offset=z.batch.map({'J':0,'L':1,'N':2})*3+z.holdout
            a.scatter(z.hz,y.min()-3-offset*.97,marker=mark,c=c,s=40 if mark=='|' else 16,lw=1,alpha=.95)
        a.set_xlim(160,1200);a.set_ylim(y.min()-13,1.5)
        a.set_title(str(t.site.iat[0])+'   |   '+str(len(b))+' added in 9 lists',fontsize=11)
        a.grid(axis='y',color=pale,lw=.6)
        a.set_xticks([160,400,640,880,1200])
    lg=[Line2D([0],[0],marker=m,ls='none',color=c,ms=9 if m=='|' else 5) for c,m in [(marine,'o'),(gold,'s'),(blue,'x'),(red,'|')]]
    fig.legend(lg,['Joint match','Shape rejected','Assignment conflict','No reference within 8 Hz'],ncol=4,loc='upper center',bbox_to_anchor=(.5,.90),frameon=False)
    fig.text(.5,.02,'Frequency (Hz)    /    Rug rows identify noise realization and held impact. A missing reference is not proof of a false mode.',ha='center',color=ash)
    finishplot(fig,'native')
def mechanisms():
    fig,ax=plt.subplots(2,2,figsize=(12,8.8))
    fig.subplots_adjust(top=.82,hspace=.44,wspace=.38,left=.18,right=.965)
    head(fig,'What changes when the physical input head is enabled?', 'Top: added vs displaced nominations. Bottom: fate of each matched-reference opportunity. All figures use paired lists.')
    flow=table('pole_flow')
    reasons=table('ref_deficits')
    for j,panel in enumerate(['T','F']):
        a=ax[0,j]
        keys=['W0','W5','N0','N5','H','color'] if j==0 else ['W5','N5','H','color']
        v=flow[flow.panel==panel].set_index('test').loc[keys]
        k=np.arange(len(v))
        a.barh(k,v['add'],.61,color=marine,label='Added')
        a.barh(k,-v['drop'],.61,color=gold,label='Displaced')
        a.scatter(v.net,k,marker='D',s=29,c=dark,label='Net')
        a.axvline(0,color=ash,lw=.65)
        a.set_yticks(k,keys);a.invert_yaxis();a.grid(axis='x',color=pale)
        a.set_title(('Truss' if j==0 else 'Frame')+'   /   poles per list')
        if j==0:a.legend(loc='upper left',bbox_to_anchor=(-.03,-.115),ncol=3,frameon=False,fontsize=9)
        a=ax[1,j];u=reasons[(reasons.panel==panel)&(reasons.test=='W5')].copy()
        u=u[u.MC_reason!='joint'].sort_values('mi_wins')
        a.barh(u.MC_reason,u.mi_wins,color=marine,label='MI recovers')
        a.barh(u.MC_reason,u.neither,left=u.mi_wins,color=ash,label='Still missed')
        for i,r in enumerate(u.itertuples()):
            a.text(r.mi_wins+r.neither+2,i,str(int(r.mi_wins))+' / '+str(int(r.neither+r.mi_wins)),va='center',fontsize=8)
        a.set_xlim(0,(u.neither+u.mi_wins).max()*1.35)
        a.set_title('White 5 dB   /   why MC missed')
        a.grid(axis='x',color=pale)
        a.legend(ncol=2,frameon=False,loc='lower left',bbox_to_anchor=(-.03,-.27),fontsize=9)
    fig.text(.05,.017,'W0, W5: injected white. N0, N5: measured waveforms without injection at assumed scales. H: held noise. Color: three spectra, J only.',color=ash)
    finishplot(fig,'mechanism')
def color():
    fig,ax=plt.subplots(1,2,figsize=(11.5,6.5))
    fig.subplots_adjust(top=.78,left=.12,right=.97,wspace=.23,bottom=.14)
    df=table('gates')
    head(fig,'Does the frozen colored correction work on MC?', 'Joint F1 relative to raw, percentage points. Added noise at 5 dB, one paired draw per spectrum, averaged by configuration.')
    for a,pn,name in zip(ax,'TF',['Truss','Frame']):
        r=df[df.panel==pn].pivot(index='method',columns='test',values='raw').loc[['Wjoint','MC','CC','Transfer','MI','IC','MU','M','M_W'],['Mx','X','R','color']]*100
        peak=max(18.,df.raw.abs().max()*100)
        a.imshow(r,aspect='auto',cmap=mpl.colors.LinearSegmentedColormap.from_list('diff',[red,'#FAFAF6',marine]),vmin=-peak,vmax=peak)
        a.set_xticks(range(4),['Mx','X','R','Mean']);a.set_yticks(range(len(r)),r.index)
        for i,k in product(range(len(r)),range(4)):
            val=r.iloc[i,k]
            a.text(k,i,f'{val:+.2f}',ha='center',va='center',color='white' if abs(val)>.60*peak else dark,
                fontweight='bold' if i==2 or k==3 else 'normal')
        a.axvline(2.5,color='#aebbc3',lw=1);a.set_title(name)
    fig.text(.09,.037,'CC, IC, M apply the same correction heads to MC, MI and MU. Transfer adds the old correction unchanged to MC.',color=ash)
    finishplot(fig,'color')
def run():
    for path in [root,dev,result/'hchold']:verify(path)
    gateplot();native();mechanisms();color()
    from PIL import Image
    for x in dst.glob('*.png'):
        with Image.open(x) as im:
            assert im.width>900 and im.height>480;im.verify()
    finish(dst,['charts.py'],nfe=0,stats=sha(root/'OK.json'))
if __name__=='__main__':run()

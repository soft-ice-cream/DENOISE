"""Redraw field decomposition on the same axis and inspect a previously illustrated pole.
No new pole finding, fitting, inference, or input generation.
"""
from evidence_checks import root,arc,art,sha,read,close,deltas,tab,norm
import numpy as np
import json
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import pandas as pd
q=root/'artifacts/pistats'
dst=root/'artifacts/piview'
palette=['#22669a','#cf6426','#197862','#233656']
plt.rcParams.update({'font.size':10.2,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':150})

def matrix_at(row):
    key=art/row.part
    old=arc/'crscores'/row.part
    k=int(row.piece)
    r=tab(old/f'references{k}.csv.gz')
    line=r[(r.group==row.group)&(r['mode']==row['mode'])]
    assert len(line)==1
    with np.load(old/f'matrices{k}.npz',allow_pickle=False) as x,np.load(key/f'vectors{k}.npz',allow_pickle=False) as a:
        y=x['ref'][int(line.iloc[0].vector_idx)].reshape(3,4)
        u=a['fit'][int(row.matrix_row),dict(CC=0,Wjoint=1)[row.readout]]
    return u,y
def contribution(r,f,fd,alpha):
    pole=2j*np.pi*fd-alpha
    s=2j*np.pi*f[:,None,None]
    v=r/(s-pole)+r.conj()/(s-pole.conjugate())
    return np.linalg.svd(v,compute_uv=False)[:,0]
def illustration():
    d=tab(q/'weak_fits.csv')
    d=d[d.uid.eq(24)&d['mode'].eq(1)&d.batch.eq('V')&d.spectrum.eq('X')&d.db.eq(5)]
    assert len(d)==20
    x=d.iloc[0];truef=x.fd;truea=2*np.pi*x.fd*x.zeta/np.sqrt(1-x.zeta**2)
    f=np.unique(np.r_[np.linspace(truef-15,truef+15,601),truef])
    i=int(np.argmin(abs(f-truef)))
    fig,axs=plt.subplots(1,2,figsize=(11,4.7),sharex=True,sharey=True)
    fig.suptitle(f'Weak mode at {truef:.3f} Hz    |    same fitted frequency, corrected decay only',weight='bold',fontsize=13)
    data={'Hz':f}
    for axis,m,label in zip(axs,['CC','Wjoint'],['CC readout','Wjoint readout on CC poles']):
        axis.set_title(label,loc='left',fontweight='bold',fontsize=11,pad=12)
        for j,stage in enumerate(['base','decay']):
            a=d[(d.readout==m)&(d.cell==stage)].iloc[0];r,y=matrix_at(a)
            orig=contribution(y,f,truef,truea)
            v=contribution(r,f,a.fhat,a.alpha)/orig[i]
            close('curve',v[i],a.pair)
            data[m+'_'+stage]=v
            data['truth']=orig/orig[i]
            axis.plot(f,100*v,lw=2.2,color=palette[1+j],label=('Blind' if j==0 else 'True decay')+f'   {100*v[i]:.1f}%')
            axis.plot(truef,100*v[i],marker='o',color=palette[1+j],ms=5)
        axis.plot(f,100*data['truth'],lw=1.7,color=palette[3],ls='--',label='True pair   100%')
        axis.axvline(truef,ls=':',lw=1,color='#818c99',zorder=0)
        axis.set_xlabel('Frequency (Hz)');axis.set_ylim(0,111)
        axis.set_xticks([397,404,411,418,425]);axis.grid(axis='y',alpha=.15)
        axis.legend(loc='upper left',fontsize=8.8,frameon=False)
    axs[0].set_ylabel('Mode-pair amplitude (% of truth at reference)')
    fig.tight_layout(rect=(0,.085,1,.93))
    fig.text(.033,.03,'Parent 24, V, X, 5 dB. Values at the true frequency. Fitted single-mode contribution, not the measured total FRF.',fontsize=9)
    fig.savefig(dst/'example.png');plt.close(fig)
    pd.DataFrame(data).to_csv(dst/'example.csv',index=False,float_format='%.12g')

def truss():
    d=tab(q/'field_sites.csv')
    d=d[(d.panel=='T')&(d.db==5)&(d.spectrum=='X')]
    f,ax=plt.subplots(1,2,figsize=(11.8,5.6),sharex=True,sharey=True)
    f.suptitle('IPPT truss    |    X at 5 dB    |    CC_W minus Wjoint',weight='bold',fontsize=14)
    for a,b in zip(ax,['O','V']):
        x=d[d.batch.eq(b)].sort_values('uid');y=np.arange(len(x))
        for i,key in enumerate(['count_effect','match_effect','mac_effect']):
            a.barh(y+.204*(i-1),100*x[key],color=palette[i],height=.18)
        a.scatter(100*x.delta,y,color=palette[-1],marker='D',s=29,zorder=3,edgecolor='white',linewidth=.6)
        a.set_yticks(y,x.site);a.grid(axis='x',alpha=.2);a.axvline(0,lw=.9,color='#555555')
        a.set_title('Noise '+b+f'     {100*x.delta.mean():+.2f} pp',weight='bold',fontsize=11)
        a.set_xlabel('Joint F1 difference (pp)')
        a.set_xlim(-35,26)
        close('F1 plot',x.match_effect+x.count_effect+x.mac_effect,x.delta)
    ax[0].invert_yaxis()
    tags=[Patch(color=c,label=n) for c,n in zip(palette,['Proposal count','Frequency match','MAC rejection'])]
    tags.append(Line2D([],[],color=palette[-1],marker='D',ls='None',label='Net'))
    f.legend(handles=tags,loc='lower center',ncol=4,frameon=False,bbox_to_anchor=(.5,.046))
    f.text(.035,.022,'All six settings use the same scale. A negative value indicates a loss relative to Wjoint. The diamond sums the three bars.',fontsize=9)
    f.tight_layout(rect=(.01,.125,.99,.94));f.savefig(dst/'truss.png');plt.close(f)

if __name__=='__main__':
    p=read(q/'OK.json')
    for k in ['field_sites.csv','weak_fits.csv','integrity.json']:assert sha(q/k)==p['files'][k]
    assert p['code']['evidence_checks.py']==sha(root/'evidence_checks.py')
    r=read(q/'integrity.json')
    for path,k in [(art/'SR',r['swap']['SR']['file']),(arc/'crscores/SR',r['scores']['SR'])]:
        assert sha(path/'OK.json')==k
        for u,s in read(path/'OK.json')['files'].items():assert sha(path/u)==s
    illustration();truss()
    report=dict(inputs=sha(q/'OK.json'),script=sha(root/'case_plot.py'),checks=deltas,
        files={p.name:sha(p) for p in dst.iterdir() if p.name not in ['OK.json','console.log']},updates=0,inference=0,fits=0)
    (dst/'OK.json').write_text(json.dumps(report,indent=2)+'\n')

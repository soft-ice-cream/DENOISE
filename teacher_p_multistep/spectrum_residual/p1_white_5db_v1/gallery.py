import numpy as np
import matplotlib.pyplot as plt
def plotset(d,stem,f,signals,title,unit):
    """Independent full-size files; identical axes on each reference / observation / estimate triplet."""
    power=np.abs(np.array(list(signals.values())))
    top=power.max()*1.08
    for (name,h),color in zip(signals.items(),['#155945','#63788e','#9b441c']):
        fig,axes=plt.subplots(h.shape[0],1,sharex=True,figsize=(11,2.1*h.shape[0]+1),layout='constrained')
        for j,ax in enumerate(axes):
            ax.plot(f,abs(h[j]),c=color,lw=.90)
            ax.set_ylabel(f'Out {j+1}')
            ax.set_ylim(0,top);ax.grid(alpha=.21);ax.set_xlim(f.min(),f.max())
        fig.supylabel(unit);axes[-1].set_xlabel('Frequency (Hz)')
        fig.suptitle(title+' | '+name)
        fig.savefig(d/(stem+'_'+name+'.png'),dpi=155);plt.close(fig)

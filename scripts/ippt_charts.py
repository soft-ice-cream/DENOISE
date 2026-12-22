from pathlib import Path
import numpy as np,csv
from scipy.signal import wiener
import matplotlib.pyplot as plt
root=Path('outputs/ippt/injected')
rows=list(csv.DictReader((root/'summary.csv').open()))
levels=[0,5,10,15,20,30]
profiles=['D-PSD','L-PSD','W']
arms=['noisy','P1','P4','PC','Wiener']
colors=['#475569','#027c76','#3568c6','#c04728','#9b719d']
for ref in ['same','repeat']:
    table={(s['profile'],int(s['db']),s['method']):s for s in rows if s['ref']==ref and s['tol']=='8' and s['kind']=='SIMO'}
    fig,axes=plt.subplots(3,3,figsize=(13,9),sharex=True,sharey='row',layout='constrained')
    for i,(field,title) in enumerate([('frf','Relative complex FRF gap'),('f1','Frequency match F1'),('shape_f1','Frequency + MAC >= 0.8 F1')]):
        for j,tag in enumerate(profiles):
            ax=axes[i,j]
            if i==0:ax.set_title(tag if tag!='W' else 'White')
            if j==0:ax.set_ylabel(title)
            if i==2:ax.set_xlabel('Added noise SNR (dB)')
            if i==0:ax.set_yscale('log')
            for m,c in zip(arms,colors):
                if m=='PC' and tag=='W':continue
                ax.plot(levels,[float(table[tag,db,m][field]) for db in levels],'.-',lw=1.65,color=c,label=m)
            base=float(table['original',-1,'base'][field])
            if base>0:ax.axhline(base,color='0.35',ls=':',lw=1,label='Unmodified')
            ax.set_xticks(levels);ax.grid(alpha=.22)
    axes[1,0].legend(fontsize=8,ncol=2)
    fig.suptitle('IPPT  |  24 shared-force groups  |  '+('same measured record' if ref=='same' else 'other two strikes (H1)')+'  |  8 Hz')
    fig.savefig(root/(ref+'.png'),dpi=160);plt.close(fig)
D=np.load(root.parent/'predict/lab.npz')
ix=list(D['names']).index('E1Z_M1Z_Test_1.txt')
a=root/'examples';a.mkdir(exist_ok=True)
base=D['raw'][ix]
f=np.arange(160,1201,4)
def frf(y):return abs(np.fft.rfft(y)[40:301]/np.fft.rfft(D['force'][ix])[40:301])
lines=['# IPPT E1Z to M1Z | Test 1','Unmodified is an experimental reference. Separate linear axes, same range per row.','','|PSD|dB|Unmodified|'+'|'.join(arms)+'|','|---|---|---|'+'---|'*5]
for tag in profiles[:2]:
    for db in levels:
        z=np.load(f'cache/{tag}_{db}.npz')
        y={m:z[m][ix].astype(float) for m in arms[:-1]}
        y['Wiener']=wiener(y['noisy'],7,z['std'][ix]**2)
        y={'Unmodified':base,**y}
        ymax=max(frf(v).max() for v in y.values())
        row=[tag,str(db)]
        for m,v in y.items():
            fig,ax=plt.subplots(figsize=(10,3.8),layout='constrained')
            ax.plot(f,frf(v),color=colors[arms.index(m)] if m in arms else '#131f46',lw=1.2)
            ax.set(title=f'IPPT  /  E1Z to M1Z  /  Test 1    |    {tag}   {db} dB comparison    |    {m}',xlabel='Frequency (Hz)',ylabel='Accelerance (m/s²/N)',xlim=(160,1200),ylim=(0,1.04*ymax))
            ax.grid(alpha=.2)
            name=f'{tag}_{db}_{m}.png'
            fig.savefig(a/name,dpi=128);plt.close(fig)
            row.append(f'[{m}]({name})')
        lines.append('|'+'|'.join(row)+'|')
(a/'README.md').write_text('\n'.join(lines))

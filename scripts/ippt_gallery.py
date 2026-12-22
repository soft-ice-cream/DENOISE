from pathlib import Path
import numpy as np,json,csv
import matplotlib.pyplot as plt
from ippt_plscf import pair,mac
root=Path('outputs/ippt/gallery')
p=root.parent/'modal'
meta=json.loads((p.parent/'predict/manifest.json').read_text())
groups=meta['groups'];outs=sum(groups,[])
curves=np.load(p/'frf.npz')
f=curves['f']
arms=['raw','P1','P4','PC','H1']
colors=['#333E56','#136DAB','#128070','#B66920','#6C458E']
# Keep identical scales per FRF. H1 is a two-other-test reference.
links=['# IPPT / E1Z / test 1','Separate FRFs, compared with the force-weighted H1 from tests 2 and 3. Rows are channels, not independent structures.','','|DOF|'+'|'.join(arms)+'|','|---|'+'---|'*5]
for j,label in enumerate(outs):
    row=[label]
    ymax=max(abs(curves['0_'+k][:,j,0]).max() for k in arms)
    for k,c in zip(arms,colors):
        fig,ax=plt.subplots(figsize=(10,3.8),layout='constrained')
        ax.plot(f,abs(curves['0_'+k][:,j,0]),color=c,lw=1.1)
        ax.set(title='IPPT   /   E1Z to '+label+'   /   '+('H1 reference (tests 2 + 3)' if k=='H1' else k+'  (test 1)'),ylabel='Accelerance (m/s²/N)',xlabel='Frequency (Hz)',xlim=(160,1200),ylim=(0,1.04*ymax))
        ax.grid(alpha=.2);name=label+'_'+k+'.png'
        fig.savefig(root/name,dpi=125);plt.close(fig)
        row.append('['+k+']('+name+')')
    links.append('|'+'|'.join(row)+'|')
(root/'README.md').write_text('\n'.join(links))
tab=list(csv.DictReader((p/'matches.csv').open()))
shapes=np.load(p/'shapes.npz')
for key,group in [('SIMO12_0_0_0',groups[0]),('SIMO9_0_0_12',groups[1]),('MIMO21_0_0_0',outs)]:
    rr=[a for a in tab if a['key']==key and a['method']=='raw']
    C=np.full((4,len(rr)),np.nan)
    fig,ax=plt.subplots(figsize=(11,3),layout='constrained')
    for j,k in enumerate(arms[:4]):
        for m in (a for a in tab if a['key']==key and a['method']==k and a['test']!=''):
            s=shapes[key+'_'+k+'_'+m['test']];t=shapes[key+'_H1_'+m['ref']]
            assert len(s)==len(group)
            z=mac(s,t);assert abs(z-float(m['MAC']))<1e-9
            C[j,int(m['ref'])]=z
    im=ax.imshow(C,cmap='viridis',vmin=0,vmax=1,aspect='auto')
    ax.set_facecolor('#dddddd')
    ax.set_xticks(range(len(rr)),[str(round(float(a['fref']),1)) for a in rr],rotation=30)
    ax.set_yticks(range(4),arms[:4])
    ax.set(title=key.split('_')[0]+'   /   fold 1   /   complex shape MAC   (gray = unmatched)',xlabel='H1 reference damped frequency (Hz)')
    for (j,l),z in np.ndenumerate(C):
        if np.isfinite(z):ax.text(l,j,f'{z:.2f}',ha='center',va='center',color='white' if z<.55 else 'black',fontsize=8)
    fig.colorbar(im,ax=ax)
    fig.savefig(root/(key.split('_')[0]+'.png'),dpi=145);plt.close(fig)
print('105 independent FRF plots and three MAC maps')

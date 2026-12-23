"""Four examples of observed flips. Deterministic illustration only, no changes to the reader."""
from pathlib import Path
import csv,gzip
from collections import Counter
from frozen_audit_v1 import modal as m
import numpy as np
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent/'artifacts'
src=root/'summary'
out=root/'examples'
def key(r):return (r['id'],r['noise'],r['rep'])
def draw(r,name):
    k=key(r);p=root/r['tier']
    roots=[];chains=[q for q in m.rows(p/'chains.csv') if key(q)==k]
    for f in sorted(p.glob('P*.csv.gz')):
        with gzip.open(f,'rt') as g:
            roots=[t for t in csv.DictReader(g) if key(t)==k]
        if roots:break
    assert roots
    modes=[q for q in m.rows(p/'modes.csv') if key(q)==k]
    centers=[float(r['fd'])]
    if r['second']:centers.append(float(r['second']))
    lo=centers[0]-2.45;hi=centers[-1]+2.45
    fig,axs=plt.subplots(1,3,figsize=(13,5.8),sharey=True,layout='constrained')
    data=[]
    for ax,a in zip(axs,['P1','F','CC']):
        zz=[q for q in modes if q['method']==a and int(q['index']) in range(int(r['index']),int(r['index'])+len(centers))]
        assert len(zz)==len(centers)
        near={q['root']:q for q in roots if q['method']==a and q['why']=='ok'}
        fits={q['candidate']:q for q in chains if q['method']==a}
        for x in centers:
            ax.axvspan(x-1,x+1,color='#e9f0f7',alpha=.7)
            ax.axvline(x,color='#637991',linestyle='--',lw=1)
        for u in near.values():
            x=float(u['fd']);y=int(u['order'])
            if not lo-.5<x<hi+.5:continue
            obj=fits.get(u['chain'])
            color=('#145c4f' if int(obj['keep']) else '#ba562a') if obj else '#8392a4'
            ax.scatter(x,y,color=color,s=20 if obj else 10,zorder=3)
            if u['next']:
                v=near[u['next']]
                ax.plot([x,float(v['fd'])],[y,int(v['order'])],color=color,lw=1.25)
        for c in fits.values():
            x=float(c['fd'])
            if lo<=x<=hi:
                keep=int(c['keep'])
                ax.scatter(x,39,marker='v' if keep else 'x',color='#145c4f' if keep else '#ba562a',s=48)
                data.append(dict(example=name,id=k[0],noise=k[1],rep=k[2],method=a,truth_index=r['index'],
                    target_hz=r['fd'],second_hz=r['second'],candidate=c['candidate'],fd=c['fd'],steps=c['steps'],
                    run=c['orders'],strength=c['fitted_energy_norm_ratio'],score=c['score'],margin=c['margin'],keep=keep,matched_index=c['target']))
        ax.set_title(a+'  |  '+' + '.join(t['stage'] for t in zz))
        ax.set_xlim(lo,hi);ax.set_ylim(0,41);ax.set_yticks(np.arange(2,37,4))
        ax.ticklabel_format(useOffset=False)
        ax.set_xlabel('Damped frequency (Hz)');ax.grid(axis='y',alpha=.2)
    axs[0].set_ylabel('Model order')
    fig.suptitle(name.replace('_',' ')+'   |   '+'  '.join(k)+'   |   '+', '.join(f'{x:.3f}' for x in centers)+' Hz',fontsize=15)
    fig.supxlabel('Blue zones: target windows     Grey: unretained roots     Orange: screened chains (x)     Green: reported chains (triangles)',fontsize=10)
    fig.savefig(out/(name+'.png'),dpi=150)
    plt.close(fig)
    return data
def main():
    ok=m.read(src/'OK.json')
    assert m.sha(src/'flips.csv')==ok['files']['flips.csv']
    flips=m.rows(src/'flips.csv')
    demos=[];chains=[]
    for ref,kind,way in [('P1','strong','loss'),('P1','pair','loss'),('P1','strong','gain'),('P1','pair','gain'),('CC','strong','gain')]:
        rows=[r for r in flips if r['ref']==ref and r['kind']==kind and r['direction']==way and (ref!='CC' or r['band']=='identical')]
        if not rows:continue
        counts=Counter(q['stage'] for q in rows)
        stage=min(counts,key=lambda k:(-counts[k],k))
        pick=min((q for q in rows if q['stage']==stage),key=lambda r:(r['tier']!='3',r['tier']!='4',key(r),int(r['index'])))
        name=ref+'_'+kind+'_'+way
        demos.append(dict(name=name,common_stage=stage,n_stage=counts[stage],n_total=len(rows),**pick))
        chains+=draw(pick,name)
    m.table(out/'cases.csv',demos)
    m.table(out/'candidates.csv',chains)
    m.done(out,script=m.sha(Path(__file__)),source=m.sha(src/'OK.json'),examples=len(demos),nfe=0)
if __name__=='__main__':main()

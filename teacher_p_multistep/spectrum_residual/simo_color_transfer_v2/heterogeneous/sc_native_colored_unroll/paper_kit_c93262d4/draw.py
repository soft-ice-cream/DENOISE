"""Draw four manuscript figures using only frozen tabular values. No signal processing."""
import csv
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_pdf import PdfPages

TOP = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent
DATA, OUT = TOP/'01_Figures', TOP/'02_Plots'
INK, SUB, GRID, MIST = '#142e44', '#415b6c', '#dce5e9', '#eff5f6'
TEAL, ORANGE, BLUE = '#006f69', '#bd4c23', '#345c99'
CONDS = ['H5', 'W5', 'H10']
CAPS = 'H5   5 dB heterogeneous colored noise        W5   5 dB white noise        H10   10 dB heterogeneous colored noise'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'text.color':INK,
    'axes.labelcolor':INK,'ytick.color':INK,'xtick.color':SUB,'xtick.labelsize':8.5,
    'ytick.labelsize':9,'svg.fonttype':'none','svg.hashsalt':'DENOISE-c93262d4',
    'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
    'axes.spines.left':False,'axes.spines.bottom':False,'axes.axisbelow':True,
    'xtick.major.size':0,'ytick.major.size':0,'axes.unicode_minus':True})
META = {'CreationDate':None,'ModDate':None, 'Author':'DENOISE', 'Subject':'c93262d4 / gate 3'}


def select(table, **keys):
    with (DATA/(table+'.csv')).open(encoding='utf-8-sig', newline='') as f:
        return [r for r in csv.DictReader(f) if all(r[k]==str(v) for k,v in keys.items())]


def one(table, **keys):
    t = select(table, **keys)
    if len(t) != 1:
        raise ValueError((table, keys, len(t)))
    return t[0]


def ci(row, col='', simultaneous=False):
    prefix = col+'_' if col else ''
    bounds = prefix + ('sim_' if simultaneous else '')
    v, left, right = map(float, (row[prefix+'delta'],row[bounds+'lo'],row[bounds+'hi']))
    if not (np.isfinite([v,left,right]).all() and left <= v <= right):
        raise ValueError((v,left,right))
    return v,left,right


def frame(heading, subtitle, height=5.5):
    f=plt.figure(figsize=(8.6,height),facecolor='white')
    f.text(.033,.96,heading,weight='bold',fontsize=14,va='top')
    f.text(.034,.90,subtitle,fontsize=9.1,color=SUB,va='top')
    return f


def caption(f, text, y=.043):
    f.text(.033,y,text,fontsize=8.25,color=SUB,va='bottom',linespacing=1.55)


def label(f,x,y,t):
    f.text(x,y,t,weight='bold',fontsize=10,va='center')


def setup(ax, names, lim, ticks, zero=True):
    ax.set(xlim=lim,ylim=(len(names)-.48,-.52))
    ax.set_yticks(range(len(names)),names)
    ax.set_xticks(ticks)
    ax.grid(axis='x',lw=.65,color=GRID)
    if zero:
        ax.axvline(0,color='#536878',lw=1,ls=(0,(3,2)),zorder=1)
    ax.tick_params(axis='both',pad=5)


def mark(ax,y,triplet,c,marker='o',offset=0,show=None):
    v,l,h=triplet
    ax.errorbar(v,y+offset,xerr=[[v-l],[h-v]],fmt=marker,markersize=5.4,mec='white',mew=.7,
                color=c,elinewidth=1.65,capsize=3.2,capthick=1.1,zorder=4)
    if show is not None:
        ax.text(1.03,y,format(v,show),transform=ax.get_yaxis_transform(),
                va='center',ha='left',fontsize=9,weight='bold',color=c)


def key(f, labels, y, x=.98):
    handles=[Line2D([],[],ls='none',color=c,marker=m,markersize=6.2,label=t)
             for t,c,m in labels]
    f.legend(handles=handles,loc='center right',bbox_to_anchor=(x,y),ncol=len(handles),frameon=False,
             handletextpad=.22, columnspacing=1.2, borderaxespad=0, fontsize=8.6)


def eth():
    f=frame('Single-impact recovery versus two raw impacts',
            'One frozen B11.s0 response estimate per channel. Paired differences over 16 layouts on one frame.')
    for j,(m,lim,ticks,fmt,title) in enumerate([
        ('f1',(-2,10.3),[-2,0,2,4,6,8,10],'+.2f','a    Modal F1 difference (pp)'),
        ('loh',(-.106,.012),[-.10,-.075,-.05,-.025,0],'+.4f','b    Held-impact error difference')]):
        label(f,.035+j*.49,.80,title)
        ax=f.add_axes([.10+.48*j,.515,.297,.24])
        setup(ax,CONDS,lim,ticks)
        for i,c in enumerate(CONDS):
            r=one('fig1_primary',condition=c,baseline='Raw2')
            t=ci(r,m) if c=='H5' else ci(one('fig1_simultaneous',condition=c,metric=m),simultaneous=True)
            mark(ax,i,t, TEAL if i<2 else ORANGE,'o' if i<2 else 's',show=fmt)
    label(f,.035,.39,'c    F1 difference by layout (pp)')
    f.text(.965,.39,'Lower LOH and higher F1 favor B11.s0',ha='right',va='center',fontsize=8.5,color=SUB)
    ax=f.add_axes([.10,.178,.86,.16])
    scale=TwoSlopeNorm(0,-6,14)
    palette=LinearSegmentedColormap.from_list('gain',[ORANGE,'#f9faf8',TEAL])
    for y,c in enumerate(CONDS):
        for x in range(16):
            r=one('fig1_layouts',condition=c,layout=f'L{x+1:02}')
            v=float(r['f1_x'])-float(r['f1_y'])
            ax.add_patch(Rectangle((x-.5,y-.5),1,1,facecolor=palette(scale(v)),ec='white',lw=.9))
            ax.text(x,y,format(v,'.1f').replace('-0.0','0.0'),ha='center',va='center',
                    color='white' if v>=9.4 or v<=-4.1 else INK,fontsize=8.2)
    ax.set(xlim=(-.5,15.5),ylim=(2.5,-.5))
    ax.set_xticks(range(16),[f'L{k+1:02}' for k in range(16)])
    ax.set_yticks(range(3),CONDS)
    caption(f,CAPS+'\n95% paired intervals: pointwise for H5 and simultaneous across the four W5 / H10 endpoints.',.03)
    return f


def background():
    f=frame('The effect reverses on native impacts',
        'First row of panels: one processed impact minus the same raw impact. Second row: paired changes to the input PSD.',
        5.95)
    for j,(m,title,lim,ticks,lim2,ticks2,form) in enumerate([
        ('f1','F1 (pp)',(-8,18),[-6,0,6,12,18],(-6,6),[-6,-3,0,3,6],'+.2f'),
        ('loh','held-impact error',(-.19,.115),[-.15,-.1,-.05,0,.05,.1],(-.11,.11),[-.1,-.05,0,.05,.1],'+.4f')]):
        x=.132+j*.48
        label(f,.035+.48*j,.799,'ab'[j]+'    B11.s0 vs. Raw1, '+title)
        ax=f.add_axes([x,.59,.266,.153])
        setup(ax,['H5','Native'],lim,ticks)
        for i,kind in enumerate(['fresh4_mean','native']):
            r=one('same_hit',metric=m,input=kind)
            mark(ax,i,ci(r),[TEAL,ORANGE][i],['o','s'][i],show='+.3f' if j==0 else '+.5f')
        label(f,.035+.48*j,.475,'cd'[j]+'    PSD change vs. S, '+title)
        ax=f.add_axes([x,.265,.266,.153])
        setup(ax,['A minus S','B minus S'],lim2,ticks2)
        for i,tag in enumerate('AB'):
            r=one('fig2_simultaneous',variant=tag,metric=m)
            mark(ax,i,ci(r,simultaneous=True),[ORANGE,TEAL][i],['s','o'][i],show=form)
    caption(f,'a–b   All 256 impacts. H5 adds 5 dB heterogeneous colored noise. Native has no added noise. Pointwise 95% intervals.\n'
              'c–d   Impacts 2–8 only (224). S uses the pre-first background. A uses the preceding 512 samples with a 20-sample gap.\n'
              '         B replaces the 0.8–10 Hz PSD by its 20–45 Hz median. B is diagnostic only. Four simultaneous 95% intervals.')
    return f


def risk():
    f=frame('Weak-mode recovery and false nominations',
        'Each comparison uses 64 synthetic parents per stratum, three noise spectra and two paired draws per spectrum.',5.8)
    key(f,[('Isolated target',BLUE,'o'),('Near a neighbor',ORANGE,'D')],.811,.967)
    names=['Raw','Wsingle','Init-EBP','SC-Tune.s0','SC-Tune.s1','B01.s0','B01.s1','B11.s0','B11.s1']
    for j,(table,col,lim,ticks,title) in enumerate([
        ('fig3_target','TPR_target_pct',(-3,66),[0,20,40,60],'a    Target hit rate (%)'),
        ('fig3_target','FPR_removed_pct',(-.28,6.6),[0,2,4,6],'b    Removal FPR (%)'),
        ('fig3_noise','stable_roots_mean',(0,6.7),[0,2,4,6],'c    Pure-noise poles')]):
        x=.152+j*.283
        label(f,x,.739,title)
        ax=f.add_axes([x,.207,.235,.492])
        setup(ax,names if j==0 else ['']*len(names),lim,ticks,False)
        ax.axhspan(6.52,7.48,fc='#e2f2ee',zorder=-3)
        if j==0:
            ax.get_yticklabels()[7].set_weight('bold')
        for i,method in enumerate(names):
            a,b=[float(one(table,method=method,kind=k,spectrum='all')[col]) for k in ('isolated','near')]
            ax.plot([a,b],[i-.11,i+.11],lw=1.3,c='#94a7ae')
            for v,k,o,mk in [(a,BLUE,-.11,'o'),(b,ORANGE,.11,'D')]:
                ax.plot(v,i+o,mk,ms=5.3,c=k,mec='white',mew=.55)
    caption(f,'b   Unassigned stable pole within ±8 Hz after matching all remaining true modes. B11.s0: 0/384 isolated, 15/384 near.\n'
              'c   Mean stable nominations per pure-noise record. No empty-reference F1 is defined. Rows show point estimates.')
    return f


def readout():
    f=frame('Pole selection and residue estimation',
        'a–b   B11.s0 minus Raw2 in H5. Methods identify their own poles or share the short- or long-window reference poles.',6.2)
    for j,(m,name,lim,ticks) in enumerate([('phase','a    Phase error (degrees)',(-.3,6.6),[0,2,4,6]),
                                            ('amp','b    Amplitude error (dB)',(-.25,1.25),[-.2,0,.4,.8,1.2])]):
        label(f,.034+.49*j,.811,name)
        ax=f.add_axes([.153+.486*j,.578,.249,.194])
        setup(ax,['Free','Fixed short','Fixed long'],lim,ticks)
        r=one('fig1_primary',condition='H5',baseline='Raw2')
        mark(ax,0,ci(r,m+'_common'),BLUE,show='+.2f')
        for i,ref in enumerate(['R4_short','R4_long']):
            r=one('fig4_fixed',input='fresh4_mean',reference=ref,base='Raw2')
            mark(ax,1+i,ci(r,m),ORANGE,'s',show='+.2f')
    f.text(.034,.469,'c–d   Same B11.s0 poles, new H1 minus B11.s0.',color=SUB,fontsize=9)
    key(f,[('Raw1 H1',TEAL,'o'),('Wsingle H1',ORANGE,'D')],.475,.97)
    for j,(m,name,lim,ticks) in enumerate([
          ('phase_common','c    Phase error (degrees)',(-6,.42),[-6,-4,-2,0]),
          ('loh','d    Held-impact error',(-.009,.047),[0,.01,.02,.03,.04])]):
        label(f,.034+.49*j,.409,name)
        ax=f.add_axes([.108+.486*j,.163,.337,.20])
        setup(ax,CONDS,lim,ticks)
        for i,c in enumerate(CONDS):
            for cand,style,color,group in [('poles+Raw1','o',TEAL,-.148),('poles+Wsingle','D',ORANGE,.148)]:
                r=one('fig4_secondary',condition=c,reference='R4_short',candidate=cand,baseline='B11.s0')
                mark(ax,i,ci(r,m),color,style,group)
    caption(f,'All panels show changes in error. Negative values favor the first method. Pointwise 95% intervals by layout.\n'
              'Fixed reference poles (a–b) and reused candidate poles (c–d) estimate different effects. Panels c–d are exploratory.',.029)
    return f


def main():
    OUT.mkdir(exist_ok=True)
    with PdfPages(OUT/'All_figures.pdf',metadata=META) as pdf:
        for fun,name in [(eth,'Fig1_paired'),(background,'Fig2_native'),(risk,'Fig3_removal'),(readout,'Fig4_phase')]:
            f=fun()
            f.savefig(OUT/(name+'.png'),dpi=320)
            f.savefig(OUT/(name+'.svg'),metadata={'Date':None})
            f.savefig(OUT/(name+'.pdf'),metadata=META)
            pdf.savefig(f)
            plt.close(f)


if __name__=='__main__':
    main()

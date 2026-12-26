"""Figures generated solely from the sealed score and energy tables."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

PANELS={'Q':'Simulation','T':'Truss','F':'Frame'}
C={'raw':'#666775','Wjoint':'#8565ab','MC':'#455a76','A':'#cd633a','Guard':'#067b69','Norm':'#9d7641','Tune':'#126eb3',
   'Cap':'#9a6a25','Bound':'#7b9d45','Local':'#558cc9','Dead':'#32648b','Soft':'#d5a634'}
CALS=['L4','Cool','Hot','Tilt','L1','Half','Quarter']
SHORT=['4x','-3 dB','+3 dB','Tilt','1x','1/2','1/4']
plt.rcParams.update({'font.size':10,'axes.titlesize':12,'axes.labelsize':10,'text.color':'#21324a','axes.labelcolor':'#21324a',
    'axes.titlecolor':'#162f49','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#b7bec8',
    'legend.frameon':False,'axes.axisbelow':True,'grid.color':'#e4e9ef','axes.titleweight':'bold'})
def create(cols,rows,title,sub,w=13.4,h=7.5):
    f,axes=plt.subplots(rows,cols,figsize=(w,h),squeeze=False)
    f.text(.065,.965,title,va='top',size=17,weight='bold')
    f.text(.065,.912,sub,va='top',size=10,color='#556674')
    f.subplots_adjust(left=.074,right=.982,top=.79,bottom=.13,hspace=.54,wspace=.29)
    return f,axes
def finish(f,dest,name,note,methods=()):
    if methods:
        f.legend(handles=[Line2D([0],[0],lw=3,color=C[m],label=m) for m in methods],
            loc='upper center',bbox_to_anchor=(.5,.889),ncol=len(methods))
    f.text(.065,.02,note,fontsize=9,color='#556674')
    path=dest/(name+'.png')
    assert not path.exists()
    f.savefig(path,dpi=140,facecolor='white');plt.close(f)
def select(t,**kw):
    for k,v in kw.items():t=t[t[k]==v]
    return t
def val(t,k,**kw):
    v=select(t,**kw)
    assert len(v)==1,(len(v),kw,k)
    return float(v[k].iloc[0])
def dot(ax,x,y,m):
    ax.plot(x,y,marker='o',markersize=4,lw=1.8,c=C[m],label=m)
def zero(ax,y=0):
    ax.grid(axis='y');ax.axhline(y,ls='--',color='#303e4d',lw=.9)
def phenotype(dest,k,h,b,model,drive,sign):
    f,a=create(3,2,'Where does the high-SNR error come from?',
        'Added colored noise, 16 quiet records. Energy is measured in the modal band, relative to the added noise.',h=8.7)
    ms=list(dict.fromkeys(['MC','A','Guard',model]))
    for j,(p,name) in enumerate(PANELS.items()):
        ax=a[0,j];ax.set_title(name);t=select(h,panel=p,kind='Added',cal='L16',gate=3)
        for m in ms:
            dot(ax,[10,20,30],[val(t,'over_pair',method=m,db=n) for n in (10,20,30)],m)
        ax.set_xticks([10,20,30]);ax.set_xlabel('Added SNR (dB)');ax.set_ylim(bottom=0)
        zero(ax,1)
        if not j:ax.set_ylabel('Error / added energy')
        t=select(b,panel=p,kind='Added',db=30,cal='L16').set_index('region')
        ax=a[1,j];x=np.arange(3)
        for q,m in enumerate(ms):
            ax.bar(x+(q-(len(ms)-1)/2)*.2,t.loc[['peak','shoulder','offlow'],m+'_excess'],.19,color=C[m])
        zero(ax,0);ax.set_xticks(x,['Peak','Middle','Low floor'])
        ax.set_title('30 dB excess by region',size=11)
        if not j:ax.set_ylabel('Excess / total added energy')
    finish(f,dest,'energy','Dashed lines mark raw. The three lower bars of each color sum to its excess above raw. Regions are defined after inference.',ms)
    f,a=create(3,2,'Update direction and dynamic range','Colored noise, 16 quiet records. A small residual alone cannot prove a correct direction.',h=8.2)
    for j,(p,name) in enumerate(PANELS.items()):
        t=select(drive,panel=p,spectrum='Color',cal='L16',kind='Added').sort_values('db')
        ax=a[0,j];ax.set_title(name)
        for k,c in [('rms','#126eb3'),('peak','#cd633a')]:
            ax.fill_between(t.db,t[k+'_p05'],t[k+'_p95'],color=c,alpha=.12)
            ax.plot(t.db,t[k+'_p50'],color=c,marker='o',lw=2,label='RMS' if k=='rms' else 'Peak')
        ax.set_xticks([10,20,30]);ax.set_yscale('log');ax.grid(axis='y')
        ax.set_xlabel('Added SNR (dB)')
        if not j:ax.set_ylabel('Internal units (log scale)');ax.legend(ncol=2)
        t=select(sign,panel=p,spectrum='Color',cal='L16',kind='Added')
        ax=a[1,j];u=[];labels=[]
        for n in (10,20,30):
            for l in ('white','head'):
                row=select(t,db=n,layer=l).iloc[0]
                u.append([100*row[k]/row.n for k in ['benefit','over','wrong','none']])
                labels.append(str(n)+(' W' if l=='white' else ' H'))
        v=np.asarray(u).T
        for i,c in enumerate(['#167961','#dba53f','#c34a35','#bcc7cf']):
            ax.bar(np.arange(6),v[i],color=c,width=.84,bottom=v[:i].sum(0))
        ax.set_ylim(0,100);ax.set_xticks(np.arange(6),labels,fontsize=8.5)
        if not j:ax.set_ylabel('Impacts (%)')
    f.legend(handles=[Patch(color=k,label=l) for k,l in zip(['#167961','#dba53f','#c34a35','#bcc7cf'],
               ['Helpful at full strength','Overshoot','Unhelpful first derivative','No change'])],
             loc='upper center',bbox_to_anchor=(.5,.89),ncol=4)
    finish(f,dest,'direction','Top bands show the 5th to 95th percentiles across impacts. W is the MC update, H the incremental color head. Replicates are paired.')
def alarms(dest,k,h,ms,active):
    f,a=create(2,1,'White input, estimated spectrum','5 dB. The statistical protection checks the independent quiet record before activating the color head.',h=5.5)
    ax=a[0,0];ix=np.arange(3)
    groups=['A','Soft','Dead','Guard']+(['Tune'] if 'Tune' in ms else [])
    for i,m in enumerate(groups):
        t=select(h if m=='Tune' else k,spectrum='W',cal='L4',gate=3,db=5)
        u=[100*(val(t,'f1',method=m,panel=p)-val(t,'f1',method='MC',panel=p)) for p in PANELS]
        ax.bar(ix+.16*(i-(len(groups)-1)/2),u,width=.15,color=C[m])
    ax.set_xticks(ix,list(PANELS.values()));ax.set_ylabel('Joint F1 difference vs MC (pp)');zero(ax)
    ax=a[0,1];sub=['L4','L1','Half','Quarter']
    for i,p in enumerate(PANELS):
        t=select(active,panel=p,spectrum='W')
        ax.bar(np.arange(4)+.25*(i-1),[val(t,'rate',cal=n)*100 for n in sub],.24,color=['#506c89','#c68333','#009795'][i],label=PANELS[p])
    ax.set_xticks(np.arange(4),['4x','1x','1/2','1/4']);ax.legend(ncol=3,fontsize=9)
    ax.set_ylabel('White noise opening rate (%)');ax.set_ylim(0,1.33*max(1,ax.get_ylim()[1]));zero(ax,.5)
    f.subplots_adjust(bottom=.21,top=.73)
    finish(f,dest,'white','Left compares four-window calibration. Right shows the actual number of openings per quiet record as a percentage. Dashed at nominal 0.5%.',groups)
def low(dest,h,ms):
    f,a=create(3,2,'Two modal operating points','Matched four-window calibration, average over three colored spectra. Increase in joint F1 over raw.',h=7.2)
    methods=['Wjoint']+ms;ix=np.arange(len(methods))
    for j,(p,name) in enumerate(PANELS.items()):
        for i,n in enumerate([0,5]):
            t=select(h,panel=p,cal='L4',db=n,kind='Added');ax=a[i,j]
            for s,g in enumerate([3,4]):
                z=select(t,gate=g)
                x=100*np.array([val(z,'f1',method=m)-val(z,'f1',method='raw') for m in methods])
                ax.bar(ix+(s-.5)*.41,x,width=.39,color=[C[m] for m in methods],alpha=1 if not s else .5)
            ax.set_title(name+'  /  '+str(n)+' dB');ax.set_xticks(ix,methods,fontsize=9)
            zero(ax)
            if not j:ax.set_ylabel('F1 gain (pp)')
    f.legend(handles=[Patch(color='#274364',label='3 orders  (primary)'),Patch(color='#274364',alpha=.5,label='4 orders')],
             loc='upper center',bbox_to_anchor=(.5,.886),ncol=2)
    finish(f,dest,'low','F1 combines frequency and mode-shape matches. Mechanical truth is available only in simulation. Physical tests use native references.')
def drift(dest,h,model):
    f,a=create(3,2,'Only the quiet record changes','Top compares 5 dB joint F1. Bottom compares 30 dB error energy to the unprocessed input. Three-order chains.',h=7.8)
    ms=list(dict.fromkeys(['Wjoint','A','Guard',model]))
    for j,(p,name) in enumerate(PANELS.items()):
        for i,n in enumerate([5,30]):
            t=select(h,panel=p,gate=3,kind='Added',db=n)
            ax=a[i,j];ax.set_title(name+'  /  '+str(n)+' dB')
            for m in ms:
                q=[val(t,'f1',method=m,cal=c)*100 if not i else val(t,'over_pair',method=m,cal=c) for c in CALS]
                dot(ax,np.arange(len(q)),q,m)
            ax.set_xticks(np.arange(7),SHORT,fontsize=8)
            zero(ax,100*val(t,'f1',method='raw',cal='L4') if not i else 1)
            if not j:ax.set_ylabel('Joint F1 (%)' if not i else 'Error / added energy')
            if i:ax.set_yscale('log')
    finish(f,dest,'stress','Dashed lines mark raw. First four use four windows. The fractional windows are zero-padded for estimation only.',ms)
def deltas(dest,t,model):
    f,a=create(3,1,'High-SNR protection checks for '+model,'Changed modal identification vs raw, 16 quiet records. Negative values indicate lost joint F1.',h=5.6)
    for j,(p,name) in enumerate(PANELS.items()):
        ax=a[0,j];ax.set_title(name)
        z=select(t,panel=p,cal='L16',method=model)
        order=[('Added',10),('Added',20),('Added',30),('Probe',30)]
        for i,(k,n) in enumerate(order):
            v=select(z,kind=k,db=n).iloc[0]
            x=v.f1_pp
            color='#067b69' if v.passed else '#be482d'
            if p=='Q':ax.plot([v.f1_pp_lo,v.f1_pp_hi],[3-i]*2,color=color,lw=1.4)
            ax.scatter(x,3-i,color=color,s=70,zorder=3,edgecolors='white')
        ax.set_yticks([3,2,1,0],['10 dB','20 dB','30 dB','Probe'])
        ax.set_ylim(-.45,3.45);ax.axvline(-1,c='#444455',lw=1.,ls='--')
        ax.set_xlabel('Joint F1 difference (pp)');ax.grid(axis='x')
    f.subplots_adjust(bottom=.23,top=.75)
    finish(f,dest,'gates','Dashed at -1 pp. Red indicates failure on any primary metric, including energy or held-out prediction. Only simulation has cluster intervals.')
def train(dest,log):
    f,a=create(2,1,'Lightweight color-head updates','Normalized residual MSE and unclipped gradient norm. Curves use trailing averages of 32 structures.',h=5.2)
    for ax,k,title in zip(a[0],['mse','gradient'],['Residual MSE','Gradient norm']):
        ax.set_title(title)
        for m,v in log.groupby('arm'):
            v=v.sort_values('step');ax.plot(v.step,v[k].rolling(32,min_periods=32).mean(),label=m)
        ax.grid(axis='y');ax.legend();ax.set_xlabel('Additional updates')
    f.subplots_adjust(bottom=.22,top=.75)
    finish(f,dest,'training','The two heads start from their own 512-step checkpoint. Both heads train on the same simulated examples. The white prior stays frozen.')

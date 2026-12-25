"""Render directly from published rows. All intervals pair force clusters."""
from evidence_checks import *
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from paired_summary import summarize,controls
from field_gap import fields

def render():
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'savefig.dpi':155,'font.family':'DejaVu Sans','axes.titleweight':'bold'})
    def finish(f,name,txt):
        f.text(.035,.018,txt,fontsize=9,color='#42556c')
        f.tight_layout(rect=(.012,.06,.995,.945),h_pad=1.65,w_pad=2.1)
        f.savefig(out/(name+'.png'),facecolor='white');plt.close(f)
    z=tab(out/'cells.csv')
    a=z[(z.db==5)&z.focus.eq('weak')]
    f,ax=plt.subplots(2,2,figsize=(11,7.1))
    f.suptitle('Matched weak modes   /   5 dB added noise   /   one pole pair changed at a time',weight='bold',fontsize=14)
    palette=['#164e83','#c65e20','#16806c','#865196']
    for axis,(metric,yname) in zip(ax.flat,[('res_err','Absolute residue error (%)'),('cpx','Complex mode-pair error at true frequency (%)'),
            ('pair','Mode-pair amplitude at true frequency (% of truth)'),('forecast','Third-hit relative error change (pp)')]):
        for i,(method,batch) in enumerate([('CC','O'),('CC','V'),('Wjoint','O'),('Wjoint','V')]):
            sub=a[a.batch.eq(batch)&a.readout.eq(method)].set_index('cell').loc[variants]
            value=sub[metric].to_numpy()
            if metric=='forecast':value=value-value[0]
            axis.plot(np.arange(5),100*value,marker='o' if batch=='O' else 's',
                      color=palette[(i//2)*2],ls='-' if batch=='O' else '--',label=method+' / '+batch)
        if metric=='pair':axis.axhline(100,color='#555555',lw=.8,ls=':')
        if metric=='forecast':axis.axhline(0,color='#555555',lw=.8,ls=':')
        axis.set_xticks(np.arange(5),['Blind','True f','True decay','Both','True list'])
        axis.axvline(3.5,color='#b9c5cb',ls=':',lw=.9)
        axis.set_title(yname,fontsize=10.5,loc='left');axis.grid(axis='y',alpha=.18)
    ax[0,0].legend(fontsize=8,ncol=2,frameon=False)
    finish(f,'swap','Parent means over matched items. Last column changes the whole catalogue. Positive third-hit change = worse.')
    z=tab(out/'intervals.csv')
    z=z[(z.db==5)&z.focus.eq('weak')&z.readout.isin(['CC','Wjoint'])]
    fig,axes=plt.subplots(1,3,figsize=(12.6,5.9))
    fig.suptitle('Which correction helps?   /   matched weak modes at 5 dB',weight='bold',fontsize=14)
    labels=[]
    for j,(m,label) in enumerate([('res_err','Residue error'),('cpx','Complex response error'),('forecast','Held-out prediction')]):
        axis=axes[j];axis.axvline(0,color='#222c48',lw=.9)
        for i,(meth,b) in enumerate([('CC','O'),('CC','V'),('Wjoint','O'),('Wjoint','V')]):
            d=z[(z.metric==m)&z.readout.eq(meth)&z.batch.eq(b)].set_index('effect')
            for p,e in enumerate(['D0','F0','both']):
                score=d.loc[e]
                y=i*4+p
                if not j:labels.append((y,meth+' '+b+'  '+['decay','frequency','both'][p]))
                axis.hlines(y,score.low*100,score.high*100,color=palette[p],lw=2)
                axis.plot(score['mean']*100,y,'o',color=palette[p],ms=5)
        axis.set_yticks([r[0] for r in labels],[r[1] if not j else '' for r in labels],fontsize=9)
        axis.set_title(label);axis.invert_yaxis();axis.grid(axis='x',alpha=.14)
        axis.set_xlabel('Error reduction (pp)')
    finish(fig,'effects','Right of zero = smaller error. 95% intervals resample six hammer-force clusters. O and V reuse the same structures.')
    d=tab(out/'controls.csv')
    f,ax=plt.subplots(1,2,figsize=(11,5))
    f.suptitle('Damping estimates before and after denoising   /   5 dB',weight='bold',fontsize=14)
    for a,focus in zip(ax,['weak','other']):
        methods=['continuous','FOH','clean','raw','MC','CC','Wjoint','M']
        for i,b in enumerate(['O','V']):
            sub=d[(d.focus==focus)&((d.db==-1)|((d.db==5)&(d.batch==b)&(d.spectrum=='ALL')))].set_index('method').loc[methods]
            y=np.arange(8)+(i-.5)*.22
            a.hlines(y,sub.zratio_lo,sub.zratio_hi,color=palette[i],lw=1.6)
            a.scatter(sub.zratio_med,y,c=palette[i],s=24,label=b)
        a.set_yticks(np.arange(8),['Exact grid','Infinite FOH','Finite clean','Noisy raw','MC','CC','Wjoint','M'])
        a.invert_yaxis();a.axvline(1,color='#404448',lw=1,ls='--')
        a.set_xlabel('Estimated damping ratio / truth');a.grid(axis='x',alpha=.18)
        a.set_title({'weak':'Weak modes','other':'Other modes'}[focus]);a.legend(loc='upper right',frameon=False)
    finish(f,'before','Median and 10th to 90th percentiles on each method’s own matches. The three clean controls are shared. Different match sets.')
    d=tab(out/'field_sites.csv')
    d=d[(d.panel=='T')&(d.db==5)&(d.spectrum=='X')]
    f,ax=plt.subplots(1,2,figsize=(11,4.9),sharey=True)
    f.suptitle('IPPT truss   /   X noise at 5 dB   /   CC_W minus Wjoint',weight='bold',fontsize=14)
    for a,b in zip(ax,['O','V']):
        x=d[d.batch.eq(b)].sort_values('uid');y=np.arange(len(x))
        for i,(key,lab) in enumerate([('count_effect','Proposals'),('match_effect','Frequency'),('mac_effect','MAC')]):
            a.barh(y+.19*(i-1),100*x[key],color=palette[i],height=.18,label=lab)
        a.scatter(100*x.delta,y,color='#17243b',marker='D',s=26,zorder=3,label='Net')
        a.set_yticks(y,x.site);a.grid(axis='x',alpha=.2);a.axvline(0,lw=.9,color='#555555')
        a.set_title('Noise '+b);a.set_xlabel('Joint F1 difference (pp)')
    ax[0].invert_yaxis()
    f.legend(loc='lower center',ncol=4,bbox_to_anchor=(.5,.05),frameon=False)
    f.text(.035,.02,'Symmetric decomposition by table. These are changes in the score, not causal effects of individual processing stages.',fontsize=9)
    f.tight_layout(rect=(.012,.115,.995,.93));f.savefig(out/'truss.png');plt.close(f)

def run():
    a,t,c=load()
    print('validated',len(a),len(t),len(c),flush=True)
    fields()
    print('field gap closed',flush=True)
    gate=summarize(a,t)
    print('single decay gate',gate,flush=True)
    controls(t,c)
    print('controls paired',flush=True)
    render()
    save(dict(inference=0,updates=0,gate=gate,arithmetic=deltas,
              code={p:sha(root/p) for p in ['PROTOCOL.md','audit_archive.py','separate_poles.py',
                    'evidence_checks.py','paired_summary.py','field_gap.py','report_figures.py']},
              files={p.name:sha(p) for p in out.iterdir() if p.name not in ['console.log','OK.json']}),'OK')
    print('complete',len(list(out.iterdir())),flush=True)
if __name__=='__main__':run()

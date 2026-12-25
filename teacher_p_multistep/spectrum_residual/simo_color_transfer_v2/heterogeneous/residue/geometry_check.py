"""Read-only joins and numerical sensitivity for the released crossing diagnostics."""
import sys,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
D=root/'artifacts'
out=D/sys.argv[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(t,z):
    t.to_csv(out/(z+'.csv'),float_format='%.12g',index=False,lineterminator='\n')
def check(p):
    k=D/p/'OK.json'
    a=json.loads(k.read_text())
    for n,v in a['files'].items():assert sha(k.parent/n)==v,(p,n)
    return a
groups=['resstats','resref','resneighbor']
man={v:check(v) for v in groups}
orig={v:sha(D/v/'OK.json') for v in groups}
assert man['resneighbor']['supplement']==orig['resref'] and man['resref']['source']==orig['resstats']==man['resneighbor']['main']
assert man['resneighbor']['budget']['waveforms']==1584
assert not any(h['updates'] for h in man.values())
for name in man['resstats']['input_archives']:
    check(name)
    assert man['resstats']['input_archives'][name]==sha(D/name/'OK.json')
ref=pd.read_csv(D/'resref'/'selected_neighbor.csv')
base=pd.read_csv(D/'resstats'/'matched_references.csv')
nn=pd.read_csv(D/'resneighbor'/'nearest.csv.gz')
freeze=pd.read_csv(D/'resstats'/'macro.csv')
primary=pd.read_csv(D/'resstats'/'decomposition.csv')
ctrl=pd.read_csv(D/'resref'/'input_differences.csv')
# All macro F1 cells must agree with the separately computed decomposition and with the input control.
scores=freeze.set_index(['dataset','area','kind','method'])
for t in primary.itertuples(index=False):
    aa=scores.loc[(t.dataset,t.area,'free',t.method),'f1']
    bb=scores.loc[(t.dataset,t.area,'free',t.base),'f1']
    q=ctrl[(ctrl.dataset==t.dataset)&(ctrl.method==t.method)&(ctrl.base==t.base)&
          (ctrl.area==t.area)&(ctrl.metric=='actual')]
    assert len(q)==2
    for reported in [t.f1_delta,t.f1_response+t.f1_catalog,*q['mean'].values]:
        assert abs(aa-bb-reported)<1.e-9
K=['dataset','uid','batch','case','cell','db','spectrum','holdout','mode']
col=base[base.both.eq(True)&base.area.eq('color')].copy()
agree=ref.merge(col[K+['event','aligned','nM','nMU']],on=K,validate='m:1')
assert len(agree)==2*len(col)==15256
agree['simple']=agree.aligned.eq(1)&agree.nMU.eq(1)&agree.nM.eq(1)
assert (agree['mac_delta']-agree.selected-agree.neighbors).abs().max()<1e-8
sets={'all':agree,'gap_ge4':agree[agree.gap>=4],
      'simple':agree[agree.simple],'simple_gap_ge4':agree[agree.simple & (agree.gap>=4)]}
records=[]
for label,d in sets.items():
    for key,q in d.groupby(['dataset','source']):
        for event,z in [('all',q),*list(q.groupby('event'))]:
            if z.empty:continue
            lev=z.assign(s_abs=z.selected.abs(),n_abs=z.neighbors.abs()).groupby('uid')[
               ['bb','aa','mac_delta','selected','neighbors','s_abs','n_abs']].mean().mean()
            records.append(dict(dataset=key[0],source=key[1],group=label,event=event,n=len(z),units=z.uid.nunique(),
                losses=(z.changed==-1).sum(),gains=(z.changed==1).sum(),**lev.to_dict()))
save(pd.DataFrame(records),'geometry')
a=nn[nn.catalog.eq('M')].merge(col[K+['event','aligned','nMU','nM','aa_mac']],on=K,validate='1:1')
assert len(a)==len(col)
assert (a.actual_mac-a.aa_mac).abs().max()<1.e-8
b=a.merge(agree[agree.source.eq('held')][K+['aa','simple','gap']].rename(columns={'gap':'mixed_gap'}),on=K,validate='1:1')
assert (b.heldmac-b.aa).abs().max()<1.e-7
usable=b[b.nearest.notna()].copy()
full=[]
for rule,pool in [('all',usable),('both_close',usable[usable.other_inside]),('single_match',usable[usable.simple])]:
    for x,q in pool.groupby('dataset'):
        for event,z in [('all',q),*list(q.groupby('event'))]:
            for inp in ['raw','original']:
                m=z[inp+'_changed'];loss=z[inp+'_drop_neighbor'];cost=z[inp+'_local_neighbor']
                assert (z[inp+'_delta']-(z[inp+'_without']-z[inp+'mac'])).abs().max()<1.e-8
                for desc,pick in [('all',m.notna()),('regained',m.eq(1)),('lost',m.eq(-1))]:
                    if not pick.any():continue
                    full.append(dict(dataset=x,variable=rule,source=inp,event=event,transition=desc,
                          n=pick.sum(),parents=z.uid[pick].nunique(),
                          both=((loss>0)&(cost>0)&pick).sum(),global_only=((loss>0)&(cost<=0)&pick).sum(),
                          local_only=((loss<=0)&(cost>0)&pick).sum(),neither=((loss<=0)&(cost<=0)&pick).sum(),
                          change=z[inp+'_delta'][pick].mean(),err=loss[pick].mean(),local=cost[pick].mean()))
save(pd.DataFrame(full),'predictive_cost')
# Joint check of only the originally highlighted two replicates, keeping a third replicate as context.
scan=usable[(usable.dataset=='field')&usable['case'].eq('M4')&usable.holdout.eq(0)&
            usable.db.eq(0)&usable.spectrum.eq('Mx')&usable['mode'].eq(6)]
assert len(scan)==3 and np.allclose(scan.fd,738.565102,atol=.0001)
save(scan,'m4_738')
plt.rcParams.update({'font.size':10.8,'axes.spines.top':False,'axes.spines.right':False,'font.family':'DejaVu Sans'})
fig,(ax,ay)=plt.subplots(1,2,figsize=(12.8,4.55),constrained_layout=False)
fig.subplots_adjust(left=.17,right=.98,bottom=.2,top=.77,wspace=.48)
fig.suptitle('Which change matters for the recovered shape?',fontsize=17,fontweight='bold',y=.978,x=.53)
fig.text(.53,.87,'IPPT truss M4   /   738.565 Hz reference   /   0 dB mixed spectrum   /   selected diagnostic',ha='center',color='#415065')
A=agree[(agree.dataset=='field')&agree['case'].eq('M4')&agree.source.eq('held')&agree.holdout.eq(0)&
         agree.db.eq(0)&agree.spectrum.eq('Mx')&agree['mode'].eq(6)]
for i,(j,c) in enumerate([('K','#116c72'),('Q','#ab4421')]):
    curve=A[A.batch.eq(j)].iloc[0]
    line=scan[scan.batch.eq(j)].iloc[0]
    for aa,v in [(ax,[curve.bb,curve.ab,curve.ba,curve.aa]),(ay,[line.heldmac,line.held_without,line.rawmac,line.raw_without])]:
        y=3-np.arange(4)+(.13 if not i else -.13)
        aa.scatter(v,y,color=c,s=57,zorder=3,label='Batch '+j)
        for value,yy in zip(v,y,strict=True):aa.text(value+(.019 if value<.19 else -.019),yy,format(value,'.3f'),ha=('left' if value<.19 else 'right'),va='center',color=c,fontsize=9)
ax.set_title('Swap target and remaining poles',fontsize=12,fontweight='bold')
ay.set_title('Keep the matched M pole',fontsize=12,fontweight='bold')
for aa,ticks in [(ax,['MU list','Only target from M','Only others from M','M list']),
                 (ay,['Held / full list','Held / omit nearest','Noisy / full list','Noisy / omit nearest'])]:
    aa.axvline(.8,color='#657388',lw=1,ls='--')
    aa.set_ylim(-.5,3.5);aa.set_xlim(0,1.035)
    aa.set_xticks([0,.2,.4,.6,.8,1])
    aa.set_xlabel('Complex MAC to the reference shape')
    aa.set_yticks([3,2,1,0],ticks)
    aa.grid(axis='x',color='#e6e9ee',lw=.7)
    aa.set_axisbelow(True)
ax.legend(ncol=1,loc='upper left',frameon=False,fontsize=9)
fig.text(.02,.032,'Dashed line = original MAC cutoff.  Held = original reference hit.  Noisy = raw two-impact fit.  These are diagnostic refits, not deployed scores.',fontsize=10,color='#415065')
fig.savefig(out/'held_738.png',dpi=150,bbox_inches='tight')
plt.close(fig)
report=dict(updates=0,network_calls=0,inputs=orig,script=sha(Path(__file__)),joined=len(a),
    overlap=len(usable),files={f.name:sha(f) for f in out.iterdir() if f.suffix in ('.txt','.csv','.png')})
(out/'OK.json').write_text(json.dumps(report,allow_nan=False,sort_keys=True,indent=1)+'\n')
print(report)

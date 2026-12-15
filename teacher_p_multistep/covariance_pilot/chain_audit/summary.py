"""Aggregate matched records with stratified parent resampling, draw the illustrative example."""
from pathlib import Path
from collections import Counter,defaultdict
import json,csv,hashlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
base=Path.cwd()/'conv_cp_runs/teacher_p_sensor_covariance_pair_v1'
out=base/'run01'
root=base/'chain_audit/run01'
def read(name,where=root):
    with (where/(name+'.csv')).open(encoding='utf-8') as f:return list(csv.DictReader(f))
def sel(q,**kw):return [r for r in q if all(r[k]==str(v) for k,v in kw.items())]
def ax(q,key):return np.array([float(r[key]) for r in q])
def trace(q,k):
    by=defaultdict(list)
    for r in q:by[r['pid']].append(float(r[k]))
    assert len(by)==64 and len({len(z) for z in by.values()})==1
    return np.array([np.mean(by[a]) for a in sorted(by)])
gen=np.random.default_rng(2026121509)
ix=np.hstack([gen.integers(i,i+16,(10000,16)) for i in range(0,64,16)])
def stat(y):
    return [y.mean(),*np.percentile(y[ix].mean(1),[2.5,97.5])]
def scalar(x):return x.item() if hasattr(x,'item') else x
results={}
low=read('LOW_BAND_AND_PRECISION')
mix=read('COUNTERFACTUAL')
extra=read('EXTRAS')
cand=read('CANDIDATES')
edge=read('BOUNDARIES')
scan=read('ORDER_ROOTS')
budget=read('FRF_BUDGET')
main=read('PRIMARY',out)
byarm={v['arm']:v for v in main}
def saved(mask):return sel(mix,mask=mask)
for mask,a in [(0,'P4'),(7,'C')]:
    assert abs(ax(saved(mask),'f1').mean()-float(byarm[a]['f1']))<1e-12
    assert len(sel(extra,arm=a))==int(byarm[a]['n_extra'])
    assert all(ax(saved(mask),'hits')+ax(saved(mask),'extras')>=0)
    assert sum(ax(saved(mask),'hits'))==int(byarm[a]['hits'])
    z=sel(extra,arm=a);t=[r for r in z if float(r['fd'])<20]
    results[a+'_extras']=dict(n=len(z),near=sum(ax(z,'distance')<=1),far=sum(ax(z,'distance')>3),below20=len(t),
                              low_median_strength=np.median(ax(t,'strength')),low_median_length=np.median(ax(t,'orders')),
                              below_one_percent=sum(ax(t,'strength')<.01))
results['bands']={}
for b in [10,20,100,160]:
    v=sel(budget,band=b)
    results['bands'][b]={k:stat(trace(v,k)) for k in ['contribution','near','background']}
assert abs(sum(x['contribution'][0] for x in results['bands'].values())-(float(byarm['P4']['frf'])-float(byarm['C']['frf'])))<1.e-12
results['mix']={}
for lab,q in [(str(i),saved(i)) for i in range(8)]+[(a,sel(low,arm=a)) for a in sorted(set(v['arm'] for v in low))]:
    results['mix'][lab]=dict(f1=ax(q,'f1').mean(),delta_vs_P4=stat(trace(q,'f1')-trace(saved(0),'f1')),
      delta_vs_C=stat(trace(q,'f1')-trace(saved(7),'f1')),hits=sum(ax(q,'hits')),extras=sum(ax(q,'extras')),
      weak=sum(ax(q,'weak')),strong=sum(ax(q,'strong')))
phase=[]
for arm,fl in [('C','10'),('P4','01')]:
    c=sel(cand,arm=arm,flip=fl)
    g=sel(edge,arm=arm,flip=fl)
    for e in g:
        if e['kind']!='gap' or 'R' not in e['gate']:continue
        def root_at(k,target):
            key={i:e[i] for i in ['arm','pid','mode','spec','rep']}
            a=sel(scan,**key,order=e[k])
            if not a[0]['root_fd'] or min(abs(float(t['root_fd'])-float(e[target])) for t in a)>1.e-9:
                return None
            r=min(a,key=lambda t:abs(float(t['root_fd'])-float(e[target])))
            assert abs(float(r['root_fd'])-float(e[target]))<1e-9
            return complex(float(r['r_real']),float(r['r_im']))
        u=root_at('order','f_from');v=root_at('next_order','f_to')
        if u is None or v is None:continue
        mag=abs(abs(u)-abs(v))/max(abs(u),abs(v))
        angle=np.angle(u/v);ph=np.sqrt(2*abs(u)*abs(v)*(1-np.cos(angle)))/max(abs(u),abs(v))
        assert abs(np.hypot(mag,ph)-float(e['rel_res']))<1.e-10
        phase.append(dict(**e,rel_magnitude=mag,rel_angle_component=ph,angle_deg=abs(angle)*180/np.pi))
    results['miss_'+arm]=dict(lengths=Counter(r['length'] for r in c),edges=Counter(r['kind'] for r in g),
           mismatch=Counter(r['gate'] for r in g if r['kind']=='gap'),
           path6={s:sum(ax(c,'path_without_'+s)>=6) for s in ['none','F','D','R','DR','FDR']},
           multi=sum(ax(c,'n_multiple')>0),members6=sum(ax(c,'members')>=6))
with (root/'RESIDUE_PHASE.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(phase[0]));w.writeheader();w.writerows(phase)
results['counts']=dict(records=len(saved(0)),gains=len(sel(cand,arm='P4',flip='01')),losses=len(sel(cand,arm='C',flip='10')),
   active=sum(r['route']=='four' for r in sel(read('BAND_EFFECTS'),band='10-100')),exposure='development only',nfe=0,updates=0)
results['sources']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}
(root/'SUMMARY.json').write_text(json.dumps(results,default=scalar,indent=1,allow_nan=False),'utf8')
print(results['bands'])
print(results['mix']['rest'])
print(results['mix']['rest_taper'])
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'font.size':11})
fig,axs=plt.subplots(2,1,figsize=(10,5.6),sharex=True,sharey=True)
for i,(a,color) in enumerate([('P4','#2460a5'),('C','#af4823')]):
    q=[v for v in sel(scan,pid='dev-1-06',spec='L-PSD',rep=1,arm=a) if v['root_fd']]
    ax0=axs[i]; truth=float(q[0]['fd'])
    ax0.axhline(truth,color='#64748b',ls='--',lw=1.1,zorder=1)
    ax0.scatter(ax(q,'order'),ax(q,'root_fd'),s=21,c='#a1adbe',zorder=2)
    chosen=sel(q,selected=1)
    prev=None
    for row in chosen:
        if prev is not None and int(row['order'])-int(prev['order'])==2:
            ax0.plot(ax([prev,row],'order'),ax([prev,row],'root_fd'),c=color,lw=2,zorder=3)
        prev=row
    ax0.scatter(ax(chosen,'order'),ax(chosen,'root_fd'),s=37,c=color,zorder=4)
    ax0.set(xticks=np.arange(2,37,2),xlim=(1,37),ylim=(98.03,99.67),ylabel='阻尼频率（Hz）')
    ax0.set_title(['原四步 P4    连续 17 个阶次，报出','协方差四步 P4-C    两段各连续 4 个阶次，未报出'][i],loc='left',color=color,weight='bold')
    ax0.grid(axis='x',alpha=.16)
axs[1].axvspan(8.1,9.9,color='#edb643',alpha=.2)
axs[1].annotate('8 → 10 阶断开\n复留数变化 44.9%',xy=(9,99.04),xytext=(3.5,98.2),arrowprops=dict(arrowstyle='->',color='#835636'),color='#835636',fontsize=10)
axs[1].set_xlabel('有理模型拟合阶数')
fig.suptitle('同一条 99.09 Hz 单模态记录，峰附近有根，连续性却不同',x=.075,ha='left',fontsize=15,weight='bold')
fig.text(.076,.018,'虚线为真频率，彩色为最终候选的成员，灰色为附近其他合格根。示例取自开发批最大 F1 退化记录。',fontsize=9,color='#46566d')
fig.tight_layout(rect=[0,.044,1,.98]);fig.savefig(root/'CHAIN.png',dpi=140)

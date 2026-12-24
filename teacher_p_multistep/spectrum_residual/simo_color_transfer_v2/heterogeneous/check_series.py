"""Read-only check of published results and their cross-panel interpretation.
No torch, prediction, selection, or optimization. All intervals come from the registered analyses.
"""
import hashlib, csv, json, sys, math
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

H=Path(__file__).resolve().parent/'artifacts'
S=H.parent.parent/'artifacts'

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for z in iter(lambda:f.read(1<<20),b''):h.update(z)
    return h.hexdigest()
def load(p):return json.loads(p.read_text('utf-8'))
def rows(p):
    with p.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def write(p,x):
    with p.open('w',encoding='utf-8',newline='') as f:
        t=csv.DictWriter(f,fieldnames=x[0].keys())
        t.writeheader();t.writerows(x)
def save(p,x):p.write_text(json.dumps(x,allow_nan=False,indent=2)+'\n',encoding='utf-8')

def check(out):
    origin=load(S/'audit/audit.json')
    listing=[]; idx={}
    for part,base in [('same',S),('heterogeneous',H)]:
        for p in sorted(base.glob('*/OK.json')):
            if p.parent==out:continue
            obj=load(p)
            assert obj.get('updates',0)==0
            n=0
            index=dict(obj['files'])
            for sidecar in ['frf','stability']:
                if (p.parent/(sidecar+'.json')).is_file():
                    for k,h in load(p.parent/(sidecar+'.json')).items():index[sidecar+'/'+k]=h
            for file,expected in index.items():
                f=p.parent/file
                assert f.is_file() and digest(f)==expected,(file,p)
                n+=f.stat().st_size
            if part=='heterogeneous':idx[p.parent.name]=obj
            listing.append(dict(series=part,stage=p.parent.name,manifest=digest(p),files=len(index),bytes=n))
    write(out/'ledger.csv',listing)
    for key in ['mixstats','zstats','imetrics','combine']:
        for k,v in idx[key]['sources'].items():assert digest(H/k/'OK.json')==v
    assert idx['information']['original']==digest(H/'mixstats/OK.json')
    assert idx['combine']['parents']==512 and idx['mixstats']['parents']==768
    assert idx['directions']['teacher']==origin['teacher'] and idx['directions']['bs']==origin['bs']
    for prefix,n in [('I',6),('J',6),('K',8),('Y',16),('Z',8)]:
        for k in range(n):
            o=idx[f'{prefix}{k:02d}']
            if 'teacher' in o:assert o['teacher']==origin['teacher']
            if 'bs' in o:assert o['bs']==origin['bs']
    counts=load(H/'validate/checks.json')
    assert counts['main']==origin['logged_completed_sample_equivalents']
    base=counts['completed_nfe'];new=idx['imetrics']['billed']+idx['directions']['nfe']+idx['combine']['sim_calls']+idx['combine']['ippt_calls']
    u=[]
    for n,f,k in [(192,S,'devsummary'),(512,S,'simstats'),(768,S,'gbstats'),(768,H,'mixstats'),(512,H,'combine')]:
        parents=load(f/k/'parents.json')
        assert len(parents)==n
        u.extend(parents)
    overlap={}
    for name in ['geometry','id','clean','first_hash']:
        overlap[name]=len(u)-len(set(z[name] for z in u))
    assert not any(overlap.values()),overlap
    return dict(overlap=overlap,parents=len(u),manifests=len(listing),entries=sum(v['files'] for v in listing),
                completed_samples=base+new,before=base,extra=new,excludes_aborted=True,source=digest(out/'ledger.csv'))
def pick(data,**conditions):
    a=[x for x in data if all(x[k]==v for k,v in conditions.items())]
    assert len(a)==1,conditions
    return a[0]
def summarize(out):
    summary=[]
    defs=[('Y','mixstats/focus.csv','Simulation  /  768'),('K','combine/focus.csv','Simulation  /  512'),
          ('Z','zstats/focus.csv','ETH  /  16 hits'),('I','imetrics/focus.csv','IPPT  /  72 hits'),
          ('J','combine/field_small.csv','IPPT  /  new noise')]
    arms=['raw','Wjoint','MU','M','eM']
    for tag,file,name in defs:
        a=rows(H/file)
        for spectrum in ['W','color']:
            group='W' if spectrum=='W' else 'pooled'
            for m in arms:
                if tag in 'YK':
                    r=pick(a,group=group,method=m)
                    f=float(r['shape_f1']);extra=float(r['extras']);n=int(r['events'])
                    groups=[t for k in range(16 if tag=='Y' else 8) for t in rows(H/f'{tag}{k:02d}'/'records.csv')
                            if t['method']==m and (t['spectrum']=='W')==(spectrum=='W')]
                    assert len(groups)==n
                    assert abs(f-np.mean([2*int(t['mac80'])/(int(t['n_eligible'])+int(t['reported'])) for t in groups]))<1e-12
                    assert abs(extra-np.mean([int(t['reported'])-int(t['hits']) for t in groups]))<1e-12
                else:
                    z=tag=='Z'
                    r=pick(a,spectrum=spectrum,db='both',ref='other',method=m,**{('test' if z else 'case'):'all'})
                    f=float(r['joint_f1']);extra=float(r['extra']);n=int(r['events' if z else 'n'])
                    v=int(r['reports' if z else 'reported']);matched=int(r['hits' if z else 'match'])
                    assert abs(f-2*int(r['joint'])/(int(r['refs'])+v))<1e-12
                    assert abs(extra-(v-matched)/n)<1e-12
                summary.append(dict(panel=tag,description=name,endpoint='truth' if tag in 'YK' else 'other impacts',spectrum=spectrum,n=n,method=m,joint=f,extra=extra,frf=float(r['frf'])))
    write(out/'scores.csv',summary)
    def calc(t,s,m,k='joint'):return pick(summary,panel=t,spectrum=s,method=m)[k]
    contrasts=[]
    for t,file,name in defs:
        x=lambda s,m:calc(t,s,m)
        assert x('W','MU')==x('W','M')
        w=x('W','MU')-x('W','raw');c=x('color','M')-x('color','raw')
        contrasts.append(dict(panel=t,white_net=w,color_net=c,gap=c-w,matched=x('color','M')-x('color','MU'),
                              comparison=x('color','M')-x('color','Wjoint'),quiet=x('color','eM')-x('color','M')))
    write(out/'matched.csv',contrasts)
    return summary,contrasts,defs


def two_figures(out,summary,cs,defs):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
        'axes.spines.left':False,'axes.spines.bottom':False,'axes.axisbelow':True,'xtick.color':'#506778','ytick.color':'#233e55',
        'text.color':'#18334b','axes.titlecolor':'#21394d','axes.labelcolor':'#294457','axes.titleweight':'bold'})
    navy='#29506d';teal='#00776d';red='#bd5741';pale='#f1f6f9';grid='#d6e1e9'
    fig,axes=plt.subplots(1,2,figsize=(12.2,5.5))
    yy=np.arange(5)[::-1]
    tag=[t for t,_,_ in defs]
    lbl=[u for _,_,u in defs]
    for col,(ax,k,title) in enumerate(zip(axes,['matched','comparison'],['M  vs  same-cost white model','M  vs  joint empirical Wiener'])):
        ax.set_facecolor(pale);ax.grid(axis='x',color=grid);ax.axvline(0,color=navy,linewidth=1)
        vals=np.array([v[k]*100 for v in cs])
        ax.set_yticks(yy,labels=lbl if col==0 else ['']*5)
        ax.set_ylim(-.52,4.62)
        ax.set_title(title,loc='left',pad=11)
        ax.set_xlim(min(vals.min()-2,-.41),vals.max()+max(1.6,.32*vals.max()))
        ax.axhline(2.5,color='#a8bccd',linestyle='--')
        ax.tick_params(length=0,pad=6)
        ax.set_xlabel('Change in joint F1  (percentage points)',labelpad=10)
        for i,(row,val) in enumerate(zip(yy,vals)):
            color=red if val<0 else teal
            ax.plot([0,val],[row,row],color=color,lw=3)
            ax.scatter([val],[row],s=66,color=color,zorder=3)
            ax.annotate('%+.2f'%val,(val,row),xytext=((35 if col==0 and i<2 else 13) if val>=0 else -13,0),textcoords='offset points',
                ha='left' if val>=0 else 'right',va='center',color=color,weight='bold')
            if i<2:
                t=rows(H/('mixstats' if i==0 else 'combine')/'contrasts.csv')
                q=pick(t,method='M',base='MU' if col==0 else 'Wjoint',group='pooled',metric='shape_f1')
                assert abs(float(q['delta'])*100-val)<1.e-9
                ax.plot([100*float(q[j]) for j in ['lo','hi']],[row,row],color=navy,linewidth=1.5,marker='|',ms=10,zorder=4)
    fig.subplots_adjust(left=.195,right=.982,top=.756,bottom=.227,wspace=.12)
    fig.text(.026,.93,'Which gains carry over to a different structure?',fontsize=17,weight='bold')
    fig.text(.026,.866,'Multi-sensor colored noise   /   0 and 5 dB   /   positive means better frequency and shape agreement for M',fontsize=10.5)
    fig.text(.026,.06,'Above the line: simulated ground truth, 95% paired intervals by structure. Below: agreement with other impacts, not clean truth.\nThe last two rows use the same IPPT impacts with different added noise. Rows are not pooled.',color=navy,fontsize=9.5)
    fig.savefig(out/'panels.png',dpi=155)
    plt.close(fig)
    fig,(a,b)=plt.subplots(1,2,figsize=(12.4,5.5))
    t=rows(H/'directions/components.csv')
    def exact(s,k,m):return float(pick(t,spectrum=s,metric='score',db='both',method=m)[k])
    for i,(k,m,l,col) in enumerate([('actual','MU','P1',navy),('actual','M','P1 + correction',teal),
                                    ('exact_input','MU','Exact white',navy),('exact_input','M','Exact white + correction',red)]):
        r=exact('color',k,m)
        a.barh(3-i,r,color=col,height=.44)
        a.text(r*1.15,3-i,'%.5f'%r,va='center',fontsize=9.2,weight='bold',color=col)
        a.text(0.00057,3-i+.33,l,color=col,fontsize=9.5)
    a.set(xscale='log',xlim=(.0005,.36),ylim=(-.48,3.72),yticks=[],xticks=[.001,.01,.1])
    a.set_xticklabels(['0.001','0.01','0.1']);a.set_xlabel('Weighted error  /  log scale  /  smaller is better',labelpad=10)
    a.set_title('Finite mechanical mixture',loc='left',pad=12)
    t=rows(H/'information/rates.csv')
    names=['low','similar','high']
    for j,(k,desc,col) in enumerate([('white_MU','White MU',navy),('MU','Color MU','#8299a9'),('M','Color M',teal)]):
        y=[100*float(pick(t,spectrum='all',kind='weak_freq',plane=r)[k]) for r in names]
        pos=np.arange(3)+.25*(j-1)
        b.bar(pos,y,width=.224,color=col,label=desc)
        for h,v in zip(pos,y):b.text(h,v+.75,'%.1f'%v,ha='center',color=col,fontsize=9)
    b.set_xticks(range(3),['Below -3 dB','Within 3 dB','Above +3 dB'])
    b.set_ylim(0,1.3*b.get_ylim()[1]);b.set_ylabel('Weak frequency recall (%)')
    b.set_title('Same modes on 768 simulated structures',loc='left',pad=12)
    b.legend(frameon=False,ncol=3,loc='upper center',fontsize=9,handlelength=1.1,columnspacing=1.3)
    b.set_xlabel('Change in profiled amplitude information',labelpad=10)
    for ax in (a,b):ax.set_facecolor(pale);ax.grid(axis='x' if ax is a else 'y',color=grid)
    fig.subplots_adjust(left=.04,right=.98,bottom=.23,top=.758,wspace=.23)
    fig.text(.026,.926,'White-model bias and observation quality are different problems',fontsize=16,weight='bold')
    fig.text(.026,.868,'Left: replacing the white input reverses the effect of spectral correction.    Right: equal total noise can hide different modes.',fontsize=10.2)
    fig.text(.026,.048,'Left compares denoised waveforms to an exact joint posterior mean. Right uses known physical modes for analysis only.\nThe two experiments use different priors and metrics. Information groups were never supplied to a denoiser.',color=navy,fontsize=9.5)
    fig.savefig(out/'mechanism.png',dpi=155)
    plt.close(fig)
if __name__=='__main__':
    p=H/sys.argv[1]
    facts=check(p)
    a,b,c=summarize(p)
    two_figures(p,a,b,c)
    save(p/'audit.json',facts)
    items={f.name:digest(f) for f in p.iterdir() if f.is_file() and f.name not in ['console.log','OK.json']}
    save(p/'OK.json',dict(nfe=0,updates=0,files=items,script=digest(Path(__file__))))
    print(facts)

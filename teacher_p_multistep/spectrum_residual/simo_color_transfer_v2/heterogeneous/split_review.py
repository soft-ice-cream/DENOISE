from pathlib import Path
from collections import defaultdict
import itertools
import numpy as np
import matplotlib.pyplot as plt
from crio import read,rows,save,tab
from split_inference import ARMS as ARM
art=Path(__file__).resolve().parent/'artifacts'

def investigate(dest,simulated):
    # All inference and all modal detection finished before the following truth-only oracle.
    dist=[];checks=[];results=[];co={}
    for panel,npart in [('V',12),('L',6)]:
        for i in range(npart):
            path=art/f'{panel}{i:02d}'
            ctl=read(path/'gaussian.json')
            checks.append(dict(name=path.name,**ctl))
            assert max(ctl.values())<1.e-10
            coef=rows(path/'coefficients.csv')
            aux=defaultdict(list)
            if panel=='L':
                tr=rows(path/'trials.csv')
                r=defaultdict(dict)
                for row in tr:
                    if row['ref']=='same':r[row['impact'],row['db'],row['spectrum']][row['method']]=row
                assert len(r)==96
            else:r=simulated
            for v in coef:
                pid=v['id'] if panel=='V' else v['impact']
                k=(pid,v['db'],v['spectrum']);rr=r[k]
                m,w,h,u=[float(rr[t]['frf'])**2 for t in ('M','Wjoint','Mix','Auto')]
                aa=2*(m+w-2*h)
                assert aa>0,(k,aa)
                bb=.5*(m+aa-w)
                f_star=float(np.clip(bb/aa,0.,1.))
                def score(t):return m-2*bb*t+aa*t*t
                assert abs(score(1.)-w)<1.e-10 and abs(score(.5)-h)<1.e-10
                for q in ['Auto','AutoU']:
                    def num(name):return float(v[q+'_'+name])
                    assert num('check')<1.e-10
                    assert num('plus_num')+num('minus_num')==num('numer')
                    assert num('plus_den')+num('minus_den')==num('denom')
                    ratio=num('numer')/num('denom') if num('denom')>0 else 0.
                    assert abs(num('coef')-np.clip(ratio,0.,1.))<1.e-12
                    assert int(v['aux_seed'])==(274919 if panel=='V' else 274929)
                ff=float(v['Auto_coef'])
                err=abs(score(ff)-u)
                assert err<1.e-9*max(1.,m,w,u)
                assert score(f_star)<=min(m,w,h,u)+1.e-10
                if v['spectrum']=='W':
                    assert ff==float(v['AutoU_coef'])
                aux[pid,v['db']].append(v['aux_white'])
                co[k]=ff
                dist.append(dict(panel=panel,id=pid,db=v['db'],spectrum=v['spectrum'],coef=ff,white=float(v['AutoU_coef']),
                    cap0=int(ff==0.),cap1=int(ff==1.),no_change=int(float(v['Auto_denom'])==0),measurable=float(v['Auto_denom']),
                    better=int(u<m),improve=m-u,base=m,empirical=w,mid=h,actual=u,oracle_t=f_star,
                    oracle=float(score(f_star)),dist2=aa,above_optimum=u-score(f_star),closeness=abs(ff-f_star),err=err))
            assert len(aux)==(64 if panel=='V' else 24) and all(len(t)==4 and len(set(t))==1 for t in aux.values())
    assert len(dist)==384*8+72*8
    tab(dest/'coefficients_scored.csv',dist);tab(dest/'checks.csv',checks)
    for panel,spec,db in itertools.product(['V','L'],['color','W','Mx','X','R'],['both','0','5']):
        g=[v for v in dist if v['panel']==panel and (v['spectrum']==spec or (spec=='color' and v['spectrum']!='W'))
            and db in ('both',v['db'])]
        def vec(k):return np.array([t[k] for t in g])
        out=dict(panel=panel,spectrum=spec,db=db,n=len(g),lo=np.quantile(vec('coef'),.1),median=np.median(vec('coef')),
           hi=np.quantile(vec('coef'),.9),min_denom=vec('measurable').min(),worst=vec('err').max(),
           cor=np.corrcoef(vec('coef'),vec('oracle_t'))[0,1] if min(vec('coef').std(),vec('oracle_t').std())>1.e-12 else None)
        for key in ['coef','white','cap0','cap1','no_change','oracle_t','closeness','better','base','empirical',
                     'mid','actual','oracle','improve','above_optimum']:out[key]=vec(key).mean()
        results.append(out)
    tab(dest/'weights.csv',results)
    return co,checks,dist

def mech_decomp(d):
    # Split the fixed gain/loss into a frequency term and a shape pass term.
    dd=[];sets=[];comp=[]
    for panel,paths,ref in [('K',8,'truth'),('V',12,'truth'),('J',6,'other'),('L',6,'other')]:
        sim=ref=='truth'
        x=defaultdict(list)
        pool=defaultdict(set);joint=defaultdict(set)
        labels=['M','Wjoint','Mix','MU']+(['Auto','AutoU'] if panel in ('V','L') else ['MixU'])
        for i in range(paths):
            path=art/f'{panel}{i:02d}'
            for z in rows(path/('records.csv' if sim else 'trials.csv')):
                if z['method'] not in labels or z['spectrum']=='W' or (not sim and z['ref']!=ref):continue
                a=int(z['n_eligible' if sim else 'refs']);b=int(z['reported'])
                n=int(z['hits' if sim else 'matched']);j=int(z['mac80' if sim else 'joint'])
                x[z['method']].append((a,b,n,j))
            for z in rows(path/('matched.csv' if sim else 'hits.csv')):
                if z['method'] not in labels or z['spectrum']=='W' or (not sim and z['ref']!=ref):continue
                item=(z['id' if sim else 'impact'],z['spectrum'],z['rep' if sim else 'db'],z['mode' if sim else 'target'])
                pool[z['method']].add(item)
                if float(z['mac'])>=.8:joint[z['method']].add(item)
        state={}
        for arm in labels:
            a,b,n,j=np.array(x[arm]).T
            assert len(pool[arm])==n.sum() and len(joint[arm])==j.sum()
            F=np.mean(2*n/(a+b)) if sim else 2*n.sum()/(a+b).sum()
            C=np.mean(2*j/(a+b)) if sim else 2*j.sum()/(a+b).sum()
            state[arm]=(F,C/F,C)
            comp.append(dict(panel=panel,method=arm,n=len(a),refs=a.sum(),reported=b.sum(),matched=n.sum(),
                joint=j.sum(),f1=F,profile=C/F,joint_f1=C,pooled=2*j.sum()/(a+b).sum(),unweighted=np.mean(2*j/(a+b))))
        for start,end in [('MU','M'),('M','Mix'),('Wjoint','Mix')]+([('M','Auto'),('Wjoint','Auto'),('AutoU','Auto'),('Mix','Auto')]
              if panel in ('V','L') else [('MixU','Mix')]):
            f,q,y=state[start];F,Q,Y=state[end]
            a=(F-f)*(q+Q)/2;b=(Q-q)*(F+f)/2
            assert abs(Y-y-a-b)<1.e-13
            dd.append(dict(panel=panel,base=start,method=end,base_freq=f,freq=F,base_q=q,q=Q,by_freq=a,by_shape=b,
                           delta=Y-y))
        for kind,ds in [('freq',pool),('joint',joint)]:
            for tag in ['Mix']+(['Auto'] if panel in ('V','L') else []):
                A,B,C=ds['M'],ds['Wjoint'],ds[tag]
                sets.append(dict(panel=panel,method=tag,kind=kind,M=len(A),wiener=len(B),merged=len(C),shared=len(A&B),
                   kept=len(A&B&C),only_M=len(A-B),only_W=len(B-A),new=len(C-A-B),found_from_W=len((C-A)&B),
                   from_M_gained=len(C-A),from_M_lost=len(A-C),from_W_gained=len(C-B),from_W_lost=len(B-C)))
    tab(d/'matching_components.csv',dd);tab(d/'aggregates.csv',comp);tab(d/'sets.csv',sets)

def display(d,s,l,dist):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
        'axes.spines.bottom':False,'axes.axisbelow':True,'xtick.color':'#506778','ytick.color':'#233e55',
        'text.color':'#18334b','axes.titlecolor':'#21394d','axes.labelcolor':'#294457','axes.titleweight':'bold'})
    sr={z['method']:z for z in s if z['group']=='pooled'}
    dr={z['method']:z for z in l if z['case']=='all' and z['spectrum']=='color' and z['ref']=='other' and z['db']=='both'}
    assert set(sr)==set(dr)==set(ARM)
    verdict=dict(above_M=bool(dr['Auto']['joint_f1']>dr['M']['joint_f1']),above_Wjoint=bool(dr['Auto']['joint_f1']>dr['Wjoint']['joint_f1']))
    verdict['retain']=all(verdict.values()) and read(d/'decision.json')['increment']
    save(d/'field_check.json',verdict)
    grid='#d6e1e9';navy='#29506d';teal='#00776d';red='#bd5741';pale='#f1f6f9'
    fig,ax=plt.subplots(2,2,figsize=(11.4,8.2))
    labels=['raw','MU','M','Wjoint','Mix','AutoU','Auto']
    palette=['#a8b4bd',navy,teal,'#a97a29','#9673a0','#779cba',red]
    for j,(data,k,panel,title) in enumerate([(sr,'shape_f1','V','384 new simulated structures'),(dr,'joint_f1','L','IPPT   /   72 impacts with fresh noise')]):
        a=ax[0,j];b=ax[1,j]
        a.set_title(title,loc='left',pad=10)
        iy=np.arange(len(labels))[::-1]
        vals=[100*data[x][k] for x in labels]
        a.barh(iy,vals,color=palette,height=.6)
        a.set(yticks=iy,yticklabels=labels,xlim=(0,100),xlabel='Joint F1 (%)')
        a.grid(axis='x',color=grid)
        for i,v in zip(iy,vals):a.text(v+1,i,'%.2f'%v,va='center')
        q=[t for t in dist if t['panel']==panel and t['spectrum']!='W']
        x=np.array([t['coef'] for t in q]);z=np.array([t['oracle_t'] for t in q])
        t0=np.linspace(0,1,11)
        for key,v,label,clr in [(0,x,'Auto',red),(1,z,'Hindsight FRF only',navy)]:
            y=np.histogram(v,bins=t0)[0]*100/len(x)
            b.bar(t0[:-1]+.03+.04*key,y,width=.038,color=clr,label=label)
        b.set_xlim(0,1);b.grid(axis='y',color=grid)
        b.set_xlabel('Fraction assigned to empirical Wiener');b.set_ylabel('Observations (%)')
        b.legend(loc='upper left',bbox_to_anchor=(-.02,1.15),ncol=2,frameon=False)
        for t in (a,b):t.tick_params(length=0,pad=5);t.set_facecolor(pale)
    fig.subplots_adjust(left=.09,right=.975,top=.81,bottom=.14,wspace=.27,hspace=.54)
    fig.text(.03,.94,'Can one impact determine the mixing weight?',fontsize=17,weight='bold')
    fig.text(.03,.893,'Same seven methods   /   multi-sensor colored noise   /   0 and 5 dB   /   no retraining',fontsize=11)
    fig.text(.03,.028,'Simulation uses true modes. IPPT uses agreement with other impacts. The hindsight coefficient minimizes squared FRF error against\nthe simulated clean waveform or the same impact before extra noise. It is never available for inference.',color=navy,fontsize=9.5)
    fig.savefig(d/'split.png',dpi=145);plt.close(fig)
    # A fresh numerical figure using the earlier immutable ledger and new estimates.
    old=rows(art/'summarycheck/matched.csv')
    vals=[(float(t['matched']),float(t['comparison'])) for t in old]
    names=['Simulation 768','Simulation 512','Simulation 384','ETH 16 hits','IPPT run 1','IPPT run 2','IPPT run 3']
    for place,T,k in [(2,sr,'shape_f1'),(6,dr,'joint_f1')]:
        vals.insert(place,(T['M'][k]-T['MU'][k],T['M'][k]-T['Wjoint'][k]))
    CIs=[]
    for folder in [art/'mixstats',art/'combine',d]:
        table=rows(folder/'contrasts.csv')
        terms=[]
        for base in ['MU','Wjoint']:
            t=next(t for t in table if t['base']==base and t['method']=='M' and t['group']=='pooled' and t['metric']=='shape_f1')
            terms.append([100*float(t[h]) for h in ['lo','hi']])
        CIs.append(terms)
    fig,ax=plt.subplots(1,2,figsize=(11.5,6))
    for j,b in enumerate(ax):
        yy=np.arange(7)[::-1]
        b.set_xlim((-1.0,6.1) if j==0 else (-5.2,21.1))
        b.set_yticks(yy,names if j==0 else ['']*7)
        b.set_ylim(-.5,6.5);b.grid(axis='x',color=grid);b.axhline(3.5,color='#8196a9',ls='--')
        b.set_title(['M  vs  same-budget white model','M  vs  joint empirical Wiener'][j],loc='left',pad=12)
        b.set_xlabel('Joint F1 difference (percentage points)',labelpad=10)
        b.tick_params(length=0,pad=7);b.set_facecolor(pale)
        b.axvline(0,color=navy,lw=1)
        for i,y in enumerate(yy):
            dx=100*vals[i][j];clr=teal if dx>=0 else red
            b.plot([0,dx],[y,y],color=clr,lw=2.5)
            b.scatter([dx],[y],color=clr,s=65,zorder=4)
            offset=dx
            if i<3:
                v=CIs[i][j]
                b.plot(v,[y,y],lw=1.5,marker='|',ms=9,color=navy,zorder=5)
                offset=v[1]
            b.annotate('%+.2f'%dx,(offset,y),xytext=(9 if dx>=0 else -9,0),textcoords='offset points',
                va='center',ha='left' if dx>=0 else 'right',weight='bold',color=clr)
    fig.subplots_adjust(left=.18,top=.79,bottom=.225,wspace=.125,right=.97)
    fig.text(.025,.93,'What changes when each sensor has its own noise spectrum?',fontsize=16,weight='bold')
    fig.text(.025,.87,'Colored noise   /   0 and 5 dB   /   higher values favor M   /   frozen parameters',fontsize=11)
    fig.text(.025,.04,'Above the line: known simulated modes and paired 95% intervals by structure. Below: agreement with other impacts, not clean truth.\nThe three IPPT rows reuse the same 72 impacts with independent added noise. The rows are not pooled.',fontsize=9.5,color=navy)
    fig.savefig(d/'replication.png',dpi=155);plt.close(fig)


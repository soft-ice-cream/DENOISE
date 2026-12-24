"""Independent end-to-end checks, shared-mode contrasts and paired amplification diagnostics."""
from crio import *
from collections import defaultdict
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent/'artifacts'
v2=D.parent.parent/'artifacts'

def nearby(x,y):
    if abs(float(x)-float(y))>1e-10*max(1.,abs(float(x)),abs(float(y))):
        raise ValueError((x,y))

def check(a):
    names=['mtest']+[f'Y{i:02d}' for i in range(16)]+[f'Z{i:02d}' for i in range(8)]+['mixstats','zstats']
    all0=[];digest=[];bills=defaultdict(int)
    for p in names:
        z=D/p;v=verify(z)
        assert not v['updates'] and v.get('teacher',TEACHER)==TEACHER
        for k,h in v.get('sources',{}).items():assert sha(D/k/'OK.json')==h
        for k,h in v.get('source',{}).items():assert sha(root.parents[2]/k)==h
        for f,h in v['files'].items():digest.append(dict(group=p,file=f,sha256=h))
        trig,task,used=(z/'source.txt').read_text().strip().split()
        bills[p[:1]]+=v['nfe']
        all0.append(dict(name=p,nfe=v['nfe'],run=task,dispatch=trig,checkout=used,ok=sha(z/'OK.json')))
    assert bills['Y']==verify(D/'mixstats')['bill'] and bills['Z']==verify(D/'zstats')['bill']
    tab(a/'inputs.csv',digest);tab(a/'ledger.csv',all0)
    return dict(entries=len(digest),filesets=len(names),calls=sum(bills.values()),main=read(v2/'audit'/'audit.json')['logged_completed_sample_equivalents'])

def sim(a):
    # Re-pool individual impacts without reusing the bootstrap script.
    ensembles=defaultdict(list)
    parents=read(D/'mixstats'/'parents.json')
    ids=[p['id'] for p in parents]
    assert len(ids)==len(set(ids))==768
    for i in range(16):
        for r in rows(D/f'Y{i:02d}'/'records.csv'):
            for label in ([r['spectrum'],'pooled'] if r['spectrum']!='W' else ['W']):
                ensembles[label,r['method']].append(r)
    focus=[r for r in rows(D/'mixstats/focus.csv') if r['group'] in ('W','pooled','X','Mx','R')]
    assert len(focus)==len(ensembles)==60
    step=[]
    for u in focus:
        g=u['group'];m=u['method'];ev=ensembles[g,m]
        assert len(ev)==int(u['events']) and len({a['id'] for a in ev})==768
        for k in ('shape_f1','f1','extras','snr','frf'):
            nearby(np.mean([float(e[k]) for e in ev]),u[k])
        for k in ('strong','weak'):nearby(sum(int(e[k+'_hit']) for e in ev)/sum(int(e[k+'_eligible']) for e in ev),u[k])
    for g in ('pooled','W','Mx','X','R'):
        for x,y in [('M','MU'),('M','BS'),('M','Gdiag'),('M','Pooled'),('eM','eMU'),('eM','M')]:
            q=defaultdict(list)
            for u,v in zip(ensembles[g,x],ensembles[g,y],strict=True):
                assert (u['id'],u['spectrum'],u['rep'])==(v['id'],v['spectrum'],v['rep'])
                q[u['id']].append([float(u[k])-float(v[k]) for k in ('shape_f1','frf','extras','snr')])
            delta=np.array([np.mean(p,axis=0) for p in q.values()])
            r=delta[:,0]
            step.append(dict(group=g,method=x,base=y,win=(r>1.e-12).sum().item(),loss=(r< -1.e-12).sum().item(),
                 tie=(abs(r)<=1.e-12).sum().item(),mean=r.mean(),median=np.median(r),
                 better_frf_worse_modal=int(((r< -1.e-12)&(delta[:,1]<0)).sum()),
                 better_wave_worse_modal=int(((r< -1.e-12)&(delta[:,3]>0)).sum())))
    tab(a/'tradeoff.csv',step)
    return {r['method']:r for r in focus if r['group']=='pooled'}

def field(a):
    sums=defaultdict(list);hit=defaultdict(dict);summary=[];modes=[]
    key=lambda r:(r['case'],r['db'],r['spectrum'])
    station=rows(D/'zstats/sensor_snr.csv')
    for i in range(8):
        p=D/f'Z{i:02d}'
        for r in rows(p/'trials.csv'):
            if r['ref']!='other':continue
            for label in ([r['spectrum'],'color'] if r['spectrum']!='W' else ['W']):sums[label,r['arm']].append(r)
        for r in rows(p/'hits.csv'):
            if r['ref']=='other':hit[key(r),r['arm']][r['i']]=r
    for r in rows(D/'zstats/summary.csv'):
        if r['ref']!='other' or r['db']!='both' or r['test']!='all':continue
        g=r['spectrum'];m=r['method'];q=sums[g,m]
        assert len(q)==int(r['events'])
        j=sum(int(float(t['mac'])>=.80) for x in q for t in hit[key(x),m].values())
        h=sum(len(hit[key(x),m]) for x in q)
        den=sum(int(x['refs'])+int(x['selected']) for x in q)
        nearby(2*j/den,r['joint_f1']);nearby(2*h/den,r['f1'])
        nearby(np.mean([float(x['frf']) for x in q]),r['frf'])
        if m!='M':continue
        for x,y in [('M','U'),('M','BS'),('M','MU'),('M','Pooled'),('M','Gdiag'),('M','Wjoint'),
                    ('eM','eMU'),('eM','eWjoint'),('eM','M')]:
            shared=[]
            bycase=defaultdict(list)
            for u,v in zip(sums[g,x],sums[g,y],strict=True):
                assert key(u)==key(v)
                h1,h0=hit[key(u),x],hit[key(v),y]
                bycase[u['case']].append([int(u['consistent']),int(u['refs'])+int(u['selected']),
                                          int(v['consistent']),int(v['refs'])+int(v['selected'])])
                for i in set(h1)&set(h0):
                    q0,q1=h0[i],h1[i]
                    def numbers(w):return [abs(float(w['goal'])-float(w['est'])),float(w['damping']),float(w['mac'])]
                    shared.append(numbers(q0)+numbers(q1))
            t=np.array([np.sum(w,axis=0) for w in bycase.values()])
            delta=2*(t[:,0]/t[:,1]-t[:,2]/t[:,3])
            s=t.sum(0)
            row=dict(group=g,method=x,base=y,paired_impacts=len(bycase),higher=int((delta>1.e-12).sum()),lower=int((delta< -1.e-12).sum()),
               mean_delta=delta.mean(),pooled_delta=2*(s[0]/s[1]-s[2]/s[3]),shared=len(shared))
            for metric,j in [('df',0),('dzpp',1),('mac',2)]:
                row['before_'+metric]=np.mean([o[j] for o in shared])
                row['after_'+metric]=np.mean([o[3+j] for o in shared])
            modes.append(row)
    tab(a/'shared_field.csv',modes)
    assert len({p['case'] for p in station})==16
    return {t['method']:t for t in rows(D/'zstats/focus.csv') if t['spectrum']=='color' and t['db']=='both' and t['test']=='all' and t['ref']=='other'}

def graphic(a,v,w):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
        'axes.spines.bottom':False,'axes.grid':True,'axes.axisbelow':True,'grid.color':'#dee6eb','text.color':'#172f46',
        'axes.labelcolor':'#172f46','axes.facecolor':'#f7f9fc','axes.titleweight':'bold'})
    order=['raw','Wiener','Wjoint','U','BS','MU','Pooled','Gdiag','M','eWjoint','eMU','eM']
    assert set(order)==set(v)==set(w)
    fig,axs=plt.subplots(1,2,figsize=(10.8,6.1),layout='constrained')
    for ax,t,src,key in zip(axs,['Simulation    /    768 structures','ETH    /    16 impacts'],[v,w],['shape_f1','joint_f1']):
        y=np.arange(len(order))[::-1]
        x=np.array([100*float(src[k][key]) for k in order])
        cols=['#117565' if k in ['M','eM'] else '#ae4862' if k in ['MU','eMU'] else '#5b7999' for k in order]
        ax.barh(y,x,color=cols,height=.57)
        ax.set(xlim=(0,100),xlabel='Joint F1  (%)')
        ax.set_yticks(y,order);ax.grid(axis='y',visible=False)
        ax.set_title(t,loc='left')
        for i,j in zip(y,x):ax.text(j+1,i,'%.2f'%j,ha='left',va='center',size=9)
    fig.suptitle('Different sensor spectra    /    0 and 5 dB    /    known and estimated noise',ha='left',x=.015,weight='bold',size=14)
    fig.savefig(a/'mixed.png',dpi=150);plt.close(fig)

def interface(dest):
    from marginal_noise import models,predict
    from adapter import verify_net
    model,heads=models()
    replicas=[]
    with np.load(D/'Y00/examples.npz',allow_pickle=False) as z:
        q=slice(*z['bounds'][3:5])
        y=z['R0_raw'][q]
        for kind,m in [('K','M'),('E','eM')]:
            v=predict(model,heads,y,noise_csd=z[kind+'_R0_36'])
            w=z['R0_'+m][q]
            gap=np.linalg.norm(v-w)/np.linalg.norm(w)
            assert gap<2.e-5
            replicas.append(dict(source=kind,method=m,relative=gap,channels=len(y),sample='Y00-36',samples=len(y)*8))
    tab(dest/'interface.csv',replicas)
    verify_net(model)
    return sum(x['samples'] for x in replicas)
def run(name):
    a=D/name;ledger=check(a)
    u=sim(a);v=field(a)
    graphic(a,u,v)
    ledger['interface']=interface(a)
    ledger['completed_nfe']=int(ledger['interface']+ledger['main']+ledger['calls'])
    save(a/'checks.json',ledger)
    write_ok(a,nfe=ledger['interface'],updates=0,source=sha(Path(__file__)),prior=sha(v2/'audit/OK.json'))
if __name__=='__main__':run(sys.argv[1])

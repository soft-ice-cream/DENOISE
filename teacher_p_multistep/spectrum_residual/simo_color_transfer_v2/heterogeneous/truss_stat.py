"""Checks, fixed paired modal statistics and independent moment tests. Zero network calls."""
from pathlib import Path
from collections import defaultdict
import itertools,sys,math
import numpy as np
import matplotlib.pyplot as plt
from crio import TEACHER,verify,sha,write_ok,tab,read,rows,root,save
from structure_files import CASES
D=Path(__file__).resolve().parent/'artifacts'
ARMS='raw Wiener Wjoint U BS MU Pooled Gdiag M eMU eM eWjoint'.split()
SPECS=['W','Mx','X','R']
def main(dest):
    cal=read(D/'modified'/'OK.json')
    assert all(sha(D/'modified'/f)==s for f,s in cal['files'].items())
    main=[];extra=[];trials=[];links=[];r=[];trace={};archives=[];totals=[0,0]
    for j,case in enumerate(CASES):
        path=D/f'I{j:02d}'
        q=verify(path)
        assert q['nfe']==q['primary']+q['auxiliary'] and q['teacher']==TEACHER and q['updates']==0 and q['case']==case
        assert q['acquisition']==sha(D/'modified'/'OK.json') and q['runner']==sha(D/'mtest'/'OK.json')
        assert all(sha(root.parents[2]/k)==v for k,v in q['source'].items())
        main+=rows(path/'exposure.csv');extra+=rows(path/'risk_inputs.csv')
        trials+=rows(path/'trials.csv');links+=rows(path/'hits.csv');r+=rows(path/'risk.csv')
        trace[path.name]=sha(path/'OK.json')
        totals[0]+=q['primary'];totals[1]+=q['auxiliary']
        archives.append(dict(group=path.name,case=case,primary=q['primary'],diagnostic=q['auxiliary'],
             manifest=trace[path.name],checkout=(path/'source.txt').read_text().strip()))
    assert len(trials)==72*8*12*2 and len(main)==576 and len(r)==72*2*2*6*2*8 and len(extra)==1728
    assert len({a['Y'] for a in main+extra})==len(main+extra)
    assert len({a['impact'] for a in main})==72
    known={};exposure=defaultdict(dict)
    for t in main+extra:
        key=t['impact'],t['db'],t['spectrum']
        assert abs(float(t['expected'])-int(t['db']))<1e-9
        if int(t['seed'])==274401:known[key]=t
        else:
            assert known[key]['K']==t['K'] and 274411<=int(t['seed'])<=274416
        exposure[t['impact'],t['db'],t['seed']][t['spectrum']]=t
    for (_,_,s),q in exposure.items():
        assert set(q)==(set(SPECS) if int(s)==274401 else {'W','R'})
        assert len(set(t['innovation'] for t in q.values()))==1
        if len(q)>2:assert q['R']['diagonal']==q['X']['diagonal']
    assert len(exposure)==72*2*7
    def uid(a):return a['impact'],a['db'],a['spectrum'],a['ref'],a['method']
    details=defaultdict(list)
    for t in links:details[uid(t)].append(t)
    armsets=defaultdict(dict)
    for t in trials:
        k=uid(t);ds=details[k]
        assert len(ds)==len({x['target'] for x in ds})==len({x['index'] for x in ds})==int(t['matched'])
        assert int(t['extra'])==int(t['reported'])-len(ds)
        assert int(t['joint'])==sum(float(x['mac'])>=.80 for x in ds)
        assert all(float(x['df'])<=8+1e-8 for x in ds)
        armsets[k[:-1]][k[-1]]=t
    assert len(armsets)==72*8*2
    for k,w in armsets.items():
        assert set(w)==set(ARMS) and known[k[:3]]['Y']==w['raw']['hash']
        if k[2]=='W':
            assert w['MU']['hash']==w['M']['hash'] and w['BS']['hash']==w['U']['hash']
        if k[2]!='R':assert w['M']['hash']==w['Gdiag']['hash']
    # Every event counted once, first at the reference level, then aggregated by configuration.
    panel=defaultdict(list)
    for t in trials:
        for case in ['all',t['case']]:
            for s in ([t['spectrum']] if t['spectrum']=='W' else [t['spectrum'],'color']):
                for db in ['both',t['db']]:panel[case,s,db,t['ref'],t['method']].append(t)
    out=[]
    for (case,s,db,ref,arm),g in panel.items():
        def sm(k):return sum(int(x[k]) for x in g)
        def mean(k):return np.mean([float(x[k]) for x in g])
        matched=[t for u in g for t in details[uid(u)]]
        assert len(g)==(72 if case=='all' else 12)*(2 if db=='both' else 1)*(3 if s=='color' else 1)
        denom=sm('reported')+sm('refs')
        out.append(dict(case=case,spectrum=s,db=db,ref=ref,method=arm,n=len(g),refs=sm('refs'),reported=sm('reported'),
             joint=sm('joint'),match=sm('matched'),joint_f1=2*sm('joint')/denom,f1=2*sm('matched')/denom,
             extra=sm('extra')/len(g),wave_gain=mean('wave_gain'),frf=mean('frf'),
             **{j:np.mean([float(x[j]) for x in matched]) if matched else None for j in ('df','dzpp','mac')}))
    focused=[q for q in out if (q['case']=='all' and (q['db']=='both' or q['spectrum']=='color') and (q['ref']=='other' or q['spectrum']=='color')) or
                 (q['spectrum'] in ('W','color') and q['db']=='both' and q['ref']=='other' and q['method'] in ('U','BS','MU','M','eM','Wiener','Wjoint'))]
    tab(dest/'summary.csv',out);tab(dest/'focus.csv',focused);tab(dest/'origins.csv',archives)
    return out,r,trace,totals,armsets,details,main

def paired(dest,armsets,details,expose):
    rows0=[]
    for s in ['W','Mx','X','R','color']:
        for start,end in [('MU','M'),('U','BS'),('U','MU'),('U','M'),('Pooled','M'),('Gdiag','M'),('eMU','eM'),
                         ('M','eM'),('Wjoint','M'),('Wiener','M'),('Wjoint','U'),('Wiener','U')]:
            same=[];hh=defaultdict(list)
            for k,g in armsets.items():
                if k[-1]!='other' or not (k[2]==s or (s=='color' and k[2]!='W')):continue
                a,b=g[start],g[end]
                def value(q):return [int(q['joint']),int(q['reported'])+int(q['refs']),float(q['frf']),float(q['wave_gain'])]
                hh[k[0]].append([value(a),value(b)])
                def pars(m):return {z['target']:[float(z[t]) for t in ('df','dzpp','mac')] for z in details[k+(m,)]}
                x,y=pars(start),pars(end)
                for t in set(x)&set(y):same.append([x[t],y[t]])
            assert len(hh)==72
            x=np.array([np.sum(qq,axis=0) for qq in hh.values()])
            freq=2*x[:,:,0]/x[:,:,1]
            diff=freq[:,1]-freq[:,0]
            sm=x.sum(axis=0)
            dff=2*(sm[1,0]/sm[1,1]-sm[0,0]/sm[0,1])
            fail=diff< -1e-12
            row=dict(spectrum=s,base=start,other=end,impacts=len(x),higher=int((diff>1e-12).sum()),
                lower=int(fail.sum()),mean_delta=diff.mean(),pooled_delta=dff,
                lower_better_frf=int((fail&(x[:,1,2]<x[:,0,2])).sum()),
                lower_better_wave=int((fail&(x[:,1,3]>x[:,0,3])).sum()),shared=len(same))
            for j,m in enumerate(['df','dzpp','mac']):
                row['pre_'+m],row['post_'+m]=np.mean(same,axis=0)[:,j]
            rows0.append(row)
    tab(dest/'paired.csv',rows0)
    noise=[]
    for s,db in itertools.product(SPECS,('0','5')):
        g=[z for z in expose if z['spectrum']==s and z['db']==db]
        def vals(k):return np.array([float(t[k]) for t in g])
        noise.append(dict(spectrum=s,db=db,n=len(g),band=vals('band').mean(),full=vals('full').mean(),
            low=np.percentile(vals('band'),5),high=np.percentile(vals('band'),95),relcsd=vals('rel').mean()))
    tab(dest/'noise.csv',noise)

def residual(dest,table):
    batches=defaultdict(list);records=[];cases=[]
    for r in table:batches[r['spectrum'],r['base'],r['other'],r['metric']].append(r)
    assert len(batches)==2*8*2
    for (s,base,other,k),g in batches.items():
        values=defaultdict(dict);tags={}
        for r in g:
            cell=r['impact'],r['db']
            tags[cell]=r['case']
            assert int(r['seed']) not in values[cell]
            values[cell][int(r['seed'])]=[float(r[x]) for x in ['a','b','base_risk','other_risk']]
        assert len(values)==144
        A=np.array([[v[b] for b in range(274411,274417)] for v in values.values()])
        assert np.isfinite(A).all() and np.max(abs(A[:,:,2]-A[:,:,3]-2*A[:,:,0]+A[:,:,1]))<1e-9
        train=A[:,:2].mean(axis=(0,1));test=A[:,2:]
        t=train[0]/train[1] if train[1]>1e-18 else 0.
        if train[1]<=1e-18:assert s=='W' and base=='MU' and other=='M'
        d=2*test[:,:,0]*t-test[:,:,1]*t**2
        control=test[:,:,2]-test[:,:,3]
        se=lambda m:np.sqrt(m.var(axis=1,ddof=1).sum()/4)/len(m)
        def record(ok):
            v=d[ok];w=control[ok];tr=test[ok]
            return dict(spectrum=s,base=base,other=other,metric=k,n=len(v),t=t,risk=tr[:,:,2].mean(),other_risk=tr[:,:,3].mean(),
                        a=tr[:,:,0].mean(),b=tr[:,:,1].mean(),delta=v.mean(),se=se(v),lo=v.mean()-1.96*se(v),hi=v.mean()+1.96*se(v),
                        direct=w.mean(),direct_se=se(w),direct_lo=w.mean()-1.96*se(w),direct_hi=w.mean()+1.96*se(w))
        records.append(record(slice(None)))
        for key in CASES:
            ok=np.array([tags[tag]==key for tag in values]);assert ok.sum()==24
            cases.append(dict(case=key,**record(ok)))
    tab(dest/'projection.csv',records);tab(dest/'projection_cases.csv',cases)
    return records

def fig(d,s,r):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
       'axes.spines.bottom':False,'axes.grid':True,'axes.axisbelow':True,'grid.color':'#e2e7ef','text.color':'#173349',
       'axes.labelcolor':'#203545','axes.facecolor':'#f7f9fb','axes.titleweight':'bold'})
    fig,axis=plt.subplots(1,2,figsize=(12,5.7),layout='constrained')
    q=['raw','Wiener','Wjoint','U','BS','MU','M','eMU','eM']
    rows={(z['case'],z['spectrum'],z['method']):z for z in s if z['ref']=='other' and z['db']=='both'}
    ax=axis[0];i=np.arange(len(q))[::-1]
    for a,(tag,lin,lab) in enumerate([('W','#376699','White'),('color','#0d756a','Colored')]):
        y=np.array([100*rows['all',tag,m]['joint_f1'] for m in q])
        ax.barh(i+.18-a*.36,y,.33,color=lin,label=lab)
        for j,x in zip(i,y):ax.text(x+.4,j+.18-a*.36,'%.2f'%x,va='center',size=8.5)
    ax.set(yticks=i,yticklabels=q,xlim=(0,65),xlabel='Pooled joint F1  (%)')
    ax.grid(axis='y',visible=False);ax.legend(loc='lower right',frameon=False)
    ax.set_title('All 72 impacts',loc='left')
    ax=axis[1]
    for j,(a,b,lin) in enumerate([('U','BS','#42587e'),('MU','M','#0d756a'),('Wjoint','M','#b46350')]):
        delta=[100*(rows[x,'color',b]['joint_f1']-rows[x,'color',a]['joint_f1']) for x in CASES]
        ax.plot(delta,np.arange(len(CASES))[::-1]+.22-j*.22,'o',color=lin,label=b+' - '+a,markersize=7)
    ax.set_yticks(np.arange(len(CASES))[::-1],CASES);ax.axvline(0,ls=':',color='gray')
    ax.legend(frameon=False,ncols=3,loc='lower center',bbox_to_anchor=(.5,-.23));ax.grid(axis='y',visible=False)
    ax.set_title('Colored noise  /  each mass configuration',loc='left')
    ax.set_xlabel('Paired change in joint F1  (percentage points)')
    fig.suptitle('IPPT truss    /    three synchronized sensors    /    0 and 5 dB',ha='left',x=.02,weight='bold',size=14)
    fig.savefig(d/'truss.png',dpi=160);plt.close(fig)

if __name__=='__main__':
    d=D/sys.argv[1]
    panel,r,sources,totals,ar,details,m=main(d)
    paired(d,ar,details,m)
    proj=residual(d,r)
    fig(d,panel,proj)
    save(d/'checks.json',dict(impacts=72,configurations=6,channels=3,observations=len(m),trials=len(ar)*12,held_noise=72*2*2*4,
        selection_noise=72*2*2*2,primary=totals[0],auxiliary=totals[1],updates=0))
    write_ok(d,nfe=0,updates=0,sources=sources,stat=sha(Path(__file__)),billed=sum(totals))

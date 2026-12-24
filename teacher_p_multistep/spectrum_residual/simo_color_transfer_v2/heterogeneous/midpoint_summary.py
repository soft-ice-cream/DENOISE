"""Independent recheck of stored hits and effects, paired at the parent level."""
from aggregate import *
from pathlib import Path
import matplotlib.pyplot as plt
from crio import verify,sha,tab,read
from collections import defaultdict,Counter
art=Path(__file__).resolve().parent/'artifacts'
from equal_pair import ARMS as ARM
TARGET=[('M','Mix'),('MU','M'),('MU','MixU'),('Wjoint','Mix'),('Wjoint','M'),('MixU','Mix'),
        ('eM','eMix'),('eWjoint','eMix'),('Mix','eMix'),('raw','Mix')]
def load_all():
    out={};ps=[];short=[];bill=0
    trace=defaultdict(dict);mt=defaultdict(dict);src={};valid={}
    for i in range(8):
        f=art/f'K{i:02d}'
        b=verify(f)
        assert b['teacher']==TEACHER and b['updates']==0 and b['pilot']==sha(art/'mtest/OK.json')
        for k,h in b['source'].items():assert sha(root.parents[2]/k)==h
        src[f.name]=sha(f/'OK.json')
        bill+=b['nfe']
        pars=read(f/'parents.json')
        ps+=pars
        for p in pars:
            v=np.array(p['isolated_h_peak'])
            valid[p['id']]=v<=v.max()*.2
        for t in rows(f/'matched.csv'):
            idx=t['id'],t['rep'],t['spectrum'],t['method']
            assert int(t['mode']) not in mt[idx]
            assert float(t['df'])<=1+1e-10 and 0<=float(t['mac'])<=1+1.e-9
            mt[idx][int(t['mode'])]=t
        for t in rows(f/'records.csv'):
            idx=t['id'],t['rep'],t['spectrum']
            group=out.setdefault(idx,dict(id=t['id'],st=t['st'],spectrum=t['spectrum'],rep=t['rep']))
            arm=t['method']
            assert arm in ARM and arm not in group
            links=mt[(*idx,arm)]
            assert len(links)==int(t['hits'])==int(t['reported'])-int(t['extras'])
            joined=[k for k in links if float(links[k]['mac'])>=.8]
            assert len(joined)==int(t['mac80'])
            assert abs(2*len(joined)/(int(t['n_eligible'])+int(t['reported']))-float(t['shape_f1']))<1e-12
            assert int(t['weak_hit'])==sum(valid[t['id']][k] for k in links)
            t['weakJ']=sum(valid[t['id']][k] for k in joined)
            t['strongJ']=len(joined)-t['weakJ']
            group[arm]=t
        for t in rows(f/'exposure.csv'):
            assert abs(float(t['expected'])-int(t['db']))<1e-10
            trace[t['id'],t['db']][t['spec']]=t
            short.append(t)
        for r in rows(f/'hashes.csv'):
            if r['spectrum']=='W':assert r['MU']==r['M'] and r['Mix']==r['MixU']
            assert r['raw']==trace[r['id'],r['db']][r['spectrum']]['observation']
    assert len(out)==512*8 and all(set(r)==set(ARM+['id','st','rep','spectrum']) for r in out.values())
    assert len(short)==len(out)==len({z['observation'] for z in short})
    for z in trace.values():
        assert set(z)=={'W','Mx','X','R'}
        for name in ('innovation','quiet_innovation'):assert len({rr[name] for rr in z.values()})==1
        assert z['X']['diagonal']==z['R']['diagonal']
        assert z['X']['spectrum_hash']!=z['R']['spectrum_hash']
    assert len(ps)==512
    for k in ['geometry','id','clean','first_hash']:
        ids={a[k] for a in ps}
        assert len(ids)==512
        assert not ids&{a[k] for a in read(art/'mixstats/parents.json')}
        for h in ['devsummary','simstats','gbstats']:
            assert not ids&{a[k] for a in read(data/h/'parents.json')}
        for p in sorted((root/'artifacts').glob('*/parents.json')):
            ar=read(p)
            if isinstance(ar,list):assert not ids&{a.get(k) for a in ar if isinstance(a,dict)}
    assert max(float(t['closure']) for t in short)<1e-12
    return ps,out,mt,src,bill,short
def effects(d,g,mt):
    compare.COLUMNS=compare.COLUMNS+['weakJ','strongJ']
    compare.RATIOS.update(weak_joint=('weakJ','weak_eligible'),strong_joint=('strongJ','strong_eligible'))
    pairs=[];sweep=[];wh=[];chosen={};ind=[];com=[]
    values=list(g.values())
    sections={'pooled':[t for t in values if t['spectrum']!='W']}
    for key in ('W','Mx','X','R'):
        sections[key]=[t for t in values if t['spectrum']==key]
        for db in '05':sections[key+db]=[t for t in sections[key] if t['rep']==db]
    for db in '05':sections['color'+db]=[t for t in sections['pooled'] if t['rep']==db]
    for k in '1234':sections['tier'+k]=[t for t in sections['pooled'] if t['st']==k]
    for k,b in sections.items():
        weights={t+'_minus_'+r:{t:1,r:-1} for r,t in TARGET}
        times=10000 if k in ('pooled','Mx','R','X','W','color0','color5','tier1','tier2','tier3','tier4') else 0
        a,z=compare.paired(k,b,ARM,None,274614,B=times,alt=weights)
        if k=='pooled':tab(d/'paired_parents.csv',z)
        lookup={(v['method'],v['metric']):v for v in a}
        keys=['shape_f1','f1','weak','strong','weak_joint','strong_joint','pairs','frf','snr','extras','any_extra','nmse','mse','precision','recall']
        for arm in ARM:
            r=dict(group=k,method=arm,events=len(b),parents=len({q['id'] for q in b}))
            for m in keys:
                if (arm,m) in lookup:r[m]=lookup[arm,m]['value']
            sweep.append(r)
        for base,arm in TARGET:
            for m in keys:
                if (arm,m) not in lookup:continue
                v=lookup[arm+'_minus_'+base,m]
                assert abs(v['value']-(lookup[arm,m]['value']-lookup[base,m]['value']))<1e-10
                p=dict(group=k,method=arm,base=base,metric=m,delta=v['value'],lo=v['lo'],hi=v['hi'],
                       value=lookup[arm,m]['value'],base_value=lookup[base,m]['value'])
                pairs.append(p)
                if k=='pooled' and arm=='Mix' and base=='M':chosen[m]=p
            if k not in ('pooled','W','Mx','X','R'):continue
            agg=defaultdict(list)
            for h in b:
                key=h['id'],h['rep'],h['spectrum']
                aa,bb=mt[(*key,base)],mt[(*key,arm)]
                for j in set(aa)&set(bb):
                    for m in ('df','dzpp','mac'):
                        agg[m].append((float(aa[j][m]),float(bb[j][m])))
            for m,q in agg.items():
                x,y=np.asarray(q).mean(0)
                com.append(dict(group=k,base=base,method=arm,metric=m,count=len(q),before=x,after=y,change=y-x))
    # Independent paired calculations from parent averages for the primary metric.
    p=rows(d/'paired_parents.csv')
    assert len(p)==len(ARM)*512
    f={t['id']:float(t['shape_f1']) for t in p if t['method']=='Mix'}
    z=[f[t['id']]-float(t['shape_f1']) for t in p if t['method']=='M']
    assert abs(np.mean(z)-chosen['shape_f1']['delta'])<1e-12
    tab(d/'focus.csv',sweep);tab(d/'contrasts.csv',pairs);tab(d/'shared.csv',com)
    cond=dict(primary=chosen['shape_f1']['lo']>0,weak=chosen['weak']['delta']>=0,frf=chosen['frf']['delta']<=0)
    save(d/'decision.json',dict(criteria=cond,increment=all(cond.values()),effects=chosen,
         wins=sum(1 for v in z if v>1e-12),losses=sum(1 for v in z if v< -1e-12)))
    return pairs,sweep

from structure_files import CASES
from crio import write_ok,save,TEACHER,root
D=art
ARMS=ARM
SPECS=['W','Mx','X','R']
def check_static(archive, case_index):
    """Only the optional trace statistic was absent. Replay original quiet seeds, no stimulus or inference."""
    import fixture as fx
    W,T,L=fx.train.shapes()
    a=4000+case_index
    order=list(dict.fromkeys(t['impact'] for t in archive))
    assert len(order)==12
    for t in archive:
        idx=order.index(t['impact'])
        spec=t['spectrum'];db=int(t['db']);sd=np.float64(t['sd'])
        v=np.random.default_rng([274312,a,idx,4401])
        if spec=='W':d=np.ones((3,1025))
        elif spec=='Mx':
            d=np.array([T,L,T] if v.integers(2) else [L,T,L]);d=d[v.permutation(3)]
        else:d=np.array([fx.unexpected(a,idx,j)[0] for j in range(3)])
        rho=.55 if spec=='R' else 0.
        w=np.random.default_rng([274623,a,idx,db]).normal(size=(8,4,fx.N))
        quiet=sd*fx.draw(d,w,rho)
        E=fx.estimate(quiet)
        K=sd**2*fx.spectrum(d,rho)
        keys=dict(diagonal=d,K=K,quiet=quiet,est=E)
        bad=[k for k,u in keys.items() if t[k]!=fx.sha_bytes(u)]
        # Never substitute an unverified cross-run replay for the original calibration.
        t['unverified']='|'.join(bad)
        t['rel']=np.linalg.norm(E-K)/np.linalg.norm(K) if not bad else None

def panel_field(dest):
    main=[];trials=[];links=[];trace={};archives=[];totals=[0,0]
    for j,case in enumerate(CASES):
        path=D/f'J{j:02d}'
        q=verify(path)
        assert q['teacher']==TEACHER and q['updates']==0 and q['case']==case and q['seed']==274621
        assert all(sha(root.parents[2]/k)==v for k,v in q['source'].items())
        t=rows(path/'exposure.csv')
        check_static(t,j)
        old=art/f'I{j:02d}';verify(old)
        used=set(x['Y'] for k in ('exposure.csv','risk_inputs.csv') for x in rows(old/k))
        assert not set(x['Y'] for x in t)&used
        assert max(float(x['closure']) for x in t)<1e-12
        main+=t;trials+=rows(path/'trials.csv');links+=rows(path/'hits.csv')
        trace[path.name]=sha(path/'OK.json')
        totals[0]+=q['nfe']
        archives.append(dict(group=path.name,case=case,primary=q['nfe'],
             manifest=trace[path.name],checkout=(path/'source.txt').read_text().strip()))
    assert len(trials)==72*8*len(ARMS)*2 and len(main)==576
    assert len({a['Y'] for a in main})==len(main)
    assert len({a['impact'] for a in main})==72
    known={};exposure=defaultdict(dict)
    for t in main:
        key=t['impact'],t['db'],t['spectrum']
        assert abs(float(t['expected'])-int(t['db']))<1e-9 and int(t['seed'])==274621
        known[key]=t
        exposure[t['impact'],t['db'],t['seed']][t['spectrum']]=t
    for (_,_,s),q in exposure.items():
        assert set(q)==set(SPECS)
        assert len(set(t['innovation'] for t in q.values()))==1
        assert q['R']['diagonal']==q['X']['diagonal']
    assert len(exposure)==72*2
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
        if k[2]=='W':assert w['MU']['hash']==w['M']['hash'] and w['Mix']['hash']==w['MixU']['hash']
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
    table=[z for z in out if (z['case']=='all' and (z['db']=='both' or z['spectrum']=='color')) or
                (z['case']!='all' and z['spectrum'] in ('W','color') and z['ref']=='other' and z['db']=='both')]
    tab(dest/'field.csv',out);tab(dest/'field_small.csv',table);tab(dest/'origins.csv',archives)
    paired(dest,armsets,details,main)
    return out,trace,totals[0]

def paired(dest,armsets,details,expose):
    rows0=[]
    for s in ['W','Mx','X','R','color']:
        for start,end in TARGET:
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
    tab(dest/'field_paired.csv',rows0)
    noise=[]
    for s,db in itertools.product(SPECS,('0','5')):
        g=[z for z in expose if z['spectrum']==s and z['db']==db]
        def vals(k):return np.array([float(t[k]) for t in g])
        noise.append(dict(spectrum=s,db=db,n=len(g),band=vals('band').mean(),full=vals('full').mean(),
            low=np.percentile(vals('band'),5),high=np.percentile(vals('band'),95),unverified=sum(bool(z['unverified']) for z in g),\
            relcsd=None if any(z['unverified'] for z in g) else vals('rel').mean()))
    tab(dest/'field_noise.csv',noise)


import itertools,sys
def display(d,s,l):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
       'axes.spines.bottom':False,'axes.grid':True,'axes.axisbelow':True,'grid.color':'#e2e7ef','text.color':'#173349',
       'axes.labelcolor':'#203545','axes.facecolor':'#f7f9fb','axes.titleweight':'bold'})
    sr={z['method']:z for z in s if z['group']=='pooled'}
    dr={z['method']:z for z in l if z['case']=='all' and z['spectrum']=='color' and z['ref']=='other' and z['db']=='both'}
    assert set(sr)==set(dr)==set(ARM)
    verdict=dict(above_M=bool(dr['Mix']['joint_f1']>dr['M']['joint_f1']),above_Wjoint=bool(dr['Mix']['joint_f1']>dr['Wjoint']['joint_f1']))
    save(d/'field_check.json',verdict)
    fig,axs=plt.subplots(1,2,figsize=(11,5.4),layout='constrained')
    labels=['Wjoint','MU','MixU','M','Mix','eWjoint','eM','eMix']
    palette=['#55748a','#585d78','#ae7981','#0a7a6b','#b75043','#55748a','#0a7a6b','#b75043']
    for ax,u,col,title in zip(axs,[sr,dr],['shape_f1','joint_f1'],['512 new multi-output structures','IPPT   /   same 72 impacts, fresh noise']):
        y=np.arange(len(labels))[::-1]
        vals=[u[k][col]*100 for k in labels]
        ax.barh(y,vals,color=palette,height=.61)
        ax.set(yticks=y,yticklabels=labels,xlim=(0,100),xlabel='Joint F1  (%)');ax.grid(axis='y',visible=False)
        ax.set_title(title,loc='left')
        for j,x in zip(y,vals):ax.text(x+1,j,'%.2f'%x,va='center')
    fig.suptitle('One equal-weight test    /    colored noise    /    0 and 5 dB',x=.02,ha='left',weight='bold',size=14)
    fig.savefig(d/'midpoint.png',dpi=155);plt.close(fig)
def run(tag):
    d=art/tag
    ps,g,mt,src,bill,short=load_all()
    save(d/'parents.json',ps)
    pairs,s=effects(d,g,mt)
    q,j,h=panel_field(d)
    display(d,s,q)
    check=0.
    with np.load(art/'K00/examples.npz') as a:
        for k in ['Mx','X','R','W']:
            for rep in ['0','5']:
                key=k+rep+'_'
                for x,y,z in [('M','Wjoint','Mix'),('MU','Wjoint','MixU'),('eM','eWjoint','eMix')]:
                    check=max(check,abs(a[key+z]-.5*(a[key+x]+a[key+y])).max())
                for i in range(4):
                    ix=slice(*a['bounds'][i:i+2])
                    sample=g[(ps[i*16]['id'],rep,k)]
                    for method in ARM:
                        v=float(np.mean((a[key+method][ix]-a['x'][ix])**2))
                        assert abs(v-float(sample[method]['mse']))<1e-10
    assert check<1e-12
    write_ok(d,nfe=0,updates=0,sources={**src,**j},sim_calls=bill,ippt_calls=h,seed=274614,parents=len(ps),
        check=float(check),script=sha(Path(__file__)),protocol=sha(art.parent/'FUSION.md'))
if __name__=='__main__':run(sys.argv[1])

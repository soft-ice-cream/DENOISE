"""Lock the rescue score on the negative panel and calibration half, then evaluate both BLAS kernels."""
from shared import *
import reader as rd
import mechanical as mech
from collections import defaultdict,Counter
import matplotlib.pyplot as plt
dst=out/'modal'
ff=root.parent/'frequency_fusion_confirmation_v1/artifacts'
arms=['R00','W','S','J','H']
signal=['P1','F']
P={};mask={};fold={};ref={};sources={};allparts=[]
rng=np.random.default_rng(271910)
master=read(ff/'summary/OK.json')
assert sha(ff/'summary/OK.json')=='2d162a07df2a51ecb60c7b4a3c138b0fb6d387f47fe5bc82c284a98ebdbc5425'
for s in range(1,5):
    choice=set(rng.permutation(128)[:64])
    for j in range(4):
        tag=f'P{s}{j}';p=ff/tag;u=ff/('s'+tag)
        assert list(master['hashes'][tag])==[sha(t/'OK.json') for t in (p,u)]
        for v in read(p/'parents.json'):
            key=v['id'];P[key]=v
            fold[key]='cal' if int(key.split('-')[-1]) in choice else 'hold'
        for r in rows(u/'records.csv'):
            if r['method'] in signal:ref[r['id'],r['noise']+r['rep'],r['method']]=r
    allparts.extend([str(s)+'0',str(s)+'1'])
assert len(P)==512 and Counter(fold.values())=={'cal':256,'hold':256}
for q in ('ND','NL'):
    p=out/q;v=verify(p);assert v['script']==sha(root/'negative.py')
    sources[q]=sha(p/'OK.json')
    for t in read(p/'parents.json'):
        key=t['id']
        if key in P:
            assert fold[key]=='negative' and P[key]['hidden_index']==t['hidden_index'] and np.max(abs(np.array(t['fd_hz'])-P[key]['fd_hz']))<1e-9
        else:
            assert q=='ND'
            P[key]=t;fold[key]='negative'
assert len(P)==544
for key,t in P.items():
    mask[key]=rd.setup(*(a*t['impulse'] for a in mech.acquisition()[7:9]))['mask']
tab(dst/'split.csv',[dict(parent=k,st=t['stratum'],group=fold[k]) for k,t in P.items()])
def chunks(core,phase):
    for part in (['N'] if phase=='negative' else allparts):
        ffkey='B'+core+part;p=out/ffkey;meta=verify(p)
        assert meta['runner']==sha(root/'extract.py') and meta['code']==sha(root/'sub.py')
        assert meta['core']=={'H':'Haswell','S':'Sandybridge'}[core]
        for k,h in meta['inputs'].items():
            assert sha((out if part=='N' else ff)/k/'OK.json')==h
        sources[ffkey]=sha(p/'OK.json')
        with gzip.open(p/'chains.jsonl.gz','rt') as f:
            for line in f:
                row=json.loads(line)
                pid,idn=row['key']
                if fold[pid]==phase:yield pid,idn,row['arms']
def eligible(x):
    return x.get('gain') is not None and x['gain']>0 and x['score']<rd.HISTORICAL_CUT and 3.5<=x['orders']<rd.HISTORICAL_CUT
def judge(k,q,threshold=None):
    if threshold is not None:
        q=[dict(x,score=rd.HISTORICAL_CUT) if eligible(x) and x['gain']>threshold else x for x in q]
    u,pairs,goals,ix=rd.score_modes(P[k],q,mask[k],'full',rd.HISTORICAL_CUT)
    u['f1']=2*u['hits']/(u['n_eligible']+u['reported'])
    u['targets']='|'.join(map(str,sorted(x[0] for x in pairs)))
    u['falsewin']=int(u['extra_near_removed']>0)
    u['rescued']=0
    # Report rescue by direct decision change outside this function.
    return u
def lock():
    path=[];count=Counter()
    for phase in ['negative','cal']:
        for k,idn,rec in chunks('H',phase):
            for arm in signal:
                q=rec[arm]['J'];count[phase]+=1
                prev=judge(k,q)
                for gain in sorted({x['gain'] for x in q if eligible(x)},reverse=True):
                    a=judge(k,q,np.nextafter(gain,-np.inf))
                    path.append(dict(gain=gain,phase=phase,arm=arm,id=k,noise=idn,
                        extra=a['extras']-prev['extras'],falsewin=a['falsewin']-prev['falsewin'],hits=a['hits']-prev['hits']))
                    prev=a
    assert count=={'negative':128,'cal':2048}
    accum=Counter();limit=0.;trace=[]
    for x in sorted(path,key=lambda x:-x['gain']):
        for name in ['extra','falsewin']:
            accum[x['phase'],x['arm'],name]+=x[name]
        trace.append(x)
        if max(accum.values())>0:
            limit=x['gain'];break
    if path:tab(dst/'threshold_path.csv',sorted(path,key=lambda x:-x['gain']))
    saved=dict(strict_threshold=limit,cal_records=dict(count),n_positive_entries=len(path),n_safe=sum(x['gain']>limit for x in path),
        first_veto=trace[-1] if limit else None,code=sha(Path(__file__)))
    save(dst/'threshold.json',saved)
    return saved
def evaluate(cut):
    a=[];gap=Counter()
    for phase in ['negative','cal','hold']:
        for core in 'HS':
            for pid,idn,rec in chunks(core,phase):
                for arm in signal:
                    for rule in arms:
                        q=rec[arm]['J' if rule=='H' else rule]
                        t=judge(pid,q,cut if rule=='H' else None)
                        t['rescued']=t['reported']-judge(pid,q)['reported'] if rule=='H' else 0
                        if phase!='negative' and rule=='R00':
                            r=ref[pid,idn,arm]
                            gap[core]+=int(any(int(r[v])!=t[v] for v in ['hits','strong_hit','weak_hit','extras','near_pairs_both']))
                        a.append(dict(phase=phase,core=core,id=pid,stratum=P[pid]['stratum'],spectrum=idn[0],
                            rep=int(idn[1]),wave=arm,rule=rule,**t))
    assert len(a)==(2048+64)*20
    tab(dst/'scores.csv',a)
    return a,dict(gap)
def count_flip(data):
    cell=defaultdict(dict)
    for r in data:
        k=r['phase'],r['rule'],r['id'],r['spectrum'],r['rep']
        cell[k][r['wave'],r['core']]=r
    rec=[]
    for (phase,rule,pid,n,rep),items in cell.items():
        v=dict(phase=phase,rule=rule,id=pid,spectrum=n,rep=rep)
        for w in signal:
            for p in ['targets','extras','reported','hits']:
                v[w+p]=int(items[w,'H'][p]!=items[w,'S'][p])
        for p in ['targets','extras','reported','hits']:v[p]=max(v[w+p] for w in signal)
        rec.append(v)
    tab(dst/'platform.csv',rec)
    return {p:{rule:{k:sum(r[k] for r in rec if r['rule']==rule and (r['phase']==p or p=='all' and r['phase']!='negative')) for k in ['targets','extras','reported','hits','P1targets','Ftargets']} for rule in arms} for p in ['all','hold','negative']}

def summarize(a):
    keep=['n_eligible','hits','reported','extras','strong_hit','weak_hit','near_pairs_both','strong_eligible','weak_eligible','near_pairs','falsewin','extra_near_removed','rescued']
    tables=[];diff=[];slices=[];bet={}
    for phase in ['hold','cal','negative','all']:
        g=defaultdict(list)
        for r in a:
            if r['phase']==phase or phase=='all' and r['phase']!='negative':
                g[r['core'],r['rule'],r['wave']].append(r)
        for key,records in g.items():
            core,rule,w=key
            def compact(batch):
                m=dict(phase=phase,core=core,rule=rule,wave=w,n=len(batch))
                for v in keep:m[v]=sum(t[v] for t in batch)
                m['f1']=np.mean([t['f1'] for t in batch]);m['ep']=m['extras']/len(batch)
                return m
            m=compact(records);tables.append(m);bet[phase,core,rule,w]=m
            assert len(records)==dict(hold=1024,cal=1024,all=2048,negative=64)[phase]
            for k in ['spectrum','stratum']:
                for item in sorted(set(u[k] for u in records)):
                    slices.append(dict(by=k,value=item,**compact([u for u in records if u[k]==item])))
        if phase!='hold':continue
        M=matrix(64,271915)
        means={}
        for key,records in g.items():
            rg=sorted(records,key=lambda r:(r['stratum'],r['id'],r['spectrum'],r['rep']))
            assert all(len({t['id'] for t in rg[j:j+4]})==1 for j in range(0,1024,4))
            assert all(len({t['stratum'] for t in rg[j:j+256]})==1 for j in range(0,1024,256))
            means[key]={k:np.array([r[k] for r in rg]).reshape(256,4).mean(1) for k in keep+['f1']}
        for core in 'HS':
            for j in arms:
                for ref,w in dict.fromkeys([(j,'P1'),('R00','P1'),('R00','F')]):
                    X=means[core,j,'F'];Y=means[core,ref,w]
                    m=dict(core=core,rule=j,reference=ref,wave=w)
                    for k in ['f1','extras','strong_hit','weak_hit','near_pairs_both','hits']:
                        add(m,k,interval(X[k]-Y[k],M))
                    for k,den in [('strong_hit','strong_eligible'),('weak_hit','weak_eligible'),('near_pairs_both','near_pairs')]:
                        assert np.array_equal(X[den],Y[den])
                        add(m,k+'_ratio',interval(X[k]-Y[k],M,X[den]))
                    diff.append(m)
    for name,v in [('metrics',tables),('paired',diff),('slices',slices)]:tab(dst/(name+'.csv'),v)
    return tables,diff,bet
def check(b,flips):
    out1={}
    for core in 'HS':
        def pick(rule,wave,phase='hold'):return b[phase,core,rule,wave]
        origin=pick('R00','P1')
        gains={}
        for k in ['strong_hit','near_pairs_both']:
            g=origin[k]-pick('R00','F')[k]
            gains[k]=dict(gap=g,same=1-(pick('H','P1')[k]-pick('H','F')[k])/g if g>0 else None,
                fixed=1-(origin[k]-pick('H','F')[k])/g if g>0 else None)
        extra={key:pick('H','F')['extras']-pick(key,'P1')['extras'] for key in ['H','R00']}
        negative={w:{k:pick('H',w,'negative')[k]-pick('J',w,'negative')[k] for k in ['extras','falsewin']} for w in signal}
        ok=[all(g[k] is not None and g[k]>.6 for k in ['same','fixed']) for g in gains.values()]
        ok.extend([max(extra.values())<=0,flips['all']['H']['targets']<=2,max(max(v.values()) for v in negative.values())<=0])
        out1[core]=dict(recovery=gains,extra=extra,negative=negative,tests=ok,passed=all(ok))
    return out1
def plot(b):
    fig,axs=plt.subplots(1,4,figsize=(14,4),layout='constrained')
    for ax,k,title in zip(axs,['strong_hit','near_pairs_both','ep','f1'],['Strong hits','Close pairs found','Unmatched / record','Mean F1']):
        for w,col in [('P1','#186483'),('F','#c64a21')]:
            ax.plot(arms,[b['hold','H',rule,w][k] for rule in arms],marker='o',color=col,label=w)
        ax.set_title(title);ax.grid(alpha=.22)
    axs[0].legend()
    fig.suptitle('Frozen signals, 256 held-out parents / 1024 paired observations')
    fig.savefig(dst/'comparison.png',dpi=160)
threshold=lock()
print('locked',threshold,flush=True)
a,gap=evaluate(threshold['strict_threshold'])
flips=count_flip(a)
tot,delta,b=summarize(a)
gates=check(b,flips)
plot(b)
save(dst/'brief.json',dict(lock=threshold,archive_disagreement=gap,flips=flips,gates=gates,
    totals=[r for r in tot if r['core']=='H'],paired=[r for r in delta if r['core']=='H']))
done(dst,steps=arms,cost=0,extra_control_nfe=sum(read(out/n/'OK.json')['nfe'] for n in ['ND','NL']),seed=271915,
     source=sources,script=sha(Path(__file__)),gates=gates)
print('part complete',gap,gates)

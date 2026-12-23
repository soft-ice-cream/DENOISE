"""Summarize the paired GP test without any new neural computation."""
from shared import *
from collections import defaultdict
import matplotlib.pyplot as plt
dst=out/'anchor'
wet=root.parent/'white_error_transfer_v1/artifacts'
gates=[];data=[];audit={};checks=[];cost=0
for n in 'DL':
    for rep in range(4):
        part='A'+n+str(rep);d=out/part
        rec=verify(d)
        assert rec['script']==sha(root/'gp.py') and rec['rep']==rep and rec['spec']==n
        audit[part]=sha(d/'OK.json');cost+=rec['nfe']
        old=wet/part[1:]
        assert rec['src']==sha(old/'OK.json')
        w=np.load(d/'predictions.npz');o=np.load(old/'waves.npz')
        for key in ['base','new']:
            rs=rows(d/(key+'.csv'))
            for r in rs:
                i=int(r['i']);arm=r['arm']
                wave=w[arm][i] if key=='new' else o[arm][i]
                for name,z in [('mse','x'),('distance','oracle')]:
                    assert abs(np.mean((wave-o[z][i])**2)-float(r[name]))<1e-11
                data.append(dict(n=n,rep=rep,block=i//2,tier=i//8+1,**r))
        for a in rec['stats']:checks.append(dict(part=part,tau=rec['floor'],raised=rec['changed'],inband=rec['changed_inband'],shift=rec['posterior_shift'],**a))
assert cost==9216 and len(data)==256*36
tab(dst/'records.csv',data);tab(dst/'checks.csv',checks)
boot=matrix(4,271902)
keys=['distance','mse','frf','extras','f1','strong_hit','weak_hit','near_pairs_both','strong_eligible','weak_eligible','near_pairs','score','score0']
lst=[];dif=[];tmp=[]
for n in ['DL','D','L']:
    pools=defaultdict(list)
    for row in data:
        if row['n'] in n:pools[row['arm']].append(row)
    for arm in ('AS','BS'):pools[arm]=sum([pools[arm+str(i)] for i in range(3)],[])
    stats={}
    for arm,raw in pools.items():
        ids=np.array([r['block'] for r in raw]);v=np.bincount(ids)
        assert len(v)==16 and v.min()==v.max()
        X={k:np.bincount(ids,weights=[float(r[k]) for r in raw])/v for k in keys}
        stats[arm]=X
        r=dict(n=n,method=arm)
        for k in keys[:5]:add(r,k,interval(X[k],boot))
        for k,num,den in [('strong','strong_hit','strong_eligible'),('weak','weak_hit','weak_eligible'),('near','near_pairs_both','near_pairs')]:
            add(r,k,interval(X[num],boot,X[den]))
        add(r,'s_rel',np.sqrt(interval(X['score'],boot,X['score0'])))
        lst.append(r)
        tmp.extend([dict(n=n,method=arm,block=j,**{k:V[j] for k,V in X.items()}) for j in range(16)])
    for arm,Y in stats.items():
        if arm.startswith(('True','Lin','Floor','GP','Added')):
            for ref in ['P1','PP','CC','BS','AS','LMMSE','Lin256','GP256_center','GP256_4']:
                X=stats[ref];r=dict(n=n,method=arm,reference=ref)
                for k in keys[:5]:
                    v=Y[k]-X[k];add(r,k,interval(v,boot));r[k+'_less']=int(sum(v<0))
                dif.append(r)
    if n=='DL':
        for arm in ('P1','LMMSE','PP','CC','BS','AS'):
            z=next(r for r in read(wet/'summary/tables.json')['method'] if r['arm']==arm and r['n']==n)
            r=next(r for r in lst if r['n']==n and r['method']==arm)
            for k in keys[:5]+['s_rel','strong','weak','near']:assert abs(z[k]-r[k])<1e-10,(k,arm)
tab(dst/'metrics.csv',lst);tab(dst/'paired.csv',dif);tab(dst/'templates.csv',tmp)
main={r['method']:r for r in lst if r['n']=='DL'}
for key in ['GP256_8','GP128_8','Floor256_8','Floor128_8']:
    d=main[key];f=next(t for t in dif if t['method']==key and t['reference']=='P1' and t['n']=='DL')
    g=[d['distance']<98.70e-6,f['f1_lo']>0,d['extras']<=.1]
    gates.append(dict(method=key,primary=key=='GP256_8',tests=g,passed=all(g),f1_diff=[f['f1'],f['f1_lo'],f['f1_hi']]))
seq=['Lin128','Lin256','LinAll','GP128_8','GP256_center','GP256_4','GP256_8','Floor256_8','PP','CC','P1','AS','BS','LMMSE','iidP']
fig,axs=plt.subplots(1,3,figsize=(13,6),layout='constrained')
for ax,k,fac,title in zip(axs,['distance','f1','extras'],[1e6,100,1],['Distance to analytic mean (x 1e6)','All-mode F1 (%)','Unmatched poles / record']):
    for i,arm in enumerate(seq):
        r=main[arm];c='#c64a21' if arm=='GP256_8' else '#186483'
        ax.plot([r[k+'_lo']*fac,r[k+'_hi']*fac],[i]*2,c=c,lw=1.7)
        ax.scatter([r[k]*fac],[i],color=c,s=19)
    ax.set_yticks(range(len(seq)),seq);ax.invert_yaxis();ax.set_title(title);ax.grid(axis='x',alpha=.25)
    if k=='distance':ax.set_xscale('log')
fig.savefig(dst/'comparison.png',dpi=154)
ss=read(out/'AD0'/'OK.json')
save(dst/'brief.json',dict(checks=checks,cov=ss['cov'],rank999=read(out/'AD0/spectrum.json')['rank999'],rankA=ss['rankA'],control=max(ss['control']),gates=gates,
    metrics=[{k:r[k] for k in ['method','n','distance','distance_lo','distance_hi','f1','mse','strong','weak','near','extras','frf','s_rel']} for r in lst],
    dif=[r for r in dif if r['n']=='DL' and r['method']=='GP256_8']))
done(dst,cost=cost,source=audit,gate=gates[0],code=sha(Path(__file__)),seed=271902)
print('part complete',gates[0])

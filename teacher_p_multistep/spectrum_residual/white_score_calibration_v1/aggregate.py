"""Frozen four-layer parent bootstrap; no inference or fitting."""
from common import *
import matplotlib.pyplot as plt
sdir=out/'summary'
sdir.mkdir()
spec=['D','L','HF','COMB','W']
count=Counter()
def data(n,file):
    p=out/n
    meta=m.read(p/'OK.json')
    assert meta['teacher']==SHA and meta['code']==m.sha(root/'common.py')
    if n not in seen:
        seen.add(n)
        for nm,h in meta['files'].items(): assert m.sha(p/nm)==h
        count.update(meta['calls'])
        qc[n]=dict(check=meta.get('tests',meta.get('check')),rel=meta['superposition'],gap=meta.get('gap'),sd=meta['sd'])
    return m.rows(p/file)
seen=set();qc={}
rng=np.random.default_rng(271511)
def weights(d):
    w=np.zeros((10000,4*d))
    for j in range(4):
        w[:,j*d:(j+1)*d]=rng.multinomial(d,np.ones(d)/d,len(w))/(4*d)
    return w
W=weights(16)
T=weights(4)
def interval(x,w):
    b=w@x
    ll,hh=np.quantile(b,[.025,.975],axis=0)
    return x.mean(),ll,hh
def stats(arr,k):
    return np.array([float(x[k]) for x in arr])
def restrict(rr,**kw):
    return [x for x in rr if all(x[k]==v for k,v in kw.items())]
def ratio(x,y,w,root=True):
    b=(w@x)/(w@y)
    a=x.mean()/y.mean()
    if root:b=np.sqrt(b);a=np.sqrt(a)
    return a,*np.quantile(b,[.025,.975])
def add(row,v,k):
    row[k],row[k+'_lo'],row[k+'_hi']=v
def by_template(x):return np.asarray(x).reshape(16,4).mean(1)
def align(r,panel):
    assert len(r)==64
    st=stats(r,'st')
    assert np.array_equal(st,np.repeat([1,2,3,4],16))
    assert len({z['id'] for z in r})==64
    assert [z['id'] for z in r]==order[panel]
order={}
J=[];diag=[];exact=[];cross=[];tests=[];mom=[]
for n in spec:
    records=data(n,'white.csv')
    jacs=data(n,'jacobian.csv')
    sd=qc[n]['sd']
    for lab in ['continuous','mix']:
        z=restrict(records,panel=lab,stage='C',band='all')
        if lab not in order:order[lab]=[r['id'] for r in z]
        align(z,lab)
    for stage in stages:
        srow=restrict(jacs,stage=stage)
        align(srow,'continuous')
        row=dict(level=n,sd=sd,stage=stage)
        for k in ['asym','fd','min_ritz','discrepancy','ray_below10','ray_low','ray_body','ray_above220']:
            v=stats(srow,k)
            row[k]=np.median(v)
            row[k+'_p90']=np.quantile(v,.9)
        row['negative']=int(sum(stats(srow,'negative')))
        row['both_below_01']=sum(int(float(z['min_ritz'])<-.01 and float(z['rayleigh_fd'])<-.01) for z in srow)
        J.append(row)
        for band_name in bands:
            meta=dict(level=n,sd=sd,stage=stage,band=band_name)
            a=restrict(records,panel='continuous',stage=stage,band=band_name)
            align(a,'continuous')
            mse=stats(a,'loss')
            row=dict(**meta)
            add(row,interval(mse,W),'risk')
            row['wave_mse']=row['risk']*sd**2
            for k in ['c_input','c_corr','input','correction']:
                v=stats(a,k)
                add(row,interval(v,W),k)
                if stage==stages[-1]:
                    tests.append(v);mom.append((row,k))
            diag.append(row)
            b=restrict(records,panel='mix',stage=stage,band=band_name)
            align(b,'mix')
            er,tr,qt,qp=[by_template(stats(b,k)) for k in ('exact_error','truth','qdot','correction')]
            row=dict(**meta)
            add(row,interval(er,T),'q_mse')
            add(row,ratio(er,tr,T),'relative_rmse')
            add(row,ratio(qp,tr,T),'amplitude')
            row['pooled_cos']=qt.mean()/np.sqrt(tr.mean()*qp.mean())
            for k in ('loss','irreducible','cross','truth'):row[k]=stats(b,k).mean()
            exact.append(row)
    for lab in ['continuous','mix']:
        w=W if lab=='continuous' else T
        for band_name in bands:
            v=[]
            for stage in stages:
                r0=restrict(records,panel=lab,stage=stage,band=band_name)
                z=stats(r0,'loss' if lab=='continuous' else 'exact_error')
                v.append(z if lab=='continuous' else by_template(z))
            for i,j in [(1,0),(2,1),(2,0)]:
                row=dict(level=n,panel=lab,band=band_name,method=stages[i],ref=stages[j])
                add(row,interval(v[i]-v[j],w),'diff')
                cross.append(row)
# Joint bootstrap critical value across two moment conditions and their second moments.
A=np.stack(tests,axis=1)
boot=W@A;se=boot.std(axis=0,ddof=1)
crit=np.quantile(np.max(abs(boot-A.mean(0))/se,axis=1),.95)
assert np.isfinite(crit)
for j,(row,k) in enumerate(mom):
    row[k+'_joint_half']=crit*se[j]
for z in diag:
    if z['stage']==stages[-1]:
        bound=[]
        for k,g in [('c_input','input'),('c_corr','correction')]:
            bound.append(max(0,abs(z[k])-z[k+'_joint_half'])**2/(z[g]+z[g+'_joint_half']))
        z['moment_lower']=max(bound)
        z['stronger_moment']=['input','correction'][np.argmax(bound)]
m.table(sdir/'physical.csv',diag)
m.table(sdir/'derivatives.csv',J)
m.table(sdir/'mixture.csv',exact)
m.table(sdir/'stage_deltas.csv',cross)
result=[];dec=[];paired=[];R={};S={}
for n in ['D','L']:
    R[n]=sum([data(n+str(j),'scores.csv') for j in range(4)],[])
    S[n]=sum([data(n+str(j),'decomposition.csv') for j in range(4)],[])
def read_arr(d,sel,key,**kw):
    xs=[]
    for n in sel:
        rows=restrict(d[n],**kw)
        assert len(rows)==64 and list(stats(rows,'idx'))==list(range(64))
        xs.append(by_template(stats(rows,key)))
    return np.mean(xs,axis=0)
methods=['raw','oracle','iid96','OO','OP','PO','PP','P1']
for name in ['D','L','DL']:
    sel=list(name)
    for bn in bands:
        pool={}
        for method in methods:
            row=dict(level=name,band=bn,method=method)
            source=dict(band=bn,method=method)
            for metric in ['distance','mse','score','true_score']:
                z=read_arr(R,sel,metric,**source)
                if metric=='distance':pool[method]=z
                add(row,interval(z,T),metric)
            add(row,ratio(read_arr(R,sel,'score',**source),read_arr(R,sel,'true_score',**source),T),'relative_colored_score')
            result.append(row)
        for i,j in [('PP','OO'),('PP','OP'),('PP','PO'),('PO','OO'),('OP','OO'),('OO','iid96'),('PP','P1')]:
            row=dict(level=name,band=bn,method=i,ref=j)
            add(row,interval(pool[i]-pool[j],T),'change')
            row.update(n_less=int((pool[i]<pool[j]).sum()),n_greater=int((pool[i]>pool[j]).sum()))
            paired.append(row)
        row=dict(level=name,band=bn)
        for metric in ['sampler','drift','readout','cross_sd','cross_sr','cross_dr','total','read_first','drift_after','interaction','probe','maxprob','entropy']:
            add(row,interval(read_arr(S,sel,metric,band=bn),T),metric)
        assert abs(row['total']-pool['PP'].mean())<1e-11
        dec.append(row)
m.table(sdir/'colored.csv',result)
m.table(sdir/'effects.csv',paired)
m.table(sdir/'decomposition.csv',dec)
fig,axes=plt.subplots(2,2,figsize=(11,7.8),layout='constrained')
for st,label,col in zip(stages,['C backbone','Input head','P1 final'],['#596476','#b86226','#006b77']):
    for ax,arr,ylabel,key in zip(axes.flat[:3],[diag,J,exact],
           ['Physical panel | DSM residual MSE','Physical panel | Jacobian asymmetry (median)','Finite prior | Relative white score RMSE'],
           ['risk','asym','relative_rmse']):
        z=sorted([r for r in arr if r['stage']==st and r.get('band','all')=='all'],key=lambda x:x['sd'])
        ax.plot([a['sd'] for a in z],[a[key] for a in z],'-o',ms=4,color=col,label=label)
        ax.grid(alpha=.16);ax.set_title(ylabel);ax.set_xlabel('White noise standard deviation')
axes[0,0].legend(frameon=False,fontsize=8)
ax=axes[1,1]
for n,offset,color in [('D',-.18,'#457b9d'),('L',.18,'#ce7040')]:
    cols=['iid96','OO','OP','PO','PP']
    a=[restrict(result,level=n,band='all',method=k)[0] for k in cols]
    v=np.array([x['distance'] for x in a])
    ax.bar(np.arange(len(v))+offset,v,.34,color=color,label=n)
    ax.errorbar(np.arange(len(v))+offset,v,yerr=[v-np.array([r['distance_lo'] for r in a]),np.array([r['distance_hi'] for r in a])-v],fmt='none',ecolor='#273346',capsize=3)
ax.set_yscale('log');ax.set_xticks(np.arange(len(v)),cols);ax.legend(frameon=False)
ax.set_title('Finite prior | MSE vs exact colored mean')
ax.set_xlabel('Drift / readout   (O = oracle, P = P1)')
fig.savefig(sdir/'score.png',dpi=170);plt.close(fig)
m.done(sdir,checks=qc,teacher=SHA,calls=dict(count),max_t=crit,bootstrap=10000,seed=271511,
       total_forward=sum(v for k,v in count.items() if k not in ['vjp','jvp']))
print('Finished',crit,count)

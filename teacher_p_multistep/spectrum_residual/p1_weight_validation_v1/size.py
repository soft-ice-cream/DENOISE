"""Compute only design variances on the development parents, then lock N."""
from common_w import *
from scipy.stats import norm,beta
import sys
def arrays(data):
    ids=sorted({r['id'] for r in data})
    g={r['id']:int(r['st']) for r in data}
    st=np.array([g[p] for p in ids])
    keys=['f1','strong_hit','weak_hit','near_pairs_both','strong_eligible','weak_eligible','near_pairs','hits','extras','nullwin','n_eligible','duplicate_near_truth']
    idx={(r['id'],r['spectrum'],r['rep'],r['rule']):r for r in data}
    ns=sorted({r['spectrum'] for r in data})
    assert len(data)==len(idx)==len(ids)*len(ns)*6
    A={}
    for a in arm:
        cells=[[idx[i,n,rep,a] for n in ns for rep in ('0','1')] for i in ids]
        A[a]={k:np.array([[float(r[k]) for r in ls] for ls in cells]) for k in keys}
        A[a]['window']=A[a]['nullwin'].max(1)
        for k in keys:A[a][k]=A[a][k].mean(1)
        for k in ['strong_eligible','weak_eligible','near_pairs','n_eligible']:assert np.array_equal(A[a][k],A['R00'][k])
    return ids,st,A
def design(d):
    ids,st,A=arrays(rows(d/'scores_H.csv'))
    assert len(ids)==192 and all(sum(st==i)==32 for i in range(1,5)) and sum(st==5)==64
    info=[];fac=float(norm.ppf(.975)+norm.ppf(.90))
    for a in arm[1:]:
        for k,den,effect in [('f1',None,.003),('strong_hit','strong_eligible',.005),('near_pairs_both','near_pairs',.02),('extras',None,.01)]:
            x=A[a][k]-A['R00'][k]
            if den:
                y=A[a][den]
                x=(x-y*x[st<5].sum()/y[st<5].sum())/y[st<5].mean()
            sd=np.sqrt(np.mean([x[st==i].var(ddof=1) for i in range(1,5)]))
            info.append(dict(arm=a,metric=k,sd=sd,delta=effect,n=int(np.ceil((fac*sd/effect)**2))))
    raw=max(q['n'] for q in info)
    n=max(1024,min(1536,128*((raw+127)//128)))
    for q in info:
        q['mde90']=fac*q['sd']/np.sqrt(n)
        q['power']=norm.cdf(q['delta']*np.sqrt(n)/q['sd']-norm.ppf(.975)) if q['sd'] else None
    return dict(confirm_positive=n,confirm_null=512,nominal_required=raw,capped=raw>n,design=info,
                zero_upper=beta.ppf(.975,1,512),seed=272102,code=source())
def end(tag):
    d=dest(tag);meta=read(d/'freeze.json')
    a=rows(d/'scores_H.csv');b=rows(d/'scores_S.csv')
    assert len(a)==len(b)==meta['nfe']*3
    for i,(x,y) in enumerate(zip(a,b)):
        assert all(x[k]==y[k] for k in ['id','spectrum','rep','rule','st'])
        assert all(x[k]==a[3*(i//3)][k] and y[k]==b[3*(i//3)][k] for k in ['id','spectrum','rep','mse','frf'])
    if tag=='DEV':
        result=design(d);save(d/'design.json',result);print('P1W locked',result,flush=True)
    write_ok(d,code=source(),part=tag,teacher=TEACHER,nfe=meta['nfe'],updates=0,split=meta['split'])
    print('part complete',tag,flush=True)
if __name__=='__main__':end(sys.argv[1])

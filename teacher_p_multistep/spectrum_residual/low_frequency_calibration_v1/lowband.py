"""One coefficient per frozen white scale. O=original P1, C=calibrated."""
from pathlib import Path
import sys,json
import numpy as np
from white_score_calibration_v1.common import m,chk,init,finish,SHA,filt,N
from collections import Counter
root=Path(__file__).resolve().parent
out=root/'artifacts'
prev=root.parent/'white_score_calibration_v1'/'artifacts'
names=['D','L','HF','COMB','W']
def low(x):
    z=np.fft.rfft(x);z[...,0]=0;z[...,40:]=0
    return np.fft.irfft(z,n=N)
def energy(a,b):
    f=np.fft.rfft(a)*np.fft.rfft(b).conj()
    f=f.real/N**2;f[...,1:-1]*=2
    e={k:f[...,i:j].sum(-1) for k,i,j in [('dc',0,1),('cal',1,40),('low',40,80),('body',80,881),('top',881,1025)]}
    e['all']=np.mean(a*b,axis=-1)
    assert np.allclose(e['all'],sum(e[k] for k in ['dc','cal','low','body','top']),rtol=1e-10,atol=1e-11)
    e['below']=e['cal']+e['dc'];e['valid_band']=e['low']+e['body']
    return e
dof=dict(all=N,dc=1,cal=78,below=79,low=80,body=1602,top=287,valid_band=1682)
def known():
    return m.check()+m.read(chk(prev/'D'/'parents.json'))+m.read(chk(prev/'D'/'geometries.json'))
def clean_check(ps,hist):
    for field in ['geometry','clean','id']:
        cur={r[field] for r in ps}
        assert len(cur)==len(ps) and not cur&{r[field] for r in hist}
def covariance(n):
    path=m.out/('ID0' if n in ['D','L','W'] else n+'0')
    file=chk(path/(n+'_fix.npz'))
    old=m.read(prev/n/'OK.json')
    assert m.sha(file)==old['source'] and old['teacher']==SHA
    z=np.load(file);k=z['d'].astype(float)*float(z['sigma'][0])**2
    assert np.sqrt(k.min())==old['sd'] and old['sigma']==float(z['sigma'][0])
    return k,old['sd'],old['source']
def frozen():
    f=chk(out/'fit'/'coefficients.json')
    c=m.read(f)
    assert c['teacher']==SHA and c['code']==m.sha(root/'lowband.py') and c['bins']==[1,39]
    return c,m.sha(f)
def white(mod,x,ps,n,eps,dest,bill,alpha=None):
    sd=covariance(n)[1]
    clean=np.tile(x.astype(float),(4,1))
    y=clean+sd*eps
    yp=low(y)
    pred=mod.predict(y,sd).astype(float);bill['white']+=len(y)
    r=pred-clean
    c=(r*yp).sum(1);g=(yp*yp).sum(1)
    fitting=alpha is None
    if fitting:alpha=float(c.sum()/g.sum())
    new=pred-alpha*yp
    if fitting:
        assert abs(np.sum((new-clean)*yp))<1e-10*g.sum()
        assert np.sum((new-clean)**2)<=np.sum(r*r)+1e-10
    side=np.fft.rfft(new-pred)
    leakage=float(abs(side[:,[0]+list(range(40,1025))]).max()/N)
    assert leakage<1e-12
    info=dict(sd=sd,alpha=alpha,leak=leakage,source=covariance(n)[2])
    stats=[]
    for key,w in [('P1',pred),('corrected',new)]:
        e=(w-clean)/sd
        mse=energy(e,e);moment=energy(e,y/sd)
        for b in mse:
            scale=N/dof[b]
            fields=dict(risk=scale*mse[b],moment=scale*moment[b],mse=mse[b]*sd**2)
            vals={k:v.reshape(4,len(x)).mean(0) for k,v in fields.items()}
            for i,p in enumerate(ps):
                stats.append(dict(id=p['id'],st=p['stratum'],level=n,band=b,method=key,
                                  **{k:v[i] for k,v in vals.items()}))
    cg=np.stack([z.reshape(4,len(x)).mean(0)/sd**2/78 for z in [c,g]],axis=1)
    np.savez_compressed(dest/(n+'_pred.npz'),p1=pred.astype('f4'),cg=cg,sd=sd,alpha=alpha)
    print(n,info,flush=True)
    return info,stats
def white_run(test):
    folder=out/('white' if test else 'fit')
    co,tag=frozen() if test else (None,None)
    split,seed=(271602,271604) if test else (271601,271603)
    mod,k,meta=init('D')
    x,ps=m.mech.panel(split,32)
    clean_check(ps,known()+(m.read(chk(out/'fit'/'parents.json')) if test else []))
    assert x.shape==(128,N)
    m.save(folder/'parents.json',ps)
    z=np.random.default_rng(seed).standard_normal((2,len(x),N))
    eps=np.stack([z[0],-z[0],z[1],-z[1]]).reshape(-1,N)
    np.savez_compressed(folder/'inputs.npz',x=x,positive_noise=z,ids=[p['id'] for p in ps])
    coef={};rows=[];bill=Counter()
    for n in names:
        a=co['scales'][n]['alpha'] if test else None
        coef[n],rs=white(mod,x,ps,n,eps,folder,bill,a)
        rows+=rs
    m.table(folder/'white.csv',rows)
    if not test:
        m.save(folder/'coefficients.json',dict(teacher=SHA,split=split,seed=seed,bins=[1,39],code=m.sha(root/'lowband.py'),
                        scales=coef,parents=m.sha(folder/'parents.json')))
    finish(folder,mod,meta,bill,split=split,seed=seed,frozen=tag,coefficients=coef)
    print('Finished',split,seed)
if __name__=='__main__':white_run(False)

"""Secondary audit using the already archived chains. No new teacher calls."""
from conditional_langevin_v2.frozen import m,inputs,chk
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent/'artifacts'
dest=out/'split'
dest.mkdir()
raw=[];summary=[];paired=[];checks=[]
bands=['all','0_10','10_20','20_220','220_end']
def energies(x):
    p=abs(np.fft.rfft(x,axis=-1,norm='ortho'))**2/2048
    p[:,1:-1]*=2
    v=np.stack([np.mean(x*x,axis=-1),p[:,:40].sum(-1),p[:,40:80].sum(-1),p[:,80:881].sum(-1),p[:,881:].sum(-1)],1)
    assert np.max(abs(v[:,0]-v[:,1:].sum(1)))<1e-12
    return v
for n in ['D','L','HF','COMB']:
    for r in '01':
        ps,src,z,_,x,_,files=inputs(n+r)
        for h,sl in [('a',slice(0,32)),('b',slice(32,64))]:
            key=n+r+h
            p=out/key
            ds=np.load(chk(p/'diagnostics.npz'))
            wave=np.load(chk(p/'waves.npz'))
            assert np.array_equal(ds['ids'],z['ids'][sl]) and np.array_equal(wave['ids'],ds['ids'])
            scored={(u['id'],u['method']):float(u['mse']) for u in m.rows(chk(out/('s'+key)/'records.csv')) if u['reader']=='R00'}
            for s in [48,96,192]:
                c=ds['chains'+str(s)]
                for lab,ix in [('mixed',[0,1,2,3]),('warm',[4,1,5,3])]:
                    pred=wave[lab+str(s)]
                    assert abs(c[ix].mean(0)-pred).max()<1e-10
                    e=energies(pred-x[sl].astype(float))
                    checks.append(float(max(abs(v-scored[pid,lab+str(s)]) for v,pid in zip(e[:,0],ds['ids']))))
                    # Two iid draws per starting center. Symmetrize over both possible pairings.
                    a,b,d,g=c[ix]
                    var=(energies(a-d)+energies(b-g))/8
                    mean=e-var
                    for i,pid in enumerate(ds['ids']):
                        for j,band in enumerate(bands):
                            raw.append(dict(id=pid,noise=n,rep=r,method=lab,step=s,band=band,
                                        mse=e[i,j],finite=var[i,j],expected=mean[i,j]))
print('MSE check',max(checks),flush=True)
assert max(checks)<1e-9
m.table(dest/'by_record.csv',raw)
w=np.zeros((10000,64));rng=np.random.default_rng(271460)
for st in sorted(set(p['stratum'] for p in ps)):
    ix=np.flatnonzero([p['stratum']==st for p in ps])
    w[:,ix]=rng.multinomial(16,np.ones(16)/16,10000)/64
idx={p['id']:i for i,p in enumerate(ps)}
metrics=['mse','finite','expected']
for n in ['DL','D','L','HF','COMB']:
    for lab in ['mixed','warm']:
        for band in bands:
            mat=np.zeros((3,64,3))
            use=['D','L'] if n=='DL' else [n]
            for t in raw:
                if t['noise'] in use and t['method']==lab and t['band']==band:
                    mat[[48,96,192].index(t['step']),idx[t['id']]]+=np.array([t[k] for k in metrics])/(2*len(use))
            for step,v in zip([48,96,192],mat):
                summary.append(dict(noise=n,method=lab,step=step,band=band,**dict(zip(metrics,v.mean(0)))))
            diff=mat[2]-mat[0]
            ci=np.quantile(w@diff,[.025,.975],axis=0)
            for k,j in enumerate(metrics):
                paired.append(dict(noise=n,method=lab,band=band,metric=j,delta=diff[:,k].mean(),lo=ci[0,k],hi=ci[1,k],positive=int((diff[:,k]>0).sum())))
m.table(dest/'levels.csv',summary);m.table(dest/'change.csv',paired)
m.done(dest,score_check=max(checks),evals=0,paired_bootstrap=10000,seed=271460)

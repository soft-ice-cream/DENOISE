"""Prospective independent parents. Input to fusion consists only of two estimated waveforms."""
from low_frequency_calibration_v1.lowband import m,chk,init,SHA,filt,N,low,known,clean_check,frozen
from low_band_extra_poles_v1.replay import codes
from pathlib import Path
import sys,hashlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
here=Path(__file__).resolve().parent
out=here/'artifacts'
prior=here.parent/'low_frequency_calibration_v1'/'artifacts'
start='62ad1c0bc90447ee090e10f4f2f230f90832755f'
split=271701
def prior_data():
    return known()+[p for q in ['white','fit'] for p in m.read(chk(prior/q/'parents.json'))]
def locked():
    for file,h in codes.items():assert m.sha(here.parents[1]/file)==h
    co,sha=frozen()
    assert sha=='65f6656add8e9c057c3939141ab47f004ffb2dd1aa0edd57229b37e09ccefc49'
    assert SHA=='63e57da0f39f9443a00bd1f30a9e4657f5aad1bedda87b3ed976afcd0b116a8f'
    return co,sha
def design():
    src=here.parent/'low_band_extra_poles_v1/artifacts/followup/metrics.csv'
    assert m.sha(src)=='c13af43bf619ebd1dd53db63b57c5c9fa1a51b87830e2607c06649806b5a4852'
    rows=m.rows(src)
    res={}
    for ref in ['PP','CC']:
        v=[]
        for arm in ['PCsoft',ref]:
            rr=[r for r in rows if r['arm']==arm]
            assert [r['id'] for r in rr]==[f'271602-{s}-{i:03d}' for s in range(1,5) for i in range(32)]*4
            v.append(np.array([float(r['f1']) for r in rr]).reshape(4,4,32).mean(0))
        d=v[0]-v[1]
        sd=np.sqrt(d.var(1,ddof=1).mean())
        res[ref]=dict(delta=d.mean(),sd=sd,mde=(2.241403+.841621)*sd/np.sqrt(512),n_for_one_pp=int(np.ceil(((2.241403+.841621)*sd/.01)**2)))
    return res
def mix(p,c):
    f=np.fft.rfftfreq(N,1/512)
    w=(1-np.cos(np.pi*np.clip((21-f)/2,0,1)))/2
    assert np.all(w[f<=19]==1) and np.all(w[f>=21]==0) and abs(w[f==20][0]-.5)<1e-14
    a,b=np.fft.rfft(p),np.fft.rfft(c)
    h=b+w*(a-b)
    z=np.fft.irfft(h,n=N)
    err=float(abs(np.fft.rfft(z)-h).max()/N)
    assert err<1e-11 and np.isfinite(z).all()
    return z,w,err
def sample(net,n,y,center,k,stream,cal):
    import train
    tag=n
    t=k.min(); h=1-t/k;sd=np.sqrt(t); r=np.exp(-.5)
    assert h.min()==0 and h.max()<1
    rng=np.random.default_rng(stream)
    def noise():
        return filt(rng.standard_normal((4,len(y),N)),np.sqrt(h))
    z=y+filt(center-y,h)+sd*noise()
    states=np.zeros_like(z);preds=np.zeros_like(z);direct=np.zeros_like(z)
    hist=[];err=0.
    for i in range(48):
        p=net.predict(z.reshape(-1,N),sd).reshape(z.shape).astype(float)
        proj=low(z)
        updated=p-cal*proj
        if i>=24:
            states+=z/24;preds+=p/24;direct+=updated/24
        drift=y+filt(updated-y,h)
        if i in (0,24,47):
            err=max(err,float(abs(drift-(y+filt(p-y,h)-cal*filt(proj,h))).max()))
        if i in (0,1,11,23,35,47):
            hist.append(dict(drift=tag,step=i+1,low_state=float(np.mean(proj**2)),
                             low_prediction=float(np.mean(low(p)**2)),change=float(np.mean((p-y)**2))))
        if i<47:z=r*z+(1-r)*drift+np.sqrt(t*(1-r*r))*noise()
    assert train.weight_hash(net)==SHA
    assert err<1e-10 and np.isfinite(preds).all()
    assert abs(direct-preds+cal*low(states)).max()<1e-10
    cc=preds.mean(0)-cal*low(states.mean(0))
    assert np.max(abs(cc-direct.mean(0)))<1e-10
    return cc,hist,err
def task(job):
    import train
    n,part,x,ids=job
    dest=out/part
    co,sha=locked()
    net,k,meta=init(n)
    spec=co['scales'][n]
    assert spec['source']==meta['source'] and spec['sd']==meta['sd']
    ni=1 if n=='D' else 2
    stats=[];traces=[]
    for rep in (0,1):
        obs=[271702,ni,rep,int(part[1]),int(part[2])]
        stream=[271703]+obs[1:]
        y=x.astype(float)+filt(np.random.default_rng(obs).standard_normal(x.shape),np.sqrt(k))
        center=net.predict(y,meta['sigma']).astype(float)
        cc,trace,err=sample(net,n,y,center,k,stream,spec['alpha'])
        z,w,gap=mix(center,cc)
        assert train.weight_hash(net)==SHA
        np.savez_compressed(dest/(n+str(rep)+'.npz'),ids=ids,k=k,weight=w,raw=y,P1=center.astype('f4'),CC=cc,F=z)
        stats.append(dict(noise=n,rep=rep,obs=obs,path=stream,drift_difference=err,roundtrip=gap))
        traces.extend([dict(rep=rep,**r) for r in trace])
        print('Finished',part,obs,err,gap,flush=True)
    return n,dict(**meta,stats=stats,scale=spec),traces
def run(part):
    co,sha=locked();power=design()
    folder=out/part
    st=int(part[1]);offset=int(part[2])*32
    rows=[m.mech.parent(st,split,i) for i in range(offset,offset+32)]
    x=np.stack([r[0] for r in rows]);ps=[r[1] for r in rows];ids=[p['id'] for p in ps]
    assert x.shape==(32,N) and np.isfinite(x).all()
    clean_check(ps,prior_data())
    m.save(folder/'parents.json',ps)
    np.savez_compressed(folder/'clean.npz',x=x,ids=ids)
    with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as pool:
        runs=list(pool.map(task,[(n,part,x,ids) for n in 'DL']))
    m.table(folder/'trace.csv',[r for _,_,trace in runs for r in trace])
    m.done(folder,source=start,code=m.sha(here/'simulate.py'),protocol=m.sha(here/'PROTOCOL.md'),
        runs={n:meta for n,meta,_ in runs},teacher=SHA,calibration=sha,split=split,power=power,
        observations=128,parents=32,center_calls=128,path_calls=128*4*48)
if __name__=='__main__':run(sys.argv[1])

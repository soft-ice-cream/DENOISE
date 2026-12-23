"""Paired drift experiment. The true waveform and poles are never passed to the transition."""
from lowband import *
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

def trace(job):
    import train
    n,tag,y,center,k,stream,ix,cal=job
    net,source,meta=init(n)
    assert np.array_equal(k,source)
    t=k.min(); h=1-t/k;sd=np.sqrt(t); r=np.exp(-.5)
    assert h.min()==0 and h.max()<1
    rng=np.random.default_rng(stream)
    def noise():
        return filt(rng.standard_normal((4,128,N))[:,ix,:],np.sqrt(h))
    z=y+filt(center-y,h)+sd*noise()
    z0=z.copy()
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
    return z0,states,preds,hist,err,rng.bit_generator.state

def run(part):
    if part=='white':
        white_run(True);return
    n=part[0];rep=int(part[1]);block=int(part[2])
    idx=np.arange(32*block,32*(block+1))
    dest=out/part
    co,tag=frozen()
    net,k,meta=init(n)
    assert co['scales'][n]['source']==meta['source']
    assert co['scales'][n]['sd']==meta['sd']
    a=co['scales'][n]['alpha']
    rows=[m.mech.parent(block+1,271602,int(i)) for i in range(32)]
    ps=[r[1] for r in rows]
    x=np.stack([r[0] for r in rows])
    clean_check(ps,known()+m.read(chk(out/'fit'/'parents.json')))
    m.save(dest/'parents.json',ps)
    ni=1 if n=='D' else 2
    obs=[271605,ni,rep];stream=[271606,ni,rep]
    eps=np.random.default_rng(obs).standard_normal((128,N))[idx]
    y=x.astype(float)+filt(eps,np.sqrt(k))
    anchor=net.predict(y,meta['sigma']).astype(float)
    jobs=[(n,b,y,anchor,k,stream,idx,c) for b,c in [('O',0.),('C',a)]]
    with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as workers:
        paths=list(workers.map(trace,jobs))
    assert np.array_equal(paths[0][0],paths[1][0]) and paths[0][-1]==paths[1][-1]
    wave=dict(raw=y,P1=anchor)
    keep={};hist=[];check=[]
    for prefix,(_,states,preds,rows,err,_) in zip('OC',paths):
        base=preds.mean(0);delta=a*low(states.mean(0))
        wave[prefix+'O']=base
        wave[prefix+'C']=base-delta
        keep[prefix+'pred']=preds;keep[prefix+'state']=states
        hist+=rows
        alt=(preds-a*low(states)).mean(0)
        gap=float(abs(alt-wave[prefix+'C']).max())
        outside=np.fft.rfft(wave[prefix+'C']-base)/N
        leakage=float(abs(outside[:,[0]+list(range(40,1025))]).max())
        check.append(dict(drift=prefix,drift_error=err,readout_error=gap,leakage=leakage))
        assert leakage<1e-11 and gap<1e-10 and np.isfinite(alt).all()
    zinit=paths[0][0]
    ids=np.array([p['id'] for p in ps])
    np.savez_compressed(dest/'waves.npz',ids=ids,x=x,k=k,alpha=a,**wave)
    np.savez_compressed(dest/'chains.npz',ids=ids,initial=zinit,**keep)
    m.table(dest/'trace.csv',hist)
    m.table(dest/'checks.csv',check)
    finish(dest,net,meta,dict(center=32,transitions=2*4*32*48),alpha=a,obs=obs,stream=stream,checks=check,frozen=tag)
    print('Finished',part,a,check)
if __name__=='__main__':run(sys.argv[1])

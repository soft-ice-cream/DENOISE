"""Time-only continuation. Keep original noise layout even on sharded parents."""
from pathlib import Path
import os,sys,time,json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from conditional_langevin_v2.frozen import inputs,chk,up,m
from white_transfer_v1.transfer import filt,rat
root=Path(__file__).resolve().parent
old=root.parent/'conditional_langevin_v2'/'artifacts'
out=root/'artifacts'
A=[0,1,2,3];B=[4,1,5,3]
groups=[[0,4],[1,3],[2,5]]
source=np.array([0,1,2,3,0,2])
teacher_hash='63e57da0f39f9443a00bd1f30a9e4657f5aad1bedda87b3ed976afcd0b116a8f'
def worker_init(y0,p10,k0,seed0,select):
    import torch,train
    from teacher_p import load_model
    global y,p1,H,lo,seed,sl,teacher,hashfn
    os.chdir(root.parents[2])
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.manual_seed(271420)
    teacher=load_model('cpu');hashfn=train.weight_hash
    assert hashfn(teacher)==teacher_hash
    y,p1,seed,sl=y0,p10,seed0,select
    lo=float(np.sqrt(k0.min()));H=1-k0.min()/k0
def stage(arg):
    ids,begin,end,z,state=arg
    rng=np.random.default_rng(seed)
    def noise():
        full=rng.standard_normal((4,64,2048))
        return filt(full[source[ids]][:,sl],np.sqrt(H))
    if not begin:
        init=np.stack([y if j in (0,2) else p1 for j in ids])
        z=y+filt(init-y,H)+np.sqrt(lo**2)*noise()
    else:rng.bit_generator.state=state
    a=np.exp(-.5)
    half=np.zeros((2,)+z.shape);zs=np.zeros_like(z)
    band=[];steps=[];last=None
    for j in range(begin,end):
        pred=teacher.predict(z.reshape(-1,2048),lo).reshape(z.shape).astype(float)
        if j>=end-24:
            half[int(j>=end-12)]+=pred/12;zs+=z/24
            S=abs(np.fft.rfft(pred,norm='ortho'))**2
            band.append(np.stack([np.log(np.maximum(S[...,i:r].sum(-1),1e-30)) for i,r in [(40,120),(120,400),(400,640),(640,881)]],-1))
        if j==end-1:last=pred
        if ids[0] in (0,2):
            gap=pred[1]-pred[0]
            power=abs(np.fft.rfft(gap,norm='ortho'))**2
            steps.append(np.stack([((z[1]-z[0])**2).mean(-1),(gap**2).mean(-1),power[:,40:80].sum(1)*2/2048,power[:,40:881].sum(1)*2/2048],-1))
        z=a*z+(1-a)*(y+filt(pred-y,H))+np.sqrt(lo**2*(1-a*a))*noise()
    assert np.isfinite(z).all() and hashfn(teacher)==teacher_hash
    return dict(z=z,rng=rng.bit_generator.state,half=half,zs=zs,band=np.array(band),steps=np.array(steps),last=last)
def run(part):
    tic=time.monotonic()
    dst=out/part
    tag=part[:-1]
    sl=slice(0,32) if part[-1]=='a' else slice(32,64)
    ps,src,base,anc,_,_,sources=inputs(tag)
    f0=chk(old/('n'+tag)/'paired.npz')
    f1=chk(f0.parent/'means.npz')
    for f in (f0,f1):sources[str(f.relative_to(root.parent))]=m.sha(f)
    ref=np.load(f0);g=np.load(f1)['means'][:,sl]
    meta=m.read(f0.parent/'OK.json')
    assert meta['teacher']==teacher_hash
    seed=meta['seed']
    assert seed==[271422,['W','D','L','HF','COMB'].index(tag[:-1]),int(tag[-1]),0]
    ids=np.array([p['id'] for p in ps])[sl]
    assert np.array_equal(ids,ref['ids'][sl])
    y=src['raw'][sl].astype(float);p1=src['P1'][sl].astype(float)
    k=src['d'].astype(float)*float(src['sigma'][0])**2
    assert .003<=np.sqrt(k.min())<=1.
    z=None;state=None;checks={};files={};trace=[];details=[];windows={};order=np.argsort(np.concatenate(groups))
    with ProcessPoolExecutor(max_workers=3,initializer=worker_init,initargs=(y,p1,k,seed,sl)) as pool:
        for begin,end in [(0,48),(48,96),(96,192)]:
            args=[(ii,begin,end,None if begin==0 else z[ii],state) for ii in groups]
            ans=list(pool.map(stage,args))
            state=ans[0]['rng']
            assert all(a['rng']==state for a in ans)
            def merge(key,axis=0):return np.take(np.concatenate([a[key] for a in ans],axis),order,axis=axis)
            z=merge('z');half=merge('half',1);zs=merge('zs');energies=merge('band',1)
            trace.append(np.stack([ans[j]['steps'] for j in [0,2]],1))
            means=half.mean(0)
            def den(ix):return np.ascontiguousarray(half[:,ix]).mean((0,1))
            mixed,warm=den(A),den(B)
            if end==48:
                for name,raw,target in [('means',means,g),('mixed',mixed,ref['mixed'][sl]),('warm',warm,ref['warm'][sl])]:
                    diff=raw-target
                    err=dict(peak=abs(diff).max(),rms=np.sqrt(np.mean(diff**2)))
                    checks[name]=err
                    m.save(dst/'replay.json',checks)
                    assert err['peak']<=2e-5 and err['rms']<=1e-6,(name,err)
            fields={}
            for lab,ix,v in [('mixed',A,mixed),('warm',B,warm)]:
                alt=y+filt(v-zs[ix].mean(0),k/k.min())
                fields[lab+'_closure']=rat(alt-v,v-y)
                seg=half[:,ix].mean(1)
                fields[lab+'_drift']=rat(seg[0]-seg[1],v-y)
                band=energies[:,ix].reshape(2,12,4,len(y),4).transpose(0,2,1,3,4).reshape(8,12,len(y),4)
                var=np.maximum(band.var(axis=1,ddof=1).mean(0),1e-30)
                fields[lab+'_rhat']=np.sqrt(11/12+band.mean(1).var(axis=0,ddof=1)/var).max(1)
                files[lab+str(end)]=v
            def power(diff):return np.mean(diff**2,-1)
            diff=means[[4,5]]-means[[0,2]]
            independent=means[[4,5]]-means[[1,3]]
            fields.update(window=power(diff).mean(0),independent=power(independent).mean(0),
                output=power(warm-mixed),ratio=rat(warm-mixed,mixed-y),
                window_low=(abs(np.fft.rfft(diff,norm='ortho'))[:,:,40:80]**2).sum(-1).mean(0)*2/2048)
            details.extend(dict(id=pid,step=end,**{k1:v1[j] for k1,v1 in fields.items()}) for j,pid in enumerate(ids))
            windows['chains'+str(end)]=means
            windows['energy'+str(end)]=energies
            print('Finished',part,end,round(time.monotonic()-tic,2),checks,flush=True)
    np.savez_compressed(dst/'waves.npz',ids=ids,**files)
    np.savez_compressed(dst/'diagnostics.npz',ids=ids,path=np.concatenate(trace,0),**windows)
    # z is the next input after 192 evaluations and 192 transitions, with RNG ready for the next innovation.
    np.savez_compressed(dst/'resume.npz',z=z,ids=ids,k=k,counter=192,rng=json.dumps(state),seed=seed)
    m.table(dst/'numbers.csv',details)
    m.done(dst,source=sources,code=m.sha(root/'extend.py'),teacher=teacher_hash,checks=checks,seed=seed,
           seconds=time.monotonic()-tic,evals=32*192*6,replayed=32*48*6,extra=32*144*6)
if __name__=='__main__':run(sys.argv[1])

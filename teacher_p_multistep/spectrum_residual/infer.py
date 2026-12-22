"""Frozen parent-disjoint comparison. No training or model selection."""
import json,time
import numpy as np
import torch
from teacher_p_multistep.sampler import predict,SEED,DRAWS
from train import Head,shapes,color,weight_hash,sha,digest,dump,load_model,here,out,ROOT,N,panel
from mechanical import parent
def ft(x):return np.fft.rfft(x,norm='ortho')
def inv(x):return np.fft.irfft(x,norm='ortho')
def trajectory(y,sd,d,eps,arm,D,log=None):
    s0=sd*np.sqrt(d.max(-1,keepdims=True)) if arm in ('C','R') else sd
    r=sd*np.sqrt(d)
    Y=ft(y)
    if arm in ('C','R'):z=y+inv(ft(eps[0])*np.sqrt(np.maximum(0,s0*s0-r*r)))
    elif arm=='W':z=inv(Y/np.sqrt(d))
    else:z=y
    ss=np.linspace(s0,.015,4)
    for step,s in enumerate(ss):
        pred=D(z,s)
        if log is not None:
            power=abs(ft(pred-y))**2
            log.append(np.stack([np.mean(power[:,(freq>=a)&(freq<b)],1) for a,b in [(0,10),(10,100),(100,160),(160,221)]]+[np.mean(r<=s,1)],1))
        if step==3:
            if arm=='W':return inv(ft(pred)*np.sqrt(d))
            if arm=='C':return inv(np.where(r>=s,ft(pred),Y+(r/s)**2*ft(pred-z)))
            return pred
        t=ss[step+1]
        if arm=='C':
            b=np.where(t>=r,s,np.minimum(s,r))
            tau=.5*t*np.sqrt(np.maximum(0,1-(t/b)**2))
            v=np.where(r<s,Y,ft(z))
            X=ft(pred);u=ft(eps[step+1])
            z=inv(np.where(t>=r,Y+np.sqrt(np.maximum(0,t*t-r*r))*u,
                           X+np.sqrt(t*t-tau*tau)/b*(v-X)+tau*u))
        else:
            tau=.5*t*np.sqrt(1-(t/s)**2)
            z=pred+np.sqrt(t*t-tau*tau)/s*(z-pred)+tau*eps[step+1]

@torch.inference_mode()
def run():
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(ROOT)
    dest=out/'infer'
    dest.mkdir(exist_ok=True)
    assert not (dest/'manifest.json').exists()
    m=json.loads((out/'training_manifest.json').read_text())
    for k,v in m['source'].items():assert sha(here/k)==v
    assert sha(here/'templates.json')==m['templates']
    weights=out/'weights_0512.pt'
    assert sha(weights)==m['weights'][-1]['sha256']
    ck=torch.load(weights,weights_only=True,map_location='cpu')
    model=load_model('cpu')
    assert ck['step']==512 and ck['seen']==6144 and weight_hash(model)==ck['teacher']==m['teacher_sha']
    heads={k:Head().eval() for k in ck['heads']}
    for k,v in heads.items():v.load_state_dict(ck['heads'][k])
    x,parents=panel(22,16)
    old=json.loads((out/'train_parents.json').read_text())
    for k in ['id','geometry','clean']:
        assert not {p[k] for p in old}.intersection({p[k] for p in parents})
    dump('infer/test_parents',parents)
    np.save(dest/'control_308.npy',parent(3,1,8)[0])
    S=shapes()
    weights={'W':[1,0,0],'D':[0,1,0],'L':[0,0,1],'M':[.2,.35,.45]}
    sigma=np.float32(.07143108)
    sd=np.full((len(x),1),sigma,dtype=float)
    hashes={}
    t0=time.time()
    def D(z,s):return model.predict(z,s[:,0])
    def tensor(x):return torch.as_tensor(x,dtype=torch.float32)
    for rep in (0,1):
        e=np.random.default_rng([ROOT,40,rep]).standard_normal(x.shape)
        idx=ROOT+rep
        for k,w in weights.items():
            d=np.tile(np.array(w)@S,(len(x),1))
            assert np.sqrt(d.max())*sigma<1.
            y=(x+sd*color(e,d)).astype('f4')
            p1=model.predict(y,sd[:,0])
            def apply(key,spec):
                return heads[key](*map(tensor,(y,p1,sd[:,0],spec,np.full(len(x),1-w[0])))).numpy()
            spec=apply('Spectrum',d)
            frac=apply('Fraction',np.ones_like(d))
            swap=apply('Spectrum',np.tile(np.array(w)[[0,2,1]]@S,(len(x),1)))
            p4,nfe=predict(model,y,sd[:,0],rng_index=idx,return_nfe=True)
            assert np.all(nfe==16)
            if k=='W':
                assert all(np.array_equal(p1,t) for t in [spec,frac,swap])
            if k=='W' and rep==1:
                p4c=p4.copy()
            else:
                paths=[]
                for draw in range(DRAWS):
                    z=np.random.default_rng([ROOT,41,rep,draw]).standard_normal((1,*x.shape),dtype=np.float32)
                    innovations=np.random.default_rng([SEED,idx,draw]).standard_normal((3,*x.shape),dtype=np.float32)
                    eps=np.concatenate((z,innovations)).astype(float)
                    paths.append(trajectory(y.astype(float),sd,d,eps,'C',D))
                p4c=np.mean(paths,axis=0).astype('f4')
                if k=='W':
                    rel=float(np.linalg.norm(p4-p4c)/np.linalg.norm(p4))
                    print('P4C white consistency',rel,flush=True)
                    assert rel<1e-4
                    p4c=p4.copy()
            waves=dict(clean=x,raw=y,P1=p1,P4=p4,P4C=p4c,Spectrum=spec,Fraction=frac,Swap=swap)
            assert all(v.shape==x.shape and np.isfinite(v).all() for v in waves.values())
            f=dest/f'waves_{k}_{rep}.npz'
            np.savez_compressed(f,**waves,ids=np.array([p['id'] for p in parents]))
            hashes[f.name]=sha(f)
            print('ready',k,rep,round(time.time()-t0,2),flush=True)
    assert weight_hash(model)==m['teacher_sha']
    dump('infer/manifest',dict(source=sha(here/'infer.py'),checkpoint=m['weights'][-1],teacher=m['teacher_sha'],
        clean=digest(x),test_parents=sha(dest/'test_parents.json'),weights=weights,seed=ROOT,sigma=float(sigma),
        P4C_white_relative=rel,hashes=hashes,head_sha={k:weight_hash(v) for k,v in heads.items()}))
if __name__=='__main__':run()

from ippt_audit import archive,load,sha,root as audit
import numpy as np,json,csv,hashlib
from pathlib import Path
from scipy import signal
import torch
from teacher_p import load_model,ACCELERATION_SCALE
from teacher_p.model import _inference_context
from teacher_p_multistep import predict
root=Path('outputs/ippt/predict')
assert hashlib.sha256(Path('teacher_p_multistep/sampler.py').read_bytes()).hexdigest()=='b3b36eb9234a0469f6ed19d66172f75daeabb7d5dfd0fb706a594dd102584f28'
torch.set_num_threads(1)
model=load_model('cpu')
def ft(x):return np.fft.rfft(x,norm='ortho')
def inv(x):return np.fft.irfft(x,norm='ortho')
def D(x,s):
    with _inference_context(torch.device('cpu')):
        return model(torch.as_tensor(x,dtype=torch.float32),torch.as_tensor(s[:,0],dtype=torch.float32))[-1].numpy()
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



import sys
db=int(sys.argv[1])
assert db in (0,5,10,15,20,30)
dst=Path('cache');dst.mkdir(exist_ok=True)
lab=root/'lab.npz'
assert sha(lab.read_bytes())=='ac017da65856ae4b2f76f4491f1d32cd8b17cd76b5a34cdd077960550802c142'
z=np.load(lab,allow_pickle=False)
Y=z['raw'];assert Y.shape==(252,2048)
tpl=Path('scripts/ippt_templates.npz')
assert sha(tpl.read_bytes())=='c8e1fcf6b16192f7b04ef7586cbda99eec03e37c6ca879a263c6c1ff599beab7'
psds=np.load(tpl,allow_pickle=False)
# Same innovation for every PSD and SNR, independent per output record, no impact-force noise.
gen=np.random.default_rng(2026122301)
innovation=gen.standard_normal(Y.shape)
freq=np.fft.rfftfreq(2048,1/8192)
std=Y.std(1)*10**(-db/20)
scale=std/.03
for key in ['D-PSD','L-PSD','W']:
    g=np.interp(freq.clip(10,220),np.arange(1025)*.25,psds[key])
    g=g/np.average(g,weights=np.r_[1.,np.full(1023,2.),1.])
    d=np.broadcast_to(g,(252,1025))
    assert g.min()>0 and np.sqrt(g.max())*.03<=1
    # Use demeaned waveform RMS for the SNR convention, retain random DC.
    E=inv(ft(innovation)*np.sqrt(g))
    E*= (std/E.std(1))[:,None]
    y=Y+E
    sn=20*np.log10(Y.std(1)/(y-Y).std(1))
    assert abs(sn-db).max()<1e-9
    x=(y/scale[:,None]).astype('f4')
    est={'noisy':y,'P1':model.predict(x,.03)*scale[:,None]}
    print(key,db,np.percentile(x.std(1),[0,50,100]),g.min(),g.max(),flush=True)
    T4=[];TC=[]
    for i in range(0,len(Y),12):
        xx=x[i:i+12]
        index=230000+i
        a,nfe=predict(model,xx,.03,rng_index=index,return_nfe=True)
        assert np.all(nfe==16)
        T4.append(a)
        def colored(Di):
            out=[]
            for draw in range(4):
                e=np.random.default_rng(np.random.SeedSequence([202601,index,draw])).standard_normal((3,len(xx),2048),dtype='f4')
                e0=np.random.default_rng(np.random.SeedSequence([20261222,index,draw])).standard_normal((1,len(xx),2048),dtype='f4')
                out.append(trajectory(xx.astype(float),np.full((len(xx),1),.03),Di,np.concatenate([e0,e]),'C',D))
            return np.mean(out,axis=0)
        c=d[i:i+12]
        if not i:assert np.linalg.norm(colored(np.ones_like(c))-a)/np.linalg.norm(a)<1e-4
        TC.append(colored(c) if key!='W' else a)
        print(i,flush=True)
    est['P4']=np.vstack(T4)*scale[:,None]
    est['PC']=np.vstack(TC)*scale[:,None]
    assert all(np.isfinite(y).all() for y in est.values())
    
    fname=dst/f'{key}_{db}.npz'
    np.savez_compressed(fname,names=z['names'],std=std,eigenvalues=g,**{m:v.astype('f4') for m,v in est.items()})
    print(fname,sha(fname.read_bytes()),flush=True)

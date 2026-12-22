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


ts,digest=archive()
assert digest==(audit/'digest.txt').read_text()
with (audit/'paths.csv').open() as fp:src={r['file']:r for r in csv.DictReader(fp)}
groups=[['M'+str(i)+a for i in (1,2,3) for a in 'XYZ']+['S1Z','S2Z','S3Z'],['M'+str(i)+a for i in (4,5,6) for a in 'XYZ']]
def ref(x):return all(x[k]==x[0] for k in range(len(x)))
for p in sorted(set(n.split('_')[0] for n in src)):
    for k in [1,2,3]:
        ids=[[src[f'{p}_{o}_Test_{k}.txt']['force'] for o in g] for g in (groups if p.startswith('E') else [groups[0][:9],groups[1]+groups[0][9:]])]
        assert all(map(ref,ids)) and ids[0][0]!=ids[1][0]
names=[f'E{i}Z_{o}_Test_{k}.txt' for k in (1,2,3) for i in range(1,5) for o in sum(groups,[])]
files={t.name:t for t in ts}
F=[];Y=[];T=[];meta=[]
for n in names:
    p=files[n];assert sha(p.read_bytes())==src[n]['sha']
    f,a=load(p)
    # Pretrigger ends over 100 raw samples before force max. Do not estimate noise from ringdown.
    y=signal.resample(a-a[:192].mean(),2048)
    u=signal.resample(f-f[:192].mean(),2048)
    t=signal.resample(a[:192]-a[:192].mean(),24)
    hh=np.fft.rfft(a)[40:881]/np.fft.rfft(f)[40:881]
    hm=np.fft.rfft(y)[40:881]/np.fft.rfft(u)[40:881]
    err=np.linalg.norm(hh-hm)/np.linalg.norm(hh)
    assert err<1e-9 and t.std()>0
    F.append(u);Y.append(y);T.append(t)
    meta.append(dict(name=n,noise=t.std(),rms=y.std(),pre_ratio=t.std()/y.std(),si_sd=t.std()/ACCELERATION_SCALE,check=err))
F,Y,T=map(np.array,[F,Y,T])
d=np.stack([np.interp(np.arange(1025)/1024,np.arange(13)/12,abs(np.fft.rfft(t*signal.windows.hann(24)))**2) for t in T])
d/=np.average(d,axis=1,weights=np.r_[1.,np.full(1023,2.),1.])[:,None]
noise=T.std(1);scale=noise/.03
assert max(noise/ACCELERATION_SCALE)<.003 and np.sqrt(d.max())*.03<1
x=(Y/scale[:,None]).astype('f4')
est={'raw':Y}
assert np.array_equal(predict(model,(Y/ACCELERATION_SCALE).astype('f4'),noise/ACCELERATION_SCALE),(Y/ACCELERATION_SCALE).astype('f4'))
est['P1']=model.predict(x,.03)*scale[:,None]
print('range sigma SI',np.percentile(noise/ACCELERATION_SCALE,[0,50,100]),'RMS normalized',np.percentile(x.std(1),[0,50,100]))
freq=np.fft.rfftfreq(2048,1/512)
T4=[];TC=[]
for i in range(0,len(Y),12):
    xx=x[i:i+12]
    index=220000+i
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
    TC.append(colored(c))
    print(i,flush=True)
est['P4']=np.vstack(T4)*scale[:,None]
est['PC']=np.vstack(TC)*scale[:,None]
assert all(np.isfinite(y).all() for y in est.values())
np.savez_compressed(root/'lab.npz',**est,force=F,names=names,noise=noise)
with (root/'input.csv').open('w') as fp:
    w=csv.DictWriter(fp,fieldnames=meta[0]);w.writeheader();w.writerows(meta)
(root/'manifest.json').write_text(json.dumps(dict(groups=groups,hash=sha((root/'lab.npz').read_bytes()),source=digest,weights=json.loads(Path('teacher_p/manifest.json').read_text()))))
r=abs(np.fft.rfft(F))
print('min rel force 160-1200',np.min(r[:,40:301]/r[:,:301].max(1,keepdims=True)),np.min(r[:,40:301]/r[:,40:301].max(1,keepdims=True)))
print('peak',np.percentile(abs(x).max(1),[0,50,100]))
for m,v in est.items():print(m,np.percentile(np.linalg.norm(v-Y,axis=-1)/np.linalg.norm(Y,axis=-1),[0,50,100]))

from pathlib import Path
import json,hashlib,urllib.request as req
import numpy as np
from scipy import signal

def get(url):
    with req.urlopen(url,timeout=60) as f:return f.read()
ref='c3288377522cab29a09dd05ad45f7a49b86c6c6b'
src='https://raw.githubusercontent.com/ladisk/pyFRF/'+ref+'/data/impact2_response0.lvm'
b=get(src)
sha=hashlib.sha256(b).hexdigest()
blob=hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
print(src,sha,blob)
assert len(b)==5156856 and blob=='e23d99ec3fb4133147b4fd3f353b5d7ea5dbe40f'
assert sha=='473b63803b03ee6ec1666114de3981f810c2aba180533aa06c0c70a5dec9e720'
assert b.count(b'1.953125E-5')==10 and b.count(b'Force (Trigger)')==5
sections=b.decode('latin1').split('***End_of_Header***')[2:]
assert len(sections)==5
data=[];summary=[]
for j,s in enumerate(sections):
    rr=s.strip().splitlines()
    print(j,rr[0],rr[-3:])
    vals=np.array([line.split()[:2] for line in rr[1:51201]],float)
    assert vals.shape==(51200,2) and np.isfinite(vals).all()
    data.append(vals.T)
    f,y=vals.T

def obtain(fs):
    # Exactly 1/25 or 4/25, output samples are synchronized, correct DC from final 200 ms.
    d=np.array(data)
    v=d-d[:,:,-10240:].mean(2,keepdims=True)
    q=signal.resample(v,fs,axis=-1)
    F,Y=signal.resample(v[:,:,:51200*2048//fs],2048,axis=-1).transpose(1,0,2)
    tail=signal.resample_poly(v,fs//2048,25,axis=-1,window=('kaiser',8.6))[:,1,-int(.2*fs):-10]
    return F,Y,tail

import torch
from teacher_p import load_model,ACCELERATION_SCALE
from teacher_p.model import _inference_context
from teacher_p_multistep import predict
root=Path('outputs/pyfrf/spectral')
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

storage={};logs=[]
for fs in [2048,8192]:
    F,Y,tail=obtain(fs)
    freq=np.fft.rfftfreq(2048,1/512)
    for j,(a,t) in enumerate(zip(Y,tail)):
        qsd=t.std()
        f,g=signal.welch(t,fs,nperseg=len(t)//3)
        d=np.interp(np.fft.rfftfreq(2048,1/fs),f,g)
        d/=np.average(d,weights=np.r_[1.,np.full(1023,2.),1.])
        idx=fs+j
        def color(y,s,d):
            ans=[]
            for draw in range(4):
                rng=np.random.default_rng(np.random.SeedSequence([202601,idx,draw]))
                e=rng.standard_normal((3,1,2048),dtype='f4')
                e0=np.random.default_rng(np.random.SeedSequence([20261222,idx,draw])).standard_normal((1,1,2048),dtype='f4')
                ans.append(trajectory(y[None].astype(float),np.array([[s]],float),d[None],np.concatenate([e0,e]),'C',D)[0])
            return np.mean(ans,0)
        key=f's{fs}_{j}_'
        storage[key+'y']=a
        for label,scale in [('SI',ACCELERATION_SCALE),('rms',2*np.sqrt(np.mean(a*a))),('noise',qsd/.03)]:
            sig=np.float32(qsd/scale)
            y=(a/scale).astype('f4')
            p1=model.predict(y,sig)
            p4,n=predict(model,y,sig,rng_index=idx,return_nfe=True)
            if n==16 and sig*np.sqrt(d.max())<=1:
                pc=color(y,sig,d)
                if j==1:assert np.linalg.norm(color(y,sig,np.ones_like(d))-p4)/np.linalg.norm(p4)<1e-4
                mode='tail_cov'
            else:pc=p4;mode='P4_back' if n==16 else ('P1' if n else 'bypass')
            if not n:assert np.array_equal(y,p4) and np.array_equal(y,p1)
            for k,z in zip(['P1','P4','PC'],[p1,p4,pc]):
                assert np.isfinite(z).all()
                if n:storage[key+label+k]=z.astype('f4')
            row=dict(fs=fs,segment=j,adapt=label,unit=scale,noise=qsd,sigma=float(sig),peak_norm=float(abs(y).max()),P4_nfe=n,C=mode,dmax=d.max())
            logs.append(row)
            print(row,flush=True)
np.savez_compressed(root/'pred.npz',**storage)
(root/'paths.json').write_text(json.dumps(logs,indent=1))
(root/'input.json').write_text(json.dumps(dict(url=src,sha256=sha,weights=json.loads(Path('teacher_p/manifest.json').read_text()),prediction=hashlib.sha256((root/'pred.npz').read_bytes()).hexdigest())))

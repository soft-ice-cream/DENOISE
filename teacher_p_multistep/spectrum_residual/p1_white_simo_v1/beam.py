"""1-s traces: apply the archived ETH Full1 adapter intact; report matching to physical shapes."""
from whiteio import *
import math,torch
import field as old
from ippt_plscf import pair,mac
from teacher_p import load_model
from teacher_p.model import _inference_context
import os
torch.set_num_threads(1)
model=load_model('cpu')
# Taken from scripts/eth_whole.py
def direct(x,s):
    c=model._control(x,s)
    b,n=x.shape
    assert c.shape==x.shape
    k=(n+2047)//2048
    L=k*2048
    idx=k*torch.arange(40,881)[None,:]+(torch.arange(k)-k//2)[:,None]
    assert idx.min()>0 and idx.max()<L//2 and idx.unique().numel()==k*841
    def band(y):
        return (torch.fft.rfft(y,n=L)[:,idx]/math.sqrt(n)).reshape(b*k,841)
    raw,ctrl=band(x),band(c)
    sd=s.repeat_interleave(k)[:,None]
    channels=[]
    for z in (raw/sd,ctrl/sd,raw/sd-ctrl/sd):
        channels.extend((z.real.asinh(),z.imag.asinh()))
    channels.extend((torch.linspace(-1.,1.,841).expand(b*k,-1),sd.log().expand(-1,841)))
    packed=torch.cat([raw.real,raw.imag],1)*math.sqrt(2.)
    d=(packed@model.templates.T).reshape(b*k,4,841)/sd[:,:,None]
    head=model.physical_input
    layers=list(head.net.children())
    h=layers[0](torch.stack(channels,1))+head.extra(d.asinh())
    for layer in layers[1:-1]:h=layer(h)
    corr=layers[-1](h)
    re,im=(model.synthesis(h).flatten(1)@model.templates).split(841,1)
    total=(torch.complex(corr[:,0],corr[:,1])+torch.complex(re,im)/math.sqrt(2.))*sd
    spec=raw.new_zeros((b,L//2+1))
    spec[:,idx]=total.reshape(b,k,841)
    return c+torch.fft.irfft(spec*math.sqrt(n),n=L)[:,:n],c

def main():
    dest0=dest('beam')
    def data(k):return np.fromfile(Path(os.environ['RUNNER_TEMP'])/(k+'.bin'),dtype='<f8')
    omega=data('omega')
    phi=data('shape').reshape(-1,3)
    F=data('force').reshape(10,-1);U=data('noisyforce').reshape(10,-1)
    x=data('x').reshape(10,-1,3).transpose(0,2,1)
    y=data('y').reshape(10,-1,3).transpose(0,2,1)
    assert x.shape==(10,3,8192) and F.shape==(10,8192)
    truth=[dict(f=w*np.sqrt(1-.01**2)/(2*np.pi),shape=p) for w,p in zip(omega,phi) if w/(2*np.pi)<=1000]
    assert len(truth)==6 and np.max(abs(omega[:6]/(2*np.pi)-[23.5,93.8,211.1,375.3,586.3,844.3]))<.1
    sd=(y-x).std(axis=(0,2))
    scale=np.tile(sd,10)[:,None]/.03
    a=torch.as_tensor(y.reshape(-1,8192)/scale,dtype=torch.float32)
    with _inference_context(torch.device('cpu')):
        v=direct(a,torch.full((len(a),),.03))[0].numpy()
    pred=(v*scale).reshape(x.shape)
    assert np.isfinite(pred).all()
    freq=np.arange(10,1001)
    def estimate(output,force):
        A=np.fft.rfft(output)[:,:,freq];B=np.fft.rfft(force)[:,freq]
        return np.concatenate([A/B[:,None,:],((A*B[:,None,:].conj()).sum(0)/np.sum(abs(B)**2,axis=0))[None,:,:]])
    H=estimate(x,F)
    rr=[];details=[]
    for method,arr,force in [('clean',x,F),('measured',y,U),('Full1',pred,U)]:
        frfs=estimate(arr,force)
        for i,h in enumerate(frfs):
            est=old.stable(h.T[:,:,None],freq,'Beam')
            links=pair(truth,est,1.)
            ids=sorted(links.keys());label=str(i+1) if i<10 else 'H1'
            values=[]
            for j in ids:
                r=truth[j];e=est[links[j]]
                v=mac(r['shape'],e['shape'])
                values.append(v)
                details.append(dict(method=method,impact=label,fref=r['f'],fd=e['f'],zeta=e['z'],mac=v))
            rr.append(dict(method=method,impact=label,n=6,est=len(est),hit=len(ids),joint=sum(z>=.8 for z in values),
                extra=len(est)-len(ids),frf=np.linalg.norm(h-H[i])/np.linalg.norm(H[i])))
    np.savez_compressed(dest0/'signals.npz',F=F,U=U,x=x,y=y,pred=pred,omega=omega,phi=phi,sd=sd)
    tab(dest0/'trials.csv',rr);tab(dest0/'matched.csv',details)
    def snr(a,b):return float(20*np.log10(np.linalg.norm(a)/np.linalg.norm(a-b)))
    s=dict(input=snr(x,y),after=snr(x,pred),force=snr(F,U),f=omega[:6]/(2*np.pi))
    for m in ['clean','measured','Full1']:
        t=[r for r in rr if r['method']==m];s[m]=dict(single={k:np.mean([v[k] for v in t[:-1]]) for k in ['est','hit','joint','extra','frf']},aggregate=t[-1])
    print('SIMO beam',s)
    save(dest0/'brief.json',s)
    write_ok(dest0,updates=0,nfe=30,generator=sha(root/'beam.jl'),adapter=sha(root/'beam.py'))
if __name__=='__main__':main()

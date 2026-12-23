"""Response noise +25 dB in power on the previous virtual hammer recording. No model training."""
from dbio import *
from gallery import plotset
import beam as base
import field as old
from ippt_plscf import pair,mac
import torch
from teacher_p.model import _inference_context
d=dest('beam')
oldbeam=prevroot/'artifacts/beam'
prior=verify(oldbeam);assert prior['adapter']==sha(prevroot/'beam.py')
data=np.load(oldbeam/'signals.npz')
F,U,x,phi,omega=[data[k] for k in ['F','U','x','phi','omega']]
s0=data['y']-x
truth=[dict(f=w*np.sqrt(1-.01**2)/(2*np.pi),shape=p) for w,p in zip(omega,phi) if w/(2*np.pi)<=1000]
assert len(truth)==6 and x.shape==(10,3,8192)
freq=np.arange(10,1001)
def estimate(output,force):
    A=np.fft.rfft(output)[:,:,freq];B=np.fft.rfft(force)[:,freq]
    return np.concatenate([A/B[:,None,:],((A*B[:,None,:].conj()).sum(0)/np.sum(abs(B)**2,axis=0))[None,:,:]])
def snr(ref,y):return float(20*np.log10(np.linalg.norm(ref)/np.linalg.norm(y-ref)))
H=estimate(x,F)
rr=[];details=[];joint=[];savebank=dict(x=x,F=F,U=U,phi=phi,omega=omega)
for rep in range(4):
    scaleup=10**(25/20)
    n=s0 if rep==0 else np.random.default_rng([272502,rep]).standard_normal(x.shape)*s0.std(axis=(0,2))[None,:,None]
    y=x+n*scaleup
    sd=(y-x).std(axis=(0,2))
    scale=np.tile(sd,10)[:,None]/.03
    a=torch.as_tensor(y.reshape(-1,8192)/scale,dtype=torch.float32)
    with _inference_context(torch.device('cpu')):
        v=base.direct(a,torch.full((len(a),),.03))[0].numpy()
    pred=(v*scale).reshape(x.shape)
    assert np.isfinite(pred).all()
    savebank['y'+str(rep)]=y;savebank['pred'+str(rep)]=pred
    savebank['sigma'+str(rep)]=sd
    overall=dict(rep=rep,input=snr(x,y),after=snr(x,pred),force=snr(F,U))
    for method,arr in [('measured',y),('Full1',pred)]:
        frfs=estimate(arr,U)
        for i,h in enumerate(frfs):
            est=old.stable(h.T[:,:,None],freq,'Beam')
            links=pair(truth,est,1.)
            ids=sorted(links.keys());label=str(i+1) if i<10 else 'H1'
            values=[]
            for j in ids:
                r=truth[j];e=est[links[j]]
                v=mac(r['shape'],e['shape'])
                values.append(v)
                details.append(dict(rep=rep,method=method,impact=label,fref=r['f'],fd=e['f'],zeta=e['z'],mac=v))
            rr.append(dict(rep=rep,method=method,impact=label,n=6,est=len(est),hit=len(ids),joint=sum(z>=.8 for z in values),
                extra=len(est)-len(ids),frf=np.linalg.norm(h-H[i])/np.linalg.norm(H[i]),
                snr=snr(x[i],arr[i]) if i<10 else None))
        t=rr[-11:]
        for k in ['est','hit','joint','extra','frf']:
            overall[method+'_'+k]=float(np.mean([v[k] for v in t[:-1]]))
            overall[method+'_h1_'+k]=t[-1][k]
    joint.append(overall)
    if rep==0:
        i=min(range(10),key=lambda j:abs(snr(x[j],y[j])-5))
        savebank['example_hit']=i+1
        for j,stem in [(i,'one'),(-1,'pooled')]:
            title=('Beam | strike '+str(i+1)+' | input %.2f dB'%snr(x[i],y[i])) if j==i else 'Beam | 10-strike H1'
            plotset(d,stem,freq,dict(clean=H[j],noisy=estimate(y,U)[j],Full1=estimate(pred,U)[j]),title,'Accelerance magnitude (m/s²)/N')
np.savez_compressed(d/'signals.npz',**savebank)
tab(d/'trials.csv',rr);tab(d/'matched.csv',details);tab(d/'comparison.csv',joint)
save(d/'brief.json',dict(hit=int(savebank['example_hit']),single_trials=40,summary={k:np.mean([r[k] for r in joint]) for k in joint[0] if k!='rep'},
    reference=joint[0],hit_snr=[rr[savebank['example_hit']-1]['snr'],rr[11+savebank['example_hit']-1]['snr']]))
write_ok(d,nfe=120,updates=0,code=sha(root/'beam_five.py'),base=sha(oldbeam/'OK.json'),seed=272502)

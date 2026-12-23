"""Common teacher, panel identity and finite response mixture. No model fitting."""
import os,sys,json,time
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.special import logsumexp
from conditional_langevin_v2.frozen import m,chk
from white_transfer_v1.transfer import filt
root=Path(__file__).resolve().parent
out=root/'artifacts'
N=2048
SHA='63e57da0f39f9443a00bd1f30a9e4657f5aad1bedda87b3ed976afcd0b116a8f'
stages=['C','physical_input','physical_synthesis']
bands=['all','below10','low','body','above220']
def dot(a,b):return np.mean(a*b,-1)
def band(a,b):
    z=np.fft.rfft(a)*np.fft.rfft(b).conj()
    z=z.real/N**2
    z[...,1:-1]*=2
    w=np.stack([dot(a,b)]+[z[...,i:j].sum(-1) for i,j in [(0,40),(40,80),(80,881),(881,None)]],-1)
    assert np.allclose(w[...,0],w[...,1:].sum(-1),atol=2e-11)
    return w
def init(n):
    import train as tr,torch
    from teacher_p import load_model
    os.chdir(root.parents[2])
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.manual_seed(271501)
    mod=load_model('cpu')
    assert tr.weight_hash(mod)==SHA and not mod.training and all(not p.requires_grad for p in mod.parameters())
    parents=m.check()
    base=m.out/('ID0' if n in ['W','D','L'] else n+'0')
    ref=chk(base/(n+'_fix.npz'))
    q=np.load(ref)
    trace=m.base/'white_transfer_v1'/'artifacts'/(n+'0')
    assert m.sha(ref)==m.read(trace/'OK.json')['source']
    archive=np.load(chk(trace/'outputs.npz'))
    assert archive['ids'].tolist()==[p['id'] for p in parents]
    assert len(set(q['sigma']))==1 and q['raw'].shape==(len(parents),N)
    sigma=float(q['sigma'][0]);k=q['d'].astype(float)*sigma**2
    sd=np.sqrt(k.min())
    assert k.shape==(1025,) and sd>=.003 and abs(np.r_[k,k[1:-1]].mean()/sigma**2-1)<1e-6
    return mod,k,dict(teacher=SHA,source=m.sha(ref),sigma=sigma,sd=sd,
             code=m.sha(Path(__file__)),parents=m.sha(m.src/'test_parents.json'),law=m.sha(m.base/'mechanical.py'))
def finish(d,model,meta,bill,**kw):
    import train
    assert train.weight_hash(model)==SHA
    m.done(d,**meta,**kw,calls=dict(bill))
def template_bank():
    # The same damped modal responses, FIR, contact and scale as in the native simulator.
    ps=[];bank=[];rel=[]
    for st in range(1,5):
        for j in [0,5,10,15]:
            x,p=m.mech.parent(st,271506,j)
            pole=-np.asarray(p['alpha'])+2j*np.pi*np.asarray(p['fd_hz'])
            rx=np.array(p['residue'])@np.array([1,1j])
            r=2*(pole*rx).real
            assert abs(r.sum()-p['direct_normalized'])<1e-9
            U=m.mech.acquisition()[7]
            for factor in [1.,1.08]:
                # Small damping perturbation at fixed damped frequency, same second-order numerator.
                pp=factor*pole.real+1j*pole.imag
                L=2*((pp**2*rx)[:,None]*m.mech.filtered_states(pp)).real+r[:,None]*U
                if factor==1:
                    rel.append(np.linalg.norm(L.sum(0)*p['impulse']-x)/np.linalg.norm(x))
                # 90% shared loading covariance, 10% independent modal factors.
                bank.append(np.vstack([np.sqrt(.9)*L.sum(0),np.sqrt(.1)*L]))
            ps.append(p)
    assert max(rel)<2e-6
    assert not {p['geometry'] for p in ps}&{q['geometry'] for q in m.check()}
    return ps,bank,max(rel)
def generate(B):
    rng=np.random.default_rng(271507)
    X=np.stack([rng.normal(size=len(b))@b for b in B for _ in range(2)])
    return X
class Oracle:
    """Finite Gaussian mixture, covariance B.T @ B + K. No dense inverse."""
    def __init__(self,bases,k):
        self.parts=[];self.k=k
        for B in bases:
            U=filt(B,1/k)
            L=np.linalg.cholesky(np.eye(len(B))+U@B.T)
            self.parts.append((np.linalg.solve(L,U),np.linalg.solve(L,B),np.log(L.diagonal()).sum()))
    def __call__(self,y,details=False):
        f=[y@u.T for u,v,c in self.parts]
        logits=np.array([.5*(z*z).sum(1)-c for z,(u,v,c) in zip(f,self.parts)]).T
        w=np.exp(logits-logsumexp(logits,axis=1,keepdims=True))
        result=sum((z*w[:,j:j+1])@v for j,(z,(u,v,c)) in enumerate(zip(f,self.parts)))
        assert np.isfinite(result).all() and abs(w.sum(1)-1).max()<1e-7
        if not details:return result
        return result,w,logsumexp(logits,axis=1)-np.log(len(self.parts))-.5*(y*filt(y,1/self.k)).sum(-1)
    def draw(self,y,rng):
        _,w,_=self(y,True)
        pick=(rng.random(len(w))[:,None]>w.cumsum(1)).sum(1).clip(max=len(self.parts)-1)
        ans=np.zeros_like(y)
        for j,(u,v,c) in enumerate(self.parts):
            sel=pick==j
            ans[sel]=(y[sel]@u.T+rng.standard_normal((sel.sum(),len(v))))@v
        return ans
def testmath():
    rng=np.random.default_rng(271508)
    B=[rng.standard_normal((r,24))*.23 for r in (2,3,5)]
    y=rng.standard_normal((4,24))*.6
    checks=[]
    for k in (np.ones(13)*.16,np.geomspace(.03,.62,13)):
        op=Oracle(B,k)
        d,w,lp=op(y,True)
        K=filt(np.eye(24),k)
        a=[];v=[]
        for b in B:
            S=K+b.T@b
            z=np.linalg.solve(S,y.T).T
            a.append(-.5*(np.linalg.slogdet(S)[1]+(z*y).sum(1)))
            v.append(z@b.T@b)
        a=np.array(a).T
        ws=np.exp(a-logsumexp(a,axis=1,keepdims=True))
        ref=np.einsum('ij,jik->ik',ws,np.array(v))
        h=1e-5;p=rng.normal(size=y.shape)
        fd=(op(y+h*p,True)[2]-op(y-h*p,True)[2])/(2*h)
        err=dict(mean=float(abs(ref-d).max()),weights=float(abs(ws-w).max()),
                 score_fd=float(abs((filt(d-y,1/k)*p).sum(1)-fd).max()))
        assert max(err.values())<2e-6
        checks.append(err)
    return checks

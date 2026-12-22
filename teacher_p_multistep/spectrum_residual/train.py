"""P1 residual colored DSM. Both arms use the same initial weights and paired training tensors."""
import math, base64, hashlib, json, copy, csv, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scipy.special import logsumexp
from teacher_p import load_model
from mechanical import ROOT, N, check, panel

here=Path(__file__).resolve().parent
out=here/'run01'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def weight_hash(model):
    h=hashlib.sha256()
    for n,v in sorted(list(model.named_parameters())+list(model.named_buffers())):
        h.update(n.encode());h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()
def dump(name,obj):
    (out/(name+'.json')).write_text(json.dumps(obj,allow_nan=False,indent=2,default=lambda x:x.tolist()))
def table(name,rows):
    with (out/(name+'.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
def shapes():
    raw=json.loads((here/'templates.json').read_text())['arr']
    S=np.stack([np.ones(1025)]+[np.frombuffer(base64.b64decode(raw[k]),dtype='<f8') for k in ('D-PSD','L-PSD')])
    assert S.min()>0 and np.max(abs((2*S.sum(1)-S[:,0]-S[:,-1])/N-1))<1e-12
    return S
def color(e,d):
    return np.fft.irfft(np.fft.rfft(e)*np.sqrt(d),n=N)
def controls():
    # In 2D, K and C do not commute. Teacher noise variance beta < min eigenvalue of K.
    K=np.array([[.66,.21],[.21,.44]])
    beta=.24
    x,w=np.polynomial.hermite.hermgauss(52)
    e=np.stack(np.meshgrid(x,x),axis=-1).reshape(-1,2)*np.sqrt(2)
    lw=np.log(np.outer(w,w).ravel()/np.pi)
    L=np.linalg.cholesky(K-beta*np.eye(2))
    ret={}
    for name,weights in [('Gaussian',[1.]),('Mixture',[.37,.63])]:
        C=np.array([[[1.,.17],[.17,.51]],[[.25,-.13],[-.13,1.2]]])[:len(weights)]
        mu=np.array([[.4,-.23],[-.7,.82]])[:len(weights)]
        assert np.linalg.norm(C@K-K@C)>.01
        def exact(y,A):
            r=y[:,None,:]-mu
            B=C+A
            b=np.stack([np.linalg.solve(v,u.T).T for v,u in zip(B,r.transpose(1,0,2))],axis=1)
            log=np.log(weights)-.5*(np.linalg.slogdet(B)[1]+(b*r).sum(2))
            l=logsumexp(log,axis=1)
            prob=np.exp(log-l[:,None])
            sc=-(prob[:,:,None]*b).sum(1)
            post=(prob[:,:,None]*(mu+np.einsum('kij,nkj->nki',C,b))).sum(1)
            return l,sc,post
        errs=[]
        for y in np.array([[.2,-.1],[1.4,.8],[-1.3,1.2],[.6,1.7]]):
            l,s,m=exact(y[None],K)
            v,z,post=exact(y-e@L.T,beta*np.eye(2))
            pr=np.exp(v+lw-logsumexp(v+lw))
            dx=1e-5*np.eye(2)
            grad=(exact(y+dx,K)[0]-exact(y-dx,K)[0])/2e-5
            errs.append([np.max(abs(m-y-s@K)),np.max(abs(s-grad)),np.max(abs(pr@z-s)),np.max(abs(pr@post-m))])
        u=np.max(errs,0)
        assert u.max()<1e-8,u
        ret[name]=dict(mean_identity=u[0],finite_difference=u[1],score_quadrature=u[2],mean_quadrature=u[3])
    S=shapes()
    err=[]
    for d in S:
        z=color(np.eye(1,N,0),d)
        err.append(float(abs(np.sum(z*z)-1)))
    assert max(err)<1e-12
    ret.update(energy_errors=err,mechanical_controls=check())
    return ret

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv1d(13,24,5,padding=2),nn.SiLU(),
            nn.Conv1d(24,24,5,padding=4,dilation=2),nn.SiLU(),
            nn.Conv1d(24,16,3,padding=1),nn.SiLU(),nn.Conv1d(16,3,1))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,y,p1,s,d,g):
        # d is unit-variance spectral shape. No-shape control sees d=1, but g is shared.
        s=s[:,None];g=g[:,None]
        X=torch.fft.rfft(y/s,norm='ortho')
        P=torch.fft.rfft(p1/s,norm='ortho')
        E=X-P
        extra=[torch.asinh(v) for a in (X,P,E) for v in (a.real,a.imag)]
        extra.extend([torch.log1p(abs(a)) for a in (X,P,E)])
        extra += [d.log(),torch.linspace(-1,1,X.shape[-1]).expand_as(d),torch.log(s).expand_as(d),g.expand_as(d)]
        q=self.net(torch.stack(extra,dim=1))
        res=q[:,0]*E+torch.complex(q[:,1],q[:,2])
        return p1+s*g*torch.fft.irfft(res,n=N,norm='ortho')

def train():
    out.mkdir(exist_ok=True)
    assert not (out/'weights_0512.pt').exists()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(ROOT)
    checks=controls()
    dump('controls',checks)
    print('controls',checks,flush=True)
    model=load_model('cpu')
    old=weight_hash(model)
    S=shapes()
    X,parents=panel(21,128)
    dump('train_parents',parents)
    print('training parents ready',digest(X),flush=True)
    heads={'Spectrum':Head()}
    heads['Fraction']=copy.deepcopy(heads['Spectrum'])
    opt={k:torch.optim.AdamW(m.parameters(),lr=.002,betas=(.9,.99),weight_decay=0.) for k,m in heads.items()}
    sample,amp,shape,noise=[np.random.default_rng([ROOT,30,i]) for i in range(4)]
    rows=[];saved=[]
    t0=time.time()
    def tensor(x):return torch.as_tensor(x,dtype=torch.float32)
    # Exactly 12 passes through 512 parents. Noise and spectrum redrawn every time.
    ids=np.concatenate([sample.permutation(len(X)) for _ in range(12)]).reshape(512,12)
    for step,ind in enumerate(ids,1):
        x=X[ind]
        sigma=np.exp(amp.uniform(np.log(.02),np.log(.14),12)).astype('f4')
        weights=np.vstack((np.tile(np.eye(3)[1:,:],(3,1)),shape.dirichlet(np.ones(3),6)))
        shape.shuffle(weights)
        d=weights@S
        g=weights[:,1:].sum(1)
        y=(x+sigma[:,None]*color(noise.standard_normal(x.shape),d)).astype('f4')
        p=model.predict(y,sigma)
        yt,pt,st,dt,gt,xt=map(tensor,(y,p,sigma,d,g,x))
        rec=dict(step=step,batch_sha=digest(y),indices='|'.join(map(str,ind)),base_loss=float(np.mean(((p-x)/sigma[:,None])**2)))
        for key,m in heads.items():
            opt[key].zero_grad(set_to_none=True)
            pred=m(yt,pt,st,dt if key=='Spectrum' else torch.ones_like(dt),gt)
            if step==1:assert torch.equal(pred,pt)
            loss=(((pred-xt)/st[:,None])**2).mean()
            assert torch.isfinite(loss)
            loss.backward()
            norm=nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            opt[key].step()
            rec[key]=float(loss.detach());rec[key+'_grad']=float(norm)
        rows.append(rec)
        if step%64==0:print('step',step,'seconds',round(time.time()-t0,2),{k:np.mean([r[k] for r in rows[-64:]]) for k in ['base_loss',*heads]},flush=True)
        if step in (256,512):
            f=out/f'weights_{step:04d}.pt'
            ckpt=dict(step=step,seed=ROOT,seen=step*12,teacher=old,heads={k:m.state_dict() for k,m in heads.items()},
                optim={k:o.state_dict() for k,o in opt.items()},rng=[r.bit_generator.state for r in (sample,amp,shape,noise)],
                torch_rng=torch.get_rng_state(),order=ids.tolist())
            torch.save(ckpt,f)
            stored=torch.load(f,map_location='cpu',weights_only=True)
            for k,m in heads.items():
                check_head=Head()
                check_head.load_state_dict(stored['heads'][k])
                assert weight_hash(check_head)==weight_hash(m)
                assert torch.equal(check_head(yt,pt,st,torch.ones_like(dt),torch.zeros_like(gt)),pt)
                assert all(torch.isfinite(v).all() for v in check_head.parameters())
            saved.append(dict(path=f.name,sha256=sha(f),step=step,samples=step*12))
    assert weight_hash(model)==old and all(t.grad is None for t in model.parameters())
    table('training',rows)
    dump('training_manifest',dict(seed=ROOT,head_parameters=sum(t.numel() for t in heads['Spectrum'].parameters()),teacher_sha=old,
        teacher_assets=json.loads(Path('teacher_p/manifest.json').read_text())['files'],weights=saved,train_clean=digest(X),templates=sha(here/'templates.json'),
        source={f.name:sha(f) for f in [here/'train.py',here/'mechanical.py',here/'PROTOCOL.md']},torch=torch.__version__,numpy=np.__version__))
if __name__=='__main__':train()

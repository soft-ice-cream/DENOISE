"""Post-primary numerical diagnosis, no tuning or changes to main methods."""
from pathlib import Path
import os,sys,torch,numpy as np
from torch.nn.attention import SDPBackend,sdpa_kernel
import modal as m
import train as tr
from teacher_p import load_model
from transfer import krylov,filt,rat,norms
root=Path(__file__).resolve().parent/'artifacts'
tag=sys.argv[1];n=tag[1:];dest=root/tag
os.chdir(root.parents[3])
torch.set_num_threads(1);torch.set_num_interop_threads(1)
parents=m.check()
idx=np.unique([p['stratum'] for p in parents],return_index=True)[1]
assert len(idx)==4
home=m.out/(('ID' if n in ('D','L') else n)+'0')
file=home/(n+'_fix.npz')
meta=m.read(root/(n+'0')/'OK.json')
assert m.sha(file)==meta['source'] and not meta['unsupported']
z=np.load(file);y=z['raw'][idx].astype(float);d=z['d']
lo,hi=meta['std']
xtrue=np.load(m.src/'waves_D_0.npz')['clean'][idx].astype(float)
net=load_model('cpu')
assert tr.weight_hash(net)==meta['teacher']
Q=d/d.max();H=1-d.min()/d
p1=z['P1'][idx]
saved=root/(n+'0')/'outputs.npz'
assert m.sha(saved)==meta['files']['outputs.npz']
jac16=np.load(saved)['J'][idx]
rng=np.random.default_rng(271425)
v=rng.standard_normal(y.shape)
v=v*np.sqrt(2048)/norms(v)[:,None]
def probe(u,sd,mode):
    x=torch.tensor(u,dtype=torch.float32,requires_grad=True)
    val=net(x,torch.full((4,),float(sd),dtype=torch.float32))[-1]
    a=torch.zeros_like(val,requires_grad=True)
    jt=torch.autograd.grad(val,x,a,create_graph=True)[0]
    def apply(vec,transpose=False):
        b,t=(val,x) if transpose else (jt,a)
        return torch.autograd.grad(b,t,torch.as_tensor(vec,dtype=torch.float32),retain_graph=True)[0].detach().numpy().astype(float)
    jv=apply(v)
    adj=apply(v,True)
    h=np.maximum(np.sqrt((u**2).mean(-1)),sd)[:,None]*1e-3
    fd=(net.predict(u+h*v,sd).astype(float)-net.predict(u-h*v,sd).astype(float))/(2*h)
    rep=dict(asym=rat(jv-adj,jv),fd=rat(fd-jv,jv))
    if mode=='high':
        def op(vec):return filt(vec,Q)+apply(filt(vec,1-Q))
        rhs=val.detach().numpy().astype(float)-u
        for steps in [16,128]:
            a0,res=krylov(rhs,op,steps)
            est=u+filt(a0,Q)
            rep['res'+str(steps)]=res
            rep['mse'+str(steps)]=((est-xtrue)**2).mean(1)
            rep['change'+str(steps)]=rat(est-jac16,jac16-y)
            rep['displacement'+str(steps)]=rat(est-y,p1-y)
    return rep
with sdpa_kernel(SDPBackend.MATH):
    out=[dict(id=parents[i]['id'],stratum=parents[i]['stratum']) for i in idx]
    for mode,u,sd in [('high',y,hi),('low',y+filt(p1-y,H),lo),('white',np.load(m.out/'ID0'/'W_fix.npz')['raw'][idx].astype(float),z['sigma'][0])]:
        result=probe(u,sd,mode)
        for i,r in enumerate(out):r.update({mode+'_'+k:a[i] for k,a in result.items()})
m.table(dest/'probe.csv',out)
assert tr.weight_hash(net)==meta['teacher']
m.done(dest,rows=len(out),seed=271425,levels=3,forward_samples=36,jvp_samples=596,vjp_samples=12,inputs=meta['source'],
       white=m.sha(m.out/'ID0'/'W_fix.npz'),selection='first parent per stratum, original replica zero')
print('Finished',out)

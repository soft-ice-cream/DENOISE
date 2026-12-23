"""Fixed teacher, no parameter gradients, no fitting or path selection."""
import os,sys,time
from pathlib import Path
from collections import Counter
import numpy as np,torch
from torch.nn.attention import sdpa_kernel,SDPBackend
from teacher_p import load_model
import train as tr
import modal as m
import experiment as ex
from transfer import filt,chain,krylov,norms,rat
folder=Path(__file__).resolve().parent
parts=folder/'artifacts'
tag=sys.argv[1]
dest=parts/tag
name,rep=tag[:-1],int(tag[-1])
os.chdir(folder.parents[2])
torch.set_num_threads(1);torch.set_num_interop_threads(1)
torch.manual_seed(271420)
ctrl=parts/'control'
assert m.read(ctrl/'OK.json')['passes'] and m.sha(ctrl/'controls.json')==m.read(ctrl/'OK.json')['files']['controls.json']
parents=m.check()
ids=np.array([p['id'] for p in parents])
path=m.out/(('ID' if name in ('D','L','W') else name)+str(rep))
file=path/(name+'_fix.npz')
assert m.sha(file)==m.read(path/'OK.json')['files'][file.name]
assets=np.load(file)
y,p1,s,d=[assets[k] for k in ('raw','P1','sigma','d')]
assert np.allclose(ex.lib[name],d,atol=1e-12,rtol=1e-12) and len(set(s))==1
assert abs(ex.avg(d)-1)<1e-6 and np.all(d>0)
net=load_model('cpu')
identity=tr.weight_hash(net)
assert identity=='63e57da0f39f9443a00bd1f30a9e4657f5aad1bedda87b3ed976afcd0b116a8f'
k=d.astype(float)*float(s[0])**2; hi=np.sqrt(k.max());lo=np.sqrt(k.min())
bill=Counter();tick=time.monotonic
def call(w,sd,key):
    bill[key]+=len(w)
    return net.predict(w,sd).astype(float)
clock=tick()
delta=abs(call(y,s,'replay')-p1)
print(tag,identity,lo,hi,delta.max())
assert delta.max()<2e-5 and np.sqrt((delta**2).mean())<1e-6
y=y.astype(float);p1=p1.astype(float)
seed=[271422,['W','D','L','HF','COMB'].index(name),rep]
rng=np.random.default_rng(seed)
Q=k/k.max();H=1-k.min()/k
def local(w):
    # Reverse over reverse JVP for the entire denoiser at constant white scale.
    x=torch.tensor(w,dtype=torch.float32,requires_grad=True)
    val=net(x,torch.full((len(x),),float(hi),dtype=torch.float32))[-1]
    bill['forward_J']+=len(w)
    v=torch.zeros_like(val,requires_grad=True)
    jt=torch.autograd.grad(val,x,v,create_graph=True)[0]
    def mat(vec,trans=False):
        bill['VJP' if trans else 'JVP']+=len(w)
        o,q=(val,x) if trans else (jt,v)
        return torch.autograd.grad(o,q,torch.as_tensor(vec,dtype=torch.float32),retain_graph=True)[0].detach().numpy().astype(float)
    mean=val.detach().numpy().astype(float)
    p=rng.standard_normal(w.shape);p*=np.sqrt(w.shape[-1])/norms(p)[:,None]
    f=mat(p);adj=mat(p,True)
    hist=dict(sym=rat(f-adj,f),rayleigh=(f*p).mean(1))
    for i,h in enumerate([.0005,.001,.002]):
        h*=np.maximum(np.sqrt((w**2).mean(1)),hi)[:,None]
        fd=(call(w+h*p,hi,'fd')-call(w-h*p,hi,'fd'))/(2*h)
        hist['fd'+str(i)]=rat(fd-f,f)
    W=[];U=[]
    def op(z):
        a=filt(z,1-Q);b=mat(a);W.append(a);U.append(b)
        return filt(z,Q)+b
    z,res=krylov(mean-w,op,16)
    hist['resid']=res
    # Restriction of the Jacobian to the actual GMRES query subspace.
    mine=[];asym=[]
    for a,b in zip(np.array(W[:-1]).transpose(1,2,0),np.array(U[:-1]).transpose(1,2,0)):
        l,g,r=np.linalg.svd(a,full_matrices=False);ok=g>g.max()*1e-4
        proj=l[:,ok].T@b@(r[ok].T/g[ok])
        mine.append(np.linalg.eigvalsh(.5*(proj+proj.T))[0])
        asym.append(np.linalg.norm(proj-proj.T)/np.linalg.norm(proj))
    return mean,w+filt(z,Q),dict(**hist,min_curvature=mine,asym=asym)
def sample(n,h,idx,order):
    xx=y[idx];u=p1[idx]
    def traces(pred):
        w=np.fft.rfft(pred,norm='ortho')
        return np.stack([np.log(np.maximum(np.sum(abs(w[...,i:j])**2,-1),1e-30)) for i,j in [(40,120),(120,400),(400,640),(640,881)]],-1)
    av,st,t,log=chain(xx,lo**2,lambda x:filt(x,H),lambda x:filt(x,np.sqrt(H)),
             lambda x:call(x,lo,'chain' if order==0 else 'sensitivity'),np.stack([xx,u,xx,u]),seed+[order],n,h,traces)
    mean=av.mean((0,1))
    alt=xx+filt(mean-st.mean(0),k/k.min())
    g=av.mean(0);half=av.mean(1)
    # Ordinary split R-hat for log band energies. Short-chain diagnostic only.
    v=t[n//2:].reshape(2,n//4,4,len(idx),4).transpose(0,2,1,3,4).reshape(8,n//4,len(idx),4)
    var=np.maximum(v.var(axis=1,ddof=1).mean(0),1e-30)
    rhat=np.sqrt(1-1/(n//4)+v.mean(1).var(axis=0,ddof=1)/var)
    div=dict(closure=rat(alt-mean,mean-xx),drift=rat(half[1]-half[0],mean-xx),
        init=rat(g[::2].mean(0)-g[1::2].mean(0),mean-xx),Rhat=rhat.max(1))
    np.savez_compressed(dest/f'chain{order}.npz',means=g.astype('f4'),direct=alt.astype('f4'),
                        mean=mean,idx=idx,energies=t,trace=log,rhat=rhat)
    return mean,div
audit={};meta=dict(teacher=identity,source=m.sha(file),tag=tag,seed=seed,std=[lo,hi],P1_max=delta.max(),
           P1_rms=np.sqrt((delta**2).mean()),torch=torch.__version__,cond=k.max()/k.min())
pred={}
if not (.003<=lo<=hi<=1.):
    m.done(dest,**meta,unsupported=True);sys.exit(0)
if name=='W':
    assert np.all(H==0) and np.all(Q==1) and hi==lo
    z=call(y,lo,'white_identity')
    assert np.max(abs(p1-z))<2e-5
    for lab in ['J','Langevin','WhiteHi','WhiteLo']:pred[lab]=z
else:
    begin=tick()
    with sdpa_kernel(SDPBackend.MATH):
        runs=[local(batch) for batch in np.split(y,8)]
    pred['WhiteHi']=np.concatenate([x[0] for x in runs])
    pred['J']=np.concatenate([x[1] for x in runs])
    audit.update({a:np.concatenate([x[2][a] for x in runs]) for a in runs[0][2]})
    meta['J_with_checks_seconds']=tick()-begin
    print('JVP complete',tag,float(np.median(audit['resid'])),bill)
    pred['WhiteLo']=call(y,lo,'low')
    sub=np.unique([p['stratum'] for p in parents],return_index=True)[1]
    assert len(sub)==4
    start=tick()
    pred['Langevin'],checks=sample(48,.5,np.arange(64),0)
    meta['chain_seconds']=tick()-start
    audit.update(checks)
    print('Langevin main',tag,bill)
    check=[]
    for no,h in enumerate([.25,.5],1):
        out,row=sample(96,h,sub,no)
        for j,i in enumerate(sub):
            check.append(dict(id=ids[i],steps=96,h=h,delta=rat(out-pred['Langevin'][sub],pred['Langevin'][sub]-y[sub])[j],
                              **{v:a[j] for v,a in row.items()}))
    m.table(dest/'sensitivity.csv',check)
    m.table(dest/'diagnostics.csv',[dict(id=pid,**{v:a[j] for v,a in audit.items()}) for j,pid in enumerate(ids)])
assert tr.weight_hash(net)==identity and all(np.isfinite(w).all() for w in pred.values())
np.savez_compressed(dest/'outputs.npz',ids=ids,**pred)
m.done(dest,**meta,bill=dict(bill),seconds=tick()-clock,unsupported=False)
print('Finished',tag,bill,tick()-clock)

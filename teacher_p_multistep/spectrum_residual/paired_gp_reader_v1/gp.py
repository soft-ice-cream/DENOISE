"""Phase 0A. Frozen P1 only. Matrix factor B has rows such that C=B.T@B."""
import sys,time,os,hashlib,json
from pathlib import Path
import numpy as np
import torch,train
from white_score_calibration_v1 import common as c
from white_error_transfer_v1.simulate import assess
from white_score_calibration_v1.common import filt,m
here=Path(__file__).resolve().parent
base=here.parent
out=here/'artifacts'
wet=base/'white_error_transfer_v1/artifacts'
def lin(B,k,y):
    V=filt(B,1/k)
    L=np.linalg.cholesky(np.eye(len(B))+V@B.T)
    W=np.linalg.solve(L,B)
    return (y@np.linalg.solve(L,V).T)@W,W
def aux(B,k,y,t):
    assert k.min()>=t>0
    mu,W=lin(B,k,y)
    J=1-t/k
    return mu,y+filt(mu-y,J),filt(W,J),np.sqrt(t*J)
def test():
    rg=np.random.default_rng(271904)
    b=rg.normal(size=(4,24))
    k=np.geomspace(.17,2.,13);t=k.min();y=rg.normal(size=(7,24))
    a,z,w,s=aux(b,k,y,t)
    E=np.eye(24);C=b.T@b;A=C+t*E;Y=C+filt(E,k)
    e=[abs(a-np.linalg.solve(Y,y.T).T@C).max(),
       abs(z-np.linalg.solve(Y,y.T).T@A).max(),
       abs((A-A@np.linalg.solve(Y,A))-(w.T@w+filt(E,s*s))).max(),
       abs(lin(b,np.full_like(k,t),z)[0]-a).max()]
    _,zw,ww,sw=aux(b,np.full_like(k,t),y,t)
    e+=[abs(zw-y).max(),abs(ww).max(),abs(sw).max()]
    assert max(e)<1e-10
    return [float(v) for v in e]
def run(tag):
    dest=out/tag;n=tag[1];rep=int(tag[2])
    tic=time.time()
    control=test()
    net,k,meta=c.init(n)
    sha=meta['teacher']
    assert sha=='63e57da0f39f9443a00bd1f30a9e4657f5aad1bedda87b3ed976afcd0b116a8f'
    summ=m.read(wet/'summary/OK.json')
    old=wet/tag[1:]
    assert m.sha(old/'OK.json')==summ['source'][tag[1:]]
    rec=m.read(old/'OK.json')
    for p,h in rec['files'].items():assert m.sha(old/p)==h
    for p,h in rec['files_used'].items():assert m.sha(base/p)==h
    assert rec['teacher']==sha and rec['spectrum']==n and rec['rep']==rep
    ar=np.load(old/'waves.npz')
    assert np.array_equal(k,ar['k'])
    y=ar['raw'];sd=meta['sigma']
    path=base/'train_v2/artifacts/fit/verified.npy'
    X=np.load(path)
    trainps=m.read(m.ref/'train_parents.json')
    man=m.read(m.ref/'training_manifest.json')
    assert X.shape==(512,2048) and train.digest(X)==man['train_clean']
    assert all(train.digest(r)==p['clean'] for r,p in zip(X,trainps,strict=True))
    ps,basis,_=c.template_bank()
    for field in ['geometry','clean','id']:
        assert not {p[field] for p in trainps}&{p[field] for p in ps}
    assert not {train.digest(x.astype('<f4')) for x in ar['x']}&{p['clean'] for p in trainps}
    _,s,V=np.linalg.svd(X.astype(float)/np.sqrt(len(X)),full_matrices=False)
    V*=np.where(V[np.arange(len(V)),abs(V).argmax(1)]<0,-1.,1.)[:,None]
    B=s[:,None]*V
    energy=np.cumsum(s*s)/sum(s*s)
    assert s[255]>1.e-12*s[0]
    m.save(dest/'spectrum.json',dict(eigenvalues=s*s,cumulative=energy,rank999=int(np.searchsorted(energy,.999)+1)))
    J=1-k.min()/k
    band=(m.freq>=10)&(m.freq<=220)
    tau=sd**2*max(.08,float(np.quantile(k[band]/sd**2,.05)))
    inflated=np.maximum(k,tau)
    rng=lambda i:np.random.default_rng([271901,rep,i])
    eta=filt(rng(1).normal(size=y.shape),np.sqrt(inflated-k))
    xi=rng(2).normal(size=(8,)+y.shape)
    noise=rng(3).normal(size=(8,len(y),256))
    pred={'LinAll':lin(B,k,y)[0]};budget=0;stats=[]
    assert len(s)==512
    A=np.vstack(basis)/np.sqrt(len(basis))
    _,ss,VV=np.linalg.svd(A,full_matrices=False)
    rankA=int(sum(ss>ss[0]*1e-12))
    cov=[]
    for rr in (128,256,512):
        nr=min(rr,rankA)
        pred['TrueLin'+str(rr)]=lin(ss[:nr,None]*VV[:nr],k,y)[0]
        cov.append(dict(rank=rr,retained=energy[rr-1],coverage=float(np.sum((A@V[:rr].T)**2)/np.sum(A**2)),true_rank=nr))
    assert np.max(abs(pred['TrueLin512']-ar['LMMSE']))<1e-9
    posterior_shift=float(np.mean((c.Oracle(basis,inflated)(y+eta)-ar['oracle'])**2))
    def q(a,t):
        nonlocal budget
        assert .003<=np.sqrt(t)<=1
        budget+=len(a)
        return net.predict(a,np.sqrt(t)).astype(float)
    for rank in (128,256):
        b=B[:rank]
        rawmu=lin(b,k,y)[0];pred['Lin'+str(rank)]=rawmu
        for label,K,Y,t in [('GP',k,y,k.min()),('Floor',inflated,y+eta,tau)]:
            mu,z,w,scale=aux(b,K,Y,t)
            normal=np.full_like(k,t)
            diff=float(abs(lin(b,normal,z)[0]-mu).max())
            assert diff<1e-8,diff
            correction=rawmu-mu
            if label=='GP':assert np.max(abs(correction))<1e-12
            start=time.time()
            pred[label+str(rank)+'_center']=q(z,t)+correction
            u=z+filt(xi,scale)+noise[:,:,:rank]@w
            clean=np.stack([q(v,t) for v in u])
            for M in (4,8):
                ans=clean[:M].mean(0)
                name=label+str(rank)+'_'+str(M)
                pred[name]=ans+correction
                if label=='Floor':pred['Added'+str(rank)+'_'+str(M)]=ans
            stats.append(dict(rank=rank,label=label,scale=np.sqrt(t),identity=diff,rms_correction=np.mean(correction**2)**.5,
                              retained=energy[rank-1],mc8=float(np.mean((clean[:4].mean(0)-clean[4:].mean(0))**2)/4),seconds=time.time()-start))
    assert budget==1152 and train.weight_hash(net)==sha
    assert all(p.grad is None for p in net.parameters())
    np.savez_compressed(dest/'predictions.npz',**pred)
    print('predictions saved',tag,stats,flush=True)
    truth=m.read(old/'truth.json')
    baselines=['P1','PP','CC','BS0','BS1','BS2','AS0','AS1','AS2','LMMSE','iidP','oracle','OO','raw']
    # The same metrics function as WET1. No network calls for archived controls.
    rows=assess(pred,truth,ar['x'],y,k,ar['oracle'])
    m.table(dest/'new.csv',rows)
    archived=[r for r in m.rows(old/'metrics.csv') if r['arm'] in baselines]
    m.table(dest/'base.csv',archived)
    assert len(rows)==22*32 and len(archived)==len(baselines)*32
    m.done(dest,teacher=sha,src=m.sha(old/'OK.json'),panel=train.digest(X),train_file=m.sha(path),script=m.sha(here/'gp.py'),
           spec=n,rep=rep,stats=stats,nfe=budget,update=0,control=control,
           cov=cov,rankA=rankA,posterior_shift=posterior_shift,floor=tau,changed=int(sum(inflated>k)),changed_inband=int(sum((inflated>k)&band)),elapsed=time.time()-tic)
    print('GP complete',tag,time.time()-tic)
if __name__=='__main__':
    with torch.inference_mode():run(sys.argv[1])

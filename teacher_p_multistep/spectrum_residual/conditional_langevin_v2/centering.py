"""Only shift the initialization centre; use exactly paired innovations."""
import os,sys,time
import torch
import train
from teacher_p import load_model
from frozen import *
from white_transfer_v1.transfer import filt,rat
def run(tag,dst):
    tic=time.monotonic()
    os.chdir(root.parents[2]);torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.manual_seed(271420)
    ps,src,prior,c,_,_,sources=inputs(tag)
    meta=m.read(up/tag/'OK.json')
    assert meta['seed']==[271422,['W','D','L','HF','COMB'].index(tag[:-1]),int(tag[-1])]
    teacher=load_model('cpu')
    assert train.weight_hash(teacher)==meta['teacher']=='63e57da0f39f9443a00bd1f30a9e4657f5aad1bedda87b3ed976afcd0b116a8f'
    y,p1=[src[k].astype(float) for k in ['raw','P1']]
    k=src['d'].astype(float)*float(src['sigma'][0])**2
    lo=float(np.sqrt(k.min()));H=1-k.min()/k;t=lo**2
    assert .003<=lo<=1 and lo==meta['std'][0]
    F=lambda x:filt(x,H)
    seed=meta['seed']+[0];rng=np.random.default_rng(seed)
    # Slots 4 and 5 replay 0 and 2 with a different centre. 1 and 3 serve both sets.
    A=[0,1,2,3];B=[4,1,5,3]
    def noise():
        e=filt(rng.standard_normal((4,*y.shape)),np.sqrt(H))
        return e[[0,1,2,3,0,2]]
    init=np.stack([y,p1,y,p1,p1,p1])
    z=y+F(init-y)+np.sqrt(t)*noise()
    residual=np.max(np.abs(z[[4,5]]-z[[0,2]]-F(p1-y)))
    assert residual<1e-10
    a=np.exp(-.5)
    av=np.zeros((2,)+z.shape);zs=np.zeros_like(z);traces=[];path=[]
    for j in range(48):
        pred=teacher.predict(z.reshape(-1,2048),lo).reshape(z.shape).astype(float)
        if j>=24:
            av[int(j>=36)]+=pred/12
            zs+=z/24
        P=np.fft.rfft(pred,norm='ortho')
        traces.append(np.stack([np.log(np.maximum(np.sum(abs(P[...,i:r])**2,-1),1e-30))
                               for i,r in [(40,120),(120,400),(400,640),(640,881)]],-1))
        if j in (0,5,11,23,35,47):
            dz=z[[4,5]]-z[[0,2]]
            err=pred[[4,5]]-pred[[0,2]]
            ee=abs(np.fft.rfft(err,norm='ortho'))**2
            path.append(dict(step=j+1,state=np.mean(dz**2),prediction=np.mean(err**2),
                  low10_20=2*ee[...,40:80].sum(-1).mean()/2048,band=2*ee[...,40:881].sum(-1).mean()/2048))
        if j<47:z=a*z+(1-a)*(y+F(pred-y))+np.sqrt(t*(1-a*a))*noise()
    g=av.mean(0)
    def estimate(idx):return np.ascontiguousarray(av[:,idx]).mean((0,1))
    replay=estimate(A);warm=estimate(B)
    diff=abs(replay-prior['Langevin'])
    rms=np.sqrt(np.mean(diff**2))
    print('cache',diff.max(),rms)
    assert train.weight_hash(teacher)==meta['teacher']
    fields={};ids=prior['ids']
    for lab,idx in [('mixed',A),('warm',B)]:
        out0=estimate(idx)
        alt=y+filt(out0-zs[idx].mean(0),k/k.min())
        fields[lab+'_closure']=rat(alt-out0,out0-y)
        seg=av[:,idx].mean(1)
        fields[lab+'_drift']=rat(seg[0]-seg[1],out0-y)
        v=np.array(traces)[24:,idx].reshape(2,12,4,len(y),4).transpose(0,2,1,3,4).reshape(8,12,len(y),4)
        var=np.maximum(v.var(axis=1,ddof=1).mean(0),1e-30)
        fields[lab+'_rhat']=np.sqrt(11/12+v.mean(1).var(axis=0,ddof=1)/var).max(1)
    fields['signal_delta']=rat(warm-replay,replay-y)
    fields['delta2']=np.mean((warm-replay)**2,1)
    for lab,idx in [('cold',[0,2]),('pairedwarm',[4,5])]:
        fields[lab+'_gap']=np.mean((g[idx[0]]-g[idx[1]])**2,1)
    np.savez_compressed(dst/'paired.npz',ids=ids,mixed=replay,warm=warm,cold2=estimate([0,2]),warm2=estimate([4,5]))
    np.savez_compressed(dst/'means.npz',means=g,energies=np.array(traces))
    m.table(dst/'mc.csv',[dict(id=pid,tag=tag,**{k:a[i] for k,a in fields.items()}) for i,pid in enumerate(ids)])
    m.table(dst/'path.csv',path)
    m.done(dst,files_in=sources,seed=seed,init_defect=residual,cache_max=diff.max(),cache_rms=rms,teacher=meta['teacher'],
      NFE=64*6*48,elapsed=time.monotonic()-tic,cols=dict(original=A,warm=B))
    print('Finished',tag,time.monotonic()-tic)
if __name__=='__main__':run(sys.argv[1][1:],out/sys.argv[1])

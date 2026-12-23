"""White-only orthogonality witnesses fitted on the 512 old development structures."""
from crio import *
from methods import filt
BINS=np.array([0,40,80,400,640,881,1025])   # [0,10), [10,20), [20,100), [100,160), [160,220], (220,256]
TIMES=[0,128,512,1024,2048]
def regressors(y,p):
    # Real orthogonal Fourier projections. Separate coherent estimate and removed residual.
    f=np.fft.rfft(np.stack((p,y-p),axis=1))
    groups=[]
    for i,j in zip(BINS,BINS[1:]):
        a=np.zeros_like(f);a[:,:,i:j]=f[:,:,i:j]
        groups.append(np.fft.irfft(a,n=y.shape[1]))
    return np.concatenate(groups,axis=1)
def fit():
    d=out/'white_check'
    old={};grams=np.zeros((4,13,13));used=0
    for q in range(16):
        tag=f'S{q:02d}'
        a=archive/'artifacts'/tag;b=prevroot/'artifacts'/tag
        assert read(b.parent/'summary'/'OK.json')['inputs'][tag]==sha(b/'OK.json')
        assert read(a.parent/'summary'/'OK.json')['inputs'][tag]==sha(a/'OK.json')
        verify(a);verify(b)
        old[tag]=[sha(a/'OK.json'),sha(b/'OK.json')]
        with np.load(a/'waves.npz') as c,np.load(b/'predictions.npz') as wr:
            ix=wr['offsets'];cs=np.diff(ix)
            x=c['clean'][:ix[-1]].astype(float)
            sd=wr['sigma']
            valid=(sd.astype('f4')>=np.float32(.003))&(sd.astype('f4')<=1)
            used+=valid.sum()
            for n in 'DL':
                y,p=[wr[n+'0'+t].astype(float) for t in ['raw','P1']]
                s=np.repeat(np.where(valid,1/(np.sqrt(cs)*sd),0),cs)
                f=np.concatenate([regressors(y,p),(x-p)[:,None,:]],axis=1)*s[:,None,None]
                for k,(i,j) in enumerate(zip(TIMES,TIMES[1:])):
                    a2=f[:,:,i:j].transpose(1,0,2).reshape(13,-1)
                    grams[k]+=a2@a2.T
    assert used==498
    grams/=used*2*2048
    # Positive definite Gram matrices. No inverse. Save rank and conditioning.
    coef=[];info=[]
    for g in grams:
        A=g[:-1,:-1];b=g[:-1,-1]
        s=np.sqrt(A.diagonal())
        a=A/s[:,None]/s[None,:]
        rank=np.linalg.matrix_rank(a);cond=np.linalg.cond(a)
        assert rank==12 and cond<1e8
        beta=np.linalg.solve(a,b/s)/s
        res=np.linalg.norm(A@beta-b)
        info.append(dict(rank=rank,cond=cond,residual=res,original=g[-1,-1],improvement=2*beta@b-beta@A@beta))
        assert res<1e-10
        coef.append(beta)
    save(d/'coefficients.json',dict(bins=BINS,times=TIMES,coefficients=coef,checks=info,used=used))
    np.save(d/'moments.npy',grams)
    write_ok(d,inputs=old,code=sha(root/'witness.py'),estimation=sha(root/'witness.md'),updates=0,nfe=0,teacher=TEACHER)
def load():
    d=out/'white_check';v=verify(d);assert v['code']==sha(root/'witness.py')
    return np.array(read(d/'coefficients.json')['coefficients'])
def apply(y,p,coef):
    f=regressors(y.astype(float),p.astype(float));out=p.astype(float).copy()
    for c,i,j in zip(coef,TIMES,TIMES[1:]):
        out[:,i:j]+=np.einsum('bim,i->bm',f[:, :,i:j],c)
    return out
if __name__=='__main__':fit()

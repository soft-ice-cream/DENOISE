"""Observation-only SIMO adapters. F and sigma are observed/design quantities.
No fitting on mechanical labels; the modal reader and references live elsewhere.
"""
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter1d
from crio import init,TEACHER,sha_bytes,sha,write_ok,verify,tab,read,save,rows,root,mech
from methods import avg,filt,wiener,bs_load,ce
from views import units
import torch,train

home=Path(__file__).resolve().parent
data=home/'artifacts'
N=2048
bsh='28a6193c4018206eb5432ed5bd81e8ed9801b61b6689f645cf4099c02a88a1d2'
def models():
    net=init()
    bs,h=bs_load()
    assert h==bsh
    return net,bs
def code(*items):
    paths=[home/a for a in ('adapter.py','PROTOCOL.md',*items)]
    paths+=[root/n for n in ('crio.py','methods.py','physical.py','views.py','../mechanical.py','../train.py','../templates.json',
                      '../p1_simo_validation_v1/joint.py','../reader.py','../stable.py','../../../teacher_p/model.py')]
    return {str(p.resolve().relative_to(root.parents[2])):sha(p) for p in paths}
def fft(x):
    return np.fft.rfft(x,norm='ortho')
def inv(X):
    return np.fft.irfft(X,n=N,norm='ortho')
def phase(f):
    # one response-independent phasor for the complete impact
    return f/np.where(abs(f)>0,abs(f),1.)+(abs(f)==0)
def align(force):
    target=mech.acquisition()[9]
    shift=int(abs(mech.acquisition()[7]).argmax())-np.argmax(abs(force),axis=-1)
    T=np.exp(-2j*np.pi*shift[:,None]*np.arange(1025)/N)
    P=phase(target)*phase(fft(force)).conj()
    for v in (P,T):
        v[:,[0,-1]]=np.sign(v[:,[0,-1]].real)
        assert np.max(abs(abs(v)-1))<3e-14
    return T,P
def smooth(A,width=9):
    k=width//2
    # rFFT of real records: extend by conjugacy before pooling.
    B=np.concatenate([A[k:0:-1].conj(),A,A[-2:-k-2:-1].conj()])
    return uniform_filter1d(B,width,axis=0)[k:-k]
def wgroup(Y,Q,debit=0.,method='spatial'):
    """Y, Q are noise-standardized complex spectra [C,J], columns ordered by frequency."""
    if method=='spatial':
        U=Q.T
        C=smooth(U[:,:,None]*U.conj()[:,None,:])
        C=.5*(C+C.conj().transpose(0,2,1))
        L,V=np.linalg.eigh(C)
        L=np.maximum(0,L-debit)
        g=L/(1+L)
        co=np.einsum('jcl,cj->jl',V.conj(),Y)
        A=np.einsum('jcl,jl->cj',V,co*g)
    elif method=='common':
        L=np.maximum(0,smooth(np.mean(abs(Q)**2,axis=0))-debit)
        A=Y*L/(1+L)
    elif method=='diag':
        L=np.maximum(0,smooth(abs(Q.T)**2)-debit).T
        A=Y*L/(1+L)
    else:raise ValueError(method)
    return A
def groups(y,pilot,sd,shape,ids,debit=0.,method='spatial'):
    noise=sd[:,None]*np.sqrt(shape)
    Y=fft(y)/noise
    Q=fft(pilot)/noise
    dest=np.zeros_like(Y)
    for ii in ids:
        dest[ii]=wgroup(Y[ii],Q[ii],debit,method)
    return inv(noise*dest)

@torch.inference_mode()
def predict(net,bs,y,s,d,ids,force=None,scale=None,keep=None,extra=None):
    # Same unit convention as v1, independent of the evaluation reference.
    y=np.asarray(y,dtype='f8');s=np.asarray(s,dtype='f8')
    shape=np.broadcast_to(d,(len(y),1025))
    assert np.isfinite(y).all() and y.shape==(len(s),N) and np.allclose(avg(shape),1) and np.min(shape)>0
    assert sorted(np.concatenate(ids))==list(range(len(y))) and all(len(ii)>=2 for ii in ids)
    if scale is None:z,a,u,_=units(y,s)
    else:a=np.full(len(s),scale);u=s/scale;z=y/u[:,None]
    assert np.all((a.astype('f4')>=.003)&(a.astype('f4')<=1.))
    count={'nfe':0}
    def D(v,ss):
        count['nfe']+=len(v)
        return net.predict(v,ss)
    def aligned(v):
        inp=inv(fft(z)*v)
        t=D(inp,a)
        b=bs(inp,t,a,shape)
        if np.all(shape==1):assert np.array_equal(t,b)
        return tuple(inv(fft(k.astype('f4'))*v.conj()) for k in (t,b))
    count['nfe']+=len(z)
    c,i,p=net.predict_stages(z,a).values()
    b=bs(z,p,a,shape).astype('f4').astype(float)
    if np.all(shape==1):assert np.array_equal(p,b)
    p=p.astype(float)
    early=dict(C=c,I=i,U=p,BS=b,Wiener=wiener(z,a,shape))
    if keep is None or 'CE4' in keep:early['CE4']=ce(z,a,shape,D,(4,),p)[0]['CE4'] if not np.all(shape==1) else p
    if force is not None:
        assert force.shape==y.shape
        assert all(np.allclose(force[ii],force[ii[0]]) for ii in ids)
        T,P=align(force)
        for k,v in [('T',T),('P',P)]:
            if keep is None or any(n.startswith(k) for n in keep):
                early[k+'U'],early[k+'BS']=aligned(v)
    for name,pilot,deb,m in [('Wjoint',z,1,'spatial'),('Wpool',z,1,'common'),('Wdiag',z,1,'diag'),
                           ('WU',p,0,'spatial'),('WB',b,0,'spatial'),('DB',b,0,'diag')]:
        if keep is None or name in keep:early[name]=groups(z,pilot,a,shape,ids,deb,m)
    if force is not None:
        for k in ('T','P'):
            if keep is None or k+'WB' in keep:early[k+'WB']=groups(z,early[k+'BS'],a,shape,ids)
    if extra:early.update(extra(z,p,b,a,shape,ids,early,D,bs,force))
    waves={'raw':y,**{k:v.astype('f4').astype(float)*u[:,None] for k,v in early.items() if keep is None or k in keep}}
    if keep:assert set(keep)<=set(waves)
    assert all(np.isfinite(v).all() and v.shape==y.shape for v in waves.values())
    return waves,count['nfe']
def verify_net(net):
    assert train.weight_hash(net)==TEACHER and not any(t.grad is not None for t in net.parameters())

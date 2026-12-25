"""Cross-drive support using independent impacts. No teacher or reference in this module."""
import numpy as np
from numpy.linalg import norm

def herm(a):return .5*(a+a.conj().swapaxes(-2,-1))
def span9(a):
    ix=np.arange(a.shape[0])
    z=np.concatenate([np.zeros_like(a[:1]),np.cumsum(a,axis=0)])
    p=np.maximum(0,ix-4);q=np.minimum(len(ix),ix+5)
    return (z[q]-z[p])/(q-p)[:,None,None]

def linear(C,V):
    v,B=np.linalg.eigh(herm(V))
    assert v.min()>0 and np.isfinite(v).all()
    W,L=[(B*v[:,None,:]**u)@B.conj().swapaxes(1,2) for u in (-.5,.5)]
    s,U=np.linalg.eigh(herm(W@C@W))
    l=np.maximum(0,s)
    g=1/(1+l[:,-1:])+l/(1+l)
    assert g.min()>=0 and g.max()<1+1.e-13 and abs(g[:,-1]-1).max()<1.e-13
    A=herm((U*g[:,None,:])@U.conj().swapaxes(1,2))
    return L@A@W,s,g

def common(H,F,K):
    # H has shape [4 positions, 2 replicates, 3 receivers, frequencies].
    t,rep,c,j=H.shape
    assert rep==2 and c==3 and t==4 and K.shape==(t,rep,j,c,c)
    assert F.shape==(t,rep,j) and np.all(abs(F)>0)
    a=abs(F)**2
    V=2048*(K*a[:,:,:,None,None]).sum(axis=1)/(a.sum(axis=1)[:,:,None,None]**2)
    X=H.transpose(0,1,3,2)
    S=herm(X[:,0,:,:,None]*X[:,1,:,None,:].conj())
    x=[linear(span9(np.delete(S,i,axis=0).mean(axis=0)),V[i]) for i in range(t)]
    return tuple(np.stack(y) for y in zip(*x))
def apply_gate(b,h):return np.einsum('mfij,mjf->mif',b,h)

def check():
    rng=np.random.default_rng(277300);f=41
    def z(shape):return rng.normal(size=shape)+1j*rng.normal(size=shape)
    F=z((4,2,f));A=z((4,2,f,3,3))
    K=A@A.conj().swapaxes(-2,-1)+np.eye(3)
    Y=z((4,2,3,f))
    Z=Y.copy();Z[0]*=100
    P,s,g=common(Y,F,K);B=common(Z,F,K)[0]
    results={'own':float(np.max(abs(P[0]-B[0])))}
    phi=z((3,));S=np.broadcast_to(z((4,1,1,f))*phi[None,None,:,None],Y.shape)
    b=common(S,F,K/1e5)[0]
    results['rank1']=norm(apply_gate(b,S[:,0])-S[:,0])/norm(S[:,0])
    results['zero']=np.max(abs(common(0*Y,F,K)[0]-np.eye(3)))
    q=np.linalg.qr(rng.normal(size=(3,3)))[0]
    rot=common(q@Y,F,q@K@q.T)[0]
    results['rotate']=np.max(abs(q@P@q.T-rot))
    results['rescale']=np.max(abs(common(4*Y,2*F,64*K)[0]-P))
    results['independent_window']=np.max(abs(span9(A[0,0])-np.stack([A[0,0,max(0,i-4):i+5].mean(0) for i in range(f)])))
    assert max(results.values())<1.e-9,results
    return results

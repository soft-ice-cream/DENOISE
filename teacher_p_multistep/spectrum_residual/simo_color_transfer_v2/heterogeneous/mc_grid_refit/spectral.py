"""Observe, never replace, the original pLSCF eigvals call."""
import numpy as np
from scipy.linalg import eig,subspace_angles
from scipy.optimize import linear_sum_assignment
from numpy.linalg import norm
from trajectory import match,ORD
import ippt_plscf as alg
import chains
from mfscore import estimate_modes
EPS=64*np.finfo(float).eps
OFF=dict(zip(ORD,np.cumsum([0]+ORD[:-1])))

def decompose(C,x):
    y,U,V=eig(C,left=True,right=True)
    d=abs(x[:,None]-y)
    i,j=linear_sum_assignment(d)
    U=U[:,j];V=V[:,j]
    gap=d[i,j]
    ok=(np.partition(d,1,axis=1)[:,1]>gap)&(np.partition(d,1,axis=0)[1,j]>gap)
    e=np.maximum(norm(C@V-x*V,axis=0),norm(C.T@U-x.conj()*U,axis=0))
    size=norm(C)
    kappa=1/np.maximum(1e-300,abs((U.conj()*V).sum(axis=0)))
    radius=gap+(e+EPS*size)*kappa
    delta=abs(x[:,None]-x)
    np.fill_diagonal(delta,np.inf)
    overlap=delta<=radius[:,None]+radius
    valid=ok&(e<=size*1e-10)&~overlap.any(1)
    return dict(x=x,V=V,U=U,C=C[-4:].copy(),valid=valid,overlap=overlap,
        info=np.column_stack([delta.min(1),e/size,kappa,radius,gap,valid]))

def association(a,b):
    x,y=a['x'],b['x']
    nn,_,strict,*_=match(x,y)
    d=abs(y[:,None]-x)
    # bidirectional top-two voting, in the companion coordinates
    def vote(d,x,V,W):
        j=np.argsort(np.where(x.imag>0,d,np.inf),axis=1)[:,:2]
        mac=np.abs(np.einsum('ki,kij->ij',W.conj(),V[:,j]))**2
        gap=mac[:,0]-mac[:,1]
        good=(gap>EPS)&(x[j[:,1]].imag>0)
        return j,good,gap
    f,p,g=vote(d,x,a['V'],b['V'])
    r,q,h=vote(d.T,y,b['V'],a['V'])
    ok=strict&a['valid'][nn]&b['valid']&p&q[nn]
    return nn,strict,ok,g,h[nn],f,r

def cluster(a,i):
    group={int(i)}
    while True:
        more=set(np.flatnonzero(a['overlap'][list(group)].any(0)))-group
        if not more:return sorted(group)
        group.update(more)

def compare(a,b,i,j):
    s=cluster(a,i);t=cluster(b,j)
    angles=np.degrees(subspace_angles(a['V'][:,s],b['V'][:,t]))
    return [len(s),len(t),*angles.tolist()]

def observe(h,f,vectors,repeat):
    raw=[];side={};rank=[]
    eig0=alg.eigvals;ls=np.linalg.lstsq
    def record(C):
        z=eig0(C)
        if repeat:rank[-1].append(float(np.max(abs(eig0(C)-z))))
        else:rank[-1].append(np.nan)
        if vectors:side[len(z)]=decompose(C,z)
        raw.append(z)
        return z
    def audit(A,B,rcond=None):
        result=ls(A,B,rcond=rcond)
        if rcond==1e-11:
            x,_,r,s=result
            cut=s[0]*rcond
            lo=s[r-1] if r else np.nan
            hi=s[r] if r<len(s) else np.nan
            diff=norm(x-ls(A,B,rcond=rcond)[0]) if repeat else np.nan
            rank.append([r,cut,lo,hi,lo/cut-1,1-hi/cut,diff])
        return result
    alg.eigvals=record
    np.linalg.lstsq=audit
    try:L,_=chains.trace(h,f,False)
    finally:alg.eigvals=eig0;np.linalg.lstsq=ls
    assert [len(z) for z in raw]==ORD and len(rank)==13
    fit,_,L=estimate_modes(L,f,h)
    return L,fit,np.concatenate(raw),np.array(rank),side

def test_side():
    C=np.array([[.3,-.2,0,0],[.2,.3,0,0],[0,0,.5,-.4],[0,0,.4,.5]])
    z=alg.eigvals(C)
    a=decompose(C,z);b=decompose(C,z[::-1])
    b['V']*=np.exp(.61j)
    assert a['valid'].all() and association(a,b)[2].sum()==2
    assert not decompose(np.eye(4),np.ones(4))['valid'].any()

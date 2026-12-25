"""Sealed frequency-wise interventions. Last axis is frequency. No label in variants()."""
import numpy as np
from numpy.linalg import norm

def unit(x,axis=0):
    scale=np.max(abs(x),axis=axis,keepdims=True)
    u=np.divide(x,scale,out=np.zeros_like(x),where=scale>0)
    length=norm(u,axis=axis,keepdims=True)
    return np.divide(u,length,out=np.zeros_like(u),where=length>0),scale*length

def inner(a,b):
    return np.sum(a.conj()*b,axis=0,keepdims=True)
def power(x):
    return float(np.vdot(x,x).real)
def linephase(z):
    return np.divide(z,abs(z),out=np.ones_like(z),where=abs(z)>0)

def variants(U,M):
    assert U.shape==M.shape and U.ndim in (2,3) and np.isfinite(U).all() and np.isfinite(M).all()
    shape=U.shape
    u=U.reshape(-1,shape[-1]);m=M.reshape(u.shape)
    e,a=unit(u); f,b=unit(m)
    z=inner(e,m)
    a0=e*z.real; a1=e*np.maximum(0,z.real);a2=e*z
    r=dict(MU=u,M=m,Norm=e*b,Dir=f*a,Axis=a2,Radius=e*abs(z),Proj=a1,
           Amp=linephase(u)*abs(m),Ph=linephase(m)*abs(u))
    bank={k:v.reshape(shape) for k,v in r.items()}
    if U.ndim==3:
        ee,_=unit(U,1);_,bb=unit(M,1)
        bank['Col']=ee*bb
    if np.array_equal(U,M):bank={k:U for k in bank}
    d1=a0-u;d2=a2-a0;d3=m-a2
    den=max(power(u)+power(m),1e-100)
    norm_ok=np.max(abs(norm(r['Norm'],axis=0)-b)*(a>0))/max(b.max(),1.e-100)
    cross=max(abs(np.vdot(t,v).real) for t,v in [(d1,d2),(d2,d3),(d1,d3)])/den
    clip=abs(power(m-u)-power(a1-u)-power(m-a1)-2*np.maximum(0,-inner(u,m).real).sum())/den
    assert max(norm_ok,cross,clip)<2e-10
    info=dict(bins=shape[-1],u_zero=int(np.sum(a==0)),m_zero=int(np.sum(b==0)),
              r_negative=int(np.sum(z.real<0)),r_grow=int(np.sum(z.real>a)),
              clipped_energy=float(np.sum(b[z.real<0]**2)/max(power(m),1.e-100)),
              norm_error=norm_ok,orth_error=cross,clip_error=clip)
    return bank,info

def geometry(ref,y):
    # Direction metric always has the same reference-defined denominator.
    x=ref.reshape(-1,ref.shape[-1]);p=y.reshape(x.shape)
    ex,ax=unit(x); ez,az=unit(p)
    valid=ax>0
    gap=np.clip(1-abs(inner(ex,ez))**2,0,1)
    proj=ex*inner(ex,p)
    den=power(x);assert den>0.
    scalar=power(proj-x)/den; normal=power(p-proj)/den
    risk=power(p-x)/den
    assert abs(scalar+normal-risk)<1.e-9*max(1.,risk)
    return dict(dir_loss=float(gap[valid].mean()),dir_energy=float(np.sum(gap*(ax**2))/den),
                ref_zero=int(np.sum(~valid)),out_zero=int(np.sum(az==0)),scalar=scalar,transverse=normal,
                rel2=risk,rel=np.sqrt(risk))

def score_terms(ref,U,M):
    # Scoring only. Projecting the reference back to the MU ray is forbidden for prediction.
    x=ref.reshape(-1,ref.shape[-1]);u=U.reshape(x.shape);m=M.reshape(x.shape)
    e,_=unit(u); g=inner(e,m); r=inner(e,x)
    den=power(x)
    z={'ray':power(x-e*np.maximum(r.real,0))/den,'line':power(x-e*r)/den}
    terms={'amplitude':e*g.real-u,'quadrature':1j*e*g.imag,'spatial':m-e*g}
    for k,d in terms.items():
        z[k]=(2*np.vdot(x-u,d).real-power(d))/den
        z[k+'_share']=power(d)/max(power(m-u),1.e-100)
    z['risk_diff']=(power(x-u)-power(x-m))/den
    z['closure']=abs(z['risk_diff']-sum(z[k] for k in terms))
    assert z['closure']<1e-9*max(1.,power(x-u)/den,power(x-m)/den)
    z['M_below_ray']=int(power(x-m)/den+1.e-11<z['ray'])
    z['M_below_line']=int(power(x-m)/den+1.e-11<z['line'])
    return z

def local_shape(a,b):
    # a, b are reference and estimate of a complex modal vector. All-channel alignment by phase only.
    x=a/norm(a);v=b/norm(b)
    v*=np.exp(-1j*np.angle(np.vdot(x,v)))
    nodes=abs(x)<=.1*abs(x).max()
    good=abs(x)>=.2*abs(x).max()
    nodal=norm(x[nodes]-v[nodes])/(np.sqrt(nodes.sum())*abs(x).max()) if nodes.any() else None
    i,j=np.triu_indices(good.sum(),k=1)
    xx=x[good];vv=v[good]
    rel=vv[i]*vv[j].conj()*xx[i].conj()*xx[j]
    angle=np.where(abs(rel)>0,np.angle(rel),np.pi)
    return dict(node_unit=nodal,phase_pairs=int(len(i)),phase_zero=int(sum(abs(rel)==0)),
                phase_loss=np.mean(.5*(1-np.cos(angle))) if len(i) else None,
                phase_abs=np.mean(abs(angle))*180/np.pi if len(i) else None)

def controls():
    rng=np.random.default_rng(276113)
    err=[];records=[]
    for shape in ((4,3,261),(17,841),(25,841)):
        rand=lambda:rng.normal(size=shape)+1j*rng.normal(size=shape)
        u=rand();m=rand();x=rand()
        u[...,0]=0;u[...,1]*=1e-200;m[...,2]=-u[...,2];m[...,3]=1j*u[...,3];m[...,4]=.5*u[...,4]
        m[...,5]=0
        b,st=variants(u,m)
        t=score_terms(x,u,m)
        assert all(np.array_equal(v,u) for v in variants(u,u)[0].values())
        for key,v in b.items():
            g=geometry(x,v);assert g['dir_loss']>=0
            assert np.isfinite(v).all()
        np.testing.assert_allclose(b['Proj'][...,2:4],0,atol=2.e-12)
        np.testing.assert_allclose(b['Proj'][...,4],.5*u[...,4],atol=2.e-12)
        np.testing.assert_allclose(b['Axis'][...,3],m[...,3],atol=2.e-12)
        np.testing.assert_allclose(b['Radius'][...,3],u[...,3],atol=2.e-12)
        perm=rng.permutation(shape[-2])
        test=variants(u[...,perm,:],m[...,perm,:])[0]
        err.append(max(norm(test[k]-v[...,perm,:])/norm(v) for k,v in b.items()))
        records.append(dict(shape=shape,score_closure=t['closure'],**st))
    assert max(err)<1e-12
    x=np.eye(2,dtype=complex)
    p=variants(x,x[::-1])[0]
    assert norm(p['Proj'])==norm(p['Axis'])==0 and power(x-x[::-1])>0
    return dict(seed=276113,checks=records,permutation=err)

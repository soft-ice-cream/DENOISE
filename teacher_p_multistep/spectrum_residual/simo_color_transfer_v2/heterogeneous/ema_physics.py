"""Low-order simply supported acceleration panels. Truth never enters denoising or pole extraction."""
from fixture import *
import joint as backend
from numpy.linalg import norm
from scipy.linalg import eig
from pathlib import Path
from adapter import code,verify_net,tab,rows,read,write_ok,verify,sha,TEACHER,bsh,save
import sys
dest=Path(__file__).resolve().parent/'artifacts'
GEOM=275041
INNOV=275051
SPECS=('W','Mx','R','Pink')
def structure(idx):
    v=np.random.default_rng([GEOM,idx])
    kind='beam' if idx%2==0 else 'plate'
    coupling=.28 if idx%4>=2 else 0.
    if kind=='beam':
        x=np.array([1/24,1/9,1/6,.218,.25,.30,1/3,.43,.48,.50,.56,.625,2/3,.73,.80,.885,.955])
        loc=np.c_[x,0*x]
        mn=np.arange(1,5)
        phi=np.sin(np.pi*np.outer(mn,x))
        fn=v.uniform(10.8,12.9)*mn**2
        mass=v.uniform(4,12)/2
        places=(3,8)
    else:
        loc=np.array([(x,y/6) for x in (1/6,1/3,.48,.65,.835) for y in range(1,6)])
        m,n=np.array([(i,j) for i in range(1,5) for j in range(1,5) if i*i+j*j<=18]).T
        phi=np.sin(np.pi*np.outer(m,loc[:,0]))*np.sin(np.pi*np.outer(n,loc[:,1]))
        fn=v.uniform(11.2,11.63)*(m*m+v.uniform(1.015,1.0625)*n*n)
        mass=v.uniform(8,24)/4
        places=(0,10)
    m=len(fn);w=2*np.pi*fn
    zeta=np.exp(v.uniform(np.log(.004),np.log(.018),m))
    d=np.sqrt(2*zeta*w)
    g=v.choice([-1.,1.],m)
    C=(1-coupling)*np.diag(d*d)+coupling*np.outer(d*g,d*g)
    A=np.block([[np.zeros((m,m)),np.eye(m)],[-np.diag(w*w),-C]])
    e,V=eig(A)
    pos=np.flatnonzero(e.imag>0)
    pos=pos[np.argsort(e[pos].imag)]
    p=e[pos];U=V[:m,pos]
    assert len(p)==m and np.all(p.real<0) and min(np.diff(p.imag))>0
    return dict(kind=kind,idx=idx,beta=coupling,phi=phi,w=w,C=C,mass=mass,p=p,V=V,U=U,
                places=places,pos=pos,loc=loc,J=float(v.uniform(.6,1.4)*v.choice([-1.,1.])))

def audit_frf(w,C,phi,q,mass,p,R,direct):
    m=len(w); b=phi[:,q]/mass
    assert R.shape==(phi.shape[1],m)
    f=np.r_[0.,np.arange(40,881)/4,p.imag/(2*np.pi)]
    s=2j*np.pi*f[:,None]
    D=np.diag(w*w)+s[:,:,None]*C+(s*s)[:,:,None]*np.eye(m)
    rhs=np.broadcast_to(b,(len(f),m))[...,None]
    H=s*s*(np.linalg.solve(D,rhs)[...,0]@phi)
    Z=R*(p*p)
    G=direct+(1/(s-p))@Z.T+(1/(s-p.conj()))@Z.conj().T
    err=norm(G-H)/norm(H)
    mo=max(norm(2*R.sum(axis=1).real)*w.min(),norm(2*(R@p).real-direct),norm(direct-phi.T@b),norm(G[0]))/norm(direct)
    assert max(err,mo)<1e-8,(err,mo)
    return float(err),float(mo)

def simulate(geom,drive):
    q=geom['places'][drive]
    phi,w,C,mass,p,V,U,pos,J=[geom[t] for t in ('phi','w','C','mass','p','V','U','pos','J')]
    m=len(p);b=phi[:,q]/mass
    R=(phi.T@U)*np.linalg.solve(V,np.r_[np.zeros(m),b])[pos]
    den=2*p*(U*U).sum(0)+(U*(C@U)).sum(0)
    R2=(phi.T@U)*((U.T@b)/den)
    assert norm(R2-R)/norm(R)<1e-8
    direct=phi.T@b
    audit,mom=audit_frf(w,C,phi,q,mass,p,R,direct)
    unit,pre=mech.acquisition()[7:9];info=rd.setup(J*unit,J*pre)
    bins=np.flatnonzero(info['mask'])
    S=mech.filtered_states(p)
    pieces=2*((R.T[:,:,None]*p[:,None,None]**2)*S[:,None,:]).real
    pieces+=2*(R*p).real.T[:,:,None]*unit
    x=J*(pieces.sum(0))
    alt=J*(2*((R*p**2)@S).real+direct[:,None]*unit)
    assert norm(x-alt)/norm(x)<1e-9
    coef=2j*p.imag*R
    fd=p.imag/(2*np.pi);alpha=-p.real;fn=abs(p)/(2*np.pi);zeta=alpha/abs(p)
    h=np.fft.rfft(x)[:,bins]/info['spectrum'][bins]
    shape,_=backend.vectors(h,fd,alpha,info)
    check=norm(shape.T-coef)/norm(coef)
    assert check<1.e-7 and np.all(abs(coef[q])>1.e-12)
    if not geom['beta']:
        assert norm(coef.imag)/norm(coef)<1.e-9 and min(coef[q].real)>0
    HH=np.fft.rfft(J*pieces)[:,:,bins]/info['spectrum'][bins]
    peak=np.max(norm(HH,axis=1),axis=1)
    info0=dict(id=geom['idx'],kind=geom['kind'],beta=geom['beta'],drive=drive,q=q,c=len(x))
    a=dict(info0,m=m,J=J,mass=mass,clean=sha_bytes(x),locations=sha_bytes(geom['loc']),poles=sha_bytes(p),
           force=sha_bytes(info['spectrum']),dynamic=audit,moment=mom,unit_error=check,
           time=norm(x-alt)/norm(x),min_drive=min(abs(coef[q])),n_bins=len(bins))
    bw=2*fn*zeta
    sep=np.diff(fd)/(.5*(bw[1:]+bw[:-1]))
    near=(sep>=1.)&(sep<=3.)
    level=20*np.log10(peak/peak.max())
    return dict(info=info,bins=bins,x=x,h=h,coef=coef,fd=fd,fn=fn,zeta=zeta,level=level,
             near=near,sep=sep,meta=info0,audit=a,truth=dict(fd_hz=fd,hidden_index=None,isolated_h_peak=peak))

def contaminate(t,db,sp,rep=0):
    m=t['meta'];x=t['x'];c=len(x)
    i,j=m['id'],m['drive']
    f=mech.FREQ
    _,D,L=train.shapes()
    rng=np.random.default_rng([INNOV+1,i,j])
    if sp=='W':d=np.ones((c,len(f)))
    elif sp=='Mx':
        d=np.asarray([D if k%2==0 else L for k in rng.permutation(c)])
    elif sp=='R':
        d=np.asarray([unexpected(GEOM+i,j,k)[0] for k in range(c)])
    elif sp=='Pink':
        base=30/np.maximum(f,2)+.15
        d=np.array([base+30*np.exp(-.5*((f-(50 if k%2 else 60))/.65)**2) for k in rng.permutation(c)])
        d/=avg(d)[:,None]
    else:raise ValueError(sp)
    rho=.55 if sp=='R' else 0.
    bins=t['bins']
    sd=np.sqrt(power(x,bins)*10**(-db/10)/(2*d[:,bins].sum()))
    K=spectrum(d,rho)*sd**2
    v=np.random.default_rng([INNOV,i,j,db,rep])
    e=v.standard_normal((c+1,N))
    n=sd*draw(d,e,rho)
    y=x+n
    expect=10*np.log10(power(x,bins)/(2*np.trace(K[bins].real,axis1=1,axis2=2).sum()))
    assert abs(expect-db)<1.e-10
    meta=dict(m,db=db,spectrum=sp,seed=INNOV,rep=rep,white=sha_bytes(e),y=sha_bytes(y),K=sha_bytes(K),
              sd=sd,expected=expect,realized=10*np.log10(power(x,bins)/power(n,bins)),
              full=10*np.log10(np.sum(x*x)/np.sum(n*n)))
    return (y,K),meta

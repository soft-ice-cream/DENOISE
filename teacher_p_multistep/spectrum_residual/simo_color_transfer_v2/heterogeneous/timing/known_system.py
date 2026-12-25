"""Known poles driven by measured hammer forces, with independent finite-window checks."""
import numpy as np
from numpy.linalg import norm
from scipy.signal import lfilter,resample
from crio import sha_bytes
from ippt_plscf import mac
import re
fs=65536
n=16384
bins=np.arange(40,301)
hz=bins*4.
def load_forces(ip,case,reg):
    root=ip.sf.temp/('ippt-'+case)/'trial'
    u=np.empty((4,3,n));used=set()
    for path in sorted(root.rglob('*')):
        if not path.is_file():continue
        z=re.search(r'E([1-4])Z_S1Z_Test_([123])\.txt$',path.name,re.I)
        if z is None:continue
        j,k=map(int,z.groups())
        assert (j,k) not in used
        used.add((j,k))
        info,_,F,*_=reg[3*(j-1)+k-1]
        f,_=ip.sf.original(path)
        assert ip.sf.digest(f.tobytes())==info['force']
        f=f-f[:192].mean()
        u[j-1,k-1]=f
        vv=resample(f,2048)
        assert int(np.argmax(abs(vv)))==info['peak']
        assert np.allclose(np.fft.rfft(vv)[bins],F,rtol=1e-11,atol=1e-13)
    assert len(used)==12
    return u

def structure(group,cell):
    rng=np.random.default_rng([277101,group,cell])
    m=10 if cell%2 else 6
    close=bool(cell//4);width=bool((cell//2)%2)
    freq=np.linspace(228,1102,m)+rng.uniform(-8.,8.,m)
    if close:
        j=m//2-1
        freq[j:j+2]=freq[j:j+2].mean()+np.array([-1,1])*rng.uniform(5.,9.)
    f=np.r_[freq,np.linspace(1800.,3000.,12-m)+rng.uniform(-20,20,12-m)]
    z=np.exp(rng.uniform(*np.log([.012,.020] if width else [.003,.006]),12))
    vec,r=np.linalg.qr(rng.normal(size=(12,12)))
    vec*=np.sign(np.diag(r))
    assert norm(vec.T@vec-np.eye(12))<5.e-13
    poles=-z*2*np.pi*f+2j*np.pi*f*np.sqrt(1.-z*z)
    fd=poles.imag/(2*np.pi)
    assert np.all(np.diff(fd)>0) and np.sum((fd>=160)&(fd<=1200))==m
    X=vec[:4];Y=vec[4:7]
    coeff=np.einsum('ir,jr->rij',X,Y)
    assert norm(coeff.sum(axis=0))<1.e-12
    measure=norm(coeff,axis=(1,2))
    peak=measure/(2*z*np.sqrt(1-z*z))
    db=20*np.log10(peak[:m]/peak[:m].max())
    truth=[dict(f=fd[a],z=z[a],shape=Y[:,a].astype(complex),fn=f[a],weak=int(-30<=db[a]<=-15),
                db=db[a],particip=measure[a],speed=np.exp(poles[a].real*.25),
                mixing=max(mac(coeff[a],coeff[b]) for b in range(m) if a!=b),
                near=int(close and a in (m//2-1,m//2))) for a in range(m)]
    return dict(id=group*8+cell,cell=cell,nmode=m,near=int(close),high=int(width)),poles,coeff,vec,truth

def factors(p,rate):
    x=p/rate;E=np.exp(x)
    a=np.expm1(x)/x
    b=(np.expm1(x)-x)/x**2
    return E,(a-b)/rate,b/rate
def response(F,G):
    tag,p,B,Q,truth=G
    xf=F.reshape(12,n)
    spec=np.fft.rfft(F,axis=-1)[...,bins]
    assert np.min(abs(spec)/abs(spec).max(axis=-1,keepdims=True))>.099999
    pos=np.exp(-2j*np.pi*hz/fs)
    s=2j*np.pi*hz
    E,b0,b1=factors(p,fs)
    Eh,c0,c1=factors(p,2*fs)
    X=np.zeros((4,3,3,n))
    Z=np.zeros((4,3,len(bins)),complex)
    transient=np.zeros((4,3,3,len(bins)),complex)
    f2=np.empty(2*n)
    f2[1::2]=xf[0]
    f2[0::2]=(xf[0]+np.r_[0.,xf[0,:-1]])/2
    errors=[];doubled=[]
    for i,v in enumerate(p):
        r=v**2/(v-v.conjugate())
        q=lfilter([b1[i],b0[i]],[1.,-E[i]],xf,axis=-1)
        q2=lfilter([c1[i],c0[i]],[1.,-Eh[i]],f2)
        doubled.append(norm(q[0]-q2[1::2])/norm(q[0]))
        projected=(xf+2*np.real(q*r)).reshape(4,3,n)
        X+=B[i][:,None,:,None]*projected[:,:,None,:]
        term=1+r/(s-v)+r.conjugate()/(s-v.conjugate())
        analytic=s**2/(s*s-2*v.real*s+abs(v)**2)
        errors.append(norm(term-analytic)/norm(analytic))
        def transfer(e,x,y):return (y+x*pos)/(1.-e*pos)
        H=1+r*transfer(E[i],b0[i],b1[i])+r.conjugate()*transfer(E[i].conjugate(),b0[i].conjugate(),b1[i].conjugate())
        Z+=B[i][:,:,None]*H
        end=E[i]*q[:,-1]+b0[i]*xf[:,-1]
        tail=(r*end[:,None]/(1-E[i]*pos)+(r*end[:,None]).conj()/(1-E[i].conj()*pos)).reshape(4,3,-1)
        transient+=B[i][:,None,:,None]*tail[:,:,None,:]
    core=np.fft.rfft(X,axis=-1)[...,bins]
    finite=Z[:,None,:,:]*spec[:,:,None,:]-transient
    time=norm(core-finite)/norm(core)
    Xd=resample(X,2048,axis=-1);Fd=resample(F,2048,axis=-1)
    reduced=np.fft.rfft(Xd,axis=-1)[...,bins]
    antialias=norm(8*reduced-core)/norm(core)
    w=abs(p)
    K=(Q*w**2)@Q.T;C=(Q*(-2*p.real))@Q.T
    roots=s[:,None,None]
    D=roots**2*np.eye(12)+C*roots+K
    sol=np.linalg.solve(D,np.broadcast_to(np.eye(12)[:,:4],(len(s),12,4)))
    direct=(roots**2*sol)[:,4:7,:].transpose(2,1,0)
    exact=np.einsum('rij,rk->ijk',B,s[None]**2/(s[None]**2-2*p.real[:,None]*s[None]+w[:,None]**2))
    stiffness=norm(exact-direct)/norm(exact)
    checks=dict(foh_time=time,double=max(doubled),dynamic=stiffness,alias=antialias,formula=max(errors))
    assert max(checks.values())<1.e-8,checks
    checks.update(finite_gap=norm(transient)/norm(core),foh_continuous=norm(Z-direct)/norm(direct),
                 force=sha_bytes(Fd),clean=sha_bytes(Xd),eigen=sha_bytes(p),shape=sha_bytes(Q))
    return Xd,Fd,Z,checks

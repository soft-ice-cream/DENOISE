import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.linalg import eigvals
from scipy.signal import find_peaks
def mac(x,y):
    return min(1.,float(abs(np.vdot(x,y))**2/max(1e-30,np.vdot(x,x).real*np.vdot(y,y).real)))
def poles(H,f,n):
    # H[freq,out,ref], real polynomial coefficients in exp(+i*w*dt)
    k,no,nr=H.shape
    dt=.5/(f[-1]+4)
    Z=np.exp(2j*np.pi*f[:,None]*dt*np.arange(n+1))
    X=np.vstack([Z.real,Z.imag])
    Q=np.linalg.qr(X,mode='reduced')[0]
    blocks=[]
    for o in range(no):
        z=(Z[:,:,None]*H[:,o,None,:]).reshape(k,-1)
        Y=np.vstack([z.real,z.imag])
        blocks.append(Y-Q@(Q.T@Y))
    B=np.vstack(blocks)
    # Enforce A_n=I. Eigenvalues of the block companion matrix.
    a=np.linalg.lstsq(B[:,:-nr],-B[:,-nr:],rcond=1e-11)[0]
    c=np.eye(n*nr,k=nr)
    c[-nr:]=-a.reshape(n,nr,nr).transpose(1,0,2).reshape(nr,-1)
    v=eigvals(c)
    p=np.log(v[(v.imag>0)&(abs(v)<1)])/dt
    fd=p.imag/(2*np.pi)
    ok=(fd>=f[0])&(fd<=f[-1])&(-p.real/abs(p)<.12)
    return p[ok][np.argsort(fd[ok])]
def residues(H,f,p):
    # common poles, conjugate pairs, complex matrix residues, lower/upper residuals
    if not len(p):return []
    s=2j*np.pi*f[:,None]
    a=1/(s-p);b=1/(s-p.conj());m=len(p)
    X=np.c_[a+b,1j*(a-b),np.ones(len(f)),(s/abs(s).max())**2]
    Xr=np.r_[X.real,X.imag];sc=np.linalg.norm(Xr,axis=0)
    y=H.reshape(len(f),-1)
    co=np.linalg.lstsq(Xr/sc,np.r_[y.real,y.imag],rcond=1e-10)[0]/sc[:,None]
    R=(co[:m]+1j*co[m:2*m]).reshape((m,)+H.shape[1:])
    out=[]
    for i,r in enumerate(R):
        u,w,v=np.linalg.svd(r,full_matrices=False)
        out.append(dict(f=float(p[i].imag/(2*np.pi)),z=float(-p[i].real/abs(p[i])),shape=u[:,0],fraction=float(w[0]**2/max(1e-30,w@w)),strength=float(np.linalg.norm(X[:,i,None]*co[i]+X[:,m+i,None]*co[m+i])/max(np.linalg.norm(y),1e-30))))
    return out

def pair(r,t,tol,damping=False):
    if not len(r) or not len(t):return {}
    df=abs(np.subtract.outer([a['f'] for a in r],[a['f'] for a in t]))
    ok=df<=tol
    if damping:
        dz=abs(np.subtract.outer([a['z'] for a in r],[a['z'] for a in t]))
        ok &= dz<=np.maximum(.005,.30*np.array([a['z'] for a in r])[:,None])
    rows,cols=linear_sum_assignment(np.where(ok,df,1e6))
    return {i:j for i,j in zip(rows,cols) if ok[i,j]}
def stable(H,f):
    runs=[];prev=[];idx=[]
    for order in range(16,65,4):
        p=poles(H,f,order//H.shape[-1])
        now=[dict(f=v.imag/(2*np.pi),z=-v.real/abs(v)) for v in p]
        match=pair(now,prev,4,True)
        keys=[]
        for j,d in enumerate(now):
            if j in match:key=idx[match[j]]
            else:key=len(runs);runs.append([])
            runs[key].append((p[j],order));keys.append(key)
        prev,idx=now,keys
    cand=[]
    for run in sorted(runs,key=lambda a:-len(a)):
        if len(run)<3:continue
        ff=np.median([v.imag for v,n in run])
        v,n=min(run,key=lambda a:abs(a[0].imag-ff))
        if all(abs(v.imag-q[0].imag)>8*np.pi for q in cand):
            cand.append((v,len(run),n))
    modes=residues(H,f,np.array([q[0] for q in cand]))
    return sorted([dict(m,orders=length,order=n) for m,(_,length,n) in zip(modes,cand)],key=lambda x:x['f'])
def check():
    f=np.arange(160,1201,4)
    dt=.5/(f[-1]+4);s=2j*np.pi*f
    poles0=-np.array([12,19,25])+2j*np.pi*np.array([232,611,745])
    rng=np.random.default_rng(42)
    phi=rng.normal(size=(3,9));dr=rng.normal(size=(3,4))
    out=[]
    for no,nr in [(1,1),(9,1),(9,4)]:
        for typ in ['z','s']:
            h=0.
            for j,p in enumerate(poles0):
                a,b=(np.exp(s*dt),np.exp(p*dt)) if typ=='z' else (s,p)
                h=h+(1/(a-b)+1/(a-b.conjugate()))[:,None,None]*np.outer(phi[j,:no],dr[j,:nr])
            if typ=='z':
                est=poles(h,f,6)
                err=max(min(abs(est-p)) for p in poles0)
                assert err<1e-4,err
            else:
                val=min(mac(d['shape'],phi[j,:no]) for j,d in enumerate(residues(h,f,poles0)))
                assert val>.99999
        out.append([no,nr,float(err),val])
    return out

"""A four-view orthogonal intervention and a separate center-excluded Wiener benchmark."""
from marginal_noise import *
from scipy.special import gammaincc
def sparse_views(K):
    c=K.shape[-1]
    if c<4 or np.all(K==K[:1]):return views(K)
    B,H=roots(zero_lag(K))
    r=list(range(c+c%2))
    a,b=np.cos(np.pi/8),np.sin(np.pi/8)
    out=[]
    for k in range(4):
        R=np.eye(c)
        if k:
            for i,j in zip(r[:len(r)//2],r[::-1]):
                if max(i,j)<c:R[np.ix_([i,j],[i,j])]=[[a,b],[-b,a]]
            r=[r[0],r[-1],*r[1:-1]]
        T,L=R@B,H@R.T
        d=np.einsum('ic,fcd,id->if',T,K.real,T,optimize=True)
        assert d.min()>0 and abs(avg(d)-1).max()<1e-9
        if abs(d-1).max()<1e-12:d=np.ones_like(d)
        out.append((T,L,d))
    return out

def sparse_predict(net,heads,y,K,level):
    cov_check(K)
    data=sparse_views(K)
    t=unit(zero_lag(K),level); c=len(y)
    z=t*np.vstack([T@y for T,L,d in data]);psd=np.vstack([d for T,L,d in data]);s=np.full(len(z),t)
    pos=batched(net,heads,z,s,psd);neg=batched(net,heads,-z,s,psd)
    def response(delta):
        return np.mean([L@delta[k*c:(k+1)*c] for k,(_,L,_) in enumerate(data)],axis=0)/t
    return dict(zip(('SU','S'),[response((p-n)/2) for p,n in zip(pos,neg,strict=True)],strict=True)),2*len(z)

def wpool_loo(y,K,diagnostic=False):
    cov_check(K)
    Y=fft(y)
    c,p=Y.shape
    assert K.shape==(p,c,c) and p>=6
    B,_=roots(K)
    w=apply(B,Y)
    power=np.mean(abs(w)**2,axis=0)
    j=np.arange(p)[:,None]+np.r_[-4:0,1:5]
    ok=(j>0)&(j<p-1)
    m=ok.sum(axis=1)
    q=(power[np.where(ok,j,0)]*ok).sum(axis=1)/m
    g=1.-1./np.maximum(1.,q)
    out=inv(Y*g[None,:])
    return (out,g,m) if diagnostic else out

def check_views(c):
    f=np.arange(N//2+1)[:,None]
    s=np.geomspace(.5,2,c)
    h=s*np.exp(-2j*np.pi*f*(np.arange(c)%3)/N)
    h[[0,-1]]=h[[0,-1]].real
    K=(1+.7*np.cos(2*np.pi*f/N))[:,:,None]*(
        .001*np.diag(s*s)+.999*h[:,:,None]*h[:,None,:].conj())
    V=sparse_views(K)
    assert len(V)==4
    e1=e2=e3=0.
    for T,L,d in V:
        e1=max(e1,abs(L@T-np.eye(c)).max())
        e2=max(e2,abs(avg(d)-1).max())
        e3=max(e3,abs(T.T@T-V[0][0].T@V[0][0]).max())
        assert np.sum(abs(T@V[0][1])>1e-9,axis=0).max()<=2
        assert np.allclose(d[:,37],np.diag(T@K[37]@T.T))
    assert max(e1,e2,e3)<1e-8
    W=np.broadcast_to(np.diag(s*s),K.shape)
    assert all(np.array_equal(a,b) for u,v in zip(sparse_views(W),views(W),strict=True) for a,b in zip(u,v,strict=True))
    r=np.random.default_rng([274965,c]);base=[];new=[]
    for _ in range(16):
        X=(r.normal(size=(512,c,9))+1j*r.normal(size=(512,c,9)))/np.sqrt(2)
        lam=np.linalg.eigvalsh(X.conj().transpose(0,2,1)@X/9)
        base.extend((lam*(1-1/np.maximum(1.,lam))**2).sum(1)/c)
        E=np.mean(abs(X)**2,axis=1)
        q=E[:,[0,1,2,3,5,6,7,8]].mean(1)
        new.extend(E[:,4]*(1-1/np.maximum(1.,q))**2)
    n=8*c
    theory=gammaincc(n,n)-2*n*gammaincc(n-1,n)/(n-1)+n*n*gammaincc(n-2,n)/((n-1)*(n-2))
    assert np.mean(base)>(1-9/c)**2 and abs(np.mean(new)-theory)<5*np.std(new,ddof=1)/np.sqrt(len(new))
    y=r.standard_normal((c,N))
    out,g,m=wpool_loo(y,K,True)
    Y=fft(y)
    ferror=np.max(abs(fft(out)-g*Y))
    Y[:,105]*=4j
    _,g2,_=wpool_loo(inv(Y),K,True)
    assert abs(g[105]-g2[105])<1.e-9 and ferror<1e-10
    return dict(c=c,identity=e1,noise_variance=e2,metric=e3,old_lower=(1-9/c)**2,old=np.mean(base),
        loo=np.mean(new),loo_exact=theory,loo_se=np.std(new,ddof=1)/np.sqrt(len(new)),
        center_delta=abs(g[105]-g2[105]),fft_error=ferror)

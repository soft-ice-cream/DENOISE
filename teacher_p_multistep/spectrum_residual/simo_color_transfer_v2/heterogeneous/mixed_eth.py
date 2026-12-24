"""No extra mechanical recording. Complete ETH responses, known perturbations, sensor-independent scales."""
from ethcheck import panel,control,variance,stable,noise,M
from ethlong import score
from adapter import code,verify,verify_net,write_ok,tab,read,save,sha,TEACHER,bsh,home,data
from fixture import *
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys,math

def csd(q,n,rho):
    p,nc=q.T.shape
    f=np.arange(p)[:,None]/n
    ph=np.exp(-2j*np.pi*f*(2*np.arange(nc)[None]))
    if n%2==0:ph[-1]=ph[-1].real
    B=np.sqrt(q.T)*ph
    H=(1-rho)*np.eye(nc)[None]*q.T[:,:,None]+rho*B[:,:,None]*B.conj()[:,None]
    assert np.max(abs(H.diagonal(axis1=1,axis2=2).real-q.T))<1.e-10
    return H

def window(H,n,k):
    c=np.fft.irfft(H,n=n,axis=0)
    w=(1.-np.arange(k)/k)[:,None,None]
    c1=c[:k]*w
    c1[1:]+=c[-(k-1):]*(1.-w[1:])
    Z=np.fft.rfft(c1,axis=0)
    assert np.max(abs(Z-np.swapaxes(Z.conj(),1,2)))<1e-10
    return (Z+np.swapaxes(Z.conj(),1,2))*.5

def synthetic(e,q,n,rho):
    ratio=np.stack([np.roll(e[...,-1,:],2*j,axis=-1) for j in range(len(q))],axis=-2)
    return np.fft.irfft(np.fft.rfft(np.sqrt(1-rho)*e[...,:-1,:]+np.sqrt(rho)*ratio)*np.sqrt(q),n=n)

def validation():
    ctl=[]
    rng=np.random.default_rng(274360)
    for n,k in [(61,18),(48,16),(37,30)]:
        e=np.eye(4*n).reshape(-1,4,n)
        q=np.exp(rng.normal(size=(3,n//2+1))*.5)
        for rho in [0.,.55]:
            H=csd(q,n,rho)
            V=window(H,n,k)
            Y=np.fft.rfft(synthetic(e,q,n,rho)[:,:,:k],norm='ortho')
            Z=np.einsum('ecj,edj->jcd',Y,Y.conj())
            assert abs(Z-V).max()<1e-10
            ctl.append(dict(n=n,k=k,rho=rho,err=abs(Z-V).max(),imag=abs(Z.imag).max()))
    return ctl

def templates(p,spec):
    t=p['test'];i=p['strike'];n=p['n']
    if spec=='W': shapes=np.ones((6,N//2+1))
    elif spec=='Mx':
        w,a,b=train.shapes()
        shapes=np.asarray([a,b]*3)
        rng=np.random.default_rng([274312,999,t,i])
        shapes=shapes[rng.permutation(6)]
    elif spec in ('X','R'):shapes=np.asarray([unexpected(1000+t,i,j)[0] for j in range(6)])
    else:raise KeyError(spec)
    q,c,v=map(np.stack,zip(*(noise(s,n) for s in shapes)))
    return q,c,v

def scene(p,x,idx,db,spec):
    n=x.shape[1]
    q,c,v=templates(p,spec)
    rho=.55 if spec=='R' else 0.
    full=csd(q,n,rho)
    K=window(full,n,N)
    rel=float(abs(K.diagonal(axis1=1,axis2=2).T-v).max())
    assert rel<1e-10 and np.max(abs(np.diag(zero_lag(K))-1))<1.e-10
    def power(a):return 2*np.sum(abs(np.fft.rfft(a,n=M)[:,idx])**2,axis=1)/M
    b=2*sum(variance(g,n,M)[idx].sum() for g in c)/M
    sd=np.sqrt(power(x).sum()*10**(-db/10)/b)
    expected=10*np.log10(power(x).sum()/(sd*sd*b))
    assert abs(expected-db)<1.e-9
    args=p['test'],p['strike'],db
    e=np.random.default_rng([274361,*args]).standard_normal((7,n))
    eps=sd*synthetic(e,q,n,rho)
    y=x+eps
    Q=np.random.default_rng([274363,*args]).standard_normal((8,7,n))
    quiet=sd*synthetic(Q,q,n,rho)[...,:N]
    H=estimate(quiet)
    K=sd**2*K
    summary=dict(**p,spectrum=spec,db=db,innovation=sha_bytes(e),input=sha_bytes(y),calibration=sha_bytes(Q),
          quiet=sha_bytes(quiet),K=sha_bytes(K),K_est=sha_bytes(H),shapes=sha_bytes(q),sd=sd,expected=expected,
          check=rel,full=20*np.log10(np.linalg.norm(x)/np.linalg.norm(eps)),band=10*np.log10(power(x).sum()/power(eps).sum()),
          relcsd=np.linalg.norm(H-K)/np.linalg.norm(K),rspread=np.linalg.cond(zero_lag(H)),window_corr=abs(zero_lag(K)/sd**2-np.eye(6)).max())
    levels=[dict(case=p['case'],db=db,spectrum=spec,sensor=i,snr=v) for i,v in enumerate(10*np.log10(power(x)/power(eps)))]
    return y,K,H,summary,levels

def infer(net,bs,y,K,E):
    n=y.shape[1]
    offsets=np.rint(np.linspace(0,n-N,1+math.ceil((n-N)/1024))).astype(int)
    win=np.hanning(2050)[1:-1]
    v,t=estimate_all(net,bs,[(y[:,j:j+N],K) for j in offsets],level=.03)
    g,h=adapt(net,bs,[(y[:,j:j+N],E) for j in offsets],level=.03)
    for r,s,j in zip(v,g,offsets,strict=True):r.update(eM=s['M'],eMU=s['MU'],eWjoint=joint(y[:,j:j+N],E))
    combined={key:np.zeros_like(y,dtype=float) for key in v[0]}
    denominator=np.zeros(n)
    for r,j in zip(v,offsets,strict=True):
        denominator[j:j+N]+=win
        for a in r:combined[a][:,j:j+N]+=win*r[a]
    assert np.min(denominator)>0
    for a in combined:combined[a]/=denominator
    assert len(combined)==12 and np.allclose(combined['raw'],y,rtol=1e-12,atol=1e-12)
    combined['raw']=y
    return combined,t+h,len(v)

def run(name):
    d=Path(__file__).resolve().parent/'artifacts'/name
    i=int(name[1:])
    known=verify(data/'ethcheck');assert known['inputs']==control()
    a=verify(d.parent/'mtest')
    assert all(sha(home.parents[2]/k)==v for k,v in a['source'].items())
    tests=validation()
    register=[t for j in range(3) for t in panel(j)]
    assert len(register)==16
    net,bs=models()
    info=[];modes=[];hits=[];ch=[];nfe=0;cases=[]
    for p,x,F,idx,f,same,other in register[i::8]:
        cases.append(p['case'])
        R=stable(other[:,:,None],f);T=stable(same[:,:,None],f)
        refs=[('other',other,R),('same',same,T)]
        with ProcessPoolExecutor(max_workers=3) as pool:
            for db in (0,5):
                jobs=[]
                for spec in ('W','Mx','X','R'):
                    y,K,E,item,levels=scene(p,x,idx,db,spec)
                    z,t,segments=infer(net,bs,y,K,E)
                    nfe+=t
                    info.append(dict(item,segments=segments))
                    ch+=levels
                    if spec=='W':assert np.array_equal(z['M'],z['MU']) and np.array_equal(z['BS'],z['U'])
                    if spec!='R':assert np.array_equal(z['Gdiag'],z['M'])
                    print(i,p['case'],db,spec,nfe,flush=True)
                    jobs.append(pool.submit(score,(dict(p,db=db,spectrum=spec),F,idx,f,z,refs,T,x,y)))
                for j in jobs:
                    r,u=j.result();modes+=r;hits+=u
    assert len(info)==16 and len(ch)==96 and len(modes)==16*12*2
    assert np.isfinite([[t['frf'],t['wave'],t['relative']] for t in modes]).all()
    verify_net(net)
    tab(d/'exposure.csv',info);tab(d/'sensor_snr.csv',ch)
    tab(d/'trials.csv',modes);tab(d/'hits.csv',hits);tab(d/'tests.csv',tests)
    write_ok(d,nfe=nfe,updates=0,cases=cases,source=code('orientation.py','ethcheck.py','ethlong.py','ETH.md',
             'heterogeneous/PROTOCOL.md','heterogeneous/marginal_noise.py','heterogeneous/fixture.py',
             'heterogeneous/ETH.md','heterogeneous/mixed_eth.py'),inputs=sha(data/'ethcheck/OK.json'),teacher=TEACHER,bs=bsh)
if __name__=='__main__':run(sys.argv[1])

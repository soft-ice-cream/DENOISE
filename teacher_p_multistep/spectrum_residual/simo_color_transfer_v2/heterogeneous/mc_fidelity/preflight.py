"""Bounded numerical controls on training sources, before any optimizer exists."""
from mfmodel import *
from scipy.optimize import minimize_scalar,brentq
def lorentz():
    ans=[]
    for kind,a,b in [('flat',0,0),('tilt',1,0),('narrow',0,-1),('broad',0,1),('tilted',.7,.4)]:
        eps=1e-5
        def f(t):return -np.log1p(t*t)+2*(eps*(a*t+b*t*t)-.31)
        t=minimize_scalar(lambda t:-f(t),bounds=(-.3,.3),method='bounded',options={'xatol':1e-13}).x
        h=lambda x:f(x)-f(t)+np.log(2.)
        lo,hi=brentq(h,-2,t),brentq(h,t,2)
        assert abs((hi-lo)/2-1-2*b*eps)<2e-9 and abs(t-eps*a)<1e-7
        ans.append(dict(kind=kind,peak=t,half_width=(hi-lo)/2,linear=1+2*b*eps))
    return ans
def bounds(job):
    y,K=job
    u=norm(mn.fft(y),axis=0).max()
    m,M=np.linalg.eigvalsh(K).min(),np.linalg.eigvalsh(K).max()
    val=[]
    for r in [1e-3,1e-4,1e-5]:
        D=np.diag([-.3,.55,-1])*m*r
        Y=mn.joint(y,K);Z=mn.joint(y,K+D)
        l=m*r/(2*np.sqrt(m-m*r));b=l/(m-m*r);w=u/np.sqrt(m-m*r)
        bnd=l*w+np.sqrt(M+m*r)*(b*u+2*w*w*b*u)
        err=norm(mn.fft(Y-Z),axis=0).max()
        a=mn.views(K);c=mn.views(K+D)
        d=norm([np.max(abs(i[2]-j[2])) for i,j in zip(a,c)],np.inf)
        spec=2*(M+m*r)*b/np.sqrt(m-m*r)+m*r/(m-m*r)
        assert err<=bnd and d<=spec
        val.append(dict(rel_delta=r,wiener=err,bound=bnd,view_spectrum=d,view_bound=spec))
    return val
def main():
    dest=ROOT/sys.argv[1];cpu();t=time.time()
    old=ps.histories();print('sources checked',len(old))
    meta=make_cache(0,CAL_N)
    v=calibrate()
    dump(dest/'calibration.json',v);dump(dest/'sources.json',meta)
    print('c lambda',v['c'],v['lam'],'params',v['params'])
    x,F,ref,_,ck=train_case(3)
    j,_=expose(x,ck['uid'],'O',5,'W')
    net,oldhead=frozen()
    y,n=infer(net,oldhead,{'zero':init(SEEDS[0])},j,True)
    assert np.array_equal(y['MC'],y['zero'])
    q,_=expose(x,ck['uid'],'O',5,'R')
    side=bounds(q[0])
    verify_net(net)
    chk=[c for row in meta for c in row['checks']]
    tests=dict(maxima={k:max(a[k] for a in chk) for k in ('adjoint','solver','fd','paired_fd','cond')},
         n=len(chk),white_max_abs=0.,perturbations=side,lorentz=lorentz(),historical=old)
    dump(dest/'controls.json',tests)
    print('controls',tests['maxima'],flush=True)
    seal(dest,BASE_FILES,updates=0,teacher_forwards=sum(a['nfe'] for a in meta)+n,seconds=time.time()-t,
         protocol='5e5bd8ac1378fc211b5bd1f139d7db7425ed3cd0',c=v['c'],lam=v['lam'])
    check(dest)
if __name__=='__main__':main()

"""Exact projected-prior and exact joint means with stationary complex cross spectra."""
from pathlib import Path
from scipy.special import logsumexp
import control as ctrl
from fixture import *
from adapter import sha,code,verify,sha_bytes,write_ok,save,tab,TEACHER,verify_net,bsh
import numpy as np
import sys

dest=Path(__file__).resolve().parent/'artifacts'
def action(a,K,solve=True):
    # Batch is on the last axis for a multiple-RHS Hermitian linear solve.
    u=fft(a).transpose(2,1,0)
    z=np.linalg.solve(K,u) if solve else K@u
    return np.fft.irfft(z.transpose(2,1,0),n=a.shape[-1],norm='ortho')

def exact(basis,y,K):
    R=[];V=[];sh=[];dims=[]
    for h in basis:
        H=h.reshape(len(h),-1)
        W=action(h,K).reshape(len(h),-1)
        A=np.eye(len(h))+W@H.T
        assert abs(A-A.T).max()<2e-8
        L=np.linalg.cholesky(A)
        R.append(np.linalg.solve(L,W));V.append(np.linalg.solve(L,H))
        sh.append(np.log(np.diag(L)).sum());dims.append(len(h))
    z=y.reshape(len(y),-1)@np.vstack(R).T
    raw=.5*np.add.reduceat(z*z,np.cumsum(dims)-dims,axis=1)-sh
    w=np.exp(raw-logsumexp(raw,axis=1)[:,None])
    ans=(z*np.repeat(w,dims,axis=1))@np.vstack(V)
    ll=logsumexp(raw,axis=1)-.5*(action(y,K)*y).sum((1,2))-np.log(len(basis))
    return ans.reshape(y.shape),w,ll

def dense():
    rng=np.random.default_rng(274502)
    checks=[]
    for n in [12,18]:
        c=3;m=c*n
        d=np.exp(rng.normal(size=(c,n//2+1))*.65)
        K=spectrum(d,.55)*.65
        bases=[rng.normal(size=(k,c,n))*.27 for k in (1,2,4,5)]
        y=rng.normal(size=(7,c,n))
        covariance=action(np.eye(m).reshape(m,c,n),K,False).reshape(m,m).T
        assert np.max(abs(covariance-covariance.T))<1e-12 and np.linalg.eigvalsh(covariance).min()>0
        direct=action(y,K).reshape(len(y),-1)
        assert abs(direct-np.linalg.solve(covariance,y.reshape(7,-1).T).T).max()<1e-11
        # independent lag formula, checks the sign of complex off-diagonal blocks
        corr=np.fft.irfft(K,n=n,axis=0)
        C=np.array([[corr[(i%n-j%n)%n,i//n,j//n] for j in range(m)] for i in range(m)])
        mu,probs,_=exact(bases,y,K)
        prior=np.array([u.reshape(len(u),-1).T@u.reshape(len(u),-1) for u in bases])
        ms=prior+C
        v=y.reshape(len(y),-1)
        sol=np.linalg.solve(ms,v.T).transpose(2,0,1)
        l=-.5*(np.linalg.slogdet(ms)[1]+(v[:,None,:]*sol).sum(-1))
        r=np.exp(l-logsumexp(l,axis=1)[:,None])
        ref=(r[:,:,None]*np.einsum('kcd,bkd->bkc',prior,sol)).sum(1)
        direction=rng.normal(size=y.shape)
        dot=(action(mu-y,K)*direction).sum((1,2));h=2.e-5
        diff=(exact(bases,y+h*direction,K)[2]-exact(bases,y-h*direction,K)[2])/(2*h)
        e=dict(n=n,cov=float(abs(C-covariance).max()),mean=float(abs(mu.reshape(v.shape)-ref).max()),
              probability=float(abs(r-probs).max()),grad=float(abs(diff-dot).max()))
        assert max(e[x] for x in ('cov','mean','probability'))<1.e-10 and e['grad']<2.e-6,e
        checks.append(e)
    return checks

def predict_all(y,bank,K,sd,net,heads):
    # Exact 1D conditionals have the correct induced prior for each individual coordinate.
    # The original hidden draw is never known. Every posterior normalizes all 36 components.
    arrays=[];single={};maxerr=0.
    for index,(A0,B0,d) in enumerate(views(K)):
        A=A0*sd;B=B0/sd
        Z=np.einsum('ij,bjt->bit',A,y)
        orig=[];colored=[]
        for j in range(3):
            q=[np.einsum('j,kjt->kt',A[j],b) for b in bank]
            r=ctrl.Mix(q,np.full(1025,sd*sd))
            v=r(Z[:,j])
            # Direct general implementation, with a one-sensor block spectrum.
            zz,wt,_=exact([p[:,None] for p in q],Z[:,j:j+1],(sd*sd*d[j])[:,None,None])
            y1=ctrl.Mix(q,sd*sd*d[j])(Z[:,j])
            maxerr=max(maxerr,float(abs(y1-zz[:,0]).max()))
            assert abs(wt.sum(axis=1)-1.).max()<1e-8
            orig.append(v)
            colored.append(y1)
        ZE=np.stack(orig,axis=1);ZC=np.stack(colored,axis=1)
        def back(z):return np.einsum('ij,bjt->bit',B,z.reshape(Z.shape))
        T=Z.reshape(-1,N)
        power=np.tile(d,(len(y),1))
        level=np.full(len(T),sd)
        wp,cp=batched(net,heads,T,level,power)
        wm,cm=batched(net,heads,-T,level,power)
        def replace(sign):
            return heads(sign*T,sign*ZE.reshape(-1,N).astype('f4'),level,power).astype('f4').astype(float)
        actual=back(.5*(wp-wm))
        adjusted=back(.5*(cp-cm))
        substituted=back(.5*(replace(1)-replace(-1)))
        if np.all(d==1):
            assert np.max(abs(ZE-ZC))<1e-9 and np.array_equal(wp,cp)
            assert abs(substituted-back(ZE)).max()<2.e-6
        arrays.append({'MU':actual,'M':adjusted,'V':back(ZC),'MU_star':back(ZE),'M_star':substituted})
        if index==0 and np.max(abs(A-np.eye(3)))<1.e-10:
            single=dict(U=back(wp),BS=back(cp),solo=back(ZC))
    outputs={k:np.mean([a[k] for a in arrays],axis=0) for k in arrays[0]}
    check,n=adapt(net,heads,[(y[0],K)],level=sd)
    assert n==24
    gap=max(np.linalg.norm(check[0][key]-outputs[key][0])/np.linalg.norm(check[0][key]) for key in ('M','MU'))
    # Batching and a second matrix multiply are evaluated in different orders.
    assert gap<2.e-5 and maxerr<1.e-8,(gap,maxerr)
    return dict(**outputs,**single),n+len(y)*24,gap,maxerr

def run(name):
    out=dest/name;ctl=dense()
    nets,heads=models()
    bank,ids=ctrl.bank()
    assert len(bank)==len(ids)==36
    meta=[];results=[];tests=[];cost=0
    W,D,L=train.shapes()
    xp=np.array([unexpected(5000,1,i)[0] for i in range(3)])
    mask=rd.setup(*mech.acquisition()[7:9])['mask']
    idx=np.flatnonzero(mask)
    assert idx.min()>0 and idx.max()<1024
    for db in (0,5):
        sigma=ctrl.SIGMA
        target=sigma**2*2*3*len(idx)*10**(db/10)
        # Expected per-component band power, never per-realization rescaling.
        H=[b*np.sqrt(target/(2*np.sum(abs(fft(b)[:,:,idx])**2))) for b in bank]
        assert max(abs(2*np.sum(abs(fft(b)[:,:,idx])**2)/target-1) for b in H)<1e-10
        rng=np.random.default_rng([274501,db])
        x=np.concatenate([np.einsum('ik,kct->ict',rng.normal(size=(4,len(b))),b) for b in H])
        eps=rng.normal(size=(len(x),4,N))
        for spec,d in [('W',np.tile(W,(3,1))),('Mx',np.stack([D,L,D])),('X',xp),('R',xp)]:
            rho=.55 if spec=='R' else 0.
            sd=sigma*np.sqrt(3*len(idx)/d[:,idx].sum())
            K=sd**2*spectrum(d,rho)
            y=x+sd*draw(d,eps,rho)
            real,r,log=exact(H,y,K)
            arr,bill,gap,maxerr=predict_all(y,H,K,sd,nets,heads)
            cost+=bill
            assert abs(r.sum(axis=1)-1).max()<1.e-8
            if spec=='W':assert np.array_equal(arr['M'],arr['MU'])
            interfaces=dict(design=db,spectrum=spec,clean=sha_bytes(x),obs=sha_bytes(y),cov=sha_bytes(K),ref=sha_bytes(real),
               sd=sd,responsibility=abs(r.sum(axis=1)-1).max(),top=r.max(axis=1).mean(),check=gap,view=maxerr)
            tests.append(interfaces)
            def inner(u,v,metric):
                q=action(u,K) if metric=='score' else u/sd**2
                return (q*v).mean((1,2))
            for metric in ['score','time']:
                def norm(q):return inner(q,q,metric)
                for alg in ['MU','M']:
                    a=arr['V']-real
                    b=arr[alg+'_star']-arr['V']
                    c=arr[alg]-arr[alg+'_star']
                    left=arr[alg]-real
                    items=dict(view=norm(a),adapt=norm(b),replace=norm(c),va=2*inner(a,b,metric),
                                 vr=2*inner(a,c,metric),ar=2*inner(b,c,metric))
                    closure=float(abs(sum(items.values())-norm(left)).max())
                    assert closure<1e-8
                    items.update(exact_input=norm(a+b),actual=norm(left),closure=np.full(len(x),closure))
                    for j in range(len(x)):
                        results.append(dict(db=db,spectrum=spec,method=alg,metric=metric,structure=ids[j//4]['id'],
                                   factor=ids[j//4]['factor'],draw=j%4,**{k:v[j] for k,v in items.items()}))
                for k,z in arr.items():
                    diff=norm(z-real)
                    meta.append(dict(db=db,spectrum=spec,metric=metric,method=k,n=len(diff),mean=diff.mean(),median=np.median(diff)))
            print(db,spec,cost,len(results),gap,maxerr,flush=True)
    assert len(tests)==8 and len(results)==4608
    verify_net(nets)
    from collections import defaultdict
    a=defaultdict(list)
    for r0 in results:
        for tag in [r0['spectrum']]+(['color'] if r0['spectrum']!='W' else []):
            for db in (r0['db'],'both'):
                a[db,tag,r0['metric'],r0['method']].append(r0)
    stats=[]
    for (db,s,k,m),records in a.items():
        stats.append(dict(db=db,spectrum=s,metric=k,method=m,n=len(records),
              **{j:np.mean([u[j] for u in records]) for j in items if j!='closure'},
              worst_closure=max(u['closure'] for u in records)))
    tab(out/'risks.csv',meta);tab(out/'terms.csv',results);tab(out/'components.csv',stats);save(out/'controls.json',dict(dense=ctl,checks=tests))
    write_ok(out,nfe=cost,updates=0,teacher=TEACHER,bs=bsh,prior=sha(ctrl.archive/'artifacts/S00/OK.json'),
        reference=sha(ctrl.root/'control.py'),seed=274501,source=code('orientation.py','heterogeneous/fixture.py',
            'heterogeneous/marginal_noise.py','heterogeneous/directional_oracle.py','heterogeneous/DIRECTIONAL_ORACLE.md'))
if __name__=='__main__':run(sys.argv[1])

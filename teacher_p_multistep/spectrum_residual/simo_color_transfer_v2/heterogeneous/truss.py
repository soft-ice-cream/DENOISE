"""Frozen P1 and M on six modified IPPT sets. Compute references offline, keep only derived quantities."""
from fixture import *
from adapter import (code,verify_net,write_ok,sha,TEACHER,bsh,home,tab,save,read,verify,rows)
import structure_files as sf
from ippt_plscf import stable,mac,pair
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys,os

D=Path(__file__).resolve().parent/'artifacts'
specs=['W','Mx','X','R']
comparisons=[('U','Wjoint'),('U','Wiener'),('U','MU'),('MU','Wjoint'),('M','Wjoint'),('M','Wiener'),('MU','M'),('BS','M')]
def take(case):
    src=D/'modified'
    hashes=read(src/'OK.json')
    assert hashes['source']==sha(Path(sf.__file__)) and all(sha(src/p)==h for p,h in hashes['files'].items())
    a=next(u for u in rows(src/'archive.csv') if u['case']==case)
    reg,meta,s=sf.bundle(case,a['sha256'])
    b=[r for r in rows(src/'files.csv') if r['case']==case]
    for u,v in zip(meta,b,strict=True):
        assert all(str(u[k])==v[k] for k in ['case','source','name','force','acc','file'])
    for q,r in zip(reg,[v for v in rows(src/'unperturbed.csv') if v['case']==case],strict=True):
        assert all(str(q[0][k])==r[k] for k in ['case','point','rep','force','Y','bins','first','last'])
        assert len(q[1])==3 and len(q[3])==261
    assert len(reg)==12
    return reg

def perturb(x,bins,a,b,spec,db,seed):
    W,T,L=train.shapes()
    v=np.random.default_rng([274312,a,b,4401])
    if spec=='W':d=np.ones((3,1025))
    elif spec=='Mx':
        d=np.array([T,L,T] if v.integers(2) else [L,T,L]);d=d[v.permutation(3)]
    elif spec in ('X','R'):d=np.array([unexpected(a,b,i)[0] for i in range(3)])
    else:raise ValueError
    rho=.55 if spec=='R' else 0.
    K=spectrum(d,rho)
    sd=np.sqrt(power(x,bins)*10**(-db/10)/(2*d[:,bins].sum()))
    e=np.random.default_rng([seed,a,b,db]).normal(size=(4,N))
    n=sd*draw(d,e,rho);y=x+n
    known=sd**2*K
    exp=10*np.log10(power(x,bins)/(2*np.trace(known[bins].real,axis1=1,axis2=2).sum()))
    assert abs(exp-db)<1e-10
    rec=dict(seed=seed,expected=exp,sd=sd,band=10*np.log10(power(x,bins)/power(n,bins)),
        full=10*np.log10(np.sum(x*x)/np.sum(n*n)),innovation=sha_bytes(e),Y=sha_bytes(y),K=sha_bytes(known),diagonal=sha_bytes(d))
    if seed!=274401:return (y,known),None,rec
    q=np.random.default_rng([274403,a,b,db]).normal(size=(8,4,N))
    quiet=sd*draw(d,q,rho)
    E=estimate(quiet)
    rec.update(quiet=sha_bytes(quiet),est=sha_bytes(E),rel=np.linalg.norm(E-known)/np.linalg.norm(known))
    return (y,known),(y,E),rec

def score(job):
    info,x,F,bins,other,same,observed,v=job
    obs=[];matches=[]
    for k,w in v.items():
        H=np.fft.rfft(w)[:,bins]/F
        V=stable(H.T[:,:,None],bins*4)
        gain=20*np.log10(np.linalg.norm(x-observed)/np.linalg.norm(x-w))
        for ref,(h,R) in [('same',same),('other',other)]:
            linked=pair(R,V,8);joint=0
            details=dict(info,method=k,ref=ref)
            for j,t in linked.items():
                m=mac(R[j]['shape'],V[t]['shape'])
                joint+=int(m>=.80)
                matches.append(dict(details,target=j,index=t,mac=m,df=abs(R[j]['f']-V[t]['f']),
                    dzpp=100*abs(R[j]['z']-V[t]['z'])))
            obs.append(dict(details,refs=len(R),reported=len(V),joint=joint,matched=len(linked),extra=len(V)-len(linked),
                frf=np.linalg.norm(H-h)/np.linalg.norm(h),wave_gain=gain,hash=sha_bytes(w)))
    return obs,matches

def risks(job):
    info,x,F,bins,K,v=job
    half=np.full(1025,2.);half[0]=half[-1]=1.
    B,L=roots(K)
    # Columns are X-D and B-D. These are never fed back to a model.
    dt=[]
    for k,b in comparisons:
        e=x-v[k];d=v[b]-v[k]
        st=fft(np.array([e,d,e-d]))
        w=np.einsum('fcd,rdf->rfc',B,st)
        Q=(w*half[None,:,None]).reshape(3,-1)@w.reshape(3,-1).conj().T/x.size
        ck=st[:,:,bins]/F[None,None,:]
        norm=(np.trace(K[bins].real,axis1=1,axis2=2)/abs(F)**2).sum()
        Qf=ck.reshape(3,-1)@ck.reshape(3,-1).conj().T/norm
        for typ,mat in [('score',Q.real),('band',Qf.real)]:
            a,z=mat[0,1],mat[1,1]
            left=mat[0,0];right=mat[2,2]
            assert abs(left-right-(2*a-z))<1e-10*(1+abs(left)+abs(right))
            if info['spectrum']=='W' and typ=='score':
                direct=np.mean(e**2)/K[0,0,0].real
                assert abs(direct-left)<1e-10*(1+abs(direct))
            dt.append(dict(info,base=k,other=b,metric=typ,a=a,b=z,base_risk=left,other_risk=right))
    return dt

def process(name):
    u=int(name[1:]);case=sf.CASES[u]
    d=D/name
    reg=take(case)
    src=verify(D/'mtest')
    assert all(sha(home.parents[2]/k)==v for k,v in src['source'].items())
    net,heads=models()
    nfe=0;nfe_extra=0;obs=[];hits=[];expose=[];risk=[];riskexp=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for idx,(p,x,F,binidx,other,same) in enumerate(reg):
            a=3000+u
            log0=dict(case=case,impact=p['impact'],drive=p['point'],rep=p['rep'])
            jobs=[];est=[];meta=[]
            for db in (0,5):
                for spec in specs:
                    key=dict(log0,db=db,spectrum=spec)
                    actual,quiet,noise=perturb(x,binidx,a,idx,spec,db,274401)
                    expose.append(dict(key,**noise))
                    jobs.append(actual);est.append(quiet);meta.append(key)
            waves,n=estimate_all(net,heads,jobs,level=.03);nfe+=n
            calibrated,n=adapt(net,heads,est,level=.03);nfe+=n
            results=[]
            for r,w,ctl,(y,K),(z,E) in zip(meta,waves,calibrated,jobs,est,strict=True):
                w.update(eM=ctl['M'],eMU=ctl['MU'],eWjoint=joint(y,E))
                assert len(w)==12 and np.array_equal(z,y)
                if r['spectrum']=='W':assert np.array_equal(w['U'],w['BS']) and np.array_equal(w['M'],w['MU'])
                if r['spectrum']!='R':assert np.array_equal(w['M'],w['Gdiag'])
                results.append(pool.submit(score,(r,x,F,binidx,other,same,y,w)))
            jobs=[];meta=[]
            for db in (0,5):
                for spec in ('W','R'):
                    for seed in range(274411,274417):
                        key=dict(log0,db=db,spectrum=spec,seed=seed)
                        actual,_,noise=perturb(x,binidx,a,idx,spec,db,seed)
                        riskexp.append(dict(key,**noise))
                        jobs.append(actual);meta.append(key)
            waves,n=estimate_all(net,heads,jobs,level=.03);nfe_extra+=n
            for v in results:
                m,h=v.result();obs.extend(m);hits.extend(h)
            for r,w,(y,K) in zip(meta,waves,jobs,strict=True):risk+=risks((r,x,F,binidx,K,w))
            print('block',name,p['impact'],nfe,nfe_extra,flush=True)
    verify_net(net)
    assert len(expose)==12*8 and len(riskexp)==12*24 and len(risk)==len(riskexp)*2*len(comparisons)
    assert len(obs)==len(expose)*12*2 and np.isfinite([[row['frf'],row['wave_gain']] for row in obs]).all()
    for base,what in zip(('exposure','risk_inputs','risk','trials','hits'),(expose,riskexp,risk,obs,hits)):tab(d/(base+'.csv'),what)
    write_ok(d,nfe=nfe+nfe_extra,primary=nfe,auxiliary=nfe_extra,updates=0,teacher=TEACHER,bs=bsh,case=case,
        source=code('orientation.py','heterogeneous/PROTOCOL.md','heterogeneous/marginal_noise.py','heterogeneous/fixture.py',
                'heterogeneous/structure_files.py','heterogeneous/MODIFIED.md','heterogeneous/WHITE_RESIDUAL.md','heterogeneous/truss.py',
                '../../../scripts/ippt_plscf.py','../../../scripts/ippt_audit.py'),
        acquisition=sha(D/'modified'/'OK.json'),runner=sha(D/'mtest'/'OK.json'))
if __name__=='__main__':process(sys.argv[1])

"""Scheduled once for each of the twelve disjoint structure blocks."""
from ema_metrics import *
from ema_views import sparse_predict,wpool_loo,sparse_views
from concurrent.futures import ProcessPoolExecutor
import time
def series(t,db,sp,y,K):
    # Nominal force and fixed absolute noise level; exact H1-equivalent
    # waveform in units of the first force. Seeds match contaminate at rep=0.
    i,j=t['meta']['id'],t['meta']['drive']
    rng=np.random.default_rng([INNOV+2,i,j])
    amps=np.r_[1.,rng.uniform(.8,1.2,19)]
    c=len(y)
    d=np.moveaxis(np.diagonal(K.real,axis1=1,axis2=2),0,1)
    e=np.array([np.random.default_rng([INNOV,i,j,db,rep]).standard_normal((c+1,N)) for rep in range(20)])
    obs=amps[:,None,None]*t['x']+draw(d,e,.55 if sp=='R' else 0.)
    np.testing.assert_allclose(obs[0],y,rtol=1e-10,atol=1.e-9)
    obs[0]=y
    den=np.cumsum(amps**2)
    result=np.cumsum(obs*amps[:,None,None],axis=0)/den[:,None,None]
    return {('raw',k):result[k-1] for k in (1,2,3,5,10,20)},amps,obs[1],sha_bytes(e)

def metrics(t,block,db,sp):
    summary=[];poles=[]
    for (name,n),y in block.items():
        a,b=score(t,y,sp,db,name,n)
        summary.append(a);poles+=b
    return summary,poles

def run(tag):
    out=dest/tag
    part=int(tag[1:]);assert 0<=part<12
    prior=verify(dest/'emacheck')
    src=code('orientation.py','heterogeneous/fixture.py','heterogeneous/marginal_noise.py',
             'heterogeneous/ema_physics.py','heterogeneous/ema_metrics.py','heterogeneous/ema_views.py',
             'heterogeneous/ema_run.py','heterogeneous/ARRAY_DESIGN.md')
    assert all(prior['source'][k]==h for k,h in src.items() if k in prior['source'])
    net,heads=models()
    summary=[];poles=[];ledger=[];audits=[];drive_data={};nfe=0;sec=time.time()
    with ProcessPoolExecutor(max_workers=2) as workers:
        for i in range(4*part,4*part+4):
            geom=structure(i)
            for j in (0,1):
                t=simulate(geom,j)
                pending=[workers.submit(metrics,t,{('clean',1):t['x']},'native',-1)]
                audits.append(t['audit'])
                xy=geom['loc']
                if not part:
                    k=f'p{i}q{j}_'
                    drive_data[k+'xyz']=xy
                    drive_data[k+'poles']=geom['p']
                    drive_data[k+'K']=t['coef']
                    drive_data[k+'force']=t['info']['spectrum']
                    drive_data[k+'bins']=t['bins']
                    drive_data[k+'clean']=t['x']
                for db in (0,5):
                    for sp in SPECS:
                        (y,K),log=contaminate(t,db,sp)
                        bank,amps,y2,noise_hash=series(t,db,sp,y,K)
                        a,n=adapt(net,heads,[(y,K),(y2,K)],.03);nfe+=n
                        log.update(innovation20=noise_hash,amps=sha_bytes(amps),second=sha_bytes(y2))
                        for key in ('MU','M'):
                            bank[key,1]=a[0][key]
                            bank[key,2]=(a[0][key]+amps[1]*a[1][key])/(1+amps[1]**2)
                        for key,fun in [('Wjoint',joint),('Wpool',wpool_loo)]:
                            bank[key,1]=fun(y,K)
                            bank[key,2]=(bank[key,1]+amps[1]*fun(y2,K))/(1+amps[1]**2)
                        if sp=='W':
                            assert all(np.array_equal(q['M'],q['MU']) for q in a)
                            b=dict(S=a[0]['M'],SU=a[0]['MU'])
                        else:
                            b,n=sparse_predict(net,heads,y,K,.03);nfe+=n
                        for key,v in b.items():bank[key,1]=v
                        assert len(bank)==16 and all(np.isfinite(h).all() for h in bank.values())
                        if not part and sp=='R' and db==0:
                            for (name,count),v in bank.items():
                                if count==1:drive_data[k+name]=v
                        log.update({key:sha_bytes(v) for (key,n),v in bank.items() if n==1})
                        ledger.append(log)
                        pending.append(workers.submit(metrics,t,bank,db,sp))
                        if len(pending)>=4:
                            s,r=pending.pop(0).result();summary.extend(s);poles.extend(r)
                for job in pending:
                    s,r=job.result();summary+=s;poles+=r
                print(i,j,'NFE',nfe,'scores',len(summary),'elapsed',round(time.time()-sec,2),flush=True)
    verify_net(net)
    assert len(summary)==8*(1+8*16) and len(ledger)==64 and nfe==4*(17+25)*8*(2*8+6)
    assert len(poles)==4*(4+11)*(1+8*16)
    tab(out/'metrics.csv',summary);tab(out/'poles.csv',poles);tab(out/'data.csv',audits);tab(out/'exposure.csv',ledger)
    if drive_data:np.savez_compressed(out/'cases.npz',**drive_data)
    write_ok(out,source=src,pre=sha(dest/'emacheck/OK.json'),updates=0,teacher=TEACHER,bs=bsh,nfe=nfe,
        structures=4,geometry=GEOM,noise=INNOV,observations=len(ledger),scores=len(summary),goals=len(poles))
if __name__=='__main__':run(sys.argv[1])

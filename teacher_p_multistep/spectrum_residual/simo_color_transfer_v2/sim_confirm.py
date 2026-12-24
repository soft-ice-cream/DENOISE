"""Locked low-SNR multi-sensor validation, identities held out from development."""
from rho_estimator import *
from crio import assess_all,noise_domain
from views import new_panel,check_ids
import sim,sys

def confirm(tag):
    dest=data/tag
    q=int(tag[1:])
    N0=8*q
    net,bs=models()
    for k in ['devsummary','riskstats','devlab','risklab']:verify(data/k)
    x,ps,ix=new_panel(N0,N0+8,274102)
    check_ids(ps,read(data/'devsummary/parents.json'))
    save(dest/'parents.json',ps)
    ids=[np.arange(i,j) for i,j in zip(ix,ix[1:])]
    M=[simweight()]*len(ids)
    bill=0;exposure=[];digests=[];probes=[];records=[];jitter=[]
    example=[ids[i] for i in [0,8,16,24]]
    ie=np.concatenate(example)
    album={'clean':x[ie],'bounds':np.cumsum([0]+[len(ii) for ii in example]),'force':mech.acquisition()[9]}
    for db in (0,5):
        for spec,d in zip('WDL',train.shapes()):
            y,s,log=sim.views(ps,ix,x,274112,db,d)
            exposure.extend(dict(r,spectrum=spec) for r in log)
            z,b=predict(net,bs,y,s,d,ids,keep=['raw','U','BS','WB','WU','CE4','Wiener','Wjoint'])
            v,t,cost=estimate(net,bs,y,s,d,ids,M,[274135,q,db])
            assert all(np.array_equal(z[k],v[k]) for k in ('U','BS','WB'))
            if spec=='W':
                assert all(np.array_equal(z['U'],z[k]) for k in ('BS','CE4'))
                assert np.array_equal(z['WB'],z['WU'])
            bill+=b+cost
            z.update(S=v['S'],H=v['H'])
            validate(t,ids,M,s,d,x,v)
            for m,w in z.items():
                digests.append(dict(spectrum=spec,rep=db,method=m,digest=sha_bytes(w)))
                if not q:album[spec+str(db)+'_'+m]=w[ie]
            for row,ii,p in zip(t,ids,ps):
                probes.append(dict(id=p['id'],st=p['stratum'],spectrum=spec,rep=db,**row))
                obs=dict(clean=x[ii],sd=s[ii[0]],active=noise_domain(s)[ii[0]],rep=db,
                         waves={(spec,k):a[ii] for k,a in z.items()})
                records.append((p,obs))
                if q<4 and spec in 'DL':
                    perturb=np.random.default_rng([274139,p['stratum'],p['draw'],db]).standard_normal(x[ii].shape)
                    perturb/=np.linalg.norm(perturb)
                    js={(spec,k):z[k][ii]+1e-6*perturb*np.linalg.norm(z[k][ii]) for k in ('BS','S')}
                    jitter.append((p,dict(obs,waves=js)))
            print(tag,db,spec,bill,flush=True)
    if q==0:np.savez_compressed(dest/'examples.npz',**album)
    rec=assess_all(dest,records)
    if jitter:
        f=dest/'stability';f.mkdir()
        extra=assess_all(f,jitter)
        tab(dest/'jitter.csv',extra)
        # Include nested digests as well as the flat comparison table.
        save(dest/'stability.json',{p.name:sha(p) for p in f.iterdir()})
    assert len(rec)==1920 and len(probes)==192
    verify_net(net)
    tab(dest/'digests.csv',digests);tab(dest/'exposure.csv',exposure);tab(dest/'choices.csv',probes)
    write_ok(dest,updates=0,nfe=bill,teacher=TEACHER,bs=bsh,parents=len(ps),seed=274112,split=274102,
        probe_seed=274135,check_seed=274139,code=code('sim.py','sim_confirm.py','rho_estimator.py','CONFIRM.md','RISK.md'),
        replay_equal=True,cpu=torch.backends.cpu.get_cpu_capability(),numpy=np.__version__,torch=torch.__version__)
if __name__=='__main__':confirm(sys.argv[1])

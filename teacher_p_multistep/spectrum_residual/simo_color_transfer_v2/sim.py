"""New multi-output mechanisms, noise budgets and unchanged complex FRF readout."""
from adapter import *
from crio import assess_all,noise_domain,sys
from views import new_panel,check_ids
import reader as rd

def views(ps,ix,X,seed,db,d,band=True,noise=None):
    bins=np.flatnonzero(rd.setup(*mech.acquisition()[7:9])['mask'])
    q=2*d[bins].sum()/N
    def energy(w):return 2*np.sum(abs(fft(w)[:,bins])**2)
    yy=[];ss=[];log=[]
    for i,p in enumerate(ps):
        a,b=ix[i:i+2]
        x=X[a:b]
        e=np.random.default_rng([seed,p['stratum'],p['draw'],db]).standard_normal(x.shape) if noise is None else noise[a:b]
        full=np.sum(x**2)
        frac=energy(x)/full
        sig=np.sqrt(full/x.size)*10**(-db/20)*(np.sqrt(frac/q) if band else 1.)
        v=sig*filt(e,np.sqrt(d))
        obs=x+v
        yy.append(obs)
        ss+=[sig]*len(x)
        log.append(dict(id=p['id'],rep=db,sd=sig,power_fraction=frac,noise_fraction=q,
                expected_band=db if band else db+10*np.log10(frac/q),
                band=10*np.log10(energy(x)/energy(v)),full=10*np.log10(full/np.sum(v**2)),
                innovation=sha_bytes(e),observation=sha_bytes(obs)))
    return np.vstack(yy),np.array(ss),log

def simulate(tag,split,seed,n,keep=None,extra=None,brands='WDL',band=True,details=False):
    dest=data/tag;net,bs=models();a=int(tag[1:])*n
    x,ps,ix=new_panel(a,a+n,split)
    ids=[np.arange(i,j) for i,j in zip(ix,ix[1:])]
    assert len(ids)==4*n
    save(dest/'parents.json',ps)
    cases=[];log=[];digest=[];bill=0
    for db in (0,5):
        arms={}
        for name,d in (brands.items() if isinstance(brands,dict) else zip('WDL',train.shapes())):
            if name not in brands:continue
            y,s,ex=views(ps,ix,x,seed,db,d,band)
            log.extend([dict(r,spectrum=name) for r in ex])
            z,cost=predict(net,bs,y,s,d,ids,keep=keep,extra=extra)
            bill+=cost
            for k,v in z.items():digest.append(dict(db=db,spectrum=name,method=k,hash=sha_bytes(v)))
            arms.update({(name,k):v for k,v in z.items()})
            print(tag,db,name,len(z),bill,flush=True)
        for p,ii in zip(ps,ids):
            cases.append((p,dict(clean=x[ii],sd=s[ii[0]],active=noise_domain(s)[ii[0]],
                waves={k:v[ii] for k,v in arms.items()},rep=db)))
    rec=assess_all(dest,cases)
    # assess_all has a shared noise field per case. In-band exposure differs by color.
    fixes={(r['id'],r['rep'],r['spectrum']):r['sd'] for r in log}
    for r in rec:
        r['sigma']=fixes[r['id'],r['rep'],r['spectrum']]
        r['active']=int(noise_domain(np.array([r['sigma']]))[0])
    tab(dest/'records.csv',rec)
    assert len(rec)==len(ps)*2*len(arms)
    assert all(np.isfinite([r['shape_f1'],r['snr'],r['frf']]).all() for r in rec)
    tab(dest/'exposure.csv',log);tab(dest/'digests.csv',digest)
    verify_net(net)
    write_ok(dest,nfe=bill,updates=0,teacher=TEACHER,bs=bsh,seed=seed,split=split,parents=len(ps),
        band=band,code=code('sim.py',*details) if details else code('sim.py'))
if __name__=='__main__':simulate(sys.argv[1],274101,274111,6)

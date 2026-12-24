"""Measured multi-output comparison. Controls differ only in response preprocessing."""
from adapter import *
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import injection as lab
import sys,json

def summary(records):
    groups=defaultdict(list)
    for r in records:
        for n in [r['spectrum']]+(['color'] if r['spectrum'] in 'DL' else []):
            for db in (r['snr'],'both'):
                groups[(r['site'],r['design'],n,db,r['arm'],r['ref'])].append(r)
    ret=[]
    for (site,design,spec,db,m,ref),g in groups.items():
        c={a:sum(int(t[a]) for t in g) for a in ('n','reported','hits','extras','joint')}
        denom=c['n']+c['reported']
        params=[q for z in g for q in json.loads(z['params'])]
        r=dict(site=site,design=design,spectrum=spec,db=db,method=m,ref=ref,cases=len(g),**c,
            f1=2*c['hits']/denom if denom else None,joint_f1=2*c['joint']/denom if denom else None,
            extra=c['extras']/len(g),frf=np.mean([float(a['frf']) for a in g]),
            wave_gain=np.mean([float(a['wave_gain']) for a in g]))
        for j,k in enumerate(['df','dzpp','mac'],1):r[k]=np.mean([q[j] for q in params]) if params else None
        ret.append(r)
    return ret

def to_pol(inx):
    name,pan,w,rep,db,method,spec,design,original,y=inx
    rec=lab.compare(name,pan,w,rep,db,method)
    for r,(_,f,F,I,idx,ref) in zip(rec,[p for p in pan for _ in p[5]],strict=True):
        gain=20*np.log10(np.linalg.norm(y[I]-original[I])/np.linalg.norm(w[I]-original[I]))
        r.update(wave_gain=gain,spectrum=spec,design=design)
    return rec

def get_data(name):
    q=verify(data/'inventory')
    x,g=lab.panels(name)
    force=(lab.old.get('ippt/predict','lab.npz','manifest.json','hash') if name=='IPPT' else lab.old.get('mandi/pilot'))[0]['force'].reshape(-1,N)
    if name=='MANDI':force=np.repeat(force,12,axis=0)
    assert all(q['prior'][k]==v for k,v in lab.old.files.items())
    return x,force,g

def noisy(X,pan,db,d,design,z):
    sd=X.std(1)*10**(-db/20)
    eta=filt(z,np.sqrt(d))
    expose=[]
    for group,f,F,I,bins,refs in pan:
        assert np.all((bins>0)&(bins<N//2))
        power=np.sum((X[I]-X[I].mean(1,keepdims=True))**2)
        def energy(x):return 2*np.sum(abs(fft(x)[:,bins])**2)
        frac=energy(X[I])/power
        q=2*d[bins].sum()/N
        if design=='band':sd[I]*=np.sqrt(frac/q)
        add=sd[I,None]*eta[I]
        expected=10*np.log10(power*frac/(N*q*np.sum(sd[I]**2)))
        assert abs(expected-(db if design=='band' else db+10*np.log10(frac/q)))<1e-8
        expose.append(dict(group=group,signal_fraction=frac,noise_fraction=q,
             expected_band=expected,band=10*np.log10(energy(X[I])/energy(add)),
             full=10*np.log10(power/np.sum(add**2)),sd_min=min(sd[I]),sd_max=max(sd[I]),
             innovation=sha_bytes(z[I]),input=sha_bytes(X[I]+add)))
    return X+sd[:,None]*eta,sd,expose

def run(tag,name='MANDI',seed=274121,reps=(0,1),designs=('band','full'),keep=None,extra=None,
        source=None,loader=get_data,album=False,custom=None):
    dest=data/tag
    net,bs=models()
    X,force,g=loader(name)
    assert len(X)%3==0 and X.shape==force.shape and X.shape[1]==N
    pan=lab.prepare(name,X,g)
    ids=[q[3] for q in pan]
    counts=0;tr=[];idsum=[];log=[];base=[];ex={}
    if album:ex.update(y0=X[ids[0]],force=force[ids[0][0]],bins=pan[0][4],group=pan[0][0])
    for group,f,F,I,bins,refs in pan:
        same=refs[0][1];other=refs[1][1]
        a,b=[r[2] for r in refs]
        paired=lab.pair(b,a,8 if name=='IPPT' else .5)
        good=sum(lab.mac(b[i]['shape'],a[j]['shape'])>=.8 for i,j in paired.items())
        base.append(dict(group=group,same=len(a),other=len(b),freq=len(paired),joint=good,
            frf=np.linalg.norm(same-other)/np.linalg.norm(other),measured=sha_bytes(X[I]),force=sha_bytes(F),channels=len(I)))
    tab(dest/'unperturbed.csv',base)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for rep in reps:
            z=np.random.default_rng([seed,rep]).standard_normal(X.shape)
            for design in designs:
                for db in (0,5):
                    for spec,d in zip('WDL',train.shapes()):
                        y,s,t=noisy(X,pan,db,d,design,z)
                        log.extend(dict(r,db=db,rep=rep,design=design,spectrum=spec) for r in t)
                        if custom:
                            waves,n=custom(net,bs,y,s,d,ids,force,keep)
                        else:
                            waves,n=predict(net,bs,y,s,d,ids,force,.03,keep,extra)
                        counts+=n
                        if album and rep==min(reps) and design=='band':
                            ex.update({f'{spec}{db}_{m}':v[ids[0]].astype('f4') for m,v in waves.items()})
                        for m,v in waves.items():
                            idsum.append(dict(method=m,rep=rep,db=db,spectrum=spec,design=design,wave=sha_bytes(v)))
                        jobs=[(name,pan,w,rep,db,m,spec,design,X,y) for m,w in waves.items()]
                        for rec in pool.map(to_pol,jobs):tr.extend(rec)
                        print(tag,rep,design,db,spec,len(waves),counts,len(tr),flush=True)
    if album:np.savez_compressed(dest/'examples.npz',**ex)
    assert len(tr)==2*len(pan)*len(idsum)
    assert all(np.isfinite([r['frf'],r['wave_gain']]).all() for r in tr)
    verify_net(net)
    tab(dest/'exposure.csv',log);tab(dest/'trials.csv',tr);tab(dest/'digests.csv',idsum)
    tab(dest/'summary.csv',summary(tr))
    write_ok(dest,nfe=counts,seed=seed,streams=list(reps),site=name,records=len(tr),teacher=TEACHER,updates=0,bs=bsh,
        source=code('measured.py','../p1_white_simo_v1/injection.py','../p1_simo_validation_v1/field.py',
                      '../../../scripts/ippt_plscf.py',*(source or [])),inventory=sha(data/'inventory/OK.json'))
if __name__=='__main__':run(sys.argv[1])

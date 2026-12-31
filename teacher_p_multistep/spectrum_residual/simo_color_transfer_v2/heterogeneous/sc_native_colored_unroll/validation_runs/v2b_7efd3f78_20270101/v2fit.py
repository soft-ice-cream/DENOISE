"""Two paired extension conditions, 76 unique fits per exposure, no reference fitting."""
from v2kit import *
import importlib.util
import torch

sys.path.insert(1,str(P))
from v3_channel import Restricted,ch,eb,single
import eth_noise
MODEL=None


def models():
    global MODEL
    if MODEL is None:
        thread_setup()
        MODEL=Restricted()
    return MODEL


@torch.inference_mode()
def denoise(y,s):
    y,s=ch.validate(y,s)
    m=models()
    out={k:y.copy() for k in ARM}
    g=np.zeros(len(y))
    for n in range(len(y)):
        u,v=y[n:n+1],s[n:n+1]
        if v.max()<=0:
            continue
        a=eb.gamma_calib(u,v).item()
        g[n]=a
        out['Wsingle'][n]=ch._wiener(u,v)[0]
        out['SC-Tune.s0'][n]=m.tune0(u,v)[0]
        if a>0:
            k=a*v
            w=ch._wiener(u,k) if a!=1 else out['Wsingle'][n:n+1]
            out['W-EBP'][n]=single.protect(u,k,w)[0]
        for j in (0,1):
            z,ga=m.eb(j,u,v)
            need(ga.item()==a,'EB replica')
            out['B11.s'+str(j)][n]=z[0]
        m.count['Wsingle_rows']+=1
        m.count['extra_Wiener']+=int(0<a<1)
        m.count['WE_P_active']+=int(a>0)
    need(all(np.isfinite(v).all() for v in out.values()) and np.all((g>=0)&(g<=1)),'channel output')
    return out,g


def proof():
    rng=np.random.default_rng(298021)
    y=rng.normal(size=(4,2048))
    s=np.tile(np.array([.01,4.,1.,0.])[:,None],(1,1025))
    y[2]=0.
    y[2,0]=1.
    y[3,0]=-0.
    a,g=denoise(y,s)
    need(g[0]==1 and 0<g[1]<1 and np.all(g[2:]==0),'calibration test')
    rev=[2,0,3,1]
    x,g1=denoise(y[rev],s[rev])
    neg,_=denoise(-y,s)
    one,_=denoise(y[:1],s[:1])
    other,_=denoise(y*np.array([1,3,-6,7])[:,None],s*np.array([1,11,3,7])[:,None])
    zero,_=denoise(y,s*0)
    scale,_=denoise(-3.7*y,3.7**2*s)
    need(np.array_equal(g1[np.argsort(rev)],g),'independent EB')
    detail={}
    for k,z in a.items():
        need(z.tobytes()==x[k][np.argsort(rev)].tobytes() and
             z[:1].tobytes()==one[k].tobytes()==other[k][:1].tobytes() and
             np.array_equal(neg[k],-z) and zero[k].tobytes()==y.tobytes(),'invariance',k)
        if k in ('W-EBP','B11.s0','B11.s1'):
            need(z[2:].tobytes()==y[2:].tobytes(),'EB bypass',k)
        err=np.linalg.norm(scale[k]/(-3.7)-z)/np.linalg.norm(z)
        need(err<1.e-5,'scale',k,err)
        detail[k]=dict(hash=sha_array(z),scale=float(err),odd=0,neighbor=0,zero=0,single=0)
    from threadpoolctl import threadpool_info
    limits=sorted([int(lib['num_threads']) for lib in threadpool_info()])
    need(limits and all(n==1 for n in limits),'thread limits')
    # A numerical pilot independent of the fit budget. Test identical transform,
    # H1 and scalar complex geometry across the serial and spawned processes.
    sample=rng.normal(size=(2,7,2048))
    f0,band=ref.fft(sample,d.ALPHA)
    h1=ref.h1(band[:,:6],band[:,6])
    ph,am,rel_strength=ratio(h1[:,:5].T,h1[:,5:10].T)
    need(all(np.isfinite(t).all() for t in (h1,ph,am,rel_strength)),'readout proof')
    return dict(methods=detail,gamma=g.tolist(),threads=torch.get_num_threads(),libraries=limits,
              spectrum_and_geometry=d.fingerprint(f0,h1,ph,am,rel_strength),counts=dict(models().count))


def observe(idx):
    code,j,i=UNITS[idx]
    need(idx in NEW and eth_noise.SEED==d.SEEDS[1],'input namespace')
    sp,db=CONDITIONS[code]
    raw=ref.group(i)[0][:8]
    seed=FRESH[j-1]
    spec=importlib.util.spec_from_file_location('fresh_impact_noise',ETH/'eth_noise.py')
    src=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(src)
    src.SEED=seed
    y,s,log=src.expose(raw,i,0,sp,db)
    need(eth_noise.SEED==d.SEEDS[1] and np.array_equal(raw[:,6],y[:,6]) and
         log['max_db_error']<1e-10 and sum(log['counts'].values())==48 and
         np.isfinite(y).all() and np.isfinite(s).all() and s.min()>0,'L4',idx)
    raw,y=raw[:,:,:2048],y[:,:,:2048]
    prior=read(V1C/'fits'/f'T{i:02}_fresh{j}.index.json')['details']['audit']
    need(d.fingerprint(raw[:,6])==prior['hammer_hash'] and d.fingerprint(raw)==prior['native_data_hash']
         and d.fingerprint(y,s)!=prior['observed_and_psd_hash'],'paired native observations')
    return raw,y,s,dict(condition=code,realization=j,test=i,layout=layout(i),seed=seed,kind=sp,db=db,
         observation_and_psd=d.fingerprint(y,s),native=d.fingerprint(raw),force=d.fingerprint(raw[:,6]),
         error=float(log['max_db_error']))


def run_one(idx):
    tic=time.monotonic()
    raw,y,s,metadata=observe(idx)
    m=models()
    before=m.count.copy()
    out,gamma=denoise(y[:,:6].reshape(-1,2048),s.reshape(-1,1025))
    usage=m.count-before
    need(usage['Wsingle_rows']==48 and usage['C_rows']==usage['Tune0_rows']==96 and
         usage['eb_rows']==96,'network calls',usage)
    f,Y=ref.fft(raw,d.ALPHA)
    held=np.stack([ref.h1(y0[None,:6],y0[None,6]) for y0 in Y])
    p=V1C/'fits'/f"T{metadata['test']:02}_fresh{metadata['realization']}.npz"
    old=reads(p,['f','held'])
    need(np.array_equal(f,old['f']) and np.array_equal(held,old['held']),'LOH roles')
    spec={k:ref.fft(v.reshape(8,6,2048),d.ALPHA)[1] for k,v in out.items()}
    ref.CALLS.clear()
    H1s=[]
    modes0=[[],[]]
    fits=[[],[]]
    for k,hits in FIT:
        ids=list(hits)
        need((len(ids)==1 and k in ARM) or (len(ids)==2 and k=='Raw'),'K budget')
        h=ref.h1(spec[k][ids],Y[ids,6])
        H1s.append(h)
        solutions=ref.identify(h,f,d.ALPHA,gates=GATES)
        for j,gate_id in enumerate(GATES):
            roots,fit=solutions[gate_id]
            need(all(r['orders']>=gate_id and np.isfinite(r['shape']).all() for r in roots),'roots')
            modes0[j].append(ref.serial(roots))
            fits[j].append(fit)
    need(ref.CALLS['pLSCF']==76 and ref.CALLS['LSFD']==152,'regular budget')
    data=dict(f=f,H=np.array(H1s),fit=np.array(fits),held=held,gamma=gamma)
    need(all(np.isfinite(v).all() for v in data.values()),'finite modal outputs')
    p=CACHE/'fits'/key(idx)
    save(p.with_suffix('.json'),modes0)
    npz(p.with_suffix('.npz'),**data)
    return commit_shard('fits',idx,[p.with_suffix('.json'),p.with_suffix('.npz')],seconds=time.monotonic()-tic,
        input=metadata,net=dict(usage),pLSCF=ref.CALLS['pLSCF'],LSFD=ref.CALLS['LSFD'],K1=48,K2_Raw=28,
        gamma_median=float(np.median(gamma)),gamma_zero=int((gamma==0).sum()),gamma_one=int((gamma==1).sum()))


def admit():
    tic=time.monotonic()
    need(not (A/'snapshot.json').exists(),'one registration')
    z=pin()
    save(A/'provenance.json',z)
    rec=validate_sources()
    save(A/'inputs.json',rec)
    roles=role_check()
    code=['v2kit.py','v2fit.py','v2readout.py','v2score.py','inputs.json','provenance.json']
    deps=[HOME/'phasekit.py',P/'v3_channel.py',P/'boundary.py',V/'geometry.py',V/'d431.py',V/'channel.py',
          V/'primary.csv',V/'results/fits.json',ETH/'eth_ref_check.py',ETH/'eth_noise.py',ETH/'eth_models.py',
          ETH/'eth_score.py',PLAN/'protocol.json',PLAN/'design/eth_splits.csv',ROAD/'budget.csv']
    save(A/'snapshot.json',dict(**SCOPE,stage='V2b/V2c',code={k:sha(A/k) for k in code},
         dependencies={rel(p):sha(p) for p in deps},registration_seconds=time.monotonic()-tic,
         protocol_files={rel(k):sha(k) for k in [PLAN/'DECISIONS.md',PLAN/'METHODS.md',ROAD/'ROADMAP.md']},
         conditions=CONDITIONS,old_fresh_seeds=list(d.SEEDS[2:]),new_paired_seeds=FRESH,
         standard_normal_key='[new_seed, test, physical_hit_1_based, 2] shared across both new conditions',
         spectral_key='[new_seed, test, physical_hit_1_based, 1]',spectrum_estimator='L4 single.scalar',
         arms_K1=ARM,arms_K2=['Raw'],primary='B11.s0',endpoint='outZ',gates=GATES,windows=WIN,roles=roles,
         count=COUNT,anchor='V1 cached fresh1..4, no re-identification',
         diagnostic=dict(names=HYB,source_poles='B11.s0 same hit and gate',main_decision=False),
         bootstrap=dict(seed=298021,draws=4000,unit='16 layouts',family=['W5.f1','W5.loh','H10.f1','H10.loh'],
                        sd_ddof=1,statistic='max absolute standardized centered paired deviation'),
         registered_checks=['4 realizations','worst per endpoint','16 delete-one layouts','exact8 28 Tests',
                            'exclude Test 9 15 26','exclude L05 L08 L13','first and last 16 Tests'],
         time_blocks=['fit pair both 1..4','fit pair both 5..8','held 1..4','held 5..8',
                      'fit first half held second','fit second half held first','both fit hits before held',
                      'both fit hits after held'],
         rare_modes='Use original support, never fill absent ratios or restore rejected poles'))
    print('input hashes and roles',roles)


def preflight():
    lock()
    start=time.monotonic()
    a=proof()
    with mp.get_context('spawn').Pool(1) as pool:
        r=pool.apply(proof)
    need(a==r and a['threads']==1,'serial/parallel')
    j=NEW[0]
    p=lookup('fits',j) or run_one(j)
    need(lookup('fits',j)==p,'pilot cache')
    save(A/'flightcheck.json',dict(**SCOPE,passed=True,serial_parallel_bytes=True,serial=a,replicates=2,
          reused_pilot=p,snapshot=sha(A/'snapshot.json'),elapsed=time.monotonic()-start,roles=role_check()))
    print('preflight, seconds per first 76 fits',p['seconds'])


def run():
    s=lock()
    fc=read(A/'flightcheck.json')
    need(fc['passed'] and fc['snapshot']==sha(A/'snapshot.json') and fc['reused_pilot']==lookup('fits',NEW[0]),
         'fit prerequisite')
    r=run_shards('fits',run_one,NEW,8)
    totals={k:sum(q[k] for q in r) for k in ('K1','K2_Raw','pLSCF','LSFD')}
    need(totals==dict(K1=12288,K2_Raw=7168,pLSCF=19456,LSFD=38912),'fit totals',totals)
    need(len({v['input']['observation_and_psd'] for v in r})==256,'condition uniqueness')
    groups={}
    for q in r:
        v=q['input']
        groups.setdefault((v['test'],v['realization']),[]).append(v)
    need(len(groups)==128 and all(len(t)==2 and {v['condition'] for v in t}=={'W5','H10'}
        and len({(v['native'],v['force'],v['seed']) for v in t})==1 for t in groups.values()),'paired keys')
    costs=Counter()
    for q in r:
        costs.update(q['net'])
    table(A/'input_checks.csv',[dict(**q['input'],**{k:q[k] for k in ('pLSCF','LSFD','seconds',
                       'gamma_median','gamma_zero','gamma_one')}) for q in r])
    save(A/'fits.json',dict(**SCOPE,**totals,cost=dict(costs),shards=r,passed=True))
    print('regular fits',totals,costs)


if __name__=='__main__':
    cmd=sys.argv[1]
    gate('V2.'+cmd,{'admit':admit,'pre':preflight,'fits':run}[cmd])

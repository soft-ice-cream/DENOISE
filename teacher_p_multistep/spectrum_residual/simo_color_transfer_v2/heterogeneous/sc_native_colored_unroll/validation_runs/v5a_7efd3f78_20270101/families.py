"""V5a prospective population. No model scoring or inference in the design."""
from phasekit import *
from admit import SEED,ID_FIELDS,inventory
import numpy as np
import runtime
b=runtime.backend()
import mfdata as m
from ippt_plscf import mac

N=128
CELLS=(2,3,2,3,6,7,6,7)
SPECTRA=('W','Mx','X')
ARMS=('Raw','Wsingle','SC-Tune.s0','SC-Tune.s1','B01.s0','B01.s1','B11.s0','B11.s1','Init-EBP')
METHODS=dict(Wsingle='Wsingle',Raw='Raw',**{f'{k}.s{j}':f'{v}-s{j}'
        for k,v in [('B01','B2-TimeOnly+Protect'),('B11','B2-TimeOnly+EB+Protect'),
                    ('SC-Tune','SC-Tune')] for j in (0,1)})
STATES=('present','removed','pure_noise')
FREQ=m.p.hz
TOL=8.
BINS=m.p.bins


def member(index):
    # A separate force ID per excitation cluster. Only parameters can affect eligibility.
    cl,cell=divmod(index,8)
    code=CELLS[cell]
    force_id=int(np.random.default_rng([SEED,1,cl]).integers(100000000,149999999))
    stream=np.random.default_rng([SEED,2,cl,cell])
    for n in range(1,500001):
        gid=int(stream.integers(150000000,249999999))
        G=m.p.structure(gid,code)
        info,p,coeff,vec,truth=G
        if truth[0]['z']<.015:
            continue
        targets=[]
        for i,v in enumerate(truth):
            if not (v['weak'] and -22<=v['db']<=-15 and 500<=v['f']<=980
                    and bool(v['near'])==(cell>=4)):
                continue
            gap,j=min((abs(v['f']-r['f']),j) for j,r in enumerate(truth) if j!=i)
            similarity=mac(v['shape'],truth[j]['shape'])
            if (cell>=4 and not (14<=gap<=18.2 and similarity<=.4)) or (cell<4 and gap<72):
                continue
            targets.append((i,gap,similarity))
        if targets:
            i,gap,sim=targets[0]
            return dict(parent=index,cluster=cl,cell=cell,kind='isolated' if cell<4 else 'near',
                force_id=force_id,group=gid,generator_cell=code,uid=info['id'],
                attempt=n,target=i,n_true=len(truth),f_star=truth[i]['f'],zeta=truth[i]['z'],
                relative_peak_db=truth[i]['db'],gap_hz=gap,neighbor_mac=sim,
                eigen=m.p.sha_bytes(p),shape=m.p.sha_bytes(vec))
    raise ValueError(('no physical parameter support',index))


def structure(row):
    return m.p.structure(int(row['group']),int(row['generator_cell']))


def design():
    proof=read(A/'provenance.json')
    need(proof['passed'] and not (A/'snapshot.json').exists(),'registration state')
    s=time.perf_counter()
    pilot=member(0)
    pt=time.perf_counter()-s
    pack=[pilot]+[member(i) for i in range(1,N)]
    prior=inventory()
    for k in ('uid','eigen','shape','group','force_id'):
        ss={z[k] for z in pack}
        need(len(ss)==(16 if k=='force_id' else 128),'new IDs',k)
        for old in prior.values():
            need(ss.isdisjoint(r['group' if k=='force_id' else k] for r in old),'old IDs',k)
    table(A/'registered.csv',pack)
    paths=[p.name for p in A.glob('*.py')]+['provenance.json','registered.csv']
    save(A/'snapshot.json',dict(**SCOPE,stage='V5a',code={k:sha(A/k) for k in paths},
         dependencies={rel(p):sha(p) for p in (Path(m.__file__),Path(m.p.__file__),
           H/'timing/known_system.py',H/'headchoice/chains.py',H/'mc_fidelity/mfscore.py',
           H/'mc_pole_support/sources.json',H/'mc_quiet/qe_core.py',H/'sc_joint_ema/single.py',
           V/'channel.py',ETH/'eth_models.py',ROOT/'scripts/ippt_plscf.py',B/'eb_calib/eb_core.py')},
         root=SEED,seed_mapping='[root,1,c] -> force ID, [root,2,c,slot] -> structure rejection stream. Frozen Q expose/quiet use new UID, O/V, drive, hit. No state in key.',
         filter='Only Q high-damping 6/10-mode families, first zeta >= 0.015, target -22..-15 dB, 500..980 Hz. Near 14..18.2 Hz and neighbor MAC <= 0.4, isolated >=72 Hz. First eligible. No clean score resampling.',
         cells=CELLS,arms=ARMS,spectra=SPECTRA,states=STATES,realizations=['O','V'],
         n=128,clusters=16,gate=[3,4],reference_window_hz=8,MAC_min=.8,
         input_shape=[4,2,3,2048],frequency_hz=[160,1200,4],grid=[40,300],
         grouping='16 force clusters, 4 cells of each kind per cluster, paired O/V',
         paired_bootstrap={'seed':298021,'draws':4000},pilot_design_seconds=pt,
         time_seconds=time.perf_counter()-s,
         calls=dict(clean_pLSCF=256,clean_LSFD=512,scored_pLSCF=20736,scored_LSFD=41472),
         LSFD_count='one mfscore.estimate_modes per gate including empty nominations. The internal trace residue extraction is included in each pLSCF nomination.',
         clean_gate='gate 3 joint hit and no remaining nomination within 8 Hz after physical removal. gate 4 reported separately.',
         windows='1025 positive frequencies incl. DC and Nyquist, L4 single.scalar, 5 dB calibrated on present.',
         concentration='Local SNR is target-component energy over realized additive noise in +/- 8 Hz, summed over drives, fit hits and response components.'))
    print('Registered',Counter(x['kind'] for x in pack),'max attempts',max(x['attempt'] for x in pack),
          'elapsed',time.perf_counter()-s,flush=True)


def construct(index):
    row=rows(A/'registered.csv')[index]
    G=structure(row)
    tag,p,coeff,Q,truth=G
    F=m.force(int(row['force_id']))
    full,force,_,ck=m.p.response(F,G)
    target=int(row['target'])
    need(ck['eigen']==row['eigen'] and ck['shape']==row['shape'] and truth[target]['weak'],
         'frozen parameters',index)
    # Independent direct modal sums with the exact same FOH coefficients as known_system.response.
    E,c0,c1=m.p.factors(p,m.p.fs)
    xf=F.reshape(12,m.p.n)
    other=np.zeros((4,3,3,m.p.n))
    for j,v in enumerate(p):
        q=m.p.lfilter([c1[j],c0[j]],[1.,-E[j]],xf,axis=-1)
        u=(xf+2*np.real(q*(v*v/(v-v.conjugate())))).reshape(4,3,m.p.n)
        z=coeff[j][:,None,:,None]*u[:,:,None,:]
        if j==target:
            chosen=m.p.resample(z,2048,axis=-1)
        else:
            other+=z
    rest=m.p.resample(other,2048,axis=-1)
    residual=full-(rest+chosen)
    bound=float(np.max(abs(residual))/np.linalg.norm(full))
    relerr=float(np.linalg.norm(residual)/np.linalg.norm(full))
    need(bound<1e-12 and relerr<1e-12 and np.isfinite(full).all() and
         np.array_equal(force,m.p.resample(F,2048,axis=-1)),'additivity',index,bound,relerr)
    return dict(full=full,rest=rest,chosen=chosen,force=force),dict(parent=index,
           clean=ck['clean'],force=ck['force'],removed=sha_array(rest),target_sha=sha_array(chosen),
           max_over_norm=bound,relative_L2=relerr,max_physical_check=max(ck[k] for k in
           ('foh_time','double','dynamic','alias','formula')))


def physical(i):
    t=time.monotonic()
    x,rec=construct(i)
    path=CACHE/'physical'/f'P{i:03}.npz'
    npz(path,**x)
    return commit_shard('physical',i,[path],summary=rec,seconds=time.monotonic()-t)


def load_parent(index):
    rec=lookup('physical',index)
    need(rec is not None,'missing physical shard',index)
    row=rows(A/'registered.csv')[index]
    with np.load(CACHE/next(iter(rec['files'])),allow_pickle=False) as f:
        data={name:f[name] for name in f.files}
    return row,structure(row)[-1],data


def solve(a,f):
    modes,trace=b.trace(a,f,False)
    out=[]
    for gate_id in (3,4):
        u=modes if gate_id==3 else [k for k in modes if k['orders']>=4]
        fit,R,pred=b.estimate_modes(u,f,a)
        need(np.isfinite(fit).all() and np.isfinite(R).all() and
             all(np.isfinite(m['shape']).all() for m in pred),'nonfinite fit')
        out.append(pred)
    return out


def clean(i):
    t=time.monotonic()
    row,ref,x=load_parent(i)
    j=int(row['target'])
    F=m.tx(x['force'],BINS)
    audit=dict(parent=i)
    for name,k in [('present','full'),('removed','rest')]:
        h=m.p.weighted(m.tx(x[k],BINS),F,[0,1])
        for g,modes in enumerate(solve(h,FREQ),3):
            prefix=name+'_g'+str(g)+'_'
            inside=[v for v in modes if abs(v['f']-ref[j]['f'])<=TOL]
            audit[prefix+'in_window']=len(inside)
            if name=='present':
                _,ix,mm,yes=b.grade(ref,modes,TOL)
                audit[prefix+'hit']=int(j in yes)
                audit[prefix+'mac']=mm.get(j)
                audit[prefix+'hz']=modes[ix[j]]['f'] if j in ix else None
    path=CACHE/'clean'/f'P{i:03}.json'
    save(path,audit)
    need(audit['present_g3_hit']==1 and audit['removed_g3_in_window']==0,'noiseless eligibility',audit)
    return commit_shard('clean',i,[path],summary=audit,pLSCF=2,LSFD=4,seconds=time.monotonic()-t)


def checksum(item):
    return {k:sha_array(v) for k,v in item.items()}


def physical_gate():
    lock()
    t=time.monotonic()
    if not lookup('physical',0):
        physical(0)
    q=lookup('physical',0)
    serial,_=construct(0)
    with mp.get_context('spawn').Pool(1) as pool:
        parallel,_=pool.apply(construct,(0,))
    need(checksum(serial)==checksum(parallel),'serial vs worker FOH')
    print('FOH pilot seconds',q['seconds'],'parallel matches',flush=True)
    items=run_shards('physical',physical,range(N),6)
    inventory_all=[{**x,**y['summary']} for x,y in zip(rows(A/'registered.csv'),items,strict=True)]
    proof={}
    for name,old in inventory().items():
        proof[name]={}
        for k in ID_FIELDS:
            a={int(r[k]) if k in ('uid','group') else r[k] for r in inventory_all}
            proof[name][k]=len(a & {r[k] for r in old})
            need(proof[name][k]==0,'identity overlap',name,k)
    for k in ('clean','force','removed','target_sha'):
        need(len({x[k] for x in inventory_all})==(16 if k=='force' else N),'fresh identities',k)
    table(A/'parents.csv',inventory_all)
    save(A/'additivity.json',dict(**SCOPE,passed=True,overlaps=proof,
        max_error=max(x['max_over_norm'] for x in inventory_all),max_L2=max(x['relative_L2'] for x in inventory_all),
        count=N,serial_parallel=True,parents=sha(A/'parents.csv'),first=q['seconds'],
        model_calls=0,seconds=time.monotonic()-t))
    print('physical, duplicate and hash controls passed',flush=True)


def clean_gate():
    lock()
    z=read(A/'additivity.json')
    need(z['passed'] and z['parents']==sha(A/'parents.csv'),'physical prerequisite')
    if not lookup('clean',0):
        clean(0)
    print('Noiseless pilot',lookup('clean',0)['summary'],lookup('clean',0)['seconds'],flush=True)
    items=run_shards('clean',clean,range(N),6)
    out=[x['summary'] for x in items]
    table(A/'noiseless.csv',out)
    rec=dict(**SCOPE,passed=True,pLSCF=sum(x['pLSCF'] for x in items),LSFD=sum(x['LSFD'] for x in items),
             present=sum(x['present_g3_hit'] for x in out),removed=sum(x['removed_g3_in_window'] for x in out),
             present_g4=sum(x['present_g4_hit'] for x in out),removed_g4=sum(x['removed_g4_in_window'] for x in out),
             csv=sha(A/'noiseless.csv'),model_calls=0)
    need((rec['pLSCF'],rec['LSFD'],rec['present'],rec['removed'])==(256,512,128,0),'clean inventory',rec)
    save(A/'clean_gate.json',rec)
    print(rec,flush=True)


if __name__=='__main__':
    command=sys.argv[1]
    gate('V5a.'+command,{'design':design,'physical':physical_gate,'clean':clean_gate}[command])

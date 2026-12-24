"""Three-fold IPPT H1 validation. Evaluate both available single hits; hold out one."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import sys
from truss import *
import truss as ip

def mpc(u):
    return float(abs(np.dot(u,u))**2/max(np.vdot(u,u).real**2,1e-40))

def few_ema(reg, waves, db, spectrum):
    points = ('E1Z','E2Z','E3Z','E4Z')
    bins = np.arange(40,301)
    case = reg[0][0]['case']
    G = {(p['point'],int(p['rep'])): (p,x,F,b,other,same)
         for p,x,F,b,other,same in reg}
    assert len(G)==len(reg)==12 and len({r[0]['force'] for r in reg})==12
    assert all(r[0]['case']==case and np.array_equal(r[3],bins) for r in G.values())
    A = {(d,j): ({'raw':r[1]} if waves is None else waves[r[0]['impact']])
         for (d,j),r in G.items()}
    names = sorted(A[points[0],1])
    assert 'raw' in names and all(sorted(q)==names for q in A.values())
    views = [(d,slice(i,i+1)) for i,d in enumerate(points)] + [('E1-4',slice(None))]
    def modes(H):return stable(H.transpose(2,1,0),bins*4)
    def fft(arr):
        x = np.asarray(arr)
        assert x.shape[1:]==(4,3,2048) and np.isrealobj(x) and np.isfinite(x).all()
        return np.fft.rfft(x.astype(float),axis=-1)[...,bins]
    def power(x):return (abs(x)**2).sum(axis=(0,2,3))
    def ratio(a,b):return a/b if b else None
    cache = {}
    out, links = [], []
    grouped = defaultdict(list)
    common = dict(case=case,spectrum=spectrum,db=db)
    for i,j,h in ((1,2,3),(2,3,1),(3,1,2)):
        HR = np.stack([G[d,h][5][0] for d in points])
        refs = [G[d,h][5][1] for d in points] + [modes(HR)]
        for ids in ((i,),(j,),(i,j)):
            n = len(ids)
            F = np.asarray([[G[d,r][2] for d in points] for r in ids])[:,:,None,:]
            assert F.shape==(n,4,1,261) and np.all(abs(F)>0)
            W = (abs(F)**2).sum(axis=0)
            def h1(Y):return combine(Y,F)
            X = fft([[G[d,r][1] for d in points] for r in ids])
            H0 = h1(X)
            check = np.stack([G[d,h][4][0] if n==2 else G[d,ids[0]][5][0] for d in points])
            np.testing.assert_allclose(H0,check,rtol=1e-10,atol=1e-12)
            den = power(X)
            assert np.all(den>0)
            for method in names:
                Y = fft([[A[d,r][method] for d in points] for r in ids])
                H = h1(Y)
                E, D = Y-X, H-H0
                arm = power(E)
                proj = (W*abs(D)**2).sum(axis=(1,2))
                np.testing.assert_allclose(arm/den,power(abs(F)*(Y/F-X/F))/den,rtol=1e-9,atol=1e-12)
                np.testing.assert_allclose(arm/den,(proj+power(E-F*D))/den,rtol=1e-9,atol=1e-12)
                for (drive,s),R in zip(views,refs,strict=True):
                    key = (ids,method,drive)
                    if key not in cache:cache[key] = modes(H[s])
                    V = cache[key]
                    pairs = pair(R,V,8)
                    tag = dict(common,drive=drive,layout='SIMO' if drive in points else 'multi_ref',
                               holdout=h,N=n,rep='+'.join(map(str,ids)),method=method)
                    joint = 0
                    for a,b in pairs.items():
                        u,v = R[a],V[b]
                        m = mac(u['shape'],v['shape'])
                        joint += int(m>=.80)
                        natural=lambda p:p['f']/np.sqrt(1-p['z']**2)
                        links.append(dict(tag,target=int(a),index=int(b),mac=m,mpc=mpc(v['shape']),
                            mpc_ref=mpc(u['shape']),df=abs(v['f']-u['f']),df_rel=abs(v['f']/u['f']-1),
                            fn=natural(u),fn_rel=abs(natural(v)/natural(u)-1),
                            z_ref=u['z'],z_est=v['z'],dzpp=100*abs(v['z']-u['z']),dz_signed_pp=100*(v['z']-u['z']),
                            dz_signed_rel=ratio(v['z']-u['z'],u['z'])))
                    total = len(R)+len(V)
                    z = dict(tag,refs=len(R),reported=len(V),matched=len(pairs),joint=joint,
                             extra=len(V)-len(pairs),joint_f1=ratio(2*joint,total),
                             f1=ratio(2*len(pairs),total),recall=ratio(len(pairs),len(R)),
                             joint_recall=ratio(joint,len(R)),
                             frf=np.linalg.norm(H[s]-HR[s])/np.linalg.norm(HR[s]),
                             same_frf=np.linalg.norm(D[s])/np.linalg.norm(H0[s]),
                             same_band_nrmse=np.sqrt(arm[s].sum()/den[s].sum()),
                             same_projected_nrmse=np.sqrt(proj[s].sum()/den[s].sum()))
                    out.append(z)
                    grouped[h,n,method,drive].append(z)
    folds = []
    for (h,n,method,drive), block in grouped.items():
        assert len(block)==(2 if n==1 else 1)
        z = dict(common,holdout=h,N=n,method=method,drive=drive,layout=block[0]['layout'],
                 used='|'.join(r['rep'] for r in block),n_scores=len(block))
        for k in ('joint_f1','f1','recall','joint_recall','extra','frf','same_frf',
                  'same_band_nrmse','same_projected_nrmse'):
            v = [r[k] for r in block]
            z[k] = None if None in v else float(np.mean(v))
        folds.append(z)
    assert len(out)==45*len(names) and len(folds)==30*len(names)
    return folds,out,links

def combine(Y,F):
    return (Y*F.conj()).sum(0)/(abs(F)**2).sum(0)
def h1_control(seed=274831):
    rng=np.random.default_rng(seed)
    k=np.arange(40,301); f=4.*k
    amp=np.array([.65,1.,1.55])[:,None,None,None]
    delay=np.array([5,19,37])[:,None,None,None]
    F=amp*rng.uniform(.85,1.15,(3,4,1,1))*np.exp(-2j*np.pi*k*delay/2048)/(1+(f/1400)**2)
    H=np.zeros((4,3,len(k)),complex)
    for fn,z in ((248.,.012),(619.,.021),(932.,.018)):
        H+=np.outer(rng.normal(size=4),rng.normal(size=3))[...,None]*(-f**2)/(fn**2-f**2+2j*z*fn*f)
    X=H*F
    color=np.sqrt(.15+(f/700)**2+5*np.exp(-((f-608)/24)**2))
    E=color*(rng.normal(size=X.shape)+1j*rng.normal(size=X.shape))/np.sqrt(2)
    norm=np.linalg.norm
    E*=.3*norm(X)/norm(E)
    err=[];miss=[]
    for i,j,h in ((0,1,2),(1,2,0),(2,0,1)):
        for ids in ([i],[j],[i,j]):
            assert h not in ids
            u,x,e=F[ids],X[ids],E[ids]
            a=combine(x,u); P=combine(x+e,u);Q=combine(x-e,u)
            d=P-H; res=e-u*d; W=(abs(u)**2).sum(0)
            err.append([norm(a-H)/norm(H),abs(norm(e)**2-(W*abs(d)**2).sum()-norm(res)**2)/norm(e)**2,
                        norm((u.conj()*res).sum(0))/(norm(u)*norm(e)),norm((P+Q)/2-H)/norm(H)])
            miss.append(norm(combine(x,F[(np.array(ids)+1)%3])-H)/norm(H))
    assert np.max(err)<1e-11 and len(miss)==9 and min(miss)>1e-3
    return dict(seed=seed,clean_closure_orthogonality_antithetic=np.max(err,axis=0),mismatch_min=min(miss))

def run(tag):
    idx=int(tag[1:])
    out=D/tag; prior=D/f'L{idx:02d}'
    case=ip.sf.CASES[idx]
    assert verify(prior)['case']==case
    reg=ip.take(case)
    key=lambda p:(p['impact'],int(p['db']),p['spectrum'])
    meta={key(p):p for p in rows(prior/'exposure.csv')}
    archive={(*key(p),p['method']):p for p in rows(prior/'trials.csv') if p['ref']=='same'}
    net,heads=models()
    nfe=0; inputs=[]; bank=defaultdict(dict)
    for b,(p,x,F,bins,other,same) in enumerate(reg):
        jobs=[];specs=[]
        for db in (0,5):
            for sp in ip.specs:
                job,_,r=ip.perturb(x,bins,9100+idx,b,sp,db,274921)
                t=(p['impact'],db,sp)
                assert all(meta[t][k]==r[k] for k in ('Y','K','diagonal','innovation'))
                jobs.append(job);specs.append(t)
        vals,n=adapt(net,heads,jobs,level=.03);nfe+=n
        for (y,K),v,t in zip(jobs,vals,specs,strict=True):
            impact,db,sp=t
            v.update(raw=y,Wjoint=ip.joint(y,K))
            if sp=='W':assert np.array_equal(v['M'],v['MU'])
            bank[db,sp][impact]=v
            for m,z in v.items():
                o=archive[t+(m,)]
                h=sha_bytes(z)
                frf=np.linalg.norm(np.fft.rfft(z)[:,bins]/F-same[0])/np.linalg.norm(same[0])
                assert abs(float(o['frf'])-frf)<1e-6,(o['frf'],frf)
                inputs.append(dict(case=case,impact=impact,db=db,spectrum=sp,method=m,
                                   hash=h,bitwise=int(h==o['hash']),delta_frf=frf-float(o['frf'])))
    verify_net(net)
    assert nfe==2304 and len(inputs)==384
    print('Exposure and predictions verified',case,sum(j['bitwise'] for j in inputs),flush=True)
    result=[[],[],[]]
    with ProcessPoolExecutor(max_workers=3) as pool:
        wait=[pool.submit(few_ema,reg,None,'native','native')]
        wait.extend(pool.submit(few_ema,reg,w,db,sp) for (db,sp),w in bank.items())
        for q in wait:
            for a,b in zip(result,q.result(),strict=True):a+=b
    for f,v in zip(('folds','single_pairs','links','replay'),[*result,inputs],strict=True):tab(out/(f+'.csv'),v)
    write_ok(out,case=case,nfe=nfe,updates=0,teacher=TEACHER,bs=bsh,seed=274921,prior=sha(prior/'OK.json'),
        control=h1_control(),source=code('orientation.py','heterogeneous/ema_ippt.py','heterogeneous/FEW_HIT_DESIGN.md',
        'heterogeneous/fixture.py','heterogeneous/structure_files.py','heterogeneous/marginal_noise.py',
        'heterogeneous/truss.py','../../../scripts/ippt_plscf.py','../../../scripts/ippt_audit.py'))
if __name__=='__main__':run(sys.argv[1])

"""Nine predeclared outputs. No labels to the adapter and no truth scoring on pure noise."""
from phasekit import *
from families import (b,m,N,ARMS,METHODS,SPECTRA,STATES,FREQ,TOL,BINS,mac,load_parent,solve)
import numpy as np
import torch
import single
import channel as ch

MODEL=None


def panel_init():
    global MODEL
    if MODEL is None:
        thread_setup()
        MODEL=ch.old.Models()
        need(all(not a.training and not any(p.requires_grad for p in a.parameters())
                 for a in (*MODEL.b,MODEL.c,*MODEL.tune)),'locked models')


def exposure(row,x,w,batch):
    uid=int(row['uid'])
    jobs,logs=m.expose(x['full'],uid,batch,5,w)
    n=[]
    S=[]
    qkeys=[]
    for (obs,K),log in zip(jobs,logs,strict=True):
        a,h=log['drive'],log['hit']
        y=x['full'][a,h]
        d,rho=m.templates(uid,a,h,w)
        sd=np.sqrt(m.power(y,BINS)*10**(-5/10)/(2*d[:,BINS].sum()))
        e=np.random.default_rng([294003,uid,a,h,'OV'.index(batch)]).standard_normal((4,2048))
        noise=sd*m.draw(d,e,rho)
        need(np.array_equal(y+noise,obs),'registered Q noise',uid,a,h)
        qkey=b.q.quiet_key('Q',uid,a,h,batch)
        quiet=b.q.draw_quiet(K,qkey,4)
        S.append(single.scalar(quiet))
        n.append(noise)
        qkeys.append(sha_array(quiet))
    n=np.array(n)
    psd=np.array(S).reshape(-1,1025)
    need(np.isfinite(n).all() and np.isfinite(psd).all() and psd.min()>0,'L4')
    sel=np.abs(FREQ-float(row['f_star']))<=TOL
    def band(z):
        v=m.tx(z.reshape(8,3,2048),BINS)[...,sel]
        return np.sum(abs(v)**2)
    db=10*np.log10(band(x['chosen'][:,:2])/band(n))
    part={'present':x['full'][:,:2],'removed':x['rest'][:,:2],'pure_noise':np.zeros_like(n)}
    yy={k:(v.reshape(8,3,2048)+n).reshape(24,2048) for k,v in part.items()}
    need(np.array_equal(yy['pure_noise'],n.reshape(24,2048)) and
         np.array_equal(yy['present'],np.stack([j[0] for j in jobs]).reshape(24,2048)),'pairing')
    return yy,psd,dict(local_snr_db=float(db),noise=sha_array(n),quiet=digest(encoded(qkeys)),
                        psd=sha_array(psd),force=sha_array(x['force']))


@torch.inference_mode()
def infer(y,s):
    # Strict width one for every neural and analytical method.
    y,s=ch.validate(y,s)
    ans={name:y.copy() for name in ARMS}
    gamma=np.zeros(len(y))
    for j in range(len(y)):
        u,v=y[j:j+1],s[j:j+1]
        if v.max()<=0:
            continue
        base,g=MODEL.outputs(u,v)
        gamma[j]=g.item()
        for k,old in METHODS.items():
            ans[k][j]=base[old][0]
        if gamma[j]>0:
            se=gamma[j]*v
            ans['Init-EBP'][j]=single.protect(u,se,ch._initial(u,se))[0]
    need(np.isfinite(gamma).all() and all(np.isfinite(z).all() for z in ans.values()),
         'output values')
    return ans,gamma


def fixture():
    panel_init()
    row,_,x=load_parent(0)
    all_y,s,k=exposure(row,x,'Mx','O')
    return all_y['present'][:6],s[:6],k


def worker_probe():
    y,s,k=fixture()
    x,g=infer(y,s)
    return dict(**{n:sha_array(a) for n,a in x.items()},gamma=sha_array(g),pair=k)


def v1_checks():
    """Resolve only the hashed V1 test module, irrespective of Q import order."""
    from importlib.util import spec_from_file_location,module_from_spec
    check(V,{'checks.py':read(V/'SEAL.json')['sha256']['checks.py']})
    spec=spec_from_file_location('v01_d38d028d_checks',V/'checks.py')
    module=module_from_spec(spec)
    spec.loader.exec_module(module)
    need(Path(module.__file__).resolve()==V/'checks.py' and module.ch is ch and
         all(callable(getattr(module,k,None)) for k in ('candidate','same_bytes','maximum')),
         'V1 validation adapter identity')
    return module


def preflight():
    lock()
    q=read(A/'clean_gate.json')
    need(q['passed'] and q['csv']==sha(A/'noiseless.csv') and q['model_calls']==0,'clean prerequisite')
    ck=v1_checks()
    from threadpoolctl import threadpool_info
    start=time.monotonic()
    y,s,tag=fixture()
    t=time.perf_counter()
    out,g=infer(y,s)
    seconds=time.perf_counter()-t
    one,_=infer(y[:1],s[:1])
    alt,_=infer(y*np.array([1,-3,4,8,-5,2])[:,None],s*np.array([1,9,2,3,4,5])[:,None])
    odd,og=infer(-y,s)
    rev,rg=infer(y[::-1].copy(),s[::-1].copy())
    zero,zg=infer(y,s*0)
    need(ck.same_bytes(g,og) and ck.same_bytes(g,rg[::-1]) and not zg.any(),'gamma symmetry')
    across={}
    for k,x in out.items():
        need(ck.same_bytes(x[:1],one[k]) and ck.same_bytes(x[:1],alt[k][:1])
             and ck.same_bytes(x,rev[k][::-1]) and ck.same_bytes(zero[k],y)
             and ck.maximum(odd[k]+x)==0, 'channel gate',k)
        across[k]=dict(neighbor=0,permutation=0,isolated=0,odd=0,zero=0)
    invariants={}
    for j in (0,1):
        q=ck.candidate(MODEL,j,y,s)
        q['V5a_six_rows']=q.pop('real_Test1_event1')
        invariants[j]=q
    local=dict(**{n:sha_array(a) for n,a in out.items()},gamma=sha_array(g),pair=tag)
    with mp.get_context('spawn').Pool(1) as pool:
        remote=pool.apply(worker_probe)
    need(local==remote,'parallel bytes',local,remote)
    threads=[dict(family=d['internal_api'],threads=d['num_threads']) for d in threadpool_info()]
    need(all(d['threads']==1 for d in threads),'BLAS',threads)
    save(A/'flightcheck.json',dict(**SCOPE,passed=True,arithmetic=read(A/'additivity.json'),
         clean=read(A/'clean_gate.json'),invariants=invariants,adapter=across,threads=threads,
         serial_parallel_bytes=local==remote,probe=local,pilot_six_rows_seconds=seconds,
         preflight_local_calls=dict(MODEL.count),time_seconds=time.monotonic()-start,
         sha256={k:sha(A/k) for k in ('v5a_panel.py','snapshot.json','parents.csv','clean_gate.json')}))
    print('PASS nine methods, two seeds, single-thread, byte-identical process, seconds per six',seconds)


def measures(name,truth,j,pred):
    star=truth[j]
    if name=='pure_noise':
        return dict(roots=len(pred),any_root=int(bool(pred)))
    if name=='present':
        _,ix,mm,yes=b.grade(truth,pred,TOL)
        return dict(tpr=int(j in yes),paired=int(j in ix),target_mac=mm.get(j))
    # Every frequency pair consumes its prediction, including a MAC rejection.
    rest=truth[:j]+truth[j+1:]
    _,ix,_,_=b.grade(rest,pred,TOL)
    paired=set(ix.values())
    win=[k for k,v in enumerate(pred) if abs(v['f']-star['f'])<=TOL]
    left=[k for k in win if k not in paired]
    sim=[mac(star['shape'],pred[k]['shape']) for k in left]
    return dict(fpr=int(bool(left)),fpr_mac=int(any(w>=.8 for w in sim)),
                max_false_mac=max(sim,default=None),window_unassigned=len(left),
                window_assigned=len(win)-len(left),all_window_before_pairing=len(win))


def work_parent(i):
    panel_init()
    t=time.monotonic()
    row,ref,x=load_parent(i)
    target=int(row['target'])
    F=m.tx(x['force'],BINS)
    out=[]
    pair_ids=[]
    gamma=[]
    count=0
    previous=MODEL.count.copy()
    for w in SPECTRA:
        for rep in 'OV':
            yy,S,info=exposure(row,x,w,rep)
            ids=dict(parent=i,cluster=int(row['cluster']),kind=row['kind'],spectrum=w,rep=rep)
            pair_ids.append(dict(**ids,**info))
            per={(method,k):{} for method in ARMS for k in (3,4)}
            for state in STATES:
                pred,g=infer(yy[state],S)
                gamma.append(dict(**ids,state=state,values=g.tolist()))
                for method,a in pred.items():
                    h=m.p.weighted(m.tx(a.reshape(4,2,3,2048),BINS),F,[0,1])
                    sol=solve(h,FREQ)
                    count+=1
                    for gate_id,roots in enumerate(sol,3):
                        per[method,gate_id].update(measures(state,ref,target,roots))
            for (method,gate_id),values in per.items():
                values.update(net=values['tpr']-values['fpr'])
                need(values['fpr_mac']<=values['fpr'] and values['tpr']<=values['paired']
                     and values['roots']>=values['any_root'],'indicator bounds')
                out.append(dict(**ids,method=method,gate=gate_id,**values))
    need(count==162 and len(out)==108 and len(gamma)==18,'per-parent accounting')
    path=CACHE/'main'/f'P{i:03}.json'
    save(path,dict(scores=out,pairs=pair_ids,gamma=gamma))
    return commit_shard('main',i,[path],pLSCF=count,LSFD=2*count,
        network=dict(MODEL.count-previous),unique_gamma=24*len(gamma),seconds=time.monotonic()-t)


def main():
    lock()
    proof=read(A/'flightcheck.json')
    need(proof['passed'] and proof['serial_parallel_bytes'],'inference prerequisites')
    check(A,proof['sha256'])
    if lookup('main',0) is None:
        work_parent(0)
    sample=lookup('main',0)
    print('One complete parent',sample['seconds'],'s, 8 single-thread workers. Shard bytes',
          (CACHE/next(iter(sample['files']))).stat().st_size,flush=True)
    start=time.monotonic()
    items=run_shards('main',work_parent,range(N),8)
    net=Counter()
    for v in items:
        net.update(v['network'])
    count={k:sum(r[k] for r in items) for k in ('pLSCF','LSFD','unique_gamma')}
    need(count=={'pLSCF':20736,'LSFD':41472,'unique_gamma':55296} and
         net['input_rows']==55296 and net['eb_rows']==110592,'calls',count,net)
    save(A/'shards.json',dict(**SCOPE,passed=True,network=dict(net),**count,
         pilot=sample['seconds'],workers=8,remaining_elapsed=time.monotonic()-start,
         files={k:h for r in items for k,h in r['files'].items()},
         timings=[r['seconds'] for r in items]))
    print('V5a scoring completed',count,net,flush=True)


if __name__=='__main__':
    gate('V5a.'+sys.argv[1],{'preflight':preflight,'score':main}[sys.argv[1]])

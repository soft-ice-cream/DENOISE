"""V0b end-to-end role, geometry, restart and cache fault probes. No method ranking."""
from vcommon import (BOUNDARY, ETH, PIN, RUN, RES, PLAN, require, require_pass, gate,
                     save, work, sha, rows, read)
from d431 import (A4, ARMS, D431, IA, IS, IH, IT, LAYOUTS, PAIR, SEEDS, TESTS, ALPHA,
                  assemble, fit_id, fingerprint, pool_map, seal_shard, stamp, verified)
import numpy as np
import eth_ref_check as ref
import geometry


def roles():
    layout=rows(PLAN/'design/eth_layouts.csv')
    hits=rows(ETH/'results/hit_segmentation.csv')
    require(len(hits)==260 and len(layout)==32,'event registry')
    require({r['layout'] for r in layout}=={f'L{x:02}' for x in range(1,17)},'layout count')
    per_test=[]
    for i in TESTS:
        z=[v for v in hits if int(v['test'])==i]
        info=LAYOUTS[i]
        require([int(t['event']) for t in z]==list(range(1,1+int(info['hits']))) and
                all(t['axis']==info['axis'] for t in z),'identity')
        require(int(info['ninth'])==int(i in ref.EXTRA) and int(info['hits'])==8+(i in ref.EXTRA),i)
        require(all(int(u['t0'])+8192-4<=int(v['t0']) for u,v in zip(z,z[1:])),('overlap',i))
        require(info['layout']==f'L{(i+1)//2:02}' and info['axis']==('+x' if i%2 else '+y'),i)
        per_test.append(fingerprint(info,z))
    for a,s,t,h in zip(IA,IS,IT,IH,strict=True):
        require(s in PAIR[t] and h not in PAIR[t] and not set(A4[a]).intersection((*PAIR[t],h)),
                ('leak',a,s,t,h))
    require((np.bincount(IA)==24).all() and (np.bincount(IS)==210).all() and
            (np.bincount(IT)==60).all() and (np.bincount(IH)==210).all(),'balance')
    return dict(main=256,ninth=4,tests=32,layouts=16,D431_per_test=280,edges_per_test=len(IA),
                overlap=0,registry=fingerprint(per_test),shared_structure=True)


def trial(key):
    """A technical K1 probe, not an R4 or D431 score. Historical 8-hit anchor used as fixture."""
    import eth_models
    model=eth_models.Models()
    i=int(key)
    x,q,_,_=ref.group(i)
    x=x[:8,:,:2048].copy()
    s=ref.ambient(q)
    anchor=geometry.modes(model.audit['groups'][key]['reference'])
    require(len(anchor)>0 and ALPHA==model.audit['alpha'],'locked anchor')
    ref.CALLS.clear()
    sig=[]
    # Four separate roles for this unit test: 1-4 reference, 5 held, 6 fit, 7/8 unused.
    for kind in ('baseline','reference_only','held_only','swap_unused'):
        y=x.copy()
        if kind=='reference_only':y[:4,0]*=-1.
        if kind=='held_only':y[4,1:3]*=-1.
        if kind=='swap_unused':y[[6,7],:6]=x[[7,6],:6]
        require(np.array_equal(y[:,6],x[:,6]),'force change')
        f,T=ref.fft(y,ALPHA)
        obs=y[5,:6]
        den,gamma=model.eb(0,obs,s)
        _,u=ref.fft(den[None],ALPHA)
        H=ref.h1(u,T[5:6,6])
        pred,fit=ref.identify(H,f,ALPHA,(3,))[3]
        # A synthetic reference perturbation also exercises recomputation of links.
        basis=[dict(m,shape=m['shape'].copy()) for m in anchor]
        if kind=='reference_only':
            for m in basis:m['shape'][0]*=-1
        match=ref.compare(basis,pred)
        held=ref.h1(T[4:5,:6],T[4:5,6])
        eta=geometry.relative(fit,held)
        sig.append(dict(kind=kind,truth=fingerprint(y[:4]),input=fingerprint(obs,s,T[5,6]),
            output=fingerprint(den,gamma),fit=fingerprint(H,fit,ref.serial(pred)),
            pairing=fingerprint(match),held=fingerprint(held),force=fingerprint(y[:,6]),
            timestamp=fingerprint([r['t0'] for r in rows(ETH/'results/hit_segmentation.csv')
                if int(r['test'])==i]),prediction=eta))
        require(eta is not None and np.isfinite(eta), ('held',i))
    for k in ('input','output','fit','force','timestamp'):
        require(len({row[k] for row in sig})==1, ('role leak',key,k))
    require(sig[1]['truth']!=sig[0]['truth'] and sig[2]['held']!=sig[0]['held'] and
            sig[0]['prediction']==sig[1]['prediction']==sig[3]['prediction'] and
            sig[0]['pairing']==sig[2]['pairing']==sig[3]['pairing'] and
            sig[0]['truth']==sig[2]['truth']==sig[3]['truth'],'role mix')
    require(ref.CALLS=={'pLSCF':4,'LSFD':4},'unit counts')
    return dict(key=key,probes=sig,calls=dict(model.count),fits=dict(ref.CALLS))


def expect_rejection(fn,reason):
    try:fn()
    except RuntimeError as exc:
        require(reason in str(exc),('wrong rejection',str(exc),reason))
        return str(exc)
    raise RuntimeError(('untrapped fault',reason))


def fragment_checks(recs):
    folder=work()/'technical'
    version=stamp('unit',['V0b',ALPHA],('geometry.py','flight.py'))
    ids=['1','2']
    parts=[]
    for row in recs:
        p=folder/(row['key']+'.json')
        save(p,row)
        parts.append(seal_shard(folder,row['key'],version,[p],{}))
    a=assemble(parts,ids,version)
    b=assemble([verified(folder,k,version) for k in ids[::-1]],ids,version)
    require(a==b and all(read(folder/(r['key']+'.json'))==r for r in recs),'restart')
    faults={}
    for reason,sample in [('duplicate key',parts+parts[:1]),('missing shard',parts[:-1]),
                          ('unexpected key',[dict(parts[0],key='3'),parts[1]]),
                          ('cache version',[dict(parts[0],version='obsolete'),parts[1]])]:
        faults[reason]=expect_rejection(lambda:assemble(sample,ids,version),reason)
    faults['no_nonraw_k2']=sum(bool(expect_rejection(
        lambda:fit_id(m,(0,1)),'undeclared fit')) for m in ARMS[1:])
    require(faults['no_nonraw_k2']==13,'K whitelist')
    return dict(checkpoint=a,restart_exact=True,reordered_exact=True,rejections=faults)


def static_checks():
    require_pass(RUN/'run_manifest.json')
    check=roles()
    geo=geometry.test()
    save(RES/'roles.json',dict(plan=PIN,passed=True,roles=check,geometry=geo))
    print('V0b roles/geometry PASS',check,geo,flush=True)


def main():
    require_pass(RUN/'run_manifest.json')
    require_pass(RES/'channel.json')
    audit=require_pass(RES/'roles.json')
    check,geo=audit['roles'],audit['geometry']
    serial=[trial(i) for i in ('1','2')]
    parallel=sorted(pool_map(trial,['2','1'],2,'V0b'),key=lambda x:x['key'])
    require(serial==parallel,'serial/parallel signatures')
    cache=fragment_checks(serial)
    report=dict(**BOUNDARY,passed=True,plan=PIN,roles=check,geometry=geo,
        channels=read(RES/'channel.json'),cache=cache,serial_vs_parallel='exact',tests=serial,
        debug_plscf=sum(r['fits']['pLSCF'] for r in serial+parallel),
        debug_lsfd=sum(r['fits']['LSFD'] for r in serial+parallel),
        logical_probe_rows=sum(r['calls']['eb_rows'] for r in serial+parallel),
        trials_are_not_V1=True)
    save(RUN/'flightcheck.json',report)
    print('V0b PASS',check,geo,cache['rejections'],flush=True)


if __name__=='__main__':
    import sys
    gate('V0b.roles',static_checks if sys.argv[1:]==['static'] else main)

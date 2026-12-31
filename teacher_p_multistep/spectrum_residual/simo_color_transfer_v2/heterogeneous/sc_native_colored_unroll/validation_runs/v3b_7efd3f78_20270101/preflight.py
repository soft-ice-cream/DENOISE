"""V3b preflight. No modal fits, extra panels, or all-arm dispatch."""
from boundary import (RUN, V1, CACHE, PLAN, BOTH, AB, SCOPE, APPROVAL, PIN, checkpoint,
                      gate, match, verify_files, save, snapshot, require, read)
import numpy as np


def adapter(m,variant):
    import checks as ck
    from v3_channel import entrance
    rng=np.random.default_rng(298021)
    p,q=ck.probes()
    y=np.vstack((rng.normal(size=(2,2048)),p,rng.normal(size=(2,2048))))
    s=np.vstack((np.full((1,1025),.01),np.full((1,1025),4.),q,np.zeros((2,1025))))
    y[-1,0]=-0.
    def run(a,b):
        return m.panel(a,b,variant)
    base,g=run(y,s)
    require(g[0]==1 and 0<g[1]<1 and not g[2:].any(),('calibration fixture',g))
    compare=(AB if variant=='A' else BOTH)
    require(tuple(base)==compare,'arm membership')
    with ck.observe(m) as obs:
        zero,z=run(y,np.zeros_like(s))
    require(not obs and not z.any() and all(ck.same_bytes(x,y) for x in zero.values()),'hard zero')
    flip=np.array([2,4,1,3,5,0])
    rev,rg=run(y[flip],s[flip])
    one,_=run(y[:1],s[:1])
    altered,_=run(y*np.array([1,-5,-5,-5,-5,-5])[:,None],s*np.array([1,11,11,11,11,11])[:,None])
    odd,og=run(-y,s)
    require(ck.same_bytes(rg[np.argsort(flip)],g) and ck.same_bytes(og,g),'gamma invariance')
    report={}
    for k,x in base.items():
        mask=g==0 if k in (*BOTH,'W-EBP') else s.max(axis=1)==0
        require(ck.same_bytes(x[mask],y[mask]) and ck.same_bytes(x[:1],one[k]) and
                ck.same_bytes(x[:1],altered[k][:1]) and ck.same_bytes(x,rev[k][np.argsort(flip)]),
                ('mixed/neighbor/isolation',k))
        mx=ck.maximum(odd[k]+x)
        require(mx==0,('odd response',k,mx))
        report[k]=dict(bypass_rows=int(mask.sum()),permutation=0,neighbor=0,single=0,odd=mx)
    gain=entrance(y[1],s[1]*g[1])
    require(gain.shape==(1025,) and np.isfinite(gain).all() and
            float(gain.min())>=np.float32(.05) and float(gain.max())<=1.,'gain readout')
    return dict(arms=report, gamma=g.tolist(), zero_calls=dict(obs))


def main():
    init=checkpoint('run_manifest.json')
    require(not (RUN/'flightcheck.json').exists(),'preflight already completed')
    verify_files(CACHE/'inputs',init['inputs']['files'])
    import checks as ck
    import eth_ref_check as ref
    from v3_channel import Restricted
    from threadpoolctl import threadpool_info
    with np.load(CACHE/'inputs/T01.npz',allow_pickle=False) as ar:
        x=ar['raw'][0]
        psd=ar['S'][0]
    invalid=ck.invalid_inputs(x[:6],psd,x[6],np.arange(2048)/100)
    limits=read(PLAN/'protocol.json')['locked']['invariants']
    require(ck.LIMIT==limits, 'invariant contract')
    gamma=ck.gamma_boundaries()
    m=Restricted()
    trials={}
    for seed in (0,1):
        # Pinned EB synthetic and Test 1 fixture only. No historical scores are rerun.
        trials[str(seed)]=ck.candidate(m,seed,x[:6],psd)
        print('Channel PASS',seed,trials[str(seed)]['synthetic']['relative_scale'],flush=True)
    branches={variant:adapter(m,variant) for variant in ('A','half')}
    # The two multiplier arms with S=0 reuse Raw. Test every input for exact bypass.
    start=m.count.copy()
    with ck.observe(m) as zero:
        for i in range(1,33):
            with np.load(CACHE/'inputs'/f'T{i:02}.npz',allow_pickle=False) as ar:
                y=ar['raw'][:,:6].reshape(48,2048)
            for seed in (0,1):
                val,g=m.eb(seed,y,np.zeros((48,1025)))
                require(not g.any() and ck.same_bytes(val,y),('zero PSD control',i,seed))
    require(not zero and (m.count-start)['gamma_zero']==3072,'EB zero calls')
    require(not ref.CALLS,'no modal fit allowed during invariant checks')
    library=[{k:v.get(k) for k in ('internal_api','version','num_threads','architecture')}
             for v in threadpool_info()]
    require(all(b['num_threads']==1 for b in library),('numeric threads',library))
    save(RUN/'flightcheck.json',dict(**SCOPE,approval=APPROVAL,plan=PIN,passed=True,
         sources=snapshot(['run_manifest.json','preflight.py','v3_channel.py','boundary.py']),
         pLSCF=0,regular_LSFD=0,fixed_LSFD=0,limit=limits,seed_checks=trials,adapter=branches,
         mixed_zero_eb_rows=3072,zero_control_change=0,zero_control_calls=dict(zero),
         invalid_inputs=invalid,gamma_boundaries=gamma,tech_counts=m.count,blas=library,
         input_jacobian_probes=2,parameters_frozen=True))
    print('Approved adapter and zero controls PASS',flush=True)


if __name__=='__main__':
    gate('V3b.invariants',main)

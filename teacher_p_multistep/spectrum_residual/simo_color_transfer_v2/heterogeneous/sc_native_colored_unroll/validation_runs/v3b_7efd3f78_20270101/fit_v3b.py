"""Single-pass native identification. No new fitting of Raw or original-spectrum S."""
from __future__ import annotations
from collections import Counter
import gzip
import json
import sys
from boundary import (RUN, CACHE, OLD, APPROVAL, PIN, SCOPE, LIMITS, VARIANTS, AB, BOTH, require,
                      read, verify_files, snapshot, save, write, table, packed, pool, sha, match,
                      checkpoint, gate)
import numpy as np
import d431 as d
import eth_ref_check as ref
import pole_trace

NET=None
SOURCES=['run_manifest.json','flightcheck.json','boundary.py','v3_channel.py',
         'fit_v3b.py','pole_trace.py','score_events.py','score_fixed.py',
         'reduce_v3b.py','stats_v3b.py']
DESIGN=[(v,m,h) for v,methods in VARIANTS.items() for m in methods
        for h in range(2 if v=='A' else 1,9)]


def get_model():
    global NET
    if NET is None:
        from v3_channel import Restricted
        NET=Restricted()
    return NET


def input_snapshot():
    weights=read(RUN/'run_manifest.json')['identity']['verification']['matched_weights']
    versions=read(RUN/'run_manifest.json')['identity']['software']
    return d.fingerprint(weights,versions,snapshot(['v3_channel.py','boundary.py']), 'cpu_modeA_outZ', PIN)


def work(i):
    key=f'T{i:02}'
    prefix=CACHE/'fits'
    require(not (prefix/(key+'.index.json')).exists(),('duplicate job',i))
    lock=checkpoint('snapshot.json')
    must=read(RUN/'run_manifest.json')
    source=CACHE/'inputs'/(key+'.npz')
    match(source,must['inputs']['files'][source.name])
    verify_files(OLD/'fits',must['old_inputs'][str(i)]['fits'])
    with np.load(source,allow_pickle=False) as z:
        x={k:z[k] for k in z}
    raw=x['raw']
    f,ff=ref.fft(raw,d.ALPHA)
    with np.load(OLD/'fits'/(key+'_native.npz'),allow_pickle=False) as old:
        held=old['held']
        require(np.array_equal(old['f'],f) and np.array_equal(old['H'][:8],held),
                ('cache: native H1',key))
    require(np.array_equal(held,np.stack([ref.h1(u[None,:6],u[None,6]) for u in ff])),
            ('force and native response agreement',i))
    model=get_model()
    model.count.clear()
    ref.CALLS.clear()
    records,trace,centers,changed,gammas=[],[],[],[],[]
    H=np.empty((107,6,len(f)),complex)
    fit=np.empty((2,107,6,len(f)),complex)
    signature=d.fingerprint(raw,*[x[v] for v in VARIANTS])
    n_new=Counter()
    for variant,methods in VARIANTS.items():
        offset=int(variant=='A')
        n=8-offset
        y=raw[offset:,:6]
        power=x[variant]
        require(y.shape==(n,6,2048) and power.shape==(n,6,1025) and
                d.fingerprint(power)==must['inputs']['spectra'][key][variant],('exposure',key,variant))
        out,g=model.panel(y.reshape(-1,2048),power.reshape(-1,1025),variant)
        require(tuple(out)==methods,('arms',variant))
        gamma=g.reshape(n,6)
        for method in methods:
            result=out[method].reshape(n,6,2048)
            grid,Y=ref.fft(result,d.ALPHA)
            require(np.array_equal(grid,f),'grid')
            for j in range(n):
                h=j+offset
                r=len(records)
                require(DESIGN[r]==(variant,method,h+1),('unauthorized K1 key',i,r))
                H[r]=ref.h1(Y[j:j+1],ff[h:h+1,6])
                sol,logs,stats=pole_trace.identify(H[r],f,d.ALPHA)
                n_new[variant]+=1
                modes={}
                for k,gate_id in enumerate((3,4)):
                    roots,curve=sol[gate_id]
                    require(np.isfinite(curve).all() and
                            all(q['orders']>=gate_id and np.isfinite(q['shape']).all()
                                and np.isfinite(q['f']) and np.isfinite(q['z']) for q in roots),
                            ('finite roots',key,variant,method,h+1,gate_id))
                    modes[str(gate_id)]=ref.serial(roots)
                    fit[k,r]=curve
                ident=dict(test=i,event=h+1,variant=variant,method=method)
                trace.append(dict(**ident,**logs))
                centers.extend(dict(**ident,**z) for z in stats)
                inputs=[d.fingerprint(key,h+1,c,variant,method,y[j,c],power[j,c],
                                      lock['backend_key']) for c in range(6)]
                records.append(dict(**ident,modes=modes,row_keys=inputs,
                                    response_hash=d.fingerprint(result[j]),
                                    fit_hash=d.fingerprint(f,d.ALPHA,H[r],fit[:,r])))
                changed.append(result[j])
                gammas.append(gamma[j])
    require(signature==d.fingerprint(raw,*[x[v] for v in VARIANTS]),'mutated input')
    require(tuple(n_new.items())==(('half',16),('double',16),('A',35),('B',40))
            and len(records)==107 and dict(ref.CALLS)==dict(pLSCF=107,LSFD=214),
            ('per-Test budget',i,n_new,ref.CALLS))
    cnt=model.count.copy()
    require(cnt['inputs']==186 and cnt['eb_rows']==282 and
            cnt['gamma_active']==cnt['eb_network_rows']==282-cnt['gamma_zero'] and
            cnt['B01_rows']==cnt['Wsingle_rows']==90 and cnt['Tune0_rows']==cnt['C_rows']==180
            and cnt['logical_B11.s0']==186 and cnt['logical_B11.s1']==96
            and sum(cnt[v] for v in ('gamma_one_inputs','gamma_zero_inputs','gamma_partial_inputs'))==186,
            ('row budget',key,cnt))
    require(len({x for r in records for x in r['row_keys']})==642 and
            np.isfinite(H).all() and np.isfinite(fit).all(),('unique fit rows',key))
    cnt.update(B2_rows=cnt['B01_rows']+cnt['eb_network_rows'],
               protect_rows=cnt['B01_rows']+cnt['eb_network_rows']+cnt['W_EBP_active']+cnt['protect_Tune_rows'])
    def path(suffix):
        return prefix/(key+suffix)
    save(path('.json'),records)
    packed(path('.npz'),f=f,H=H,fit=fit,held=held,gamma=np.stack(gammas),changed=np.stack(changed))
    # Full trajectories are external only. JSON keys map to zero-based sorted prediction IDs.
    data=json.dumps(trace,ensure_ascii=True,allow_nan=False,separators=(',',':'),default=lambda v:v.item())
    write(path('.trace.json.gz'),gzip.compress(data.encode(),compresslevel=4,mtime=0))
    table(path('.tracks.csv'),centers)
    files={path(ext).name:sha(path(ext)) for ext in ('.json','.npz','.trace.json.gz','.tracks.csv')}
    item=dict(test=i,pLSCF=ref.CALLS['pLSCF'],regular_LSFD=ref.CALLS['LSFD'],network=cnt,
              per_variant=n_new,files=files)
    save(path('.index.json'),item)
    return item


def main(n):
    init=checkpoint('run_manifest.json')
    flight=checkpoint('flightcheck.json')
    require(flight['pLSCF']==0 and init['pLSCF']==0 and not (CACHE/'fits').exists()
            and not (RUN/'snapshot.json').exists(),'fresh fitting namespace only')
    require(1<=n<=12 and len(set(DESIGN))==len(DESIGN)==107 and
            sum(m in BOTH for _,m,h in DESIGN)==47 and tuple(AB)==
            ('Wsingle','W-EBP','B01.s0','B11.s0','SC-Tune.s0'), 'fit design')
    (CACHE/'fits').mkdir()
    save(RUN/'snapshot.json',dict(**SCOPE,approval=APPROVAL,plan=PIN,passed=True,
         backend_key=input_snapshot(),nproc=n,methods=VARIANTS,ordered_keys_per_test=DESIGN,
         budget=LIMITS,sources=snapshot(SOURCES),S='cached V1 only',zero='verified Raw reuse',
         gates=[3,4],nfft=2048,window='exp20',reference_sets_per_event=35,holds_per_reference=3,
         simultaneous=['A_f1','A_loh','B_f1','B_loh'],bootstrap=dict(seed=298021,clusters=16,draws=4000)))
    recs=pool(work,n,'V3b.K1')
    net=Counter()
    budgets=Counter()
    for rec in recs:
        verify_files(CACHE/'fits',rec['files'])
        net.update(rec['network'])
        budgets.update(rec['per_variant'])
    calls={k:sum(r[k] for r in recs) for k in ('pLSCF','regular_LSFD')}
    require(calls['pLSCF']==LIMITS['pLSCF'] and calls['regular_LSFD']==LIMITS['regular_LSFD']
            and budgets==dict(half=512,double=512,A=1120,B=1280),'K1 coverage')
    save(CACHE/'fits/manifest.json',recs)
    save(RUN/'fits.json',dict(**SCOPE,approval=APPROVAL,plan=PIN,passed=True,**calls,
         sources=snapshot(['snapshot.json',*SOURCES]),network=net,by_variant=budgets,
         manifest=sha(CACHE/'fits/manifest.json'),retries=0,controls_refit=0))
    print('K1 done',calls,net,flush=True)


if __name__=='__main__':
    gate('V3b.K1',lambda:main(int(sys.argv[1]) if len(sys.argv)>1 else 6))

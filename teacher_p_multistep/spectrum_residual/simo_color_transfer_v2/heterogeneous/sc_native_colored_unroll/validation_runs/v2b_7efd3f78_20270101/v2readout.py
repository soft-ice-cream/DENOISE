"""Secondary mechanism readout after all ordinary fits. No pLSCF or denoiser invocation."""
from v2kit import *


def one(idx):
    start=time.monotonic()
    d0,mods=load_fit(idx)
    given=d0['H']
    freq=d0['f']
    fits=[[],[]]
    diag=[[],[]]
    ref.CALLS.clear()
    max_roundtrip=0.
    for g,gate_id in enumerate(GATES):
        for reg in range(2):
            for event in range(8):
                selected=mods[g][8*ARM.index('B11.s0')+event]
                omega=2*np.pi*np.array([p['f'] for p in selected])
                damp=np.array([p['z'] for p in selected])
                need(np.all((damp>0)&(damp<1)),'debiased damping')
                # Undo the short-window real-part correction only for the LSFD design matrix.
                u=omega*(-damp+1j*np.sqrt(1-damp*damp))
                v=u-d.ALPHA
                h1=given[8*reg+event]
                fit,vec=ref.lsfd(h1,freq,v)
                need(np.isfinite(fit).all() and np.isfinite(vec).all() and len(selected)==len(vec),'refit')
                delta=float(np.max(abs(np.abs(v+d.ALPHA)-omega),initial=0.))
                max_roundtrip=max(max_roundtrip,delta)
                roots=[dict(p,shape=z) for p,z in zip(selected,vec,strict=True)]
                diag[g].append(ref.serial(roots))
                fits[g].append(fit)
    need(max_roundtrip<1e-10 and not ref.CALLS['pLSCF'] and ref.CALLS['LSFD']==32,'readout counts')
    file=CACHE/'secondary'/key(idx)
    save(file.with_suffix('.json'),diag)
    npz(file.with_suffix('.npz'),fit=np.array(fits))
    return commit_shard('secondary',idx,[file.with_suffix('.json'),file.with_suffix('.npz')],
          seconds=time.monotonic()-start,pLSCF=0,LSFD=32,max_roundtrip=max_roundtrip,
          input_H1=d.fingerprint(given[:16]),source_poles=d.fingerprint(
               [[ref.serial(row) for row in q[8*ARM.index('B11.s0'):8*(ARM.index('B11.s0')+1)]] for q in mods]))


def run():
    lock()
    need(read(A/'fits.json')['passed'],'regular fits complete')
    if lookup('secondary',0) is None:
        one(0)
    print('readout pilot',lookup('secondary',0)['seconds'])
    z=run_shards('secondary',one,range(len(UNITS)),6)
    cnt=dict(pLSCF=sum(r['pLSCF'] for r in z),LSFD=sum(r['LSFD'] for r in z))
    need(cnt==dict(pLSCF=0,LSFD=12288),'secondary ledger')
    save(A/'readout.json',dict(**SCOPE,passed=True,secondary_only=True,**cnt,shards=z))
    print(cnt)


if __name__=='__main__':
    gate('V2.secondary',run)

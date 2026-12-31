"""Six authorized inputs only. All keys come from the approved plan and original event IDs."""
from vcommon import ETH, RES, PLAN, RUN, PIN, BOUNDARY, gate, require_pass, require, save, sha, rows, table
from d431 import INPUTS, LAYOUTS, SEEDS, TESTS, fingerprint
import importlib.util
import numpy as np
import eth_ref_check as ref


def expose(raw,i,s,dry=False):
    """Use a private module instance. Never change eth_noise.SEED in the legacy module."""
    import eth_models
    import eth_noise as old
    require(i in TESTS and s in range(6) and s>0 and old.SEED==SEEDS[1], (i,s))
    spec=importlib.util.spec_from_file_location('pinned_input',ETH/'eth_noise.py')
    source=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(source)
    source.SEED=SEEDS[s]
    x,psd,log=source.expose(raw[:8],i,0,'HetColor',5)
    require(log['max_db_error']<1.e-10 and (psd>0).all() and np.array_equal(x[:,6],raw[:8,6]),
            ('input',i,s))
    if dry:
        require(s==1,'old stream only')
        a,b,c=old.expose(raw[:8],i,0,'HetColor',5)
        require(np.array_equal(a,x) and np.array_equal(b,psd) and log==c,('noise replay',i))
    if i in ref.EXTRA:
        last,sp2,_=source.expose(raw[1:9],i,1,'HetColor',5)
        require(np.array_equal(x[1:],last[:-1]) and np.array_equal(psd[1:],sp2[:-1]),
                ('event identity',i,s))
        # The 9th output never enters the primary panel, fit or score.
    require(old.SEED==SEEDS[1],'legacy module mutated')
    return x,psd,log


def data(i,s):
    require(i in TESTS and s in range(6),(i,s))
    raw,q,tails,gap=ref.group(i)
    if not s:
        x=raw[:8]
        psd=np.broadcast_to(ref.ambient(q),(8,6,1025)).copy()
        log=dict(max_db_error=None,counts={})
    else:
        x,psd,log=expose(raw,i,s)
    return raw[:8,:,:2048],x[:,:,:2048],psd,log


def history():
    require_pass(RUN/'flightcheck.json')
    signatures=[]
    events=[]
    ledger=rows(ETH/'results/hit_segmentation.csv')
    for i in TESTS:
        raw,q,tails,gap=ref.group(i)
        z=[r for r in ledger if int(r['test'])==i]
        require(len(raw)==len(z)==int(LAYOUTS[i]['hits']) and np.isfinite(raw).all() and
                415<=q.shape[-1]<=1090 and gap>6000, i)
        x,psd,log=expose(raw,i,1,dry=True)
        signatures.append(dict(test=i,events=8,offset1_overlap=7 if i in ref.EXTRA else 0,
            original_equals_replica=True,both_hash=fingerprint(x[:,:,:2048],psd),
            native_hash=fingerprint(raw[:8,:,:2048],ref.ambient(q)),
            hammer_hash=fingerprint(x[:,6,:2048]),max_db_error=log['max_db_error']))
        floor=np.std(q,axis=1)
        for m,r in enumerate(z[:8]):
            # Frozen group() computes std over x[:,peak-420:peak-20]. Verify start time.
            f=np.fft.rfftfreq(2048,1/ref.FS)
            p=abs(np.fft.rfft(raw[m,:6,:2048],norm='ortho'))**2
            lo=p[:,(f>=.8)&(f<=10)].sum(1)
            valid=int(r['peak'])>=420 and bool((floor>0).all() and (tails[m]>0).all())
            tail=20*np.log10(tails[m]/floor) if valid else None
            prev=None if m==0 else int(r['t0'])-int(z[m-1]['t0'])
            ratio=None if m==0 or float(z[m-1]['force_N'])==0 else float(r['force_N'])/float(z[m-1]['force_N'])
            events.append(dict(test=i,layout=LAYOUTS[i]['layout'],axis=r['axis'],event=m+1,
                t0=r['t0'],peak=r['peak'],force_N=r['force_N'],quiet_samples=r['quiet_samples'],
                previous_gap_s=None if prev is None else prev/ref.FS,force_ratio=ratio,
                previous='first' if m==0 else 'valid' if prev>=8192 else 'short',
                tail_status='valid' if valid else 'short_or_zero',tail_db_mean=tail.mean() if valid else None,
                **{f'tail_db_{k}':v for k,v in zip('ABCDEF',tail if valid else [None]*6)},
                **{f'native_power_0p8_10_{k}':v for k,v in zip('ABCDEF',lo)}))
    require(len(events)==256 and sum(s['offset1_overlap'] for s in signatures)==28,'registry')
    table(RES/'events.csv',events)
    save(RES/'noise_replay.json',dict(**BOUNDARY,plan=PIN,passed=True,model_calls=0,pLSCF=0,
         events=sha(RES/'events.csv'),stream=SEEDS[1],checks=signatures))
    print('V0c historical noise input replay exact: 32 x 8, overlap events 2-8 x 4')


if __name__=='__main__':
    gate('V0c.historical_inputs',history)

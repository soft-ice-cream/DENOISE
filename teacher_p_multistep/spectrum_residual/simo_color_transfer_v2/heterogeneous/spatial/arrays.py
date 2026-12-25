"""Locked array panel. The orientation rule sees only paired MU and M estimates."""
from ema_metrics import *
import directions as dr
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from collections import defaultdict
import csv,sys,gzip
base=Path(__file__).resolve().parent
outdir=base/'artifacts'

def check():
    before=verify(outdir/'vectest')
    for k,file in [('contract','DESIGN.md'),('operator','directions.py'),('script','check.py')]:
        assert before[k]==sha(base/file)
    assert sha(dest/'emaclose/OK.json')==before['old']
    return sha(outdir/'vectest/OK.json')

def gztab(path,data):
    fields=list(dict.fromkeys(k for r in data for k in r))
    with gzip.open(path,'wt',newline='',compresslevel=5) as f:
        q=csv.DictWriter(f,fieldnames=fields);q.writeheader();q.writerows(data)

def modal_mac(a,b):
    return float(min(1.,abs(np.vdot(a,b))**2/max(norm(a)*norm(b),1.e-100)**2))

def evaluate_group(t,sp,db,x,save_ref):
    ref=t['h'];info=t['info']
    conv=lambda a:np.fft.rfft(a,axis=-1)[:,t['bins']]/info['spectrum'][t['bins']]
    u,m=conv(x['MU']),conv(x['M'])
    bank,basecheck=dr.variants(u,m)
    if sp=='W':assert np.array_equal(u,m)
    bank.update(raw=conv(x['raw']),Wjoint=conv(x['Wjoint']))
    # Blind detection is complete before any reference-based diagnostics.
    fit={};vals=[];poles=[]
    for arm,H in bank.items():
        fit[arm]=fit['MU'] if arm not in ('MU','raw','Wjoint') and sp=='W' else blind(H,info)
    for arm,H in bank.items():
        est=fit[arm]
        a,p=evaluate(t,H,est,sp,db,arm,1)
        direct=dr.geometry(ref,H)
        assert abs(direct['rel']-a['rel_frf'])<1e-10
        a.update(direct)
        # Oracle pole columns are for offline diagnostics only. No rescoring of detection.
        fixed,_=backend.vectors(H,t['fd'],t['zeta']*2*np.pi*t['fn'],info)
        for row in p:
            i=row['mode']
            truth=t['coef'][:,i]
            m0=modal_mac(truth,fixed[i])
            z=dr.local_shape(truth,fixed[i])
            row.update(fixed_mac=m0,fixed_phase=z['phase_loss'],fixed_node=z['node_unit'])
            if row['matched']:
                w=est[row['estimate']]
                phi=w['shape_re']+1j*w['shape_im']
                z=dr.local_shape(truth,phi)
                row.update(z)
        denom=a['n_eligible']+a['reported']
        a.update(soft_f1=2*sum(row.get('mac',0.) for row in p)/denom,
                fixed_mac=np.mean([row['fixed_mac'] for row in p]),
                fixed_phase=np.mean([row['fixed_phase'] for row in p if row['fixed_phase'] is not None]),
                node_total=sum(int(row['nodes']>0) for row in p),
                node_joint=sum(row['passed'] for row in p if row['nodes']>0),
                digest=sha_bytes(H))
        assert all(np.isfinite(a[key]) for key in ('soft_f1','fixed_mac','fixed_phase','rel','joint_f1'))
        vals.append(a);poles+=p
    key=dict(t['meta'],db=db,spectrum=sp)
    terms=dr.score_terms(ref,u,m)
    if sp=='W':assert abs(terms['risk_diff'])==0
    examples={}
    if save_ref:
        examples.update(bank);examples.update(reference=ref,hz=t['bins']/4.,drive=int(t['meta']['q']),
                                    true_fd=t['fd'],force=info['spectrum'][t['bins']])
    return vals,poles,dict(key,**basecheck,**terms),examples

def run(tag):
    pre=check();out=outdir/tag
    subset=int(tag[1:]);assert 0<=subset<12
    source=code('orientation.py','heterogeneous/fixture.py','heterogeneous/marginal_noise.py',
        'heterogeneous/ema_metrics.py','heterogeneous/ema_physics.py',
        *('heterogeneous/spatial/'+s for s in ['DESIGN.md','directions.py','arrays.py']))
    net,heads=models()
    waves=[];truth=[];records=[];log=[];algebra=[];snap={}
    bill=0;tasks=[]
    def collect(task):
        a,p,e,s=task.result()
        waves.extend(a);truth.extend(p);algebra.append(e)
        if s:snap.update({f"id{e['id']}_"+k:v for k,v in s.items()})
    with ProcessPoolExecutor(max_workers=2) as pool:
        for i in range(200+4*subset,204+4*subset):
            geom=structure(i)
            t=simulate(geom,(i//4)%2)
            records.append(t['audit'])
            for db in (0,5):
                for sp in SPECS:
                    (y,K),z=contaminate(t,db,sp)
                    v,n=adapt(net,heads,[(y,K)],.03);bill+=n
                    a=v[0];a.update(raw=y,Wjoint=joint(y,K))
                    z.update({k:sha_bytes(h) for k,h in a.items()})
                    assert z['raw']==z['y']
                    log.append(z)
                    tasks.append(pool.submit(evaluate_group,t,sp,db,a,subset<2 and db==0 and sp=='R'))
                    if len(tasks)>=4:collect(tasks.pop(0))
            print(i,len(waves),bill,flush=True)
        for task in tasks:collect(task)
    verify_net(net)
    assert bill==2*(17+25)*8*8 and len(waves)==32*11 and len(truth)==2*(4+11)*8*11
    for k,v in [('results',waves),('source_rows',records),('identity',log),('energy',algebra)]:tab(out/(k+'.csv'),v)
    gztab(out/'poles.csv.gz',truth)
    if snap:np.savez_compressed(out/'complex_examples.npz',**snap)
    write_ok(out,updates=0,nfe=bill,operator=pre,teacher=TEACHER,bs=bsh,
            rowcount=len(waves),polecount=len(truth),source=source,geometry=GEOM,seed=INNOV)

if __name__=='__main__':run(sys.argv[1])

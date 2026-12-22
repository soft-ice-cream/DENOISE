"""Frozen SK2 modal analysis on complex FRFs, paired at the structure level."""
import json,csv,hashlib,time,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import reader
import mechanical as ph

here=Path(__file__).resolve().parent
src=here/'run01'/'infer'
out=here/'run01'/'score'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def dump(name,o):(out/(name+'.json')).write_text(json.dumps(o,indent=2,allow_nan=False,default=lambda v:v.tolist()))
def table(name,rows):
    with (out/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader();w.writerows(rows)
def task(arg):
    p,cases=arg
    force,pre=ph.acquisition()[7:9]
    info=reader.setup(force*p['impulse'],pre*p['impulse'])
    mask=info['mask']
    freq=ph.FREQ
    fd=np.array(p['fd_hz']);zeta=np.array(p['zeta'])
    x=cases[0][2]['clean'].astype(float)
    target=reader.conform(x,info)
    norm=np.linalg.norm
    cache={}
    cols=[];poles=[];scores=[]
    for k,rep,ws in cases:
        snr=20*np.log10(norm(x)/norm(ws['raw']-x))
        for method,wave in ws.items():
            ident=dict(id=p['id'],stratum=p['stratum'],noise=k,rep=rep,method=method)
            h=digest(wave)
            if h not in cache:
                w=wave.astype(float)
                pred=reader.conform(w,info)
                pops=reader.detect(pred,info)[0]
                m,linked,goals,use=reader.score_modes(p,pops,mask,'full',reader.HISTORICAL_CUT)
                assert m['n_eligible']>0
                matches=dict(linked)
                high=set(i for i in goals if fd[i]>=160)
                band=mask&(np.min(abs(freq[:,None]-fd[goals]),axis=1)<=3)
                delta=pred-target
                v=dict(**m,f1=2*m['hits']/(m['n_eligible']+m['reported']),recall=m['hits']/m['n_eligible'],
                    high_eligible=len(high),high_hit=len(high.intersection(matches)),
                    mse=np.mean((w-x)**2),frf=norm(delta[mask])/norm(target[mask]),
                    frf_local=norm(delta[band])/norm(target[band]),frf_high_abs=norm(delta[mask&(freq>=160)]),
                    frf_norm=norm(target[mask]),frf_abs=norm(delta[mask]))
                pp=[dict(**pops[j],match=next((i for i,jj in linked if jj==j),-1)) for j in use]
                rr=[]
                for i in goals:
                    r=dict(mode=i,fd=fd[i],zeta=zeta[i],hit=int(i in matches),freq_abs='',damping_pp='')
                    if i in matches:
                        u=pops[matches[i]]
                        r.update(freq_abs=abs(u['fd']-fd[i]),damping_pp=100*abs(u['zeta']-zeta[i]))
                    rr.append(r)
                cache[h]=v,pp,rr
            v,pp,rr=cache[h]
            cols.append(dict(**ident,snr=snr,**v))
            poles.extend(dict(**ident,**r) for r in pp)
            scores.extend(dict(**ident,**r) for r in rr)
    return cols,poles,scores,len(cache)

def run():
    out.mkdir(exist_ok=True)
    assert not (out/'verification.json').exists()
    f=src/'manifest.json'
    m=json.loads(f.read_text())
    assert m['test_parents']==sha(src/'test_parents.json')
    parents=json.loads((src/'test_parents.json').read_text())
    ref=np.frombuffer(zlib.decompress(base64.b64decode((here/'dev-3-08.f32.zlib.b64').read_text())),dtype='<f4')
    assert digest(ref)==ph.BASELINE[2]['h']
    a=np.load(src/'control_308.npy')
    delta=a.astype(float)-ref
    control=dict(changed=int(np.count_nonzero(delta)),max_abs=np.max(abs(delta)),relative=np.linalg.norm(delta)/np.linalg.norm(ref))
    print('full generator check',control,flush=True)
    assert control['relative']<2e-6
    tasks=[(p,[]) for p in parents]
    for k in m['weights']:
        for rep in range(2):
            path=src/f'waves_{k}_{rep}.npz'
            assert m['hashes'][path.name]==sha(path)
            with np.load(path,allow_pickle=False) as wf:
                waves={key:wf[key] for key in wf.files if key!='ids'}
                assert wf['ids'].tolist()==[p['id'] for p in parents]
                assert digest(waves['clean'])==m['clean']
                for j,(p,cases) in enumerate(tasks):
                    assert p['clean']==digest(waves['clean'][j])
                    cases.append((k,rep,{key:w[j] for key,w in waves.items()}))
    rec=[];poles=[];modes=[];count=0
    t=time.time()
    with ProcessPoolExecutor(max_workers=2) as pool:
        for j,(v,pp,rr,n) in enumerate(pool.map(task,tasks),1):
            rec.extend(v);poles.extend(pp);modes.extend(rr);count+=n
            if j%4==0:print('parents',j,'elapsed',round(time.time()-t,2),flush=True)
    assert len(rec)==64*4*2*8 and all(np.isfinite(v['frf']+v['mse']+v['f1']) for v in rec)
    table('by_record',rec);table('reported_poles',poles);table('by_mode',modes)
    dump('verification',dict(generator=control,records=len(rec),unique_modal_fits=count,parents=len(tasks),manifest=sha(f),
         source={k:sha(here/k) for k in ['score.py','stable.py','reader.py','mechanical.py']},
         results={k.stem:sha(k) for k in out.glob('*.csv')}))
if __name__=='__main__':run()

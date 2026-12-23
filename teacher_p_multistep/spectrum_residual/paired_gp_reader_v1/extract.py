"""Frozen panel reader. No neural inference. Each OpenBLAS core is selected before import."""
import json,hashlib,gzip,os,sys,time
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import reader as rd,mechanical as mech
import sub
from threadpoolctl import threadpool_info
here=Path(__file__).resolve().parent
out=here/'artifacts'
ff=here.parent/'frequency_fusion_confirmation_v1/artifacts'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def verify(p,h=None):
    if h:assert sha(p/'OK.json')==h
    v=read(p/'OK.json')
    for k,z in v['files'].items():assert sha(p/k)==z
    return v
def sanity():
    checks=[]
    for f,band in zip([40,95,145,190],sub.BANDS):
        p=-2+2j*np.pi*f;r=3+2j
        idx=np.flatnonzero((rd.FREQ>=band[0])&(rd.FREQ<=band[1]))
        s=2j*np.pi*rd.FREQ[idx]
        h=.2+r/(s-p)+r.conjugate()/(s-p.conjugate())
        a=next(q for q in sub.subroots(h,np.ones(len(s)),idx,band) if q['order']==2)
        w=a['frequency_Hz']*2*np.pi;z=a['damping']
        checks.extend([abs(w*(-z+1j*np.sqrt(1-z*z))-p),abs(complex(a['residue_real'],a['residue_imag'])-r)])
    assert max(checks)<1e-7,checks
    return float(max(checks))
def worker(t):
    key,imp,waves,k=t
    info=rd.setup(*(a*imp for a in mech.acquisition()[7:9]))
    d=k/np.fft.irfft(k)[0]
    z={}
    for method,v in waves.items():
        h=rd.conform(v,info)
        z[method]=dict(R00=rd.detect(h,info)[0],**sub.solve(h,info,d))
        for arm,pol in z[method].items():
            for q in pol:
                assert np.isfinite([q['fd'],q['score'],q['alpha']]).all()
    return dict(key=key,arms=z)
def run(part):
    tic=time.time()
    dest=out/part
    core={'H':'Haswell','S':'Sandybridge'}[part[1]]
    mm=threadpool_info()
    names=[o['architecture'] for o in mm if o['internal_api']=='openblas']
    print('BLAS',core,names,flush=True)
    assert len(names)>=2 and all(v.lower()==core.lower() for v in names)
    tol=sanity()
    print('analytic root and residue',tol,flush=True)
    controls=part[2]=='N'
    pin='2d162a07df2a51ecb60c7b4a3c138b0fb6d387f47fe5bc82c284a98ebdbc5425'
    assert sha(ff/'summary/OK.json')==pin
    master=read(ff/'summary/OK.json')
    groups=['ND','NL'] if controls else ['P'+part[2]+str(i) for i in [2*int(part[3]),2*int(part[3])+1]]
    manifest={};nr=0
    with ProcessPoolExecutor(max_workers=2) as pool, gzip.open(dest/'chains.jsonl.gz','wt',compresslevel=4) as fp:
        for name in groups:
            src=(out if controls else ff)/name
            v=verify(src,None if controls else master['hashes'][name][0])
            assert v['teacher']=='63e57da0f39f9443a00bd1f30a9e4657f5aad1bedda87b3ed976afcd0b116a8f'
            ps=read(src/'parents.json')
            manifest[name]=sha(src/'OK.json')
            for idn in ([name[1]+'0'] if controls else ['D0','D1','L0','L1']):
                with np.load(src/('control.npz' if controls else idn+'.npz')) as a:
                    assert list(a['ids'])==[p['id'] for p in ps]
                    w={key:a[key].astype(float) for key in ['P1','F']}
                    k=a['k'];assert k.min()>0
                jobs=[([p['id'],idn],p['impulse'],{key:q[i] for key,q in w.items()},k) for i,p in enumerate(ps)]
                for rec in pool.map(worker,jobs,chunksize=2):
                    fp.write(json.dumps(rec,separators=(',',':'),allow_nan=False,default=lambda v:v.tolist())+'\n');nr+=1
                print(part,name,idn,nr,time.time()-tic,flush=True)
    assert nr==(64 if controls else 256)
    meta=dict(inputs=manifest,code=sha(here/'sub.py'),runner=sha(here/'extract.py'),blas=mm,ref=pin,n=nr,err=tol,core=core,
      nfe=0,updates=0,seconds=time.time()-tic,files={'chains.jsonl.gz':sha(dest/'chains.jsonl.gz')})
    (dest/'OK.json').write_text(json.dumps(meta,indent=2))
    print('part complete',part,nr,flush=True)
if __name__=='__main__':run(sys.argv[1])

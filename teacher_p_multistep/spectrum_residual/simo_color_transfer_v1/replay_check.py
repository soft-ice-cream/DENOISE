"""CPU replay diagnostic, no denoiser. Log field-by-field, keep bit-identical arrays."""
import os,sys
from panel import *
from numpy._core._multiarray_umath import __cpu_features__ as cpu
d=out/'replay'
mu=sys.argv[1]
zlog=[];cache={};vs=[];qt=[]
for i in range(16):
    pth=out/f'C{i:02d}';verify(pth)
    old=read(pth/'parents.json')
    x,ps,ix=new_panel(i*8,(i+1)*8,273103)
    bad=0;geom=0
    for p,t in zip(ps,old):
        assert p['id']==t['id']
        a=dict(id=t['id'],shard=pth.name,version=mu)
        for k in ('geometry','clean','first_hash','attempts','impulse','nodes','order','draw'):
            a[k]=int(p[k]==t[k])
        for k in ('fd_hz','zeta','f_hz','alpha','shape','direct_all','residue','isolated_h_peak','per_sensor_peak'):
            a['error_'+k]=float(np.max(np.abs(np.array(p[k])-np.array(t[k]))))
        bad+=1-a['clean']
        geom+=1-a['geometry']
        vs.append(a)
    olddig=read(pth/'digests.json')
    hits=0
    for db in [0,5]:
        s=amplitudes(x,ix,db)
        z=innovation(ps,db,273113)
        for n,shape in zip('WDL',train.shapes()):
            a=x+s[:,None]*(z if n=='W' else filt(z,np.sqrt(shape)))
            hits+=int(sha_bytes(a)==olddig[str(db)][n+'_raw'])
    if not bad and hits==6:cache[pth.name]=x.astype('<f4')
    zlog.append(dict(tag=pth.name,geometry_misses=geom,clean_misses=bad,raw_matches=hits))
    print(mu,zlog[-1],flush=True)
tab(d/(mu+'.csv'),vs)
save(d/(mu+'.json'),dict(cpu=cpu,shards=zlog,valid=sorted(cache)))
np.savez_compressed(d/(mu+'.npz'),**cache)
if mu=='generic':
    write_ok(d,source=sha(root/'replay_check.py'),confirmation=sha(out/'confirmation'/'OK.json'),nfe=0,updates=0)

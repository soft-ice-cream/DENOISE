from pathlib import Path
import importlib.util, json, os, time, uuid, ast, csv
import numpy as np
D=Path(__file__).resolve().parent;P=D.parents[1]
OLD=P/'diagnostics/observation_reverse_sde_multirecord_v1'
REL=P/'diagnostics/continuous_modal_prior_v0_release'
SRC=P/'experiments/continuous_modal_local_v1'
BENCH=P/'diagnostics/random_modal_gaussian_mixture'
sp=importlib.util.spec_from_file_location('frozen_previous_util',OLD/'common.py');prev=importlib.util.module_from_spec(sp);sp.loader.exec_module(prev)
read,sha,ah,archive,replace,write_json=prev.read,prev.sha,prev.ah,prev.archive,prev.replace,prev.write_json
def write(name,v):write_json(D/name,v)
def csvout(name,rows):
    with (D/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def table(rows,keys):
    fmt=lambda v:f'{v:.7g}' if isinstance(v,float) else str(v)
    return '| '+' | '.join(keys)+' |\n|'+'|'.join(['---']*len(keys))+'|\n'+'\n'.join('| '+' | '.join(fmt(r[k]) for k in keys)+' |' for r in rows)+'\n'
def rng(*ids):return np.random.default_rng(np.random.SeedSequence(ids))
MECH_NAMES=[f'Fourier_energy_{a}_{a+32}Hz' for a in range(0,256,32)]+['autocorrelation_lag1','autocorrelation_lag4','autocorrelation_lag8','last64_energy_fraction']
def mechanical(z):
    z=np.asarray(z,dtype=np.float64);f=np.fft.rfft(z,axis=-1,norm='ortho');power=abs(f)**2
    power[...,1:-1]*=2;freq=np.fft.rfftfreq(256,1/512)
    bands=np.stack([power[..., (freq>=j*32)&(freq<((j+1)*32) if j<7 else freq<=256)].sum(-1)/256 for j in range(8)],axis=-1)
    energy=np.mean(z*z,axis=-1);assert np.allclose(bands.sum(-1),energy,rtol=1e-12,atol=1e-14)
    ac=np.stack([np.sum(z[...,:-lag]*z[...,lag:],axis=-1)/(256-lag) for lag in [1,4,8]],axis=-1)
    ratio=np.divide(np.sum(z[...,-64:]**2,axis=-1),energy*256,out=np.full(energy.shape,np.nan),where=energy>0)
    return np.concatenate([bands,ac,ratio[...,None]],axis=-1)
def pair_summary(delta,indices):
    delta=np.asarray(delta);return {'mean_difference':float(delta.mean()),'median_difference':float(np.median(delta)),
       'bootstrap95':np.quantile(delta[indices].mean(1),[.025,.975]).tolist(),
       'increased':int((delta>0).sum()),'decreased':int((delta<0).sum()),'equal':int((delta==0).sum()),'records':len(delta)}
def structural(e,h):
    q,s,_=np.linalg.svd(h,full_matrices=False);rank=int((s>max(h.shape)*np.finfo(float).eps*s[0]).sum());q=q[:,:rank]
    et=(e@q)@q.T;en=e-et;a=float(np.mean(et**2));b=float(np.mean(en**2));total=float(np.mean(e**2))
    assert abs(a+b-total)<1e-11*max(1,total)
    return a,b,rank

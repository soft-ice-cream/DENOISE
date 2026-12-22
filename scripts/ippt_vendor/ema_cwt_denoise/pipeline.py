import argparse,json
import numpy as np
import yaml
from .config import Config
from .preprocess import prepare,candidates
from .denoiser import estimate,synthesize

def analyze(Y,fs,frequencies=None,*,idx_start=None,clamped_indices=None,x_coords=None,cfg=Config()):
    a,start=prepare(Y,cfg,idx_start,clamped_indices)
    f=np.sort(np.array(frequencies,float)) if frequencies is not None else candidates(a,fs,cfg)
    if f.ndim!=1 or np.any(np.diff(f)<=0) or cfg.n_freqs<3:raise ValueError("distinct candidate frequencies required")
    modes=[];ridges=np.zeros_like(a)
    for j,fc in enumerate(f):
        gap=min(abs(np.delete(f,j)-fc)) if len(f)>1 else cfg.single_gap
        m,z=estimate(a,fs,fc,gap,x_coords,cfg)
        modes.append(m)
        if z is not None:ridges[:,:z.shape[1]]+=z.real
    out=dict(modes=modes,idx_start=start)
    if cfg.reconstruction is not None:
        if cfg.reconstruction=='ridge_sum':y=ridges
        elif cfg.reconstruction=='modal_synthesis':y=synthesize(a,fs,modes)
        else:raise ValueError("reconstruction")
        out['denoised_signals']=np.concatenate([np.atleast_2d(Y)[:,:start],y],axis=1)
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument('data',help='npz with Y,fs and optional frequencies, idx_start, x_coords, clamped_indices')
    p.add_argument('--config');p.add_argument('--prefix',default='result')
    s=p.parse_args()
    cfg=Config(**(yaml.safe_load(open(s.config)) or {})) if s.config else Config()
    with np.load(s.data) as d:out=analyze(**dict(d),cfg=cfg)
    if 'denoised_signals' in out:np.save(s.prefix+'.npy',out.pop('denoised_signals'))
    with open(s.prefix+'.json','w') as f:json.dump(out,f,default=lambda o:o.tolist(),allow_nan=False)
if __name__=='__main__':main()

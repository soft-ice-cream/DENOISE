from pathlib import Path
import sys
import numpy as np
import json,hashlib

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"all_mode_review"))
import reconstruction as acq


def pack(v):
    return np.sqrt(2)*np.concatenate([v.real,v.imag],axis=-1)


def main():
    f=np.arange(40,881)/4
    z=[]
    for alpha in (.5,2,8,32):
        entries=[]
        for part in np.array_split(f,54):
            b=acq.designs(tuple(part),tuple(np.full(len(part),alpha)))[0]
            entries.append(np.fft.rfft(b.T,norm="ortho")[:,40:881])
        z.append(np.concatenate(entries))
    z=np.asarray(z)
    amp=np.linalg.norm(pack(z),axis=-1,keepdims=True)
    assert np.isfinite(amp).all() and amp.min()>0
    u=z/amp
    rng=np.random.default_rng(120264577)
    phase=np.exp(1j*rng.uniform(0,2*np.pi,len(f)))
    a,b=pack(u).reshape(-1,1682),pack(u*phase).reshape(-1,1682)
    norm=float(np.max(np.abs(np.linalg.norm(a,axis=1)-1)))
    pick=rng.choice(len(a),120,replace=False)
    gram=float(np.max(np.abs(a[pick]@a[pick].T-b[pick]@b[pick].T)))
    exact=float(np.max(np.abs(np.sum(a[pick]*a[pick],axis=1)-1)))
    noise=rng.normal(size=(512,2048))
    e=pack(np.fft.rfft(noise,norm="ortho")[:,40:881])@a[pick].T
    var=float(np.mean(np.var(e,axis=0,ddof=1)))
    assert max(gram,norm,exact)<1e-12 and .93<var<1.07
    dst=HERE/"TEMPLATES.npz"
    np.savez_compressed(dst,physical=a.astype("float32"),rotated=b.astype("float32"),freq=f,phase=phase)
    (HERE/"TEMPLATES.json").write_text(json.dumps(dict(norm_error=norm,gram_error=gram,unit_response_error=exact,
        sample_white_variance=var,sha=hashlib.sha256(dst.read_bytes()).hexdigest(),shape=a.shape),indent=2))

if __name__=="__main__":main()

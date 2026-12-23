"""Prospective missing-pole controls. No modification of positive waveforms."""
from frequency_fusion_confirmation_v1 import simulate as ref
from pathlib import Path
import numpy as np
import sys,torch,train
from frequency_fusion_confirmation_v1.simulate import m,init,filt,N
root=Path(__file__).resolve().parent
def run(tag):
    n=tag[1];dest=root/'artifacts'/tag
    net,k,meta=init(n)
    co,sha=ref.locked()
    pc=m.read(m.ref/'train_parents.json')
    for i in range(1,5):
        for j in range(4):pc.extend(m.read(ref.out/f'P{i}{j}'/'parents.json'))
    clean=[];parents=[]
    for i in range(32):
        x,p=m.mech.parent(5,271911,i)
        freq=np.array(p['fd_hz'])
        gap=abs(freq[None,:]-freq[:,None])+np.eye(len(freq))*1000
        valid=np.flatnonzero(gap.min(1)>2.)
        assert len(valid)
        r=int(np.random.default_rng([271912,i]).choice(valid))
        z=-np.array(p['alpha'])+2j*np.pi*freq
        res=np.array(p['residue'])@np.array([1.,1j])
        states=m.mech.filtered_states(z)
        unit=m.mech.acquisition()[7]
        cols=p['impulse']*(2*(z[:,None]**2*res[:,None]*states).real+2*(z*res).real[:,None]*unit)
        assert m.mech.relative(cols.sum(0),x)<2e-6
        xx=np.delete(cols,r,axis=0).sum(0).astype('f4')
        p.update(hidden_index=r,original_clean=p['clean'],clean=train.digest(xx),removed_hz=float(freq[r]))
        parents.append(p);clean.append(xx)
    for key in ('id','clean','geometry'):
        assert not {p[key] for p in parents}&{p[key] for p in pc}
    x=np.stack(clean)
    stream=[271913,1 if n=='D' else 2]
    y=x.astype(float)+filt(np.random.default_rng(stream).standard_normal(x.shape),np.sqrt(k))
    p1=net.predict(y,meta['sigma']).astype(float)
    cc,trace,_=ref.sample(net,n,y,p1,k,[271914,stream[1]],co['scales'][n]['alpha'])
    f,w,err=ref.mix(p1,cc)
    assert train.weight_hash(net)==ref.SHA
    m.save(dest/'parents.json',parents)
    np.savez_compressed(dest/'control.npz',x=x,raw=y,k=k,P1=p1,CC=cc,F=f,ids=[q['id'] for q in parents])
    m.done(dest,script=m.sha(Path(__file__)),freeze=m.sha(ref.here/'simulate.py'),calibration=sha,
      teacher=ref.SHA,split=271911,nfe=32*193,spectrum=n,observations=32,updates=0,err=err)
    print('part complete',tag,flush=True)
if __name__=='__main__':
    with torch.inference_mode():run(sys.argv[1])

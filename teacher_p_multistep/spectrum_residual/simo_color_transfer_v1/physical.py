"""Same SIMO generator as p1_simo_validation_v1/simulate.py, explicit parent split."""
import numpy as np
import train
import mechanical as mech
from types import SimpleNamespace
def physical(st,i,SPLIT):
    # Select two-DOF draws only in tier 1. No replicated copy of a single DOF.
    draw=16*(i//8)+8+(i%8) if st==1 else i
    x,p=mech.parent(st,SPLIT,draw)
    law=SimpleNamespace(local=mech.LocalLaw(None),global_law=mech.GlobalLaw({'meta':{'scale':1}}))
    spec=list(mech.specs(st))[draw%16];spec['draw']=draw
    f,z,Q,mass,K,C,drive,sensor,j,g,_,_,_,_=mech.geometry(st,SPLIT,spec,law)
    nodes=sorted(set([0,len(f)//2,len(f)-1]))
    assert drive==len(f)-1 and nodes[0]==sensor==0 and len(nodes)>1 and p['impulse']==j*g
    ds=[mech.poles(K,C,mass,drive,c) for c in nodes]
    pole=ds[0]['pole']
    assert all(np.allclose(d['pole'],pole,atol=1e-10,rtol=0) for d in ds)
    r=np.stack([d['rx'] for d in ds])
    direct=np.array([d['direct'] for d in ds])
    # Check mass-normalized modal residue identity, including driving-point feedthrough.
    fd=f*np.sqrt(1-z*z);order=np.argsort(fd)
    vr=Q[nodes,:]/np.sqrt(mass[nodes,None])
    amplitude=mech.G/mech.SCALE*vr*(Q[drive,:]/np.sqrt(mass[drive]))
    rr=(amplitude/(4j*np.pi*fd))[:,order]
    assert np.linalg.norm(rr-r)<1e-7*np.linalg.norm(r)
    assert np.allclose(amplitude.sum(1),direct,atol=1e-11)
    unit=mech.acquisition()[7];states=mech.filtered_states(pole)
    cols=j*g*(2*(pole[None,:,None]**2*r[:,:,None]*states[None,:,:]).real+amplitude[:,order,None]*unit)
    true=np.stack([mech.response(d,j*g) for d in ds])
    err=mech.relative(cols.sum(1),true)
    assert err<2.e-6 and np.array_equal(true[0].astype('<f4'),x)
    peaks=np.stack([mech.isolated_peaks(d) for d in ds])
    p.update(nodes=nodes,drive=drive,first_peak=p['isolated_h_peak'],first_hash=p['clean'],
         isolated_h_peak=np.linalg.norm(peaks,axis=0).tolist(),shape=vr[:,order].T.tolist(),
         direct_all=direct.tolist(),closure=err,per_sensor_peak=peaks.tolist())
    if st==5:
        hz=np.array(p['fd_hz'])
        gap=abs(hz[None,:]-hz[:,None])+np.eye(len(hz))*1000
        valid=np.flatnonzero(gap.min(1)>2.)
        assert len(valid),p['id']
        idx=int(np.random.default_rng([SPLIT,273100,i]).choice(valid))
        p.update(hidden_index=idx,removed_hz=float(hz[idx]))
        true=np.delete(cols,idx,axis=1).sum(1)
    X=true.astype('<f4')
    assert np.linalg.matrix_rank(X.astype(float))==len(nodes)
    p['clean']=train.digest(X)
    return X,p


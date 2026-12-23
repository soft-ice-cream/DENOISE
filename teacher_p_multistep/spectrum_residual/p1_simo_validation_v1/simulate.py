"""Generate independent parents once. Persist P1 and every spectral weight input."""
from simio import *
import sys,torch,train
from frequency_fusion_confirmation_v1 import simulate as ref
from low_frequency_calibration_v1.lowband import covariance
from frequency_fusion_confirmation_v1.simulate import m,init,filt,N

from types import SimpleNamespace
def physical(st,i):
    mech=m.mech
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
        idx=int(np.random.default_rng([272202,i]).choice(valid))
        p.update(hidden_index=idx,removed_hz=float(hz[idx]))
        true=np.delete(cols,idx,axis=1).sum(1)
    X=true.astype('<f4')
    assert np.linalg.matrix_rank(X.astype(float))==len(nodes)
    p['clean']=train.digest(X)
    return X,p

def run(tag):
    d=dest(tag);idx=int(tag[1:])
    ref.locked();net,k0,meta=init('D')
    data=[physical(st,i) for st in range(1,6) for i in range((8 if st<5 else 24)*idx,(8 if st<5 else 24)*(idx+1))]
    P=[p for x,p in data];save(d/'parents.json',P)
    old=ref.prior_data()+m.read(m.ref/'train_parents.json')
    for st in range(1,5):
        for i in range(4):old.extend(read(ref.out/f'P{st}{i}/parents.json'))
    old.extend(read(root.parent/'paired_gp_reader_v1/artifacts/ND/parents.json'))
    for part in ['DEV']+[f'C{i:02d}' for i in range(16)]:
        old.extend(read(root.parent/'p1_weight_validation_v1/artifacts'/part/'parents.json'))
    unique(P,old)
    assert not {p['first_hash'] for p in P}&{p['clean'] for p in old}
    x=np.vstack([x for x,p in data]);offsets=np.cumsum([0]+[len(p['nodes']) for p in P])
    assert len(x)==160 and len(P)==56
    obs=dict(clean=x,ids=np.array([p['id'] for p in P]),offsets=offsets,
        unit_force=m.mech.acquisition()[7],unit_pre=m.mech.acquisition()[8])
    keys=[(p['stratum'],p['draw'],c) for p in P for c in p['nodes']]
    bill=0;psd={}
    for no,n in enumerate('DL',1):
        k,sd,src=covariance(n)
        sig=float(np.load(m.out/'ID0'/(n+'_fix.npz'))['sigma'][0])
        assert abs(np.fft.irfft(k)[0]/sig**2-1)<1e-6
        obs[n+'k']=k;psd[n]=dict(source=src,sigma=sig)
        eta=np.stack([np.random.default_rng([272203,no,*kk]).standard_normal((8,N)) for kk in keys])
        background=filt(eta.reshape(-1,N),np.sqrt(k)).reshape(eta.shape)
        hat=np.mean(abs(np.fft.rfft(background))**2,axis=1)/N
        assert np.all(hat>0) and np.allclose(np.fft.irfft(hat)[:,0],np.mean(background**2,axis=(1,2)))
        obs[n+'hat']=hat
        for rep in range(2):
            z=np.stack([np.random.default_rng([272204,no,rep,*kk]).standard_normal(N) for kk in keys])
            y=x.astype(float)+filt(z,np.sqrt(k))
            v=np.vstack([net.predict(y[j:j+32],sig) for j in range(0,len(y),32)]).astype('<f4')
            assert np.isfinite(v).all() and v.shape==x.shape
            obs[n+str(rep)+'raw']=y;obs[n+str(rep)+'P1']=v
            bill+=len(x)
    assert train.weight_hash(net)==TEACHER and bill==640 and all(p.grad is None for p in net.parameters())
    np.savez_compressed(d/'waves.npz',**obs)
    save(d/'frozen.json',dict(nfe=bill,teacher=TEACHER,updates=0,split=SPLIT,hist=len(old),psd=psd,source=source(),
         waves=sha(d/'waves.npz'),parents=sha(d/'parents.json'),max_closure=max(p['closure'] for p in P)))
    print('SIMO frozen',tag,bill,flush=True)
if __name__=='__main__':
    with torch.inference_mode():run(sys.argv[1])

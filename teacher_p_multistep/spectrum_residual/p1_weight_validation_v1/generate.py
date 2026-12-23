"""Generate independent parents once. Persist P1 and every spectral weight input."""
from common_w import *
import sys,torch,train
from frequency_fusion_confirmation_v1 import simulate as ref
from low_frequency_calibration_v1.lowband import covariance
from frequency_fusion_confirmation_v1.simulate import m,init,filt,N

def remove(x,p,split,i):
    freq=np.array(p['fd_hz'])
    gap=abs(freq[None,:]-freq[:,None])+np.eye(len(freq))*1000
    valid=np.flatnonzero(gap.min(1)>2.)
    if not len(valid):raise ValueError(('No isolated mode',p['id']))
    r=int(np.random.default_rng([272103,split,i]).choice(valid))
    z=-np.array(p['alpha'])+2j*np.pi*freq
    res=np.array(p['residue'])@np.array([1.,1j])
    states=m.mech.filtered_states(z)
    unit=m.mech.acquisition()[7]
    cols=p['impulse']*(2*(z[:,None]**2*res[:,None]*states).real+2*(z*res).real[:,None]*unit)
    assert m.mech.relative(cols.sum(0),x)<2e-6
    xx=np.delete(cols,r,axis=0).sum(0).astype('<f4')
    p.update(hidden_index=r,original_clean=p['clean'],clean=train.digest(xx),removed_hz=float(freq[r]))
    return xx

def panels(tag):
    dev=tag=='DEV'
    split=272101 if dev else 272102
    if dev:
        shard=0;pos=32;neg=64
    else:
        lock=verify(out/'DEV')
        assert lock['code']==source()
        choice=read(out/'DEV/design.json')
        assert choice['confirm_null']==512 and choice['confirm_positive']%128==0
        pos=choice['confirm_positive']//64
        neg=32;shard=int(tag[1:]);assert 0<=shard<16
    P=[];X=[]
    for st in range(1,6):
        count=pos if st<5 else neg
        for i in range(shard*count,(shard+1)*count):
            x,p=m.mech.parent(st,split,i)
            if st==5:x=remove(x,p,split,i)
            X.append(x);P.append(p)
    old=ref.prior_data()+m.read(m.ref/'train_parents.json')
    for st in range(1,5):
        for i in range(4):old.extend(read(ref.out/f'P{st}{i}/parents.json'))
    old.extend(read(root.parent/'paired_gp_reader_v1/artifacts/ND/parents.json'))
    if not dev:old.extend(read(out/'DEV/parents.json'))
    unique(P,old)
    assert all(train.digest(x)==p['clean'] for x,p in zip(X,P))
    return split,P,np.stack(X),len(old)

def estimated(k,split,st,i,n):
    # K is only used here to simulate independent sensor-only data.
    w=np.random.default_rng([272105,split,st,i,n]).standard_normal((8,N))
    eps=filt(w,np.sqrt(k))
    raw=np.mean(abs(np.fft.rfft(eps))**2,axis=0)/N
    assert abs(np.fft.irfft(raw)[0]-np.mean(eps**2))<1.e-12
    assert np.all(raw>0)
    return raw

def run(tag):
    d=dest(tag)
    ref.locked()
    net,k0,meta=init('D')
    split,P,X,n_hist=panels(tag)
    save(d/'parents.json',P)
    obs=dict(clean=X,ids=np.array([p['id'] for p in P]))
    spectra={};count=0
    for code,n in enumerate('DL',1):
        k,sd,src=covariance(n)
        if n=='D':assert np.array_equal(k0,k)
        sig=float(np.load(m.out/'ID0'/(n+'_fix.npz'))['sigma'][0])
        assert np.all(k>0) and abs(np.fft.irfft(k)[0]/sig**2-1)<1e-6
        spectra[n]=dict(source=src,sigma=sig,shape=train.digest(k))
        obs[n+'k']=k
        obs[n+'hat']=np.stack([estimated(k,split,p['stratum'],p['draw'],code) for p in P])
        for rep in range(2):
            key=n+str(rep)
            z=np.stack([np.random.default_rng([272104,split,p['stratum'],p['draw'],code,rep]).standard_normal(N) for p in P])
            y=X.astype(float)+filt(z,np.sqrt(k))
            # Per-record estimator never receives this y, and P1 never receives either spectrum.
            pred=np.vstack([net.predict(y[i:i+32],sig) for i in range(0,len(y),32)]).astype('<f4')
            assert pred.shape==y.shape and np.isfinite(pred).all()
            obs[key+'P1']=pred
            obs[key+'y']=y
            count+=len(y)
            print('P1W frozen',key,len(P),flush=True)
    assert count==4*len(P) and train.weight_hash(net)==TEACHER and all(p.grad is None for p in net.parameters())
    np.savez_compressed(d/'observations.npz',**obs)
    save(d/'freeze.json',dict(teacher=TEACHER,source=BASE,split=split,code=source(),part=tag,records=count,
        nfe=count,updates=0,history_count=n_hist,spectra=spectra,meta=meta,parents=sha(d/'parents.json'),
        waves=sha(d/'observations.npz'),design=None if tag=='DEV' else sha(out/'DEV/design.json')))
if __name__=='__main__':
    with torch.inference_mode():run(sys.argv[1])

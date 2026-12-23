"""One common mechanical readout per paired record. No model dependency."""
import sys,time,hashlib
from pathlib import Path
import numpy as np,scipy.linalg as la
import modal as m
from transfer import filt
from concurrent.futures import ProcessPoolExecutor
root=Path(__file__).resolve().parent/'artifacts'
part=sys.argv[1];dst=root/part;tag=part[1:];n=tag[:-1];rep=int(tag[-1])
def checked(f):
    assert m.sha(f)==m.read(f.parent/'OK.json')['files'][f.name],str(f)
    return np.load(f)
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def run():
    t=time.time()
    parents=m.check()
    ids=[p['id'] for p in parents]
    wave=np.load(m.src/'waves_D_0.npz')
    clean=wave['clean']
    assert digest(clean)==m.read(m.src/'manifest.json')['clean'] and list(wave['ids'])==ids
    trpath=m.base/'train_v2'/'artifacts'
    X=np.load(trpath/'fit'/'verified.npy')
    assert digest(X)==m.read(trpath/'fit'/'OK.json')['clean']=='6a005e89e392b74ec540ea5387a20da21a7e6e49779d85ee1df39f980774a598'
    ps=m.read(m.ref/'train_parents.json')
    for f in ['geometry','clean','id']:assert not set(p[f] for p in parents)&set(p[f] for p in ps)
    X=X.astype(float);N=len(X)
    home=m.out/(('ID' if n in ['D','L','W'] else n)+str(rep))
    old=home/(n+'_fix.npz');z=checked(old)
    bs=trpath/(('old' if n in ['D','L','W'] else 'high' if n=='HF' else 'side')+str(rep))/old.name
    h=checked(bs);assert list(h['ids'])==ids
    g=m.read(root/tag/'OK.json')
    assert g['source']==m.sha(old)
    if g['unsupported']:
        m.done(dst,unsupported=True);return
    new=checked(root/tag/'outputs.npz')
    assert list(new['ids'])==ids
    y=z['raw'].astype(float);k=z['d'].astype(float)*float(z['sigma'][0])**2
    power=(abs(np.fft.rfft(X,norm='ortho'))**2).mean(0)
    KX=filt(X,1/k)
    S=N*np.eye(N)+KX@X.T
    coef=la.solve(S,KX@y.T,assume_a='pos')
    linear=dict(Wiener=filt(y,power/(power+k)),LMMSE=coef.T@X)
    assert np.linalg.norm(S@coef-KX@y.T)/np.linalg.norm(KX@y.T)<1e-9
    np.savez_compressed(dst/'linear.npz',ids=np.array(ids),**linear)
    preds={'clean':clean,**linear,**{j:new[j] for j in new.files if j!='ids'},
       **{q:z[q] for q in ('P1','P4C','raw','Spec')},**{q:h[q] for q in h.files if q[:2] in ('AS','BS')}}
    assert all(a.shape==(64,2048) and np.isfinite(a).all() for a in preds.values())
    tasks=[(p,{k:v[j] for k,v in preds.items()},False) for j,p in enumerate(parents)]
    rows=[];fits=0
    with ProcessPoolExecutor(max_workers=2) as pool:
        for i,(out,_,count) in enumerate(pool.map(m.one,tasks)):
            fits+=count
            for k,mets in out.items():
                for r in ['R00','R11']:
                    v=mets[r]
                    rows.append(dict(id=ids[i],st=parents[i]['stratum'],noise=n,rep=rep,model=k,reader=r,
                                  band=sum(v['b'+str(b)] for b in range(1,5)),**v))
            if i%16==15:print('elapsed',i+1,time.time()-t)
    assert len(rows)==64*len(preds)*2
    m.table(dst/'metrics.csv',rows)
    m.done(dst,unsupported=False,rows=len(rows),fits=fits,train=m.sha(trpath/'fit'/'verified.npy'),
          inputs={str(f.relative_to(m.base)):m.sha(f) for f in [old,bs,root/tag/'outputs.npz']},
          reader=m.sha(m.here/'modal.py'),seconds=time.time()-t)
if __name__=='__main__':run()

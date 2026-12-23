"""Reconstruct only the signed, archived FP32 training panel. Never train on an approximation."""
import os,sys,json,subprocess,hashlib
from pathlib import Path
from itertools import product
here=Path(__file__).resolve().parent
ref=here.parent/'run01'
dst=here/'artifacts'/'fit'
def digest(x):return hashlib.sha256(x.tobytes()).hexdigest()
def worker():
    import numpy as np, mechanical as mc
    rows=json.loads((ref/'train_parents.json').read_text())
    x,ps=mc.panel(21,128)
    assert len(ps)==len(rows)==512
    errs=[];changes=[];missing=[]
    for j,(old,new) in enumerate(zip(rows,ps)):
        assert old['id']==new['id']
        if digest(x[j])==old['clean']:continue
        assert abs(np.array(old['f_hz'])-new['f_hz']).max()<1.e-9
        w=np.array(old['fd_hz'])*2*np.pi
        r=np.array(old['residue'])@[1.,1j]
        def wave(omega):
            d=dict(pole=-np.array(old['alpha'])+1j*np.array(omega),rx=r,direct=old['direct_normalized'])
            return mc.response(d,old['impulse']).astype('<f4')
        near=wave(w)
        err=abs(near.astype(float)-x[j])
        errs.append(dict(id=old['id'],replay_hash=new['clean'],expected=old['clean'],
             max_delta_vs_archived_poles=err.max(),rms=float(np.mean(err**2)**.5)))
        if digest(near)==old['clean']:z=near
        else:
            # Invert serialization of the imaginary part to Hz within the rounding cell.
            vals=[[v for v in (v0,np.nextafter(v0,np.inf),np.nextafter(v0,-np.inf)) if v/(2*np.pi)==fd] for v0,fd in zip(w,old['fd_hz'])]
            z=None
            for q in product(*vals):
                candidate=wave(q)
                if digest(candidate)==old['clean']:
                    z=candidate;break
        if z is None:missing.append(j);continue
        changes.append(dict(id=old['id'],max_abs=float(abs(z-x[j]).max()),n=int((z!=x[j]).sum())))
        x[j]=z
    result=dict(backend=os.environ.get('OPENBLAS_CORETYPE','auto'),mismatches=errs,reconstructed=changes,missing=missing,clean=digest(x))
    print('reconstruction',result['backend'],len(errs),len(changes),missing[:15],digest(x),flush=True)
    if not missing:
        assert all(digest(w)==row['clean'] for w,row in zip(x,rows))
        assert digest(x)==json.loads((ref/'training_manifest.json').read_text())['train_clean']
        np.save(dst/'verified.npy',x)
    (dst/('match_'+result['backend']+'.json')).write_text(json.dumps(result,indent=1))
    return 1 if missing else 0
if __name__=='__main__':
    if sys.argv[1]=='worker':sys.exit(worker())
    for cpu in ['auto','Haswell','SkylakeX']:
        env=os.environ.copy()
        if cpu!='auto':env['OPENBLAS_CORETYPE']=cpu
        if subprocess.run([sys.executable,__file__,'worker'],env=env).returncode==0:
            os.execve(sys.executable,[sys.executable,'-u',str(here/'fit.py'),'fit'],env)
    raise RuntimeError('historical panel not recovered')

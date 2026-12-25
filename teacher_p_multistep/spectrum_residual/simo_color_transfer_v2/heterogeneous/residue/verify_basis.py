"""No torch, no measurements, no training."""
from polefit import *
import ippt_plscf
from pathlib import Path
import json,hashlib,sys
root=Path(__file__).resolve().parent
out=root/'artifacts'/sys.argv[1]
rng=np.random.default_rng(278100)
def rand(sh):return rng.normal(size=sh)+1j*rng.normal(size=sh)
def err(y,x):return float(np.linalg.norm(y-x)/np.linalg.norm(x))
ls=[dict(f=f,z=z) for f,z in [(201.5,.017),(610,.012),(621.5,.018),(1031.,.004)]]
p=roots(ls)
m=len(p); s=2j*np.pi*freq[:,None]
u=rand((m,3,1));v=rand((m,1,4))
z=u*v
Z=rand((2,3,4)).real*.0001
def wave(r):
    w=np.einsum('km,mij->kij',1/(s-p),r)+np.einsum('km,mij->kij',1/(s-p.conj()),r.conj())
    return (w+Z[0]+Z[1]*(s[:,:,None]/abs(s).max())**2).transpose(2,1,0)
Y=wave(z)
H=np.stack([Y,2*Y,.15*Y])
F=(.1+rng.random((4,len(s))))*np.exp(-s.T*rng.uniform(.01,.07,(4,1)))
a,y1,c=fit(H,ls)
b,y2,d=fit(H,ls,F)
rot=[2,1,3,0]
k,_,_=fit(H,[ls[i] for i in rot])
old=ippt_plscf.residues(Y.transpose(2,1,0),freq,p)
F1=[compare(factors(q),factors(r)) for q,r in zip(a[1],z)]
P=1j*freq[:,None]*2*np.pi
B=rand((m,3,4)).real
ar=B*(p*p/(p-p.conj()))[:,None,None]
ha=np.einsum('km,mij->kij',P**2/((P-p)*(P-p.conj())),B).transpose(2,1,0)
ra,ya,_=fit(ha[None],ls)
small=dict(waveform=err(y1,H),forced=err(y2,H),amplitudes=err(a[0],z),
    force_residue=err(b[0],z),permutation=err(k,a[:,rot]),independent_acceleration=err(ra[0],ar),
    reference_ls=max(1-mac(x['shape'],factors(q)[0][:,0]) for x,q in zip(old,a[0])),
    fractions=max(abs(1-x['fraction']) for x in F1),linear=err(a[2],.15*a[0]),
    gain=max(abs(x['amp']-1) for x in F1),phase=max(x['phase_mae'] for x in F1))
_,wrong,_=fit(H,ls[:2]+ls[3:])
_,bad,_=fit(H/F[None,:,None,:],ls)
_,_,dup=fit(H,ls+[ls[0]])
e,yy,none=fit(H,[])
assert max(small.values())<1e-9 and err(wrong,H)>1e-5 and err(bad,H)>1e-5
assert dup['deficient'] and len(e[0])==0 and none['rank']==2 and c['rank']==d['rank']==2*m+2
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
log=dict(tolerance=1e-9,error=small,missing_pole_rel=err(wrong,H),wrong_force_rel=err(bad,H),
    design=c,forced_design=d,duplicated=dup,empty=none,
    code={f:sha(root/f) for f in ['PROTOCOL.md','polefit.py','verify_basis.py']},
    files={'source.txt':sha(out/'source.txt')},updates=0,nfe=0)
print(log)
(out/'OK.json').write_text(json.dumps(log,indent=2,allow_nan=False)+'\n')

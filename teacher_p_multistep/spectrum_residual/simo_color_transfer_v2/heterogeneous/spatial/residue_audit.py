"""Attribution after blind detection. No reference enters candidate construction."""
from itertools import permutations
import numpy as np
from numpy.linalg import norm
from ippt_plscf import mac,pair
from ema_effects import parts
from directions import local_shape
FREQ=np.arange(40,301)*4.

def residues(h,basis):
    """All pole pairs in one fit. h[drive,receiver,frequency] with real coefficients."""
    f=np.array([p['f'] for p in basis])
    z=np.array([p['z'] for p in basis])
    if len(f)==0:return np.empty((0,3,4),complex),False,0.
    assert np.all((z>0)&(z<1))
    p=2*np.pi*f*(1j-z/np.sqrt(1-z*z))
    s=2j*np.pi*FREQ[:,None]
    a=1/(s-p);b=1/(s-p.conj())
    X=np.c_[a+b,1j*(a-b),np.ones(len(s)),(s/abs(s).max())**2]
    A=np.r_[X.real,X.imag];scale=norm(A,axis=0)
    y=h.transpose(2,1,0).reshape(len(s),-1)
    co,_,rank,sv=np.linalg.lstsq(A/scale,np.r_[y.real,y.imag],rcond=1.e-10)
    co=co/scale[:,None];k=len(f)
    return (co[:k]+1j*co[k:2*k]).reshape(k,3,4),rank==A.shape[1],float(sv[-1]/sv[0])

def svd_shape(y):
    u,w,v=np.linalg.svd(y,full_matrices=False)
    return u[:,0],(w[0]-w[1])/max(w[0],1.e-150),w[0]**2/max(w@w,1.e-150)

def shap(v):
    z=np.zeros(3)
    for perm in permutations(range(3)):
        idx=0
        for a in perm:
            j=idx|(1<<a)
            z[a]+=(v[j]-v[idx])/6
            idx=j
    assert abs(z.sum()-(v[-1]-v[0]))<1e-10
    return z

def decompose(tag,U,M,A,B,ref):
    H=[U,M];basis=[A,B];map0=[pair(ref,x,8) for x in basis]
    matching=[{i:int(mac(ref[i]['shape'],r[j]['shape'])>=.80) for i,j in g.items()}
              for r,g in zip(basis,map0)]
    counts=[(len(ref),len(r),len(g),sum(g.values())) for r,g in zip(basis,matching)]
    w=100*sum(1/sum(q[:2]) for q in counts)
    tot=parts(counts[1],counts[0],matching[1],matching[0])
    rows=[]; keys=('poles','direction','drive')
    fit=[[residues(h,y) for h in H] for y in basis]
    orth=[];phase_err=[]
    for t in sorted(set(map0[0])&set(map0[1])):
        r=ref[t]['shape']
        k=[e[t] for e in map0]
        obs=np.array([mac(r,basis[m][k[m]]['shape']) for m in range(2)])
        delta=int(obs[1]>=.8)-int(obs[0]>=.8)
        row=dict(tag,target=t,rf=ref[t]['f'],df_M=B[k[1]]['f']-ref[t]['f'],df_U=A[k[0]]['f']-ref[t]['f'],
                  original_U=obs[0],original_M=obs[1],cross=delta,observed_pp=w*delta)
        values=np.empty(8)
        sep=[];shape=[];ratio=[];stable=True
        for b in range(2):
            Z=[fit[b][i][0][k[b]] for i in range(2)]
            lengths=[norm(v,axis=0) for v in Z]
            ratio.append(fit[b][0][2])
            if not all(f[1] for f in fit[b]) or min(v.min()/max(norm(v),1.e-150) for v in lengths)<1.e-10:
                stable=False
                break
            for i in (0,1):
                for j in (0,1):
                    u,g,a=svd_shape(Z[i]*(lengths[j]/lengths[i])[None,:])
                    values[b+2*i+4*j]=mac(r,u)
                    sep.append(g);shape.append(a)
            if sep[-1]>1.e-6:
                u=svd_shape(Z[1])[0]
                v=svd_shape(Z[1]*np.exp(1j*np.array([.1,-.8,.4,1.2])))[0]
                phase_err.append(abs(mac(u,v)-1))
        stable=stable and min(sep,default=0.)>1e-8
        if stable:
            err=max(abs(values[[0,7]]-obs));orth.append(err)
            stable=bool(err<1.e-8 and np.array_equal(values[[0,7]]>=.8,obs>=.8))
        row.update(resolved=int(stable),min_condition=min(ratio),gap=min(sep,default=None),rank1=min(shape,default=None))
        if stable:
            crosses=w*shap((values>=.8).astype(float))
            real=shap(values)
            row.update({f'cell_{i}':v for i,v in enumerate(values)})
            row.update(margin=min(abs(values-.8)))
        else:crosses=real=np.zeros(3)
        for i,n in enumerate(keys):row[n+'_pp']=crosses[i];row[n+'_mac']=real[i]
        row.update(unresolved_pp=0. if stable else w*delta)
        assert abs(sum(crosses)+row['unresolved_pp']-row['observed_pp'])<1.e-9
        rows.append(row)
    total=dict(tag,**tot)
    total.update({k+'_pp':sum(r[k+'_pp'] for r in rows) for k in (*keys,'unresolved')})
    total.update(resolved=sum(r['resolved'] for r in rows),rebuild=max(orth,default=0.),invariance=max(phase_err,default=0.))
    assert abs(sum(total[k+'_pp'] for k in (*keys,'unresolved'))-total['mac_flip_pp'])<1.e-8
    assert total['invariance']<1.e-9
    return total,rows

def fixed_modes(H,ref):
    z,ok,invcond=residues(H,ref)
    if not ok:return dict(fixed_n=0,fixed_mac=None,fixed_share=None,fixed_hit=None)
    vals=[(s,v,a) for m,r in zip(z,ref,strict=True) for u,g,a in [svd_shape(m)] if g>1e-8
          for s,v in [(mac(u,r['shape']),int(mac(u,r['shape'])>=.8))]]
    return dict(fixed_n=len(vals),fixed_mac=np.mean([r[0] for r in vals]) if vals else None,
                fixed_share=np.mean([r[2] for r in vals]) if vals else None,
                fixed_hit=np.mean([r[1] for r in vals]) if vals else None)

"""Cross-impact validation. An omission is refitted on the proposing impact alone."""
from features_xh import *
from numpy.linalg import norm
import paired as p
import polefit as pf
from ippt_plscf import mac,pair
from marginal_noise import roots as csd_roots

def solve(H,f,modes):
    # H[drive,response,freq]. Real-valued impulse responses with shared complex poles.
    n,c,k=H.shape;m=len(modes)
    assert k==len(f)
    s=2j*np.pi*f[:,None]
    v=pf.roots(modes)
    a=1/(s-v);b=1/(s-v.conj())
    X=np.c_[a+b,1j*(a-b),np.ones(k),(s/abs(s).max())**2]
    B=np.r_[X.real,X.imag]
    d=norm(B,axis=0)
    y=H.reshape(n*c,k).T
    coef,_,rk,sv=np.linalg.lstsq(B/d,np.r_[y.real,y.imag],rcond=1e-10)
    coef/=d[:,None]
    R=(coef[:m]+1j*coef[m:2*m]).reshape(m,n,c).transpose(0,2,1)
    return (X@coef).T.reshape(n,c,k),R,int(2*m+2-rk)

def err(x,ref):return float(norm(x-ref)/norm(ref))
def energy(x):return (x.real**2+x.imag**2).sum((0,1))
def whiten(mat,obs):
    # left multiplication in sensor coordinates, independently at each frequency/drive
    return np.einsum('dfij,djf->dif',mat,obs)

def risks(x,force,target,B):
    residual=target-x*force[:,None,:]
    return np.stack([energy(residual),energy(whiten(B,residual))])

def predict_side(h,catalog,f,y,force,B,radius):
    # All fits take h only. No validation observation or pooled table in hypotheses.
    full,R,rk=solve(h,f,catalog)
    loss=risks(full,force,y,B)
    den=risks(np.zeros_like(full),force,y,B)
    assert np.all(den.sum(axis=1)>0)
    rows=[]
    for i,m in enumerate(catalog):
        smaller,_,r2=solve(h,f,catalog[:i]+catalog[i+1:])
        change=risks(smaller,force,y,B)-loss
        loc=abs(f-m['f'])<=radius
        ratios=change.sum(1)/den.sum(1)
        locval=change[:,loc].sum(1)/den.sum(1)
        rows.append(dict(proposal=i,fd=m['f'],zeta=m['z'],D=ratios[0],DK=ratios[1],
                         locD=locval[0],locDK=locval[1],bins=int(loc.sum()),dfull=rk,domit=r2))
    return rows

def panel(h_all,first,second,one,two,f,ya,yb,fa,fb,ba,bb,pooled,tol):
    # Cross checks with force and spectral weights from the validation impact.
    qa=predict_side(first,one,f,yb,fb,bb,tol)
    qb=predict_side(second,two,f,ya,fa,ba,tol)
    links=[pair(pooled,u,tol/2,True) for u in (one,two)]
    records=[];drop={'base':[], 'D':[], 'DK':[]}
    for i,mode in enumerate(pooled):
        a,b=[m.get(i) for m in links]
        hits=[d[k] for d,k in ((qa,a),(qb,b)) if k is not None]
        rec=dict(index=i,fd=mode['f'],zeta=mode['z'],A=a,B=b,n_dir=len(hits))
        for rule in ('D','DK'):
            pos=sum(r[rule]>0 for r in hits)
            rec[rule+'_support']=pos
            rec[rule+'_A']=qa[a][rule] if a is not None else None
            rec[rule+'_B']=qb[b][rule] if b is not None else None
            if hits and not pos:drop[rule].append(i)
        records.append(rec)
    solutions={}
    for rule,lst in drop.items():
        keep=[j for j in range(len(pooled)) if j not in lst]
        rows=[pooled[j] for j in keep]
        fit,r,defect=solve(h_all,f,rows)
        if lst:
            rows=[dict(w,shape=np.linalg.svd(v,full_matrices=False)[0][:,0]) for v,w in zip(r,rows,strict=True)]
        solutions[rule]=rows,fit,r,keep,defect
    return qa,qb,records,solutions

def grade(ref,pred,tol):
    if tol==8:return p.score(ref,pred)
    ix=pair(ref,pred,tol)
    mm={i:mac(ref[i]['shape'],pred[j]['shape']) for i,j in ix.items()}
    yes={i for i,w in mm.items() if w>=.8}
    n=len(ref)+len(pred)
    def avg(x):return float(np.mean(x)) if len(x) else None
    return (dict(R=len(ref),P=len(pred),J=len(yes),paired=len(ix),miss=len(ref)-len(yes),unmatched=len(pred)-len(ix),
            rejected=len(ix)-len(yes),f1=2*len(yes)/n if n else None,soft=2*sum(mm.values())/n if n else None,
            freq_f1=2*len(ix)/n if n else None,shape=avg(list(mm.values())),
            df=avg([abs(ref[i]['f']-pred[j]['f']) for i,j in ix.items()]),
            dz=avg([100*abs(ref[i]['z']-pred[j]['z']) for i,j in ix.items()])),ix,mm,yes)

def evaluate(args):
    tag,bank,F,original,truth,R,f,detect,tol,folds=args
    scores=[];singles=[];pool=[];modes=[]
    sides=sorted({i for a,b,h in folds for i in (a,b)})
    # Only these strikes are observed by the validation rules for each fold.
    raw=bank['raw']
    B=csd_roots(bank['K'])[0]
    one={(m,i):p.weighted(bank[m],F,[i]) for i in sides for m in ['raw','Wjoint','MU','M']}
    rods={k:detect(H) for k,H in one.items()}
    for a,b,h in folds:
        # Fold-specific pair. Neither holder in this function depends on the held-out reference.
        for meth in ('raw','Wjoint','MU','M'):
            hs=p.weighted(bank[meth],F,[a,b])
            both=detect(hs)
            ca,cb=rods[meth,a],rods[meth,b]
            qa,qb,records,answers=panel(hs,one[meth,a],one[meth,b],ca,cb,f,raw[:,a],raw[:,b],
                      F[:,a],F[:,b],B[:,a],B[:,b],both,tol)
            # Reference quantities are used from here on for scoring only.
            target=p.weighted(original,F,[a,b])
            hold=p.weighted(original,F,[h])
            ref=truth if truth is not None else detect(hold)
            key=dict(tag,holdout=h,method=meth)
            for g,lst,src,dst in [(ca,qa,a,b),(cb,qb,b,a)]:
                _,link,mm,yes=grade(ref,g,tol);inv={j:i for i,j in link.items()}
                for j,q in enumerate(lst):
                    i=inv.get(j)
                    singles.append(dict(key,train=src,valid=dst,reference=i,matched=int(i is not None),
                              joint=int(i in yes),mac=mm.get(i),weak=ref[i].get('weak') if i is not None else None,**q))
            hits={};before=None
            for stage,(pred,fit,r,keep,defect) in answers.items():
                met,ix,mm,yes=grade(ref,pred,tol);inv={j:i for i,j in ix.items()}
                hits[stage]=yes
                if stage=='base':
                    before=ix
                    for j,q in enumerate(records):
                        i=inv.get(j)
                        pool.append(dict(key,**q,reference=i,paired=int(i is not None),joint=int(i in yes),
                                   mac=mm.get(i),weak=ref[i].get('weak') if i is not None else None))
                weak=[];weakerr=[];singular=0;extras=0
                for i,v in enumerate(ref):
                    j=ix.get(i);u=pred[j] if j is not None else None
                    only=sum(abs(t['f']-v['f'])<=2*tol for t in ref)==1
                    neighbors=sum(abs(t['f']-v['f'])<=tol for t in pred)
                    extras+=int(only)*max(0,neighbors-1);singular+=int(only)
                    err_amp=sgn=None
                    if R is not None and v['weak']:
                        if j is not None:
                            sgn=np.linalg.svd(r[j],compute_uv=False)[0]/np.linalg.svd(R[i],compute_uv=False)[0]-1
                            err_amp=abs(sgn);weakerr.append(err_amp)
                        weak.append(err_amp if err_amp is not None else 1.)
                    modes.append(dict(key,stage=stage,ref=i,fd=v['f'],zeta=v['z'],near=v.get('near'),weak=v.get('weak'),
                                     j=keep[j] if j is not None else None,mac=mm.get(i),joint=int(i in yes),
                                     df=abs(u['f']-v['f']) if u else None,dz=100*abs(u['z']-v['z']) if u else None,
                                     isolated=int(only),neighbors=neighbors,amp=sgn))
                total=len(ref);cov=sum(q['n_dir']>0 for q in records)
                scores.append(dict(key,stage=stage,**met,drop=len(both)-len(pred),n_link=cov,
                         agree=sum(q['n_dir']==2 for q in records),isolated=singular,extra=extras,
                         lost=len(hits['base']-yes),won=len(yes-hits['base']),
                         n_amp=len(weakerr),amp_matched=np.mean(weakerr) if weakerr else None,
                         amp_missed1=np.mean(weak) if weak else None,defect=defect,
                         raw_frf=err(hs,target),fit_frf=err(fit,target),direct=err(hs*F[:,h,None,:],original[:,h]),
                         forecast=err(fit*F[:,h,None,:],original[:,h])))
    return scores,singles,pool,modes

def controls():
    # Coefficient and shape agreement with original readout; risk differences and held-out exclusion.
    rng=np.random.default_rng(281404)
    f=p.hz
    H=rng.normal(size=(4,3,len(f)))+1j*rng.normal(size=(4,3,len(f)))
    ls=[dict(f=232.,z=.004),dict(f=540.,z=.012),dict(f=554.,z=.015)]
    z,r,defect=solve(H,f,ls);r0,z0,_=pf.fit(H[None],ls)
    err0=max(err(r,r0[0]),err(z,z0[0]));assert err0<1e-10 and not defect
    noise=rng.normal(size=H.shape)+1j*rng.normal(size=H.shape)
    ff=rng.normal(size=(4,len(f)))+1j*rng.normal(size=(4,len(f)))
    A=np.broadcast_to(np.eye(3),(4,len(f),3,3))
    y=z*ff[:,None,:]
    qa=predict_side(H,ls,f,y,ff,A,8);assert min(t['D'] for t in qa)>0
    assert max(abs(t['D']-t['DK']) for t in qa)<1e-12
    h,_,_=solve(H,f,ls[1:])
    qb=predict_side(H,ls,f,h*ff[:,None,:],ff,A,8)
    assert qb[0]['D']<0
    residuals=[risks(h,ff,y+v,A)-risks(z,ff,y+v,A) for v in [noise,-noise,noise*0]]
    delta=abs((residuals[0]+residuals[1])/2-residuals[2]).max();assert delta<1.e-10
    return dict(regr=err0,Dmin=min(t['D'] for t in qa),Dneg=qb[0]['D'],noise_closure=delta)

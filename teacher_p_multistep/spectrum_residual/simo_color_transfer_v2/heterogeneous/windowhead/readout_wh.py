"""Frozen pooling and independent scoring. Estimate poles, then change the LSFD source only."""
import numpy as np
from numpy.linalg import norm,svd
from cross_validation import solve,grade,err,mac
import paired as p
from store_wh import digest
def mag(R):return svd(R,compute_uv=False)[...,0]
def average(a):return np.mean(a) if len(a) else None
def shape(r):return svd(r,full_matrices=False)[0][:,0]
def evaluate(tag,waves,F,X,truth,phys,f,detect,tol,folds,split):
    scores=[];modes=[]
    for a,b,h in folds:
        ix=[a,b]
        H={m:p.weighted(x,F,ix) for m,x in waves.items()}
        choices={};memo={}
        for name,hs in H.items():
            sig=digest(hs)
            if sig not in memo:memo[sig]=detect(hs)
            choices[name]=memo[sig]
        arms=[(m,m,m) for m in H]
        if split:
            arms+=[('M_W','M','Wjoint'),('M_raw','M','raw')]
        def fit(proposals,source):
            fitted,r,defect=solve(H[source],f,choices[proposals])
            table=[dict(m,shape=shape(v)) for m,v in zip(choices[proposals],r,strict=True)]
            return fitted,r,defect,table
        sols={m:fit(pr,src) for m,pr,src in arms}
        # Nothing below is used for pole choice, gate, fitter, or nominee acceptance.
        clean=p.weighted(X,F,ix)
        hold=p.weighted(X,F,[h]);hf=F[:,h,None,:];hx=X[:,h]
        ref=truth if truth is not None else detect(hold)
        assert len(ref)>0
        if truth is not None:
            true=mag(phys);weak=np.flatnonzero([u['weak'] for u in truth])
            keep=weak
        else:
            _,rn,ref_defect=solve(hold,f,ref)
            true=mag(rn)
            assert ref_defect==0
            keep=np.arange(len(ref));weak=[]
        fixed={}
        for src,hs in H.items():
            if len(keep):
                _,r,defect=solve(hs,f,ref)
                assert not defect
                fixed[src]=r
        for m,pr,src in arms:
            ht=H[src];hp=H[pr]
            hfitted,R,defect,ls=sols[m]
            row,idx,mm,yes=grade(ref,ls,tol)
            if pr==src:
                check=grade(ref,choices[pr],tol)
                assert (row['P'],row['J'],idx)==(check[0]['P'],check[0]['J'],check[1])
            else:
                assert idx==grade(ref,choices['M'],tol)[1]
            sig=digest(np.array([(q['f'],q['z']) for q in ls],float))
            full=dict(tag,holdout=h,method=m)
            fixed_err=[];free=[];allw=[];bias=[];signed=[]
            for k in keep:
                item=ref[k];j=idx.get(k)
                r=fixed[src][k]
                v=mag(r)/true[k]-1
                u=mag(R[j])/true[k]-1 if j is not None else None
                if u is not None:
                    free.append(u)
                allw.append(abs(u) if u is not None else 1.)
                fixed_err.append(v)
                left=shape(r)
                met=mac(left,item['shape'])
                if truth is not None:
                    bias.append(v)
                    signed.append(np.vdot(phys[k],r).real/norm(phys[k])**2)
                modes.append(dict(full,mode=k,frequency=item['f'],zeta=item['z'],near=item.get('near'),
                    weak=item.get('weak'),matched=int(j is not None),joint=int(k in yes),ref_s1=true[k],
                    fixed_bias=v,fixed_abs=abs(v),fixed_mac=met,fixed_signed=signed[-1] if truth is not None else None,
                    free_bias=u,free_abs=abs(u) if u is not None else None,missed1=allw[-1],
                    estimated=ls[j]['f'] if j is not None else None,free_mac=mm.get(k)))
            scores.append(dict(full,nominate=pr,fit_source=src,**row,pole_digest=sig,
                 deficiency=defect,direct=err(ht*hf,hx),nom_direct=err(hp*hf,hx),forecast=err(hfitted*hf,hx),
                 direct_frf=err(ht,clean),nom_frf=err(hp,clean),modal_frf=err(hfitted,clean),
                 held_frf=err(ht,hold),modal_held=err(hfitted,hold),
                 fixed_bias=average(bias),fixed_abs=average(np.abs(bias)),signed=average(signed),
                 weak_free=average(free) if truth is not None else None,
                 weak_matched=average(np.abs(free)) if truth is not None else None,
                 weak_miss=average(allw) if truth is not None else None,
                 fixed_repeat_abs=average(np.abs(fixed_err)) if truth is None else None,
                 fixed_repeat_bias=average(fixed_err) if truth is None else None))
    return scores,modes

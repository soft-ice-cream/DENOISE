"""Frozen pLSCF proposals -> LSFD -> scoring. No pole, true/noiseless waveform or other hammer enters inference."""
import numpy as np
from numpy.linalg import norm
from paired_sources import p,tx
from cross_validation import solve,grade,err
from readout_wh import shape,mag
from chains import trace,deficit
from mfops import mode_response
TESTS=['A0','A1','B0','B1']
DIRECT=['raw','Wjoint','MC','CC','M',*TESTS]
READOUT=['M','CC',*TESTS]
METHODS=DIRECT+[a+'_W' for a in READOUT]
def mean(x):return float(np.mean(x)) if len(x)>0 else None
def ip(x,y):return (x.conj()*y).real.sum(axis=(-2,-1))
def sq(x):return ip(x,x)
def compare(estimate,ref):
    amp=mag(estimate)/mag(ref)
    return dict(gain=amp,complex_error=np.sqrt(sq(estimate-ref)/sq(ref)),retained=ip(estimate,ref)/sq(ref))
def estimate_modes(peak,freq,H):
    fit,R,d=solve(H,freq,peak)
    assert d==0 and np.isfinite(R).all() and np.isfinite(fit).all()
    return fit,R,[dict(v,shape=shape(r)) for v,r in zip(peak,R,strict=True)]
def metrics(tag,signals,x,Ftime,bins,phys,book,mem):
    freq=bins*(.25 if tag['panel']=='F' else 4.)
    sim=phys is not None;frame=tag['panel']=='F';tol=.5 if frame else 8.
    F=tx(Ftime,bins);X=tx(x,bins)
    spectra={m:tx(s,bins) for m,s in signals.items()}
    methods=METHODS
    for a,b,h in p.folds[:1] if sim else p.folds:
        anchor=dict(tag,holdout=h)
        H={m:p.weighted(spectra[m],F,[a,b]) for m in DIRECT}
        # pLSCF does not see any references. Only identical spectra reuse a pole nomination.
        blind={};resolved={}
        for m in DIRECT:
            key='MC' if tag['spectrum']=='W' and m in ['CC',*TESTS] else m
            if key!=m:assert np.array_equal(H[m],H[key])
            if key not in blind:blind[key]=trace(H[m],freq,frame)
            blind[m]=blind[key]
        for m in methods:
            pr=m.removesuffix('_W');src=pr if m==pr else 'Wjoint'
            resolved[m]=(pr,src,*estimate_modes(blind[pr][0],freq,H[src]))
        target=p.weighted(X,F,[a,b]);hold=p.weighted(X,F,[h])
        if sim:ref,truthR=phys
        else:
            ref=trace(hold,freq,frame)[0]
            _,truthR,d=solve(hold,freq,ref)
            assert d==0
        assert len(ref)>0
        fd=np.array([v['f'] for v in ref]);z=np.array([v['z'] for v in ref])
        weak=np.array([bool(v.get('weak',0)) for v in ref])
        truth=mode_response(truthR,ref,fd)
        _,cleanR,d=solve(target,freq,ref)
        assert d==0
        samewindow=mode_response(cleanR,ref,fd)
        fixed={}
        for m in DIRECT:
            _,R,d=solve(H[m],freq,ref)
            assert d==0
            fixed[m]=mode_response(R,ref,fd)
        hf=F[:,h,None,:];hx=X[:,h]
        for m in methods:
            pr,src,fit,R,ls=resolved[m]
            score,idx,mac,yes=grade(ref,ls,tol)
            if m==pr:
                original,series=blind[pr]
                _,j0,_,y0=grade(ref,original,tol)
                assert j0==idx and y0==yes
                reasons=dict(deficit(ref,ls,series,tol,idx,mac,yes))
                for j,item in enumerate(ls):
                    book['poles'].append(dict(anchor,method=m,candidate=j,fd=item['f'],zeta=item['z'],order=item['order'],
                        chain=item['chain'],length=item['orders'],amplitude=mag(R[j])))
            else:
                assert idx==grade(ref,resolved[pr][-1],tol)[1]
                reasons=None
            n=len(ref);present=np.array([k in idx for k in range(n)])
            which=np.flatnonzero(present);loc=np.array([idx[j] for j in which],int)
            success=np.array([k in yes for k in range(n)])
            r=np.zeros_like(truthR);r[which]=R[loc]
            g=np.zeros_like(truth)
            if len(loc):g[which]=mode_response(R[loc],[ls[u] for u in loc],fd[which])
            comp=compare(g,truth);res=mag(r)/mag(truthR)
            f1=np.array([ls[j]['f'] for j in loc]);zz=np.array([ls[j]['z'] for j in loc])
            df=np.abs(f1-fd[which])/fd[which];dz=np.abs(zz-z[which])/z[which]
            ge=comp['complex_error'];ag=np.abs(comp['gain']-1.)
            uerror=abs(res-1.)
            q=signals[src][:,[a,b]];clean=x[:,[a,b]]
            lab=dict(anchor,method=m)
            book['scores'].append(dict(lab,nominate=pr,readout=src,**score,recall=len(yes)/n,
              precision=len(yes)/len(ls) if ls else None,false=len(ls)-len(yes),
              forecast=err(fit*hf,hx),direct=err(H[src]*hf,hx),
              frf=err(H[src],target),modal_frf=err(fit,target),held=err(H[src],hold),
              wave_rel=err(q,clean),wave_nmse=err(q,clean)**2,wave_mse=np.mean((q-clean)**2),
              df_rel=mean(df),dz_rel=mean(dz),mac_avg=mean(list(mac.values())),
              residue=mean(uerror[which]),residue1=uerror.mean(),amp=mean(ag[which]),amp1=ag.mean(),
              cpx=mean(ge[which]),cpx1=ge.mean(),weak_cpx1=mean(ge[weak]),weak_amp1=mean(ag[weak]),
              weak_mac_n=int((weak&present).sum()) if sim else None,
              weak_mac=mean([mac[k] for k in which if weak[k]]) if sim else None,
              fixed_error=np.mean(sq(fixed[src]-truth)/sq(truth)),
              window_error=np.mean(sq(fixed[src]-samewindow)/sq(samewindow))))
            for k in range(n):
                found=idx.get(k)
                reason='joint' if k in yes else ('mac' if found is not None else (reasons[k]['reason'] if reasons is not None else 'not_paired'))
                book['modes'].append(dict(lab,mode=k,fd=fd[k],zeta=z[k],weak=ref[k].get('weak'),near=ref[k].get('near'),
                    j=found,joint=int(success[k]),mac=mac.get(k),reason=reason,
                    fhat=ls[found]['f'] if found is not None else None,zhat=ls[found]['z'] if found is not None else None,
                    rel_res=res[k],gain=comp['gain'][k],cpx1=ge[k],proj=comp['retained'][k]))
        for key,g0 in [('reference',truth),('window',samewindow)]:
            for m in DIRECT:
                index=(h,key,m)
                if tag['batch']=='O':
                    mem[index]=(fixed[m]-g0,g0)
                    continue
                eo,ref0=mem.pop(index)
                assert np.allclose(ref0,g0,rtol=1e-12,atol=1e-12)
                ev=fixed[m]-g0;den=sq(g0)
                assert np.min(den)>0
                u,v=ip(eo,g0)/den,ip(ev,g0)/den
                total=.5*(sq(eo)+sq(ev))/den;cross=ip(eo,ev)/den;spread=.5*sq(eo-ev)/den
                ct=u*v;st=.5*(u-v)**2
                perp_o=eo-u[:,None,None]*g0;perp_v=ev-v[:,None,None]*g0
                co=ip(perp_o,perp_v)/den;so=.5*sq(perp_o-perp_v)/den
                for lhs,rhs in [(total,cross+spread),(cross,ct+co),(spread,st+so)]:
                    np.testing.assert_allclose(lhs,rhs,rtol=1e-10,atol=1e-10)
                for k,t in enumerate(ref):
                    book['geometry'].append(dict(panel=tag['panel'],uid=tag['uid'],cluster=tag['cluster'],db=tag['db'],
                        spectrum=tag['spectrum'],holdout=h,method=m,target=key,mode=k,fd=fd[k],weak=t.get('weak'),near=t.get('near'),
                        E=total[k],C=cross[k],S=spread[k],Cpar=ct[k],Spar=st[k],Cperp=co[k],Sperp=so[k],
                        proj=1+(u[k]+v[k])/2,proj_o=1+u[k],proj_v=1+v[k],ref_energy=den[k]))

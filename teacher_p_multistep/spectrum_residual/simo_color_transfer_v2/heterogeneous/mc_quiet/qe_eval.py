"""Exact historical solver and grading; derivative audit tables use labels only after nomination."""
from qe_core import *
from mfscore import trace,estimate_modes,grade,err,mean
from qe_truss import truss
from qe_weak import weak

def setup(pn,x,Ftime,phys):
    ix=ps.grid(pn);frame=pn=='F'
    freq=ix*(.25 if frame else 4.)
    F=ps.tx(Ftime,ix);X=ps.tx(x,ix)
    sim=phys is not None
    sets=[]
    for a,b,h in (ps.p.folds[:1] if sim else ps.p.folds):
        target=ps.p.weighted(X,F,[a,b]);hold=ps.p.weighted(X,F,[h])
        native=ps.p.weighted(X,F,[0,1,2])
        ref=phys[0] if sim else trace(hold,freq,frame)[0]
        assert len(ref)
        sets.append((a,b,h,ref,native,hold,target))
    return ix,frame,freq,F,X,sets

def chain_effect(tag,book,ref,tol,freq,H,oldls,oldyes):
    keep=[v for v in oldls if v['orders']>=4]
    _,idx0,_,j0=grade(ref,oldls,tol)
    assert j0==oldyes
    _,idxf,_,jf=grade(ref,keep,tol)
    fit,R,L=estimate_modes(keep,freq,H)
    z,idx,macs,j4=grade(ref,L,tol)
    assert idx==idxf
    jk={k for k in oldyes if oldls[idx0[k]]['orders']>=4}
    u=1/(len(oldls)+len(ref));v=1/(len(keep)+len(ref))
    delta=[2*len(oldyes)*(v-u),2*(len(jk)-len(oldyes))*v,2*(len(jf)-len(jk))*v,2*(len(j4)-len(jf))*v]
    assert abs(sum(delta)-(z['f1']-2*u*len(oldyes)))<1e-11
    book['chain'].append(dict(tag,P3=len(oldls),P4=len(keep),R=len(ref),J3=len(oldyes),Jk=len(jk),Jf=len(jf),J4=len(j4),
        denominator=delta[0],removed=delta[1],reassign=delta[2],lsfd=delta[3],lost=len(oldyes-j4),gained=len(j4-oldyes)))
    return fit,R,L,z,idx,macs,j4

def score(tag,book,signals,x,prep):
    bins,frame,freq,F,X,sets=prep
    tol=.5 if frame else 8.
    pn=tag['panel']
    spectra={n:ps.tx(q,bins) for n,q in signals.items()}
    replay=(tag['kind']=='Added' and tag['db']==5 and tag['spectrum']!='W' and tag['cal']=='K')
    sweep=(tag['kind']=='Added' and tag['db'] in (0,5) and tag['cal'] in ('K','L4'))
    for a,b,h,ref,native,held,target in sets:
        sub=[a,b];hf=F[:,h,None,:];hx=X[:,h]
        H={n:ps.p.weighted(q,F,sub) for n,q in spectra.items()}
        blind={};cache={}
        for n,q in H.items():
            key=q.tobytes()
            if key not in cache:cache[key]=trace(q,freq,frame)
            blind[n]=cache[key]
        den=(abs(spectra['raw'][:,sub]-X[:,sub])**2).sum()
        scale=(abs(X[:,sub])**2).sum()
        for m in [*signals]+[n+'_W' for n in signals if n in ('A0','A1')]:
            pr=m.removesuffix('_W');src=pr if pr==m else 'Wjoint'
            label=dict(tag,method=m,holdout=h)
            original,series=blind[pr];qh=H[src]
            fit,R,L=estimate_modes(original,freq,qh)
            z,idx,macs,yes=grade(ref,L,tol)
            if m==pr:
                _,ii,_,jj=grade(ref,original,tol)
                assert idx==ii and yes==jj
            if replay and pn=='T':
                truss(book,label,qh,freq,ref,L,R,idx,macs,yes,native,held,hf,hx)
            if replay and pn=='Q' and m in ('B0','B1'):
                weak(book,label,ref,L,series,idx,macs,yes)
            true=x[:,sub];pred=signals[src][:,sub]
            e=(abs(spectra[src][:,sub]-X[:,sub])**2).sum()
            metrics=dict(direct=err(qh*hf,hx),frf=err(qh,target),held=err(qh,held),wave_nmse=err(pred,true)**2,
                err_energy=e,noise_energy=den,base_energy=scale,band_nmse=e/scale,noise_nmse=den/scale)
            for gate in ([3,4] if sweep and not m.startswith('B') else [3]):
                if gate==4:fit,R,L,z,idx,macs,yes=chain_effect(label,book,ref,tol,freq,qh,L,yes)
                mac_avg=mean(list(macs.values()))
                df=mean([abs(ref[i]['f']-L[j]['f'])/ref[i]['f'] for i,j in idx.items()])
                dz=mean([abs(ref[i]['z']-L[j]['z'])/ref[i]['z'] for i,j in idx.items()])
                extra=dict(weak_mac_n=sum(int(ref[k].get('weak',0)) for k in idx) if pn=='Q' else None)
                book['scores'].append(dict(label,gate=gate,**z,**metrics,**extra,recall=len(yes)/len(ref),
                    precision=len(yes)/len(L) if L else None,false=len(L)-len(yes),forecast=err(fit*hf,hx),
                    modal_frf=err(fit,target),df_rel=df,dz_rel=dz,mac_avg=mac_avg))

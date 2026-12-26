"""Modal readout. All reconstructions finish before the reference or force is used."""
from qe_eval import setup,trace,estimate_modes,grade,err,mean
from qe_core import ps,np
import hashlib

def score(tag,book,signals,x,prep,cal_noise,gates=(3,4)):
    bins,frame,freq,F,X,sets=prep
    tol=.5 if frame else 8.
    pn=tag['panel']
    spectra={n:ps.tx(q,bins) for n,q in signals.items()}
    Z=ps.tx(cal_noise.reshape(signals['raw'].shape),bins)
    for a,b,h,ref,native,held,target in sets:
        sub=[a,b];hf=F[:,h,None,:];hx=X[:,h]
        H={n:ps.p.weighted(q,F,sub) for n,q in spectra.items()}
        cache={}
        den=(abs(spectra['raw'][:,sub]-X[:,sub])**2).sum()
        scale=(abs(X[:,sub])**2).sum()
        paired=(abs(Z[:,sub])**2).sum()
        true=x[:,sub]
        for name,qh in H.items():
            key=hashlib.sha256(qh.tobytes()).digest()
            if key not in cache:
                rows=[]
                ls,_=trace(qh,freq,frame)
                for gate in gates:
                    r=ls if gate==3 else [v for v in ls if v['orders']>=4]
                    fit,R,L=estimate_modes(r,freq,qh)
                    z,idx,macs,yes=grade(ref,L,tol)
                    df=mean([abs(ref[i]['f']-L[j]['f'])/ref[i]['f'] for i,j in idx.items()])
                    dz=mean([abs(ref[i]['z']-L[j]['z'])/ref[i]['z'] for i,j in idx.items()])
                    mac_avg=mean(list(macs.values()))
                    extra=dict(weak_mac_n=sum(int(ref[k].get('weak',0)) for k in idx) if pn=='Q' else None)
                    rows.append(dict(gate=gate,**z,**extra,recall=len(yes)/len(ref),
                        precision=len(yes)/len(L) if L else None,false=len(L)-len(yes),forecast=err(fit*hf,hx),
                        modal_frf=err(fit,target),df_rel=df,dz_rel=dz,mac_avg=mac_avg))
                cache[key]=rows
            pred=signals[name][:,sub]
            e=(abs(spectra[name][:,sub]-X[:,sub])**2).sum()
            metrics=dict(direct=err(qh*hf,hx),frf=err(qh,target),held=err(qh,held),wave_nmse=err(pred,true)**2,
                    err_energy=e,noise_energy=den,matched_energy=paired,base_energy=scale,band_nmse=e/scale,noise_nmse=den/scale)
            for row in cache[key]:
                book['scores'].append(dict(tag,method=name,holdout=h,**metrics,**row))

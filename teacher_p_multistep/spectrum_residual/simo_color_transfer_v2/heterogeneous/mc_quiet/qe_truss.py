"""Leave one proposal out and evaluate a fixed frequency assignment. Reference labels used only here."""
import numpy as np
from scipy.signal import find_peaks
from chains import spectrum,shape_fields
from cross_validation import err
from ippt_plscf import mac
from mfscore import estimate_modes

def truss(book,tag,H,freq,ref,ls,R,idx,macs,yes,native,held,hf,hx):
    f=np.asarray(freq,float)
    assert H.shape==native.shape==held.shape==hx.shape==(4,3,len(f))
    assert hf.shape==(4,1,len(f)) and np.linalg.norm(hx)>0
    rev={int(j):int(k) for k,j in idx.items()}
    assert len(rev)==len(idx) and set(yes)<=set(idx)
    assert all(abs(ref[k]['f']-ls[j]['f'])<=8. for k,j in idx.items())
    ids=tuple(range(len(ls)))
    dr=[min(abs(q['f']-v['f']) for v in ref) for q in ls]
    kind=[0 if j in rev else (1 if dr[j]<=8. else 2) for j in ids]
    peaks={}
    for src,h in [('native',native),('held',held)]:
        for key,y in spectrum(h).items():
            ix,info=find_peaks(y,prominence=3.,wlen=17)
            peaks[src+'_'+key]=(f[ix],info['prominences'])
    def support(hz):
        out={}
        for key,(fp,prom) in peaks.items():
            i=int(np.argmin(abs(fp-hz))) if len(fp) else None
            out[key+'_peak']=int(i is not None and abs(fp[i]-hz)<=8.)
            out[key+'_hz']=float(fp[i]) if i is not None else None
            out[key+'_prom']=float(prom[i]) if i is not None else None
        return out
    cache={}
    def fit(keep):
        if keep not in cache:
            pred,_,resolved=estimate_modes([ls[j] for j in keep],f,H)
            shapes={j:v['shape'] for j,v in zip(keep,resolved,strict=True)}
            cache[keep]=(float(err(pred*hf,hx)),shapes)
        return cache[keep]
    full,_=fit(ids)
    cells=[]
    for mask in range(4):
        keep=tuple(j for j in ids if kind[j]==0 or (kind[j]&mask))
        _,shapes=fit(keep)
        cells.append({k:float(mac(ref[k]['shape'],shapes[j])) for k,j in idx.items()})
    for j,q in enumerate(ls):
        k=rev.get(j)
        u=np.asarray(q['shape']).reshape(-1)
        assert len(u)==3 and np.isfinite(u).all() and np.linalg.norm(u)>0
        power=abs(u)**2
        sv=np.linalg.svd(R[j],compute_uv=False)
        drop,_=fit(tuple(i for i in ids if i!=j))
        book['roots'].append(dict(tag,candidate=j,fd=q['f'],zeta=q['z'],chain=q['chain'],
                 length=q['orders'],order=q['order'],kind=('matched','near','away')[kind[j]],
                 mode=k,paired=int(k is not None),joint=int(k in yes),mac=macs.get(k),nearest_dr=dr[j],
                 amplitude=float(np.linalg.norm(R[j])),fraction=sv[0]**2/(sv@sv) if sv[0]>0 else None,
                 sv_gap=1-sv[1]/sv[0] if sv[0]>0 else None,mpc_null=np.sum(power**2)/power.sum()**2,
                 forecast=full,forecast_delete=drop,delete_delta=drop-full,**shape_fields(u),**support(q['f'])))
    totals=np.zeros(8,float)
    for k,t in enumerate(ref):
        j=idx.get(k);vals=[v.get(k) for v in cells];comps=[None]*6
        if j is not None:
            assert abs(vals[3]-macs[k])<1e-9 and (vals[3]>=.80)==(k in yes)
            d=np.array([int(v<.80) for v in vals])
            a,n,g,b=d
            en=np.array([n-a,b-g]);ef=np.array([g-a,b-n])
            nh,nl=np.maximum(en,0).mean(),np.maximum(-en,0).mean()
            fh,fl=np.maximum(ef,0).mean(),np.maximum(-ef,0).mean()
            comps=[nh-nl,fh-fl,nh,nl,fh,fl]
            assert a+comps[0]+comps[1]==b
            totals+=np.r_[d,nh,nl,fh,fl]
        book['refs'].append(dict(tag,mode=k,fd=t['f'],zeta=t['z'],j=j,
            paired=int(j is not None),joint=int(k in yes),mac0=vals[0],macN=vals[1],
            macF=vals[2],macNF=vals[3],dN=comps[0],dF=comps[1],
            harmN=comps[2],helpN=comps[3],harmF=comps[4],helpF=comps[5]))
    a,n,g,b,nh,nl,fh,fl=totals
    assert b==len(idx)-len(yes) and a+(nh-nl)+(fh-fl)==b
    book['share'].append(dict(tag,P=len(ls),R=len(ref),paired=len(idx),J=len(yes),
        near=kind.count(1),away=kind.count(2),rejected=int(b),forecast=full,
        D0=int(a),DN=int(n),DF=int(g),DNF=int(b),dN=nh-nl,dF=fh-fl,
        harmN=nh,helpN=nl,harmF=fh,helpF=fl))

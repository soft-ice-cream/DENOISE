"""Score the fixed SIMO chain. No labels or windowing enter Models.outputs."""
from collections import defaultdict
import numpy as np
import eth_ref_check as ref


def truth(a,i):
    return [dict(m,shape=np.array(m['shape'])@np.array([1,1j]))
            for m in a['groups'][str(i)]['reference']]


def metric(r,p,fit,held):
    links=ref.compare(r,p)
    hits=[v for v in links if v['mac']>=.8]
    err=np.linalg.norm(fit-held,axis=(1,2))/np.linalg.norm(held,axis=(1,2))
    z=dict(f1=200*len(hits)/(len(r)+len(p)),J=len(hits),U=len(p)-len(links),
           rejected=len(links)-len(hits),loh=float(err.mean()))
    samples=defaultdict(list)
    for v in links:
        shape=r[v['i']]['shape']
        pred=p[v['k']]['shape']
        samples['mac'].append(v['mac'])
        for n,c in enumerate(ref.CENTERS):
            if v['i']==min(range(len(r)),key=lambda j:abs(r[j]['f']-c)):
                samples[f'mac{n+1}'].append(v['mac'])
        # Compare C/A, D/B, E/A and F/B after removing the arbitrary modal phase.
        for j in range(2,6):
            q=j%2
            if min(abs(shape[j]),abs(shape[q]),abs(pred[j]),abs(pred[q]))==0:continue
            ratio=(pred[j]/pred[q])/(shape[j]/shape[q])
            for label in ('', 'CDEF'[j-2]):
                samples['amp_db'+label].append(abs(20*np.log10(abs(ratio))))
                samples['phase_deg'+label].append(abs(np.angle(ratio,deg=True)))
            samples['amp_pct'].append(100*abs(abs(ratio)-1))
    for v in hits:
        samples['df'].append(v['df_pct'])
        samples['dz'].append(v['dz_pct'])
    return z,samples,[(v['i'],p[v['k']]['z']) for v in hits]


def score(r,f,Y,F,native,k,alpha):
    rows={g:[] for g in (3,4)}
    pooled={g:defaultdict(list) for g in rows}
    damp={g:defaultdict(list) for g in rows}
    for a in range(0,8,k):
        ids=np.arange(a,a+k)
        held=np.delete(native,ids,axis=0)
        sol=ref.identify(ref.h1(Y[ids],F[ids]),f,alpha)
        if k==8:
            # No disjoint ninth hit. Report only a separately named delete-one diagnostic.
            cv={3:[],4:[]}
            for j in ids:
                other=ids[ids!=j]
                for g,(_,v) in ref.identify(ref.h1(Y[other],F[other]),f,alpha).items():
                    cv[g].append(np.linalg.norm(v-native[j])/np.linalg.norm(native[j]))
        for g,(p,fit) in sol.items():
            z,s,d=metric(r,p,fit,held if k<8 else native)
            if k==8:
                z.pop('loh')
                z['loo7']=float(np.mean(cv[g]))
            rows[g].append(z)
            for key,v in s.items():pooled[g][key].extend(v)
            for i,v in d:damp[g][i].append(v)
    for g in rows:
        stats={key:np.mean([x[key] for x in rows[g]]) for key in rows[g][0]}
        s=pooled[g]
        for key,v in s.items():
            stats[key]=(np.median if key in ('df','dz') else np.mean)(v)
        if s['mac']:stats['mac_p10']=np.quantile(s['mac'],.1)
        if s['df']:stats['df_p90']=np.quantile(s['df'],.9)
        std=[np.std(z,ddof=1)*100 for z in damp[g].values() if len(z)>=2]
        if std:stats['std_zeta_pp']=np.mean(std)
        assert all(np.isfinite(v) for v in stats.values())
        yield dict(gate=g,K=k,**stats)


def panel(models,i,start,x,s,native):
    a=models.audit
    alpha=a['alpha']
    r=truth(a,i)
    y=x[:,:6,:ref.N]
    out,gamma=models.outputs(y.reshape(-1,2048),s.reshape(-1,1025))
    # Window AFTER inference. The hammer never enters a model.
    f,t=ref.fft(native[...,:ref.N],alpha)
    F=t[:,6]
    assert np.array_equal(x[:,6],native[:,6])
    held=np.stack([ref.h1(u[None,:6],u[None,6]) for u in t])
    rows=[]
    for method,z in out.items():
        _,Y=ref.fft(z.reshape(y.shape),alpha)
        for k in ([1] if start=='native' else [1,2,4,8] if method=='Raw' else [1,2]):
            for row in score(r,f,Y,F,held,k,alpha):
                rows.append(dict(test=i,method=method,**row))
    return rows,gamma.reshape(8,6)

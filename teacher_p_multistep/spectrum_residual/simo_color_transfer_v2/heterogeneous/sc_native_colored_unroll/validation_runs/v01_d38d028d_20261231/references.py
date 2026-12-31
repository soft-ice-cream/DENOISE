"""Gate V1.0. Reuse native() and record the roots handed to the unmodified lsfd()."""
import sys
from vcommon import (RUN, RES, PLAN, ETH, PIN, BOUNDARY, gate, require, save, read, sha,
                     require_pass, table, work)
from d431 import (A4, R4, LAYOUTS, ALPHA, TESTS, REST, assemble, event_key, fingerprint,
                  pool_map, seal_shard, stamp, verified)
import numpy as np
from unittest.mock import patch
import eth_ref_check as ref
from eth_score import truth
from geometry import phys, relative, modes

SOURCES=('references.py','geometry.py')
GRID=(2048,8192)
WINDOW=(ALPHA,0.)


def folder():
    return work()/'references'


def rkey(i,j):
    return f'T{i:02}_{R4[j]}'


def load(i,j):
    return read(folder()/(rkey(i,j)+'.json'))


def capture(x,j):
    """Keep exact native-frequency order and LSFD input order separately."""
    n,alpha=GRID[j],WINDOW[j]
    solver=ref.lsfd
    rec=[]
    def tap(h,f,v):
        fit,shape=solver(h,f,v)
        rec.append((h,f,v.copy(),fit,shape))
        return fit,shape
    with patch.object(ref,'lsfd',tap):
        arr=ref.native(x,n,alpha)
    require(len(rec)==1,'one LSFD per reference')
    h,f,roots,fit,sh=rec[0]
    require(np.isfinite(h).all() and np.isfinite(fit).all() and np.isfinite(sh).all(),
            'nonfinite reference')
    ids=np.argsort(abs(roots+alpha),kind='stable')
    u=roots[ids]+alpha
    require(len(arr)==len(roots) and all(np.array_equal(m['shape'],sh[k])
            for k,m in zip(ids,arr,strict=True)), 'LSFD/root order')
    error=float(max(abs(phys(arr)-u),default=0.))
    require(error<1e-10,('representative root',error))
    # The stored roots are not reconstructed from rounded frequency/damping columns.
    return dict(modes=ref.serial(arr),root_input_index=ids.tolist(),
                v_real=roots[ids].real.tolist(),v_imag=roots[ids].imag.tolist(),
                native_h1=fingerprint(f,h),native_fit=fingerprint(fit),
                recovery_max=error,fit_err=relative(fit,h)),arr,h,fit


def principal(anchor):
    return [min((k for k,m in enumerate(anchor) if abs(m['f']-u)<=2*ref.DF),
                key=lambda k:abs(anchor[k]['f']-u),default=None) for u in ref.CENTERS]


def row(i,j,a,rec,anchor):
    arr=rec[1]
    links={v['i']:v for v in ref.compare(anchor,arr)}
    cover=[any(abs(m['f']-z)<=2*ref.DF for m in arr) for z in ref.CENTERS]
    data=dict(test=i,layout=LAYOUTS[i]['layout'],reference=R4[j],A=event_key(A4[a]),
        n_roots=len(arr),empty=int(not arr),covered=sum(cover),complete4=int(all(cover)),
        cover_bits=''.join(str(int(c)) for c in cover),native_fit_err=rec[0]['fit_err'])
    for m,k in enumerate(principal(anchor),1):
        v=links.get(k)
        issue='anchor_missing' if k is None else 'unpaired' if v is None else (
            'invalid_zeta' if anchor[k]['z']==0 else 'MAC_reject' if v['mac']<.8 else 'hit')
        data[f'state_{m}']=issue
        data[f'dz_pct_{m}']=v['dz_pct'] if v is not None and issue!='invalid_zeta' else None
        data[f'mac_{m}']=v['mac'] if v is not None else None
    return data


def job(args):
    i,j,version=args
    key=rkey(i,j)
    if (folder()/(key+'.index.json')).is_file():
        return verified(folder(),key,version)
    x=ref.group(i)[0][:8]
    anchor=truth(read(ETH/'results/ref_modal_audit.json'),i)
    ref.CALLS.clear()
    bundle=[capture(x[list(a)],j) for a in A4]
    require(ref.CALLS=={'pLSCF':70,'LSFD':70},dict(ref.CALLS))
    quality=[]
    for a,(rec,r,H,_) in enumerate(bundle):
        data=row(i,j,a,bundle[a],anchor)
        b=A4.index(REST[a])
        _,p,_,fit=bundle[b]
        links=ref.compare(r,p)
        hits=sum(u['mac']>=.8 for u in links)
        data.update(complement=event_key(A4[b]),complement_roots=len(p),
                    complement_f1=200.*hits/(len(p)+len(r)) if r else None,
                    complement_J=hits,complement_rejected=len(links)-hits,
                    complement_U=len(p)-len(links),complement_fit_err=relative(fit,H))
        rec.update(A=data['A'],quality=data,complement_links=links)
        quality.append(data)
    path=folder()/(key+'.json')
    save(path,[v[0] for v in bundle])
    require(any(r['n_roots'] for r in quality),('empty_reference_group',key))
    return seal_shard(folder(),key,version,[path],dict(**ref.CALLS,
        main=sum(d['covered'] for d in quality),complete=sum(d['complete4'] for d in quality),
        empty=sum(d['empty'] for d in quality),root_error=max(v[0]['recovery_max'] for v in bundle)))


def stats(values):
    arr=np.array([v for v in values if v is not None])
    if not len(arr):
        return dict(n=0,median=None,p10=None,p90=None,iqr=None,sample_sd=None)
    require(np.isfinite(arr).all(),'NaN in stability values')
    p,q,med,r,t=np.quantile(arr,[.1,.25,.5,.75,.9])
    return dict(n=len(arr),median=med,p10=p,p90=t,iqr=r-q,
                sample_sd=np.std(arr,ddof=1) if len(arr)>1 else None)


def summarize(tab):
    out,stability={},[]
    for j,name in enumerate(R4):
        z=[r for r in tab if r['reference']==name]
        require(len(z)==2240 and len({(r['test'],r['A']) for r in z})==len(z),'A4 coverage')
        for k,c in enumerate(ref.CENTERS,1):
            state=[r[f'state_{k}'] for r in z]
            for measure in ('mac','dz_pct'):
                stability.append(dict(reference=name,mode=k,center_hz=c,metric=measure,
                    opportunities=len(z),frequency_cover=sum(r['cover_bits'][k-1]=='1' for r in z),
                    frequency_coverage=sum(r['cover_bits'][k-1]=='1' for r in z)/len(z),
                    unpaired=state.count('unpaired'),MAC_reject=state.count('MAC_reject'),
                    invalid=state.count('invalid_zeta'),missing_anchor=state.count('anchor_missing'),
                    **stats([r[f'{measure}_{k}'] for r in z])))
        coverage=sum(r['covered'] for r in z)
        pairs=[r['complement_f1'] for r in z if r['complement_f1'] is not None]
        require(pairs,'no complementary score')
        out[name]=dict(opportunities=8960,covered=coverage,coverage=coverage/8960,
            subsets=2240,complete4=sum(r['complete4'] for r in z),
            complete4_fraction=sum(r['complete4'] for r in z)/2240,
            all_folds=8960,complete4_folds=sum(r['complete4']*4 for r in z),
            empty=sum(r['empty'] for r in z),complement_directed=len(pairs),
            complement_f1=float(np.mean(pairs)),per_mode=[r['frequency_cover']
            for r in stability if r['reference']==name and r['metric']=='mac'])
    table(RES/'reference_stability.csv',stability)
    both=sum(a['complete4']*b['complete4'] for a,b in zip(
        (r for r in tab if r['reference']==R4[0]),(r for r in tab if r['reference']==R4[1]),strict=True))
    return out,both


def check_snapshot():
    v0=require_pass(RUN/'V0.json')
    require(sha(RUN/'snapshot.json')==v0['snapshot'],'locked design')
    snapshot=read(RUN/'snapshot.json')
    for file,expected in snapshot['source_hashes'].items():
        require(sha(RUN/file)==expected,('locked implementation changed',file))
    require(sha(PLAN/'protocol.json')==snapshot['protocol'],'protocol changed')
    return v0


def main():
    v0=check_snapshot()
    require(ALPHA==ref.WINDOWS['exp20'] and ref.DF==.048828125,'window or spacing changed')
    version=stamp('GateV1.0',[v0['snapshot'],sha(ETH/'results/ref_modal_audit.json')],SOURCES)
    jobs=[(i,j,version) for i in TESTS for j in range(2)]
    keys=[rkey(i,j) for i,j,_ in jobs]
    rec=assemble(pool_map(job,jobs,int(sys.argv[1]),'Gate V1.0'),keys,version)
    tab=[r['quality'] for i,j,_ in jobs for r in load(i,j)]
    table(RES/'reference_quality.csv',tab)
    sums,both=summarize(tab)
    warn=[]
    if sums[R4[0]]['coverage']<.90:warn.append('R4_short_coverage_below_90')
    if sums[R4[0]]['complement_f1']<80:warn.append('R4_short_complement_F1_below_80')
    if any(v['empty'] for v in sums.values()):warn.append('empty_reference')
    counts={k:sum(r['details'][k] for r in rec) for k in ('pLSCF','LSFD')}
    require(counts==dict(pLSCF=4480,LSFD=4480),'R4 calls')
    save(folder()/'manifest.json',rec)
    out=dict(**BOUNDARY,passed=True,plan=PIN,model_calls=0,**counts,windows=sums,
        warnings=warn,full_modal_claim_on_hold=bool(warn),both_complete=both,
        both_complete_folds=4*both,max_root_error=max(r['details']['root_error'] for r in rec),
        manifest=sha(folder()/'manifest.json'),version=version,
        quality=sha(RES/'reference_quality.csv'),stability=sha(RES/'reference_stability.csv'))
    save(RES/'gate_V1_0.json',out)
    print('Gate V1.0',out,flush=True)


if __name__=='__main__':
    gate('Gate V1.0',main)

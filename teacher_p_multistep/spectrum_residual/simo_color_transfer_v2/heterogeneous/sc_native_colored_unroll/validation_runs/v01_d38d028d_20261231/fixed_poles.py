"""Fixed-root attribution, separate from all free-pole detection scores."""
import sys
import numpy as np
from vcommon import RES, PIN, BOUNDARY, gate, require_pass, require, save, work, sha
from d431 import (A4, REST, IA, IS, IT, IH, PAIR, FIT, R4, TESTS, INPUTS, ALPHA, stamp,
                  verified, pool_map, assemble, packed, seal_shard, fingerprint)
from edge_stats import (FIDX, EDGE, MASK, inputs, windows, mean, fold_summary, validate_fit_archive)
from geometry import ratio, phys
import eth_ref_check as ref

SOURCES=('fixed_poles.py','edge_stats.py','geometry.py','references.py')
METHODS=('B11.s0','B11.s1','Raw','Raw2')
SIMPLE=('fit_err','native_err','loh')
MODAL=('phase','amp','mac','angle')
FHITS=np.array([[k for k,(m,h) in enumerate(FIT)
                 if m in METHODS and set(h)<=set(rest)] for rest in REST],dtype=int)
require(FHITS.shape==(70,18),'fixed fit whitelist')
LANE=np.full((70,140),-1,dtype=int)
LANE[np.arange(70)[:,None],FHITS]=np.arange(18)[None,:]
for a,sel in enumerate(FHITS):
    require(sum(len(FIT[k][1])==2 for k in sel)==6 and
            all(len(FIT[k][1])==1 or FIT[k][0]=='Raw' for k in sel),'fixed fit K')
LOCATION={m:LANE[IA,FIDX[m]] for m in METHODS}
require(all((x>=0).all() for x in LOCATION.values()),'ineligible fixed fit')


def norm(x,den):
    d=np.linalg.norm(den)
    return np.linalg.norm(x-den)/d if d>0 else np.nan


def refit(d,L,refs,j):
    n=max(len(r) for r in refs)
    size=(70,18)
    Z=np.full((*size,n,6),np.nan+0j,complex)
    roots=np.full((70,n),np.nan+0j,complex)
    refshape=np.full((70,n,6),np.nan+0j,complex)
    fit_err,native_err=[np.full(size,np.nan) for _ in range(2)]
    held=np.full((70,18,8),np.nan)
    calls=0
    keys=[]
    mask=np.zeros((70,n),bool)
    for a,(rec,r) in enumerate(zip(L,refs,strict=True)):
        if not r:
            keys.append(None)
            continue
        m=len(r)
        order=np.asarray(rec['root_input_index'],int)
        presort=np.argsort(order)
        v=np.asarray(rec['v_real'])+1j*np.asarray(rec['v_imag'])
        u=v+(ALPHA if j==0 else 0.)
        require(np.max(abs(u-phys(r)))<1e-10 and (u.real<0).all(),'debias')
        # Preserve original vector and solver order exactly for short-window roots.
        vf=v if j==0 else u-ALPHA
        require(np.allclose(vf,u-ALPHA,atol=1e-13,rtol=0),'physical-root mapping')
        roots[a,:m]=vf
        mask[a,:m]=True
        refshape[a,:m]=np.array([z['shape'] for z in r])
        keys.append(fingerprint(vf[presort],d['f'],FHITS[a],d['H'][FHITS[a]]))
        for loc,k in enumerate(FHITS[a]):
            h=d['H'][k]
            fit,res=ref.lsfd(h,d['f'],vf[presort])
            calls+=1
            require(np.isfinite(fit).all() and np.isfinite(res).all(),('nonfinite fixed LSFD',j,a,k))
            Z[a,loc,:m]=res[order]
            fit_err[a,loc]=norm(fit,h)
            native_err[a,loc]=norm(fit,d['native'][k])
            for t in REST[a]:
                if t not in FIT[k][1]:
                    held[a,loc,t]=norm(fit,d['held'][t])
    require(calls==18*sum(bool(r) for r in refs),'fixed count')
    valid=np.broadcast_to(mask[:,None,:],Z.shape[:-1])
    base=np.broadcast_to(refshape[:,None],Z.shape)
    phase=np.full((*valid.shape,4),np.nan)
    amp=phase.copy()
    phase[valid],amp[valid],_=ratio(base[valid],Z[valid])
    a,b=base[valid],Z[valid]
    mac=np.full(valid.shape,np.nan)
    mac[valid]=np.minimum(1.,abs((a.conj()*b).sum(1))**2/((abs(a)**2).sum(1)*(abs(b)**2).sum(1)))
    require(np.isfinite(mac[valid]).all(),'MAC')
    angle=np.degrees(np.arccos(np.sqrt(mac)))
    return dict(residue_unit=Z,root_fit=roots,phase=phase,amp=amp,mac=mac,angle=angle,
                fit_err=fit_err,native_err=native_err,loh=held,valid=mask),calls,fingerprint(keys)


def common_ids(L):
    # Pair physical (f,z) after undoing the short window. Rejections remain visible.
    n=max(len(r) for ll in L for r in ll)
    ids=np.full((2,70,n),-1,int)
    mac=np.full((70,n),np.nan)
    for a,(r,p) in enumerate(zip(*L,strict=True)):
        links=ref.compare(r,p)
        for k,v in enumerate(links):
            ids[:,a,k]=v['i'],v['k']
            mac[a,k]=v['mac']
    return ids,mac


def select(data,common=None):
    result={}
    for m,l in LOCATION.items():
        vals={k:data[k][IA,l] for k in ('fit_err','native_err')}
        vals['loh']=data['loh'][IA,l,IH]
        for k in MODAL:
            if common is None:
                x=data[k][IA,l]
            else:
                ids=common[IA]
                x=data[k][IA[:,None],l[:,None],np.maximum(0,ids)]
                x[ids<0]=np.nan
            vals[k]=mean(x.reshape(len(IA),-1))
            if k in ('phase','amp'):
                vals[k+'_cells']=x
                for ix,label in enumerate('CDEF'):
                    vals[k+'_'+label]=mean(x[:,:,ix])
        result[m]=vals
    return result


def contrasts(x,other=None):
    out={}
    for arm in METHODS[:2]:
        for base in METHODS[2:]:
            label=arm+'-'+base
            v={}
            p,q=[x[t].copy() for t in (arm,base)]
            for k in ('phase','amp'):
                a,b=[v.pop(k+'_cells') for v in (p,q)]
                ok=np.isfinite(a)&np.isfinite(b)
                if other is not None:
                    ok &= np.isfinite(other[arm][k+'_cells'])&np.isfinite(other[base][k+'_cells'])
                for d,z in ((p,a),(q,b)):
                    z=np.where(ok,z,np.nan)
                    d[k]=mean(z,(-1,-2))
                    d[k+'_ratios']=ok.sum((1,2))
                    for n,tag in enumerate('CDEF'):
                        d[k+'_'+tag]=mean(z[:,:,n])
            for k,a in p.items():
                b=q[k]
                ok=np.isfinite(a)&np.isfinite(b)
                v[k+'_x']=np.where(ok,a,np.nan)
                v[k+'_y']=np.where(ok,b,np.nan)
                v[k+'_delta']=a-b
            out[label]=v
    return out


def report(x,masks):
    return {pop:{k:fold_summary(d,m) for k,d in x.items()} for pop,m in masks.items()}


def job(args):
    i,s,version=args
    folder=work()/'fixed'
    key=f'T{i:02}_{INPUTS[s]}'
    if (folder/(key+'.index.json')).is_file():
        return verified(folder,key,version)
    L,refs,masks=windows(i)
    d=inputs(i,s)
    ids,mac=common_ids(refs)
    ref.CALLS.clear()
    report_data={}
    totals={}
    common=[]
    files=[]
    for j,label in enumerate(R4):
        out,count,hash_key=refit(d,L[j],refs[j],j)
        totals[label]=count
        report_data[label]=report(contrasts(select(out)),masks[j])
        common.append(select(out,ids[j]))
        file=folder/f'{key}_{label}.npz'
        packed(file,**out,fit_ids=FHITS,alignment=ids,alignment_MAC=mac,edges=EDGE,
               fit_key=np.array(hash_key))
        files.append(file)
    common=[contrasts(common[j],common[1-j]) for j in range(2)]
    change={k:{z:common[1][k][z]-x for z,x in dct.items()} for k,dct in common[0].items()}
    for k,z in [('paired_short',common[0]),('paired_long',common[1]),('paired_change',change)]:
        report_data[k]=report(z,dict(all=MASK,both4=masks[0]['both4']))
    file=folder/(key+'.json')
    save(file,report_data)
    require(ref.CALLS['pLSCF']==0 and ref.CALLS['LSFD']==sum(totals.values()),'fixed counters')
    return seal_shard(folder,key,version,files+[file],dict(**totals,shared=int(np.isfinite(mac).sum()),
        reject=int((mac<.8).sum()),test=i,exposure=s))


def run():
    h=validate_fit_archive()
    gate_record=require_pass(RES/'gate_V1_0.json')
    version=stamp('V1d.fixed',h,SOURCES)
    jobs=[(i,s,version) for i in TESTS for s in range(6)]
    keys=[f'T{i:02}_{INPUTS[s]}' for i,s,_ in jobs]
    entries=assemble(pool_map(job,jobs,int(sys.argv[1]),'V1d.fixed',4),keys,version)
    totals={k:sum(r['details'][k] for r in entries) for k in R4}
    for k,v in totals.items():
        require(v==6*18*(2240-gate_record['windows'][k]['empty']),('fixed count',k,v))
    folder=work()/'fixed'
    save(folder/'manifest.json',entries)
    save(RES/'fixed.json',dict(**BOUNDARY,plan=PIN,passed=True,version=version,
        shards=len(entries),pLSCF=0,LSFD=sum(totals.values()),calls=totals,manifest=sha(folder/'manifest.json'),
        common_roots=sum(r['details']['shared'] for r in entries if r['details']['exposure']==0),
        common_mac_rejects=sum(r['details']['reject'] for r in entries if r['details']['exposure']==0),
        schema='Test x input x window. Physical root alignment via frozen compare. '
            'root_fit=u-alpha_short, residue_unit from original lsfd sorted to reference IDs, '
            '18 eligible fits per reference. Free F1, damping and LOH are never replaced.'))
    print('V1d fixed LSFD PASS',totals,flush=True)


if __name__=='__main__':
    gate('V1d.fixed',run)

"""Free-pole D431 scores. Frozen matching, one native held impact, no identification."""
import itertools
import sys
import numpy as np
from vcommon import (RES, PIN, BOUNDARY, gate, require_pass, require, read, save, work, sha)
from d431 import (A4, IA, IS, IT, IH, PAIR, ARMS, FIT, FIT_ARMS, NONOVERLAP, R4, TESTS,
                  INPUTS, stamp, verified, pool_map, assemble, packed, seal_shard)
from edge_stats import (FIDX, METHODS, COMPS, BASIC, FIDELITY, GATES, SPAN, EDGE, MASK, inputs,
                    windows, mean, maskmed, safe, paired, fold_summary, by_seed, ids,
                    validate_fit_archive)
import eth_ref_check as ref
import eth_score
from geometry import ratio, RATIOS

SOURCES=('free_scores.py','edge_stats.py','geometry.py','references.py')
ALL_FITS=NONOVERLAP.copy()
ALL_FITS[:,FIDX['B11.s0']]=True
ALL_FITS[:,112:]=True


def overlap_sets():
    """Explicit indices for each replacement. The original held hit remains excluded."""
    sets={'S':[], 'other':[], 'both':[]}
    for a,s,t,h in EDGE:
        T=set(PAIR[t])
        for k,insert in zip(sets,({s},T-{s},T),strict=True):
            indices=[]
            for out in itertools.combinations(A4[a],len(insert)):
                updated=(set(A4[a])-set(out))|insert
                require(len(updated)==4 and h not in updated and updated&T==insert,'overlap identity')
                indices.append(A4.index(tuple(sorted(updated))))
            sets[k].append(indices)
    return {k:np.array(x,dtype=int) for k,x in sets.items()}


SWAPS=overlap_sets()


def held_errors(d):
    # H1 and the free-pole fit never depend on the reference. Only disjoint held hits count.
    a=d['held']
    den=np.linalg.norm(a,axis=(1,2))
    require((den>0).all() and np.isfinite(den).all(),'held norm')
    err=np.empty((2,140,8))
    for g in range(2):
        for h in range(8):
            err[g,:,h]=np.linalg.norm(d['fit'][g]-a[h],axis=(1,2))/den[h]
    require(np.isfinite(err).all(),'LOH nonfinite')
    for l,(_,subset) in enumerate(FIT):
        err[:,l,list(subset)]=np.nan
    return err


def materialize(refs,pred,fit,held):
    """Compute each distinct (A, fit) assignment once. -2 padded, -1 unpaired."""
    n=max(map(len,refs))
    count=np.array([len(x) for x in refs],int)
    n_pred=np.array([len(x) for x in pred],int)
    size=(70,140,n)
    pos=np.full(size,-2,dtype=np.int16)
    alt=np.full_like(pos,-2)
    competing=np.zeros(size,dtype=bool)
    mac=np.full(size,np.nan)
    df_pct=np.full_like(mac,np.nan)
    dz_pct=np.full_like(mac,np.nan)
    rshape=np.zeros((70,n,6),complex)
    rf,rz=[np.full((70,n),np.nan) for _ in range(2)]
    pshape=np.zeros((140,max(1,max(n_pred)),6),complex)
    pf,pz=[np.full(pshape.shape[:2],np.nan) for _ in range(2)]
    for k,p in enumerate(pred):
        for t,m in enumerate(p):
            pshape[k,t]=m['shape']
            pf[k,t],pz[k,t]=m['f'],m['z']
    eligible=ALL_FITS.copy()
    held_checks=0
    checks={}
    for a,r in enumerate(refs):
        for t,m in enumerate(r):
            rshape[a,t]=m['shape']
            rf[a,t],rz[a,t]=m['f'],m['z']
        distances=abs(rf[a,:len(r),None,None]-pf[None])
        freq_ok=distances<=2*ref.DF
        for k in np.flatnonzero(eligible[a]):
            p=pred[k]
            links=ref.compare(r,p)
            pos[a,k,:len(r)]=-1
            alt[a,k,:len(r)]=-1
            for link in links:
                t,j=link['i'],link['k']
                pos[a,k,t]=j
                mac[a,k,t]=link['mac']
                df_pct[a,k,t],dz_pct[a,k,t]=link['df_pct'],link['dz_pct']
            if a==0 and NONOVERLAP[a,k] and r:
                h=next(t for t in range(8) if t not in A4[a] and t not in FIT[k][1])
                z,samples,_=eth_score.metric(r,p,fit[k],held[[h]])
                checks[k]=(z,samples,h)
                held_checks+=1
        # Nearest other eligible prediction and competition for the selected prediction.
        # The original one-to-one assignment is never revised.
        if r:
            idx=np.maximum(0,pos[a,:,:len(r)].T)
            kk=np.arange(140)[None,:]
            selected=pos[a,:,:len(r)].T>=0
            competing[a,:,:len(r)]=(selected & (freq_ok.sum(0)[kk,idx]>1)).T
            valid=freq_ok & (np.arange(pf.shape[1])[None,None,:]!=pos[a,:,:len(r)].T[:,:,None])
            m=np.where(valid,distances,np.inf).argmin(2)
            alt[a,:,:len(r)]=np.where(eligible[a,:,None],np.where(valid.any(2),m,-1).T,-2)

    ok=pos>=0
    hit=ok&(mac>=.8)
    require(np.isfinite(mac).sum()==int(ok.sum()),'MAC denominator')
    ix=np.maximum(0,pos)
    pp=np.arange(140)[None,:,None]
    # Expand only paired rows. Invalid ratios stay missing and count as missing.
    rr=np.broadcast_to(rshape[:,None],(*size,6))
    ps=pshape[pp,ix]
    phase,amp,strength=[np.full((*size,4),np.nan) for _ in range(3)]
    if ok.any():
        phase[ok],amp[ok],strength[ok]=ratio(rr[ok],ps[ok])
    df=abs(pf[pp,ix]-rf[:,None])
    dz=100*abs(pz[pp,ix]-rz[:,None])
    J=hit.sum(-1)
    reject=ok.sum(-1)-J
    U=n_pred[None]-ok.sum(-1)
    require(np.all(U>=0) and np.all(U+J+reject==n_pred[None]),'predicted roots accounting')
    data=dict(f1=safe(200*J,count[:,None]+n_pred[None]),J=J,U=U,rejected=reject,bad=U+reject,
              n_pred=np.broadcast_to(n_pred[None],J.shape),n_ref=np.broadcast_to(count[:,None],J.shape))
    for k,v in list(data.items()):
        data[k]=np.where(eligible & ((count[:,None]>0) if k not in ('n_pred','n_ref') else True),v,np.nan)
    scalars=dict(mac=mac,angle=np.degrees(np.arccos(np.sqrt(mac))),df_hz=np.where(hit,df,np.nan),
                 df_bins=np.where(hit,df/ref.DF,np.nan),df_pct=np.where(hit,df_pct,np.nan),
                 dz_pp=np.where(hit,dz,np.nan),dz_pct=np.where(hit,dz_pct,np.nan))
    for k,v in scalars.items():
        data[k]=mean(v) if k in ('mac','angle') else maskmed(v.transpose(0,2,1))
    for k,v in (('phase',phase),('amp',amp)):
        data[k]=mean(v,(-1,-2))
    for k,(z,tmp,h) in checks.items():
        for label in ('J','U','rejected','f1'):
            require(abs(data[label][0,k]-z[label])<1e-10,('metric',k,label))
        for label,name in (('phase_deg','phase'),('amp_db','amp'),('df','df_pct'),('dz','dz_pct'),('mac','mac')):
            if tmp[label]:
                target=(np.median if label in ('df','dz') else np.mean)(tmp[label])
                require(abs(data[name][0,k]-target)<1e-9,('frozen metric',k,label))
    atom=dict(pos=pos,alt=alt,competing=competing,mac=mac,phase=phase,amp=amp,strength=strength,
              n_pred=n_pred,n_ref=count,hit=hit)
    return data,atom,scalars,checks


def extract_edges(data,err):
    result={}
    for m,k in FIDX.items():
        result[m]={name:v[IA,k] for name,v in data.items()}
        result[m]['loh']=err[k,IH]
        require(np.isfinite(result[m]['loh']).all(),('held index',m))
    return by_seed(result)


def decomposition(a,b,prefix,out):
    ok=np.isfinite(a)&np.isfinite(b)
    flat=lambda x:mean(x.reshape(len(IA),-1))
    ax,by=flat(a),flat(b)
    ca,cb=flat(np.where(ok,a,np.nan)),flat(np.where(ok,b,np.nan))
    valid=np.isfinite(ca)&np.isfinite(cb)
    total=np.where(valid,ax-by,np.nan)
    common=ca-cb
    xshift,yshift=ax-ca,by-cb
    residual=total-common-(xshift-yshift)
    require(np.max(abs(residual[valid]),initial=0)<1e-8,('composition closure',prefix))
    out.update({prefix+'_'+k:v for k,v in dict(all_delta=ax-by,valid_delta=total,common_x=ca,
        common_y=cb,common_delta=common,shift_x=xshift,shift_y=yshift,composition=xshift-yshift,
        closure_abs=abs(residual)).items()})


def common(atom,scalars,arm,base,centers):
    """Edge-level paired sets. Count MAC per reference and phase per valid ratio."""
    ix,iy=FIDX[arm],FIDX[base]
    def side(a):return a[IA,ix],a[IA,iy]
    x,y=side(atom['pos'])
    hx,hy=side(atom['hit'])
    cp=(x>=0)&(y>=0)
    ch=hx&hy
    states=np.where(x<0,0,1+hx.astype(int))*3+np.where(y<0,0,1+hy.astype(int))
    valid=(x!=-2)&(y!=-2)
    require((valid.sum(1)==atom['n_ref'][IA]).all(),'state denominator')
    trans={f't{a}{b}':((states==(3*a+b))&valid).sum(1)
           for a in range(3) for b in range(3)}
    require(np.array_equal(sum(trans.values()),valid.sum(1)),'transitions')
    px,py=side(atom['phase'])
    ax,ay=side(atom['amp'])
    strength,_=side(atom['strength'])
    both=np.isfinite(px)&np.isfinite(py)
    n=both.sum((1,2))
    support=dict(Cpair=cp.sum(1),Chit=ch.sum(1),ref_modes=valid.sum(1),x_pair=(x>=0).sum(1),
        y_pair=(y>=0).sum(1),x_hit=hx.sum(1),y_hit=hy.sum(1),common_ratios=n,
        x_ratios=np.isfinite(px).sum((1,2)),y_ratios=np.isfinite(py).sum((1,2)),
        invalid_ratios=4*cp.sum(1)-n,
        x_rival=((atom['alt'][IA,ix]>=0)|atom['competing'][IA,ix]).sum(1),
        y_rival=((atom['alt'][IA,iy]>=0)|atom['competing'][IA,iy]).sum(1),**trans)
    v={}
    for n,kk in enumerate(centers.T,1):
        z=kk[IA]
        use=z>=0
        code=states[SPAN,np.maximum(z,0)]
        support['m'+str(n)+'_reference']=use.astype(int)
        for k in range(9):
            support[f'm{n}_t{k//3}{k%3}']=((code==k)&use).astype(int)
    for prefix,a,b in [('phase',px,py),('amp',ax,ay)]:
        decomposition(a,b,prefix,v)
        for tag,keep in [('Chit',ch[:,:,None]),('ref01',strength>=.01),('ref05',strength>=.05),
                         ('only_x',(hx&~hy)[:,:,None]),('only_y',(hy&~hx)[:,:,None]),
                         ('reject_both',(cp&~(hx|hy))[:,:,None])]:
            v[prefix+'_'+tag]=mean(np.where(keep,a-b,np.nan),(-1,-2))
        for h,label in enumerate('CDEF'):
            v[prefix+'_'+label]=mean(a[:,:,h]-b[:,:,h])
    for key,z in scalars.items():
        a,b=side(z)
        for tag,keep in ([('Cpair',cp),('Chit',ch)] if key in ('mac','angle') else [('Chit',ch)]):
            f=mean if key in ('mac','angle') else maskmed
            am,bm=f(np.where(keep,a,np.nan)),f(np.where(keep,b,np.nan))
            label=key+'_'+tag
            v[label+'_x'],v[label+'_y'],v[label+'_delta']=am,bm,paired(am,bm)
    return v,support


def overlap(data,errors):
    """All swaps within the four reference positions are averaged before the six edges."""
    results={}
    a,b=FIDX['B11.s0'],FIDX['Raw2']
    loh=errors[a,IH]-errors[b,IH]
    for k,ix in dict(disjoint=IA[:,None],**SWAPS).items():
        values={}
        for label in ('f1','J','rejected','U','n_ref'):
            d=data[label]
            xx,yy=d[ix,a[:,None]],d[ix,b[:,None]]
            values[label+'_x'],values[label+'_y']=mean(xx),mean(yy)
            values[label+'_delta']=mean(xx-yy)
            values[label+'_shift_x']=mean(xx-d[IA,a,None])
            values[label+'_shift_y']=mean(yy-d[IA,b,None])
            values[label+'_shift_delta']=mean(xx-yy-(d[IA,a]-d[IA,b])[:,None])
        # Re-index by fit and held event for every replacement. No reference in the key.
        require(not (np.asarray(A4)[ix]==IH[:,None,None]).any(), 'held overlaps reference')
        held=np.broadcast_to(IH[:,None],ix.shape)
        xx,yy=errors[a[:,None],held],errors[b[:,None],held]
        require((xx==errors[a,IH,None]).all() and (yy==errors[b,IH,None]).all(), 'overlap LOH')
        values['loh_delta']=xx[:,0]-yy[:,0]
        values['loh_shift_delta']=mean((xx-yy)-loh[:,None])
        results[k]=fold_summary(values)
    require(len({d['loh_delta'][0] for d in results.values()})==1,'reference affected LOH')
    return results


def time_conditions(scores):
    duo=np.array(PAIR)[IT]
    singles=IS[:,None]
    out={}
    for m,hits in [('Raw2',duo),('Raw',singles)]:
        masks=dict(adjacent=(abs(hits-IH[:,None])==1).any(1),
                   after=(hits<IH[:,None]).all(1),held_first=(IH==0),fit_includes_first=(hits==0).any(1))
        diff={k:scores['B11.s0'][k]-scores[m][k] for k in ('f1','loh','J','U','rejected')}
        for k,sel in masks.items():
            for flag in (0,1):
                out[m+'_'+k+'_'+str(flag)]=fold_summary(diff,sel==bool(flag))
    return out


def one_window(i,s,g,j,refs,masks,d,errors,file):
    data,atom,scalars,checks=materialize(refs,d['modes'][g],d['fit'][g],d['held'])
    centers=np.array([[min((t for t,m in enumerate(r) if abs(m['f']-c)<=2*ref.DF),
                  key=lambda t:abs(r[t]['f']-c),default=-1) for c in ref.CENTERS] for r in refs])
    for k,(z,tmp,h) in checks.items():
        require(abs(errors[k,h]-z['loh'])<1e-10,('LOH metric',i,s,g,k,h))
    scores=extract_edges(data,errors)
    metric_set=BASIC+FIDELITY
    matrices={k:np.stack([scores[m][k] for m in METHODS]) for k in metric_set}
    m0=METHODS.index('B11.s0')
    out=dict(scores={},common={},overlap=overlap(data,errors),
             timing=time_conditions(scores),metric_replay=len(checks),populations={})
    for pop,mask in masks.items():
        require(np.all(mask.reshape(280,6)==mask.reshape(280,6)[:,:1]),'unequal selection by method')
        out['populations'][pop]=int(mask.sum()//6)
        methods=METHODS if pop=='all' else ('B11.s0','B11.s1','B11.mean','Raw2','Raw')
        out['scores'][pop]={m:fold_summary(scores[m],mask) for m in methods}
    for u,v in COMPS:
        label=u+'-'+v
        vals,support=common(atom,scalars,u,v,centers)
        out['common'][label]={}
        for pop,mask in masks.items():
            if pop!='all' and v!='Raw2':continue
            totals={k:int(a[mask].sum()) for k,a in support.items()}
            if v=='Raw2':
                # Store key paired arrays for explicit long-minus-short changes.
                for metric in ('dz_pp_Chit_delta','dz_pct_Chit_delta','df_hz_Chit_delta',
                               'phase_common_delta','amp_common_delta','mac_Cpair_delta'):
                    matrices[u+'_'+metric]=vals[metric]
            out['common'][label][pop]=dict(values=fold_summary(vals,mask),support=totals)
    packed(file,edge=EDGE,**{'root_'+k:v for k,v in atom.items()},**matrices)
    for side in ('B11.s0','Raw2'):
        matrices['selected_'+side]=atom['pos'][IA,FIDX[side]]
        for k in ('dz_pp','dz_pct','df_hz','mac','amp','phase'):
            m=atom if k in ('phase','amp') else scalars
            matrices['atomic_'+side+'_'+k]=m[k][IA,FIDX[side]]
    return out,matrices


def paired_physical(refs,matrices,masks):
    """Same physical roots on both windows, same prediction pair on each edge.

    Damping and frequency require four hits. MAC and phase include rejections.
    The four ratio measurements must exist on exactly the same index.
    """
    n=max(len(r) for win in refs for r in win)
    idx=np.full((2,70,n),-1,int)
    for a,(short,long) in enumerate(zip(*refs,strict=True)):
        for col,link in enumerate(ref.compare(short,long)):
            idx[:,a,col]=link['i'],link['k']
    all_delta={}
    for side in ('B11.s0','Raw2'):
        chosen=[]
        for j,m in enumerate(matrices):
            loc=idx[j,IA]
            u=m['selected_'+side][SPAN[:,None],np.maximum(loc,0)]
            chosen.append(np.where(loc>=0,u,-1))
        x,y=chosen
        eligible=(x>=0)&(y>=0)
        all_delta['joint_assignments_'+side]=eligible.sum(1)
        all_delta['root_switches_'+side]=(eligible&(x!=y)).sum(1)
        all_delta['assignment_gains_'+side]=((x<0)&(y>=0)).sum(1)
        all_delta['assignment_losses_'+side]=((x>=0)&(y<0)).sum(1)
    for name in ('dz_pp','dz_pct','df_hz','mac','amp','phase'):
        terms=[]
        for j,m in enumerate(matrices):
            loc=idx[j,IA]
            for side in ('B11.s0','Raw2'):
                u=m['atomic_'+side+'_'+name]
                x=u[SPAN[:,None],np.maximum(loc,0)]
                x[loc<0]=np.nan
                terms.append(x)
        valid=np.logical_and.reduce([np.isfinite(t) for t in terms])
        avg=maskmed if name in ('dz_pct','dz_pp','df_hz') else mean
        short_x,short_y,long_x,long_y=[avg(np.where(valid,t,np.nan).reshape(len(IA),-1)) for t in terms]
        for k,v in [('shared_short',short_x-short_y),('shared_long',long_x-long_y),
                    ('shared_change',(long_x-long_y)-(short_x-short_y)),
                    ('shared_count',valid.reshape(len(IA),-1).sum(1))]:
            all_delta[k+'_'+name]=v
    return {pop:fold_summary(all_delta,mask) for pop,mask in
            [('all',MASK),('both4',masks[0]['both4'])]}


def cross_window(short,long,masks):
    u,v=METHODS.index('B11.s0'),METHODS.index('Raw2')
    require(np.array_equal(short['loh'],long['loh']),'LOH depends on R4 type')
    def contrast(m):
        z={k:m[k][u]-m[k][v] for k in ('f1','loh','J','U','rejected')}
        z.update({k:m[k] for k in m if k.startswith('B11.s0_')})
        return z
    s,l=map(contrast,(short,long))
    out={}
    for pop,mask in [('all',MASK),('both4',masks[0]['both4'])]:
        out[pop]=fold_summary({k:l[k]-s[k] for k in s},mask)
    return out


def job(args):
    i,s,version=args
    folder=work()/'free'
    key=f'T{i:02}_{INPUTS[s]}'
    if (folder/(key+'.index.json')).is_file():
        return verified(folder,key,version)
    _,refs,masks=windows(i)
    d=inputs(i,s)
    errors=held_errors(d)
    report={}
    files=[]
    for g,gate_num in enumerate(GATES):
        mats=[]
        for j,name in enumerate(R4):
            file=folder/f'{key}_{gate_num}_{name}.npz'
            out,mat=one_window(i,s,g,j,refs[j],masks[j],d,errors[g],file)
            mats.append(mat)
            report[f'{gate_num}_{name}']=out
            files.append(file)
        report[f'{gate_num}_cross']=cross_window(*mats,masks)
        for pop,stats in paired_physical(refs,mats,masks).items():
            report[f'{gate_num}_cross'][pop].update(stats)
    require(not ref.CALLS,'free summary executed new fits')
    file=folder/(key+'.json')
    save(file,report)
    return seal_shard(folder,key,version,files+[file],dict(test=i,exposure=s,
        edges=1680,rechecks=sum(d.get('metric_replay',0) for d in report.values())))


def run():
    inputs_hash=validate_fit_archive()
    version=stamp('V1c-d.free',inputs_hash,SOURCES)
    jobs=[(i,s,version) for i in TESTS for s in range(6)]
    keys=[f'T{i:02}_{INPUTS[s]}' for i,s,_ in jobs]
    entries=assemble(pool_map(job,jobs,int(sys.argv[1]),'V1c-d.free',4),keys,version)
    folder=work()/'free'
    save(folder/'manifest.json',entries)
    save(RES/'free.json',dict(**BOUNDARY,plan=PIN,passed=True,version=version,
        shards=len(entries),plscf=0,lsfd=0,primary_pairs=32*4*1680,
        calls_rechecked=sum(e['details']['rechecks'] for e in entries),manifest=sha(folder/'manifest.json'),
        edges_per_test=1680,free_loh_max_change=0,transition_closure=True,methods=METHODS,
        overlaps={k:v.shape[1] for k,v in SWAPS.items()},pair_ids='sorted zero-based',
        schema='edge[A4, single, Raw pair, held], g3/g4, 70 x 140 x root x ratio. '
            'root_pos=-1 no match, -2 padding or ineligible. root_alt=closest unselected prediction. '
            'competing=selected candidate eligible for other reference roots. '
            'Free metrics by method and edge. Per test/exposure summaries store '
            '[estimate, valid edges, valid rotations].'))
    print('V1 free paired summary PASS',len(entries),flush=True)


if __name__=='__main__':
    gate('V1c-d.free',run)

"""Fit only on the two proposing impacts. Reference-free grouping and deletion."""
import numpy as np
from numpy.linalg import norm
from itertools import combinations
from chains import fields, trace, deficit
from cross_validation import solve, grade, err, pair, mac
from mfscore import estimate_modes

def groups(modes,tol):
    out=[]
    for i,m in enumerate(modes):
        if not out or m['f']-modes[i-1]['f']>2*tol:
            out.append([])
        out[-1].append(i)
    return [tuple(z) for z in out]

def fit_all(H,f,tol):
    modes,series=trace(H,f,tol==.5)
    full,R,L=estimate_modes(modes,f,H)
    chunks=groups(L,tol)
    omitted={}
    for ix in [(i,) for i in range(len(L))]+[c for c in chunks if len(c)>1]:
        smaller,_,defect=solve(H,f,[m for i,m in enumerate(L) if i not in ix])
        assert not defect and np.isfinite(smaller).all()
        loc=np.any([abs(f-L[j]['f'])<=tol for j in ix],axis=0)
        omitted[ix]=(smaller,loc)
    strong=[m for m in modes if m['orders']>=4]
    return series,full,R,L,chunks,omitted,estimate_modes(strong,f,H)

def basis(L):
    if not L: return None,0,[]
    u,s,_=np.linalg.svd(np.column_stack([z['shape'] for z in L]),full_matrices=False)
    n=int((s>s[0]*1e-6).sum())
    return u[:,:n],n,s.tolist()

def join(v):
    return '|'.join(map(str,v))

def space(A,B):
    U,a,x=basis(A)
    V,b,y=basis(B)
    angles=[]
    if a and b:
        cos=np.linalg.svd(U.conj().T@V,compute_uv=False)
        angles=np.degrees(np.arccos(np.clip(cos,0,1)))
    return dict(nA=len(A),nB=len(B),rankA=a,rankB=b,dim_gap=a-b,
                svA=join(x),svB=join(y),angles=join(angles),
                saturated=int(bool(a and b and a==b==len(U))))

def energy(a):
    return np.sum(abs(a)**2,axis=(0,1))

def vector_archive(store,key,L,R=None):
    store[key+'_p']=np.array([[m['f'],m['z']] for m in L],float).reshape(-1,2)
    store[key+'_v']=np.array([m['shape'] for m in L],complex)
    if R is not None: store[key+'_r']=R

def compare(tag,fit,L,ref,tol,fx,hx,target,book):
    z,ix,mm,yes=grade(ref,L,tol)
    def mean(a):return np.mean(a) if len(a) else None
    near={i for i,m in enumerate(ref) if m.get('near')}
    weak={i for i,m in enumerate(ref) if m.get('weak')}
    z.update(weak=len(weak),weak_joint=len(weak&yes),near_both=int(near<=yes) if near else None,
             forecast=err(fit*fx,hx),modal_frf=err(fit,target),
             f_bias=mean([L[j]['f']-ref[i]['f'] for i,j in ix.items()]),
             z_bias=mean([L[j]['z']-ref[i]['z'] for i,j in ix.items()]))
    assert z['P']==z['J']+z['rejected']+z['unmatched']
    book['scores'].append(dict(tag,**z))
    return ix,mm,yes

def diagnostic(tag,f,H,result,refs,tol,fx,hx,target,book,store,key):
    series,fit,R,L,chunks,omits,strong=result
    vector_archive(store,key,L,R)
    vector_archive(store,key+'s',strong[2],strong[1])
    book['paths'].extend(dict(tag,**v) for v in fields(series))
    loss=energy(fit*fx-hx)
    den=energy(hx).sum()
    results={}
    for ix,(drop,loc) in omits.items():
        diff=energy(drop*fx-hx)-loss
        out=dict(delta=diff.sum()/den,local=diff[loc].sum()/den,
                 full=loss.sum()/den,omit=(diff+loss).sum()/den,
                 band_full=loss[loc].sum()/den,band_omit=(diff+loss)[loc].sum()/den,
                 bins=int(loc.sum()),positive=int(diff.sum()>0))
        results[ix]=out
        book['deletions'].append(dict(tag,members=join(ix),size=len(ix),**out))
    for src,ref in refs.items():
        t=dict(tag,reference=src)
        ix,mm,yes=compare(dict(t,gate=3),fit,L,ref,tol,fx,hx,target,book)
        compare(dict(t,gate=4),strong[0],strong[2],ref,tol,fx,hx,target,book)
        inverse={j:i for i,j in ix.items()}
        reasons=dict(deficit(ref,L,series,tol,ix,mm,yes))
        for i,r in enumerate(ref):
            j=ix.get(i)
            book['reference'].append(dict(t,ref=i,hz=r['f'],zeta=r['z'],weak=r.get('weak'),
               near=r.get('near'),candidate=j,**reasons[i]))
        for chunk in chunks:
            neighborhood=[i for i,r in enumerate(ref) if any(abs(r['f']-L[j]['f'])<=tol for j in chunk)]
            book['groups'].append(dict(t,members=join(chunk),refs=join(neighborhood),
                **space([L[j] for j in chunk],[ref[i] for i in neighborhood]),**results[chunk]))
            for j in chunk:
                u=L[j]
                i=inverse.get(j)
                phase_err=offset=None
                if i is not None:
                    a,b=u['shape'],ref[i]['shape']
                    offset=np.angle(np.vdot(a,b))
                    phase_err=norm(a/norm(a)*np.exp(1j*offset)-b/norm(b))
                book['poles'].append(dict(t,j=j,hz=u['f'],zeta=u['z'],chain=u['chain'],order=u['order'],
                    length=u['orders'],group=join(chunk),size=len(chunk),neighbors=len(neighborhood),
                    ref=i,weak=ref[i].get('weak') if i is not None else None,
                    near=ref[i].get('near') if i is not None else None,
                    paired=int(i is not None),joint=int(i in yes),mac=mm.get(i),
                    margin=mm[i]-.8 if i is not None else None,rotation=offset,aligned=phase_err,
                    strength=norm(R[j]),**results[(j,)]))

def links(tag,models,ref,tol,book):
    for a,b in [('raw','MC'),('Wjoint','MC')]+[(a,b) for k in '01' for a,b in [
            ('Wjoint','Tune'+k),('raw','Tune'+k),('MC','A'+k),('A'+k,'Dead'+k),
            ('Dead'+k,'Guard'+k),('Guard'+k,'Norm'+k),('Norm'+k,'Tune'+k)]]:
        U,V=models[a][3],models[b][3]
        match=pair(U,V,tol)
        for i,j in list(match.items())+[(i,None) for i in range(len(U)) if i not in match]+[
                (None,j) for j in range(len(V)) if j not in match.values()]:
            book['links'].append(dict(tag,left=a,right=b,i=i,j=j,
                shared_mac=mac(U[i]['shape'],V[j]['shape']) if None not in (i,j) else None,
                n_right=sum(abs(v['f']-U[i]['f'])<=tol for v in V) if i is not None else None,
                n_left=sum(abs(u['f']-V[j]['f'])<=tol for u in U) if j is not None else None))
        lu=grade(ref,U,tol)[3]
        lv=grade(ref,V,tol)[3]
        book['changes'].append(dict(tag,left=a,right=b,won=join(sorted(lv-lu)),lost=join(sorted(lu-lv)),
             gained=len(lv-lu),dropped=len(lu-lv),add=len(V)-len(match),remove=len(U)-len(match)))

def probe(tag,H,f,tol,book):
    for name in ['Tune0','Tune1']:
        z=H[name]
        tiny=np.nextafter(z.real,np.inf)+1j*np.nextafter(z.imag,np.inf)
        for amount,q in [('ulp',tiny)]+[(str(k),H['raw']+k*(z-H['raw']) if k!=1 else z)
                                         for k in [0,.01,.1,1]]:
            modes,(runs,states,leaders)=trace(q,f,tol==.5)
            for j,run in enumerate(runs):
                v,o=leaders[j]
                book['probe'].append(dict(tag,method=name,amount=amount,chain=j,
                    hz=v.imag/(2*np.pi),zeta=-v.real/abs(v),order=o,length=len(run),
                    status=states[j],count=len(modes),rel=err(q,z)))

def fold(tag,H,metrics,f,tol,fx,hx,target,held,truth,book,store):
    cache={}
    models={}
    for name,h in H.items():
        key=h.tobytes()
        if key not in cache:cache[key]=fit_all(h,f,tol)
        models[name]=cache[key]
    swaps={}
    for m in ['MC','Tune0','Tune1']:
        for a,b in [(m,'Wjoint'),('Wjoint',m)]:
            swaps[a,b]=estimate_modes(models[a][3],f,H[b])
    # No reference or validation signal in proposal, grouping, LSFD or refitting.
    proxy=trace(held,f,tol==.5)[0]
    refs={'held':proxy}
    if truth is not None:refs['truth']=truth
    ref=refs['truth'] if truth is not None else proxy
    prefix=str(tag['case'])+'_'+str(tag['holdout'])+'_'
    for src,v in refs.items(): vector_archive(store,prefix+src,v)
    for m,result in models.items():
        t=dict(tag,method=m)
        start=len(book['scores'])
        diagnostic(t,f,H[m],result,refs,tol,fx,hx,target,book,store,prefix+m)
        for r in book['scores'][start:]:
            r.update(metrics[m],frf=err(H[m],target),direct=err(H[m]*fx,hx))
    for (a,b),(fit,R,L) in swaps.items():
        for src,r in refs.items():
            compare(dict(tag,method=a+'@'+b,reference=src,gate=3),fit,L,r,tol,fx,hx,target,book)
    links(tag,models,ref,tol,book)
    if tag['kind']=='Probe':probe(tag,H,f,tol,book)

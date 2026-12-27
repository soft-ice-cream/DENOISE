"""In-memory field factorial. Only derived diagnostics leave the runner."""
from collections import defaultdict
from functools import lru_cache
from itertools import product
import numpy as np
from scipy.linalg import eigvalsh
from book import BASE,load,read,sha
from single import protect
from mg_extension import apply,soften
from cross_validation import solve,grade,err,pair,mac,pf
from mfscore import shape
from cross import patterns,group_info
from pathlib import Path
GRID=BASE.parent/'mc_grid_refit'

def original(net,heads,y,K,active,S,pn):
    def tap(net,z,d,views,active,raw,beta,s):
        for i in '01':s['Pre'+i]=s['Tune'+i].copy()
        return soften(net,z,d,views,active,raw,beta,s)
    buf=defaultdict(list);n=0
    step=2 if pn=='F' else 8
    for j in range(0,len(y),step):
        sl=slice(j,j+step)
        out,bill,_=apply(net,heads,list(zip(y[sl],K[sl])),active[sl],full=False,extra=tap)
        n+=bill
        for name in ['MC','A0','A1','Tune0','Tune1','Pre0','Pre1']:buf[name].append(out[name])
    sig={m:np.concatenate(v) for m,v in buf.items()}
    for i in '01':
        sig['Solo'+i]=protect(y.reshape(-1,2048),S.reshape(-1,1025),sig['Pre'+i].reshape(-1,2048)).reshape(y.shape)
    return sig,n

def change(H,t):
    return H if not t else np.nextafter(H.real,t*np.inf)+1j*np.nextafter(H.imag,t*np.inf)

def design(P,f):
    s=2j*np.pi*f[:,None];v=pf.roots(P)
    a=1/(s-v);b=1/(s-v.conj())
    X=np.c_[a+b,1j*(a-b),np.ones(len(f)),(s/abs(s).max())**2]
    X=np.r_[X.real,X.imag]
    return X/np.linalg.norm(X,axis=0)

def diagnostics(P,j,f):
    X=design(P,f)
    idx=[j,j+len(P)]
    V=X[:,idx];Z=np.delete(X,idx,axis=1)
    Y=V-Z@np.linalg.lstsq(Z,V,rcond=1e-10)[0]
    sv=np.linalg.svd(Y,compute_uv=False)
    try:vif=eigvalsh(V.T@V,Y.T@Y)[-1]
    except np.linalg.LinAlgError:vif=np.nan
    sep=min([abs(p['f']-P[j]['f']) for i,p in enumerate(P) if i!=j],default=None)
    return sv[-1],vif,sep

@lru_cache(1)
def previous(old):
    d=GRID/'artifacts'/old.parent.name
    assert sha(d/'OK.json')==read(GRID/'MANIFEST.json')['blocks'][d.name]['sha256']
    for k,v in read(d/'OK.json')['files'].items():assert sha(d/k)==v
    a=load(d/old.name,'references')
    return {(x.case,x.holdout,x.seed,x.ref):x for x in a.itertuples()}

def ablate(tag,H,f,ref,sol,z,old,rows,arr,X,F):
    case=tag['case'];h=tag['holdout']
    tol=.5 if tag['panel']=='F' else 8.
    prefix=f'{case}_{h}_'
    hist=previous(old)
    P={m:sol[m,3][2] for m in ['Ws','ST0','ST1']}
    for m in ['Wjoint','Tune0','Tune1']:
        P[m]=[dict(f=a,z=b) for a,b in z[prefix+m+'_p']]
        live=sol[m,3][2]
        rows['recover'].append(dict(tag,method=m,old=len(P[m]),current=len(live),matched=len(pair(P[m],live,tol))))
    store={};geometry={};calls=0
    def compute(p,inp):
        nonlocal calls
        key=tuple((a['f'],a['z']) for a in p)
        if (key,inp) not in store:
            out=[]
            for t in (0,1,-1):
                pred,R,defect=solve(change(H[inp],t),f,p)
                calls+=1
                sv=np.linalg.svd(R,compute_uv=False)
                gap=(sv[:,0]-(sv[:,1] if sv.shape[1]>1 else 0))/np.maximum(sv[:,0],1e-300)
                L=[dict(a,shape=shape(b)) for a,b in zip(p,R,strict=True)]
                out.append((L,defect,gap,err(pred*F,X),err(pred,H[inp]),R if not t else None))
            store[key,inp]=out
        return store[key,inp],key
    for seed in range(2):
        for family,w,u in [('legacy','Wjoint','Tune'+str(seed)),('single','Ws','ST'+str(seed)),('joint','Wjoint','ST'+str(seed))]:
            base=dict(tag,seed=seed,family=family)
            cells={}
            for cell,a,b in [('WW',w,w),('WU',w,u),('UW',u,w),('UU',u,u)]:
                out,_=compute(P[a],b)
                L,defect,gap,forecast,residual,R=out[0]
                score,ix,mm,yes=grade(ref,L,tol)
                variants=[grade(ref,v[0],tol)[3] for v in out[1:]]
                cells[cell]=(ix,mm,yes,variants,defect,gap,L)
                key=prefix+a+'@'+b
                arr[key+'_R']=R;arr[key+'_V']=np.array([r['shape'] for r in L])
                rows['cells'].append(dict(base,cell=cell,P=len(L),R=len(ref),J=len(yes),paired=len(ix),
                    f1=score['f1'],forecast=forecast,residual=residual,defect=defect))
            W=P[w];U=P[u];cross=pair(W,U,tol)
            fw=np.array([v['f'] for v in W]);fu=np.array([v['f'] for v in U])
            plan=[]
            for i,r in enumerate(ref):
                j=cells['WW'][0].get(i);k=cells['UU'][0].get(i)
                same=j is not None and k is not None and cross.get(j)==k
                unique=bool(same and sum(abs(fu-fw[j])<=tol)==1 and sum(abs(fw-fu[k])<=tol)==1)
                a=int(i in cells['WW'][2]);b=int(i in cells['UU'][2])
                event=j is not None and k is not None and a!=b
                cat=('lost' if a else 'gain') if event else 'other'
                rec=dict(base,ref=i,w=j,u=k,hz=r['f'],eligible=int(unique),same=int(same),category=cat)
                if event:
                    bits=tuple(int(i in cells[c][2]) for c in ['WU','UW'])
                    rec['mechanism']=next(n for n,z0 in patterns(a).items() if z0==bits)
                safe=True;comp=False
                for key,(ix,mm,yes,other,defect,gap,L) in cells.items():
                    rec[key]=mm.get(i)
                    rec[key+'hit']=int(i in yes)
                    safe &= not defect and all((i in yes)==(i in v) for v in other)
                    if i in ix:safe &= bool(gap[ix[i]]>1e-10)
                for label,lst in [('W',fw),('U',fu)]:
                    near=np.flatnonzero(abs(lst-r['f'])<=tol)
                    if len(near)>1 or any(sum(abs(v['f']-lst[l])<=tol for v in ref)>1 for l in near):
                        comp=True
                        regions=[[cells[label+v][-1][q0]['shape'] for q0 in near] for v in 'WU']
                        rows['groups'].append(dict(base,ref=i,poles=label,**group_info(*regions)))
                rec.update(competition=int(comp),safe=int(safe))
                if family=='legacy':
                    v=hist[case,h,seed,i]
                    assert unique==v.eligible
                    rec['changed']=int(any(rec[c+'hit']!=getattr(v,c+'hit') for c in cells))
                    rec['max_drift']=max([abs(rec[c]-getattr(v,c)) for c in cells if rec[c] is not None],default=0)
                rows['targets'].append(rec)
                if unique:plan.append((i,j,k))
            back={v:k for k,v in cross.items()}
            for i,j,k in plan:
                for location,target in [('U',U[k]),('W',W[j])]:
                    # Start in U order. Reproduce W order at the other endpoint.
                    edits=[('A',l) if l not in back else ('B',l) for l in range(len(U)) if l!=k]
                    edits += [('D',l) for l in range(len(W)) if l not in cross]
                    cases=[(''.join(map(str,bits)),{q0 for q0 in edits if bits['ABD'.index(q0[0])]}) for bits in product([0,1],repeat=3)]
                    cases += [(letter+':'+str(l),{(letter,l)}) for letter,l in edits]
                    for code,ops in cases:
                        p=[];freq=None;band=None
                        if ':' in code:
                            letter,l=next(iter(ops))
                            freq=abs((W if letter=='D' else U)[l]['f']-target['f'])/(tol/2)
                            band='near' if freq<2 else 'middle' if freq<=5 else 'far'
                        if code=='111':
                            p=list(W);idx=j;p[idx]=target
                        else:
                            for l,v in enumerate(U):
                                if l==k:idx=len(p);p.append(target)
                                elif ('A',l) not in ops:p.append(W[back[l]] if ('B',l) in ops else v)
                            p.extend(W[l] for l in range(len(W)) if ('D',l) in ops)
                        for inp,source in [('W',w),('U',u)]:
                            out,key=compute(p,source)
                            if (key,idx) not in geometry:geometry[key,idx]=diagnostics(p,idx,f)
                            low,vif,sep=geometry[key,idx]
                            values=[mac(ref[i]['shape'],v[0][idx]['shape']) for v in out]
                            valid=all(not v[1] and v[2][idx]>1e-10 for v in out) and (sep is None or sep>1e-8)
                            valid=valid and np.isfinite(vif) and len({t>=.8 for t in values})==1
                            if (location,code) in [('W','111'),('U','000')]:
                                assert abs(values[0]-cells[location+inp][1][i])<1e-11
                            rows['blocks'].append(dict(seed=seed,case=case,holdout=h,family=family,ref=i,pole=location,
                                source=inp,op='g'+code,valid=int(valid),mac=values[0],up=values[1],down=values[2],
                                gap=out[0][2][idx],rank_loss=out[0][1],fit_error=out[0][4],forecast=out[0][3],
                                sigma=low,vif=vif,sep=sep,distance=freq,band=band))
    rows['cost'].append(dict(tag,lsfd=calls,nominal=calls//3))

def controls():
    f=np.arange(160.,1204.,4.)
    p=[dict(f=380.,z=.01)]
    assert diagnostics(p,0,f)[0]>0
    assert diagnostics(p+p,0,f)[0]<1e-10
    H=np.ones((4,3,len(f)),complex)
    assert solve(H,f,[])[1].shape[0]==0 and solve(H,f,p+p)[2]>0
    # The held waveform is never passed into solve.
    A=solve(H,f,p)
    for v in (1.,3.):
        err(A[0],H*v)
        assert np.array_equal(solve(H,f,p)[1],A[1])

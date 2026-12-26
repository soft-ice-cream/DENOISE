"""Re-estimate LSFD on historical pole tables only. No field H1 leaves memory."""
from book import *
from numpy.linalg import norm
from mfscore import estimate_modes,shape
from cross_validation import solve,grade,err
from cross import pair,mac,patterns,group_info
from functools import lru_cache

@lru_cache(maxsize=1)
def tables(old):
    p=BASE.parent/'mc_root_trace'/'results'/old.parent.name/old.name
    refs=load(p,'reference')
    scores=load(old,'scores')
    score={(r.case,r.holdout,r.method):r for r in scores.itertuples() if r.gate==3 and r.reference=='held'}
    return refs,score,np.load(old/'complex.npz')

def fit(H,f,L,hybrid=False):
    ls=np.linalg.lstsq
    record=[]
    def audit(a,b,rcond=None):
        x,r,k,s=ls(a,b,rcond=rcond)
        record.append(dict(rank=k,defect=a.shape[1]-k,ratio=s[-1]/s[0]))
        return x,r,k,s
    np.linalg.lstsq=audit
    try:
        if hybrid:
            pred,R,defect=solve(H,f,L)
            v=[dict(m,shape=shape(r)) for m,r in zip(L,R,strict=True)]
        else:pred,R,v=estimate_modes(L,f,H)
    finally:np.linalg.lstsq=ls
    diag,=record
    diag['residual']=err(pred,H)
    sv=np.linalg.svd(R,compute_uv=False)
    # Single-drive residues have one singular value. In the output-space
    # covariance the orthogonal complement has structural eigenvalue zero.
    second=sv[:,1] if sv.shape[1]>1 else np.zeros(len(sv))
    gap=(sv[:,0]-second)/np.maximum(sv[:,0],1e-300)
    return pred,R,v,diag,gap

def move(x,t):
    return x if t==0 else np.nextafter(x.real,t*np.inf)+1j*np.nextafter(x.imag,t*np.inf)

def run_fold(old,tag,H,f,X,F,book,arr):
    refs,score,z=tables(old)
    case=tag['case'];h=tag['holdout'];tol=8 if tag['panel']=='T' else .5
    name=f'{case}_{h}_'
    W='Wjoint';arms=[W,'Tune0','Tune1']
    def modes(m):
        return [dict(f=a,z=b,shape=s) for (a,b),s in zip(z[name+m+'_p'],z[name+m+'_v'],strict=True)]
    P={m:modes(m) for m in arms}
    cells=[(m,m) for m in arms]+[(W,m) for m in arms[1:]]+[(m,W) for m in arms[1:]]
    base={}
    for t in [0,1,-1]:
        inputs={m:move(H[m],t) for m in arms}
        for a,b in cells:
            key=a if a==b else a+'@'+b
            pred,R,L,diag,gap=fit(inputs[b],f,P[a])
            label=name+key+'_'+str(t)
            V=np.array([v['shape'] for v in L])
            arr[label+'_r']=R;arr[label+'_v']=V;arr[label+'_g']=gap
            base[a,b,t]=dict(pred=pred,L=L,gap=gap,diag=diag,R=R,V=V,label=label)
    ref=modes('held')
    rf=np.array([v['f'] for v in ref])
    for (a,b,t),g in base.items():
        key=a if a==b else a+'@'+b
        previous=score[case,h,key]
        s,ix,mm,yes=grade(ref,g['L'],tol)
        held=err(g['pred']*F,X)
        valid=all(s[k]==getattr(previous,k) for k in ['J','P','paired','R'])
        g.update(ok=valid,ix=ix,mm=mm,yes=yes)
        diag=dict(g['diag'],held=held,J=len(yes),f1=s['f1'],P=s['P'],R=s['R'],paired=s['paired'],
            oldJ=previous.J,old_f1=previous.f1,old_held=previous.forecast,compatible=int(valid),
            held_diff=abs(held-previous.forecast),perturb=err(move(H[b],t),H[b]))
        if a==b:
            orig=z[name+a+'_r']
            diag.update(exact=int(np.array_equal(orig,g['R']) and np.array_equal(z[name+a+'_v'],g['V'])),
                Rdiff=err(g['R'],orig) if len(orig) else 0.,
                shape_loss=max([1-mac(v,w) for v,w in zip(g['V'],z[name+a+'_v'])],default=0.))
        book['fits'].append(dict(tag,cell=key,t=t,**diag))
    for seed in [0,1]:
        U='Tune'+str(seed)
        coords=[(W,W),(W,U),(U,W),(U,U)]
        oldrows=refs[(refs['case']==case)&(refs.holdout==h)&(refs.seed==seed)].sort_values('ref')
        assert len(oldrows)==len(ref)
        fs={m:np.array([v['f'] for v in P[m]]) for m in [W,U]}
        wt=pair(fs[W],fs[U],tol)
        plan=[]
        for row in oldrows.itertuples():
            i=row.ref
            j=base[W,W,0]['ix'].get(i);k=base[U,U,0]['ix'].get(i)
            same=j is not None and k is not None and wt.get(j)==k
            assert same==row.same
            unique=same and (abs(fs[U]-fs[W][j])<=tol).sum()==1 and (abs(fs[W]-fs[U][k])<=tol).sum()==1
            if unique:plan.append((i,j,k))
            stamp=dict(tag,seed=seed,ref=i)
            book['candidates'].append(dict(stamp,w=j,u=k,same=int(same),eligible=int(unique),planned=4*int(unique)))
            rec=dict(stamp,category=row.category,event=row.mac_event,same=row.same,competition=row.competition,
                recur=row.recur,possible=row.possible,eligible=int(unique),Wj=j,Uj=k,hz=rf[i])
            safe=True
            for cell,(a,b) in zip(['WW','WU','UW','UU'],coords):
                g=base[a,b,0]
                ix=g['ix'].get(i);v=g['mm'].get(i,np.nan)
                rec.update({cell:v,cell+'hit':int(i in g['yes']),cell+'gap':g['gap'][ix] if ix is not None else None,
                    cell+'margin':v-.8,cell+'align':np.sqrt(max(0,2-2*np.sqrt(v))) if ix is not None else None})
                if a==b:
                    safe &= int(i in g['yes'])==getattr(row,cell[0]+'joint')
                    if ix is not None:rec[cell+'diff']=abs(v-getattr(row,cell[0]+'mac'))
                for t,suffix in [(0,''),(1,'plus'),(-1,'minus')]:
                    gg=base[a,b,t]
                    assert g['ix']==gg['ix']
                    safe &= gg['ok'] and not gg['diag']['defect'] and ((i in gg['yes'])==(i in g['yes']))
                    if ix is not None:safe &= gg['gap'][ix]>1e-10
                    if t:rec[cell+suffix]=gg['mm'].get(i)
            if row.mac_event:
                target=(rec['WUhit'],rec['UWhit'])
                rec['mechanism']=next(s for s,y in patterns(row.Wjoint).items() if y==target)
                safe &= rec['mechanism'] in str(row.possible).split('|')
            rec['safe']=int(safe)
            book['references'].append(rec)
            if row.competition:
                for m in [W,U]:
                    near=np.flatnonzero(abs(fs[m]-rf[i])<=tol)
                    regions=[[base[m,b,0]['V'][q] for q in near] for b in [W,U]]
                    book['groups'].append(dict(stamp,table=m,**group_info(*regions)))
        assert len({(j,k) for i,j,k in plan})==len(plan)
        for i,j,k in plan:
            for a,b,x,y in [(W,U,j,k),(U,W,k,j)]:
                # Keep target at its original position in frequency-damping space.
                poles=list(P[b]);poles[y]=P[a][x]
                sep=min([abs(p['f']-poles[y]['f']) for q,p in enumerate(poles) if q!=y],default=np.inf)
                for inp in [W,U]:
                    _,R,L,diag,gap=fit(H[inp],f,poles,True)
                    g=base[a,inp,0]
                    score0=g['mm'][i];score1=mac(L[y]['shape'],ref[i]['shape'])
                    good=not diag['defect'] and min(gap[y],g['gap'][x])>1e-10 and sep>1e-8
                    book['switches'].append(dict(tag,seed=seed,ref=i,target=a,source=inp,sep=sep,gap=gap[y],
                        before=score0,after=score1,flip=int(score1>=.8)-int(score0>=.8),valid=int(good),**diag))
                    arr[f'{name}swap_{seed}_{i}_{a}_{inp}']=R[y]

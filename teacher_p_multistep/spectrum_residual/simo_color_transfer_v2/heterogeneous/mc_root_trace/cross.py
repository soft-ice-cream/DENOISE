"""Exact finite-population bounds under the observed assignment sets and two crossed hit totals."""
from records import *
from itertools import product

def mac(a,b):
    return float(abs(np.vdot(a,b))**2/(np.vdot(a,a)*np.vdot(b,b)).real)
def extent(m,j,s,bit=1):
    assert 0<=s<=m and 0<=j<=m
    n=j if bit else m-j
    return max(0,n-m+s),min(s,n)
def patterns(a):return dict(nomination=(a,1-a),fit=(1-a,a),both=(a,a),either=(1-a,1-a))
def bounds(a,m,n,j,k,s):
    row=dict(m=m,n=n,wu=j,uw=k,size=s)
    for label,(x,y) in patterns(a).items():
        l,h=extent(m,j,s,x);u,v=extent(n,k,s,y)
        row[label+'_lo']=max(0,l+u-s)
        row[label+'_hi']=min(h,v)
    for tag,p,q in [('wu',m,j),('uw',n,k)]:
        row[tag+'_lo'],row[tag+'_hi']=extent(p,q,s)
    return row

def group_info(V,U):
    def basis(Y):
        if not len(Y):return None,0
        z,s,_=np.linalg.svd(np.asarray(Y).T,full_matrices=False)
        r=int(sum(s>1.e-6*s[0]))
        return z[:,:r],r
    a,r=basis(V);b,s=basis(U)
    angles=np.degrees(np.arccos(np.clip(np.linalg.svd(a.conj().T@b,compute_uv=False),0,1))) if min(r,s) else []
    return dict(rankW=r,rankU=s,rankGap=r-s,angles='|'.join(map(str,angles)),saturated=int(r==s and r>0 and r==a.shape[0]))
def effect(v):
    a,b,c,d=v
    return dict(WW=a,WU=b,UW=c,UU=d,nomW=c-a,nomU=d-b,fitW=b-a,fitU=d-c,
        nomination=((c-a)+(d-b))/2,fit=((b-a)+(d-c))/2,interaction=d-b-c+a,total=d-a)
def field_one(key):
    part=key['part'];pn=part[0];path=P/'artifacts'/part/str(key['uid'])
    tol=8 if pn=='T' else .5
    def selected(table):
        z=csv(path,table)
        return z[(z.db==5)&(z.cal=='L4')&(z.spectrum!='W')]
    sc=selected('scores')
    scores={(r.case,r.holdout,r.method):r for r in sc.itertuples() if r.gate==3 and r.reference=='held'}
    refs={(r.case,r.holdout,r.method,r.ref):r for r in selected('reference').itertuples() if r.reference=='held'}
    poles={(r.case,r.holdout,r.method,r.j):r for r in selected('poles').itertuples() if r.reference=='held'}
    links=selected('links')
    detail=[];counts=[];groups=[];effects=[];missing=[]
    folds=sorted({k[:2] for k in scores})
    assert len(folds)==18
    with np.load(path/'complex.npz') as z:
        def readv(case,h,m):
            name=f'{case}_{h}_{m}'
            f=z[name+'_p'];v=z[name+'_v']
            assert len(v)==len(f)
            if m!='held':assert len(z[name+'_r'])==len(f)
            return f[:,0],v
        for case,h in folds:
            rf,V=readv(case,h,'held')
            recur=np.zeros(len(rf),int)
            for k in sorted(set(t[1] for t in folds)-{h}):
                f,v=readv(case,k,'held')
                for i,j in pair(rf,f,tol).items():recur[i]+=int(mac(V[i],v[j])>=.80)
            for seed in '01':
                W='Wjoint';U='Tune'+seed
                ww,wu,uw,uu=[scores[case,h,m] for m in [W,W+'@'+U,U+'@'+W,U]]
                tag=dict(panel=pn,**key,case=case,holdout=h,seed=seed,spectrum=ww.spectrum,batch=ww.batch)
                assert ww.P==wu.P and uu.P==uw.P and ww.paired==wu.paired and uu.paired==uw.paired
                for r in [ww,wu,uw,uu]:
                    assert r.R==len(rf) and abs(r.f1-2*r.J/(r.R+r.P))<1e-10
                for metric in ['f1','J','forecast']:
                    effects.append(dict(tag,metric=metric,**effect([getattr(r,metric)*(100 if metric=='f1' else 1) for r in [ww,wu,uw,uu]])))
                wf,A0=readv(case,h,W);uf,A1=readv(case,h,U)
                aw=pair(rf,wf,tol);au=pair(rf,uf,tol);x=pair(wf,uf,tol)
                assert len(aw)==ww.paired and len(au)==uu.paired
                prior=links[(links.case==case)&(links.holdout==h)&(links.left==W)&(links.right==U)]
                assert x=={int(r.i):int(r.j) for r in prior.itertuples() if pd.notna(r.i) and pd.notna(r.j)}
                missing.append(dict(tag,R=len(rf),W=len(wf),U=len(uf),WU_vectors=0,UW_vectors=0,
                    add=len(uf)-len(x),remove=len(wf)-len(x),m=len(aw),n=len(au),wu=wu.J,uw=uw.J))
                allhits=[]
                for i,hz in enumerate(rf):
                    row=dict(tag,ref=i,hz=hz,recur=recur[i])
                    votes=[];comp=False;regions=[]
                    for label,name,fs,arr,match,total in [('W',W,wf,A0,aw,wu.J),('U',U,uf,A1,au,uw.J)]:
                        j=match.get(i);r=refs[case,h,name,i]
                        assert (-1 if pd.isna(r.candidate) else r.candidate)==(-1 if j is None else j)
                        neighbors=np.flatnonzero(abs(fs-hz)<=tol)
                        regions.append(arr[neighbors]);score=delta=aligned=None
                        if j is not None:
                            score=mac(V[i],arr[j]);delta=fs[j]-hz
                            aligned=np.sqrt(max(0.,2-2*np.sqrt(score)))
                            t=poles[case,h,name,j]
                            assert abs(t.mac-score)<1.e-9 and t.ref==i and t.joint==int(score>=.8)
                        vote=int(j is not None and score>=.8);votes.append(vote)
                        assert int(r.joint)==vote
                        comp |= len(neighbors)>1 or any(sum(abs(rf-fs[r0])<=tol)>1 for r0 in neighbors)
                        row.update({label+'j':j,label+'mob':'|'.join(map(str,neighbors)),label+'df':delta,
                            label+'mac':score,label+'margin':score-.8 if score is not None else None,
                            label+'align':aligned,label+'joint':vote,label+'reason':r.reason,
                            label+'cross':0 if j is None or total==0 else 1 if total==len(match) else None})
                    a,b=votes;allhits.append(votes)
                    dual=i in aw and i in au
                    same=dual and x.get(aw[i])==au[i]
                    category='lost' if a>b else 'gain' if a<b else 'hit' if a else 'miss'
                    event=dual and a!=b
                    if a!=b:
                        assert (row['Ureason' if a else 'Wreason']=='mac')==event
                    if any(len(v)>1 for v in regions):
                        groups.append(dict(tag,ref=i,**group_info(*regions)))
                    possible=[]
                    if event:
                        for label,xy in patterns(a).items():
                            if all(val is None or val==t for val,t in zip([row['Wcross'],row['Ucross']],xy)):possible.append(label)
                    detail.append(dict(row,category=category,mac_event=int(event),same=int(same),competition=int(comp),
                        possible='|'.join(possible)))
                assert np.array_equal(np.sum(allhits,axis=0),[ww.J,uu.J])
                for a,cat in [(1,'lost'),(0,'gain')]:
                    s=sum(i in aw and i in au and t==[a,1-a] for i,t in enumerate(allhits))
                    counts.append(dict(tag,category=cat,**bounds(a,len(aw),len(au),wu.J,uw.J,s)))
    return detail,counts,groups,effects,missing

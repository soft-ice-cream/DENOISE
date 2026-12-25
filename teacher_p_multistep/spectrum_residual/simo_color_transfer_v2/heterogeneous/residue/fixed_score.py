"""Fixed-pole comparisons. Objects in Yheld never nominate or weight the fit."""
import numpy as np
import paired as p
from polefit import fit,factors,compare
from numpy.linalg import norm
arms=('raw','Wjoint','MU','M')
def scalar(t):
    a=[x for x in t if x is not None]
    return float(np.mean(a)) if a else None
def rowq(t):
    return {k:(float('%.10g'%v) if isinstance(v,(np.floating,float)) else v) for k,v in t.items()}
def assess(H,src,ref,Htarget,hold,Fh,target_R,tag,mode_rows,scores,F=None):
    # Htarget is the original response on the SAME fitting strike(s), for diagnostic scoring only.
    methods=np.stack([H[k] for k in arms]+[Htarget,hold])
    R,Z,Q=fit(methods,src,F)
    U,W,V=factors(R)
    nr=len(src);match=p.pair(ref,src,8)
    inverse={v:k for k,v in match.items()}
    if target_R is not None:
        left,am,right=factors(target_R)
        assert len(left)==len(ref)
    else:
        left,am,right=U[-1],W[-1],V[-1]
    freq=np.array([o['f'] for o in src])
    nearest=min(np.diff(np.sort(freq)),default=None)
    ref_scale=W[-1,:,0].max(initial=0)
    Yheld=hold*Fh[:,None,:]
    def err(h):return float((norm(h*Fh[:,None,:]-Yheld)/norm(Yheld))**2)
    true_scale=am[:,0].max(initial=0)
    out={}
    for j,name in enumerate(arms):
        est=[dict(f=x['f'],z=x['z'],shape=U[j,r,:,0] if W[j,r,0]>0 else np.zeros(3)) for r,x in enumerate(src)]
        met,mt,vals,yes=p.score(ref,est)
        assert mt==match
        label=dict(tag,method=name)
        cond=tag['fit']=='pooled' and name==tag['catalog']
        dev=0.
        if cond:
            old,idx,mm,passed=p.score(ref,src)
            assert old['J']==met['J'] and idx==mt and passed==yes
            dev=max((abs(mm[k]-vals[k]) for k in mm),default=0.)
            assert dev<1e-8,dev
        rr=[];nearzero=0;scale=W[j,:,0].max(initial=0)
        for r,e in enumerate(est):
            i=inverse.get(r)
            param=ref[i] if i is not None else {}
            physical=target_R is not None and i is not None
            sv=(U[j,r],W[j,r],V[j,r])
            target=(left[i],am[i],right[i]) if physical else (U[-1,r],W[-1,r],V[-1,r])
            paired=compare(sv,target)
            nz=int(W[j,r,0]<=scale*1e-10)
            refsmall=int(target[1][0]<=(true_scale if physical else ref_scale)*1e-10)
            nearzero+=nz
            reg=p.mac(U[j,r,:,0],U[-2,r,:,0]) if W[j,r,0]*W[-2,r,0]>0 else None
            o=dict(label,pole=r,mode=i,f=e['f'],z=e['z'],fd=param.get('f'),zeta=param.get('z'),
                 weak=param.get('weak'),near=param.get('near'),level=param.get('db'),
                 possible=int((abs(freq-param['f'])<=8).sum()) if i is not None else None,
                 ref_within=sum(abs(x['f']-e['f'])<=8 for x in ref),mac=vals.get(i),
                 pass_joint=int(i in yes),small=nz,refsmall=refsmall,short_mac=reg,
                 short_amp=W[j,r,0]/W[-2,r,0]-1 if W[-2,r,0]>0 else None,
                 short_physical=p.mac(U[-2,r,:,0],param['shape']) if physical else None,
                 ref_kind='analytical' if physical else 'hold_same_dictionary',**paired)
            if i is not None:rr.append(o)
            mode_rows.append(rowq(o))
        def mean(v):return scalar(o[v] for o in rr)
        def meanabs(v):return scalar(abs(o[v]) for o in rr if o[v] is not None)
        out[name]=dict(label,**met,**Q,dev=dev,empty=int(nr==0),gap=nearest,duplicate=int(nearest is not None and nearest<1e-7),
           nearzero=nearzero,refsmall=sum(q['refsmall'] for q in rr),ties=sum(o['tie'] or 0 for o in rr),
           highdim=mean('r21'),rank1=mean('fraction'),amp=mean('amp'),ampabs=meanabs('amp'),
           phase=mean('phase_mae'),rmac=mean('rmac'),short_mac=mean('short_mac'),
           short_amp=mean('short_amp'),short_physical=mean('short_physical'),phase_count=sum(o['nphase'] for o in rr),
           forecast=err(Z[j]),unfit=err(methods[j]),fit_rel=float((norm(Z[j]-methods[j])/norm(methods[j]))**2))
        scores.append(out[name])
    if tag['spectrum']=='W':
        assert np.array_equal(methods[2],methods[3])
        assert np.allclose(R[2],R[3],rtol=1.e-9,atol=1.e-10)
        assert out['MU']['J']==out['M']['J']
    return out
def contrast(tag,tables):
    marks=[]
    for u,v in [('M','MU'),('M','Wjoint'),('MU','Wjoint'),('M','raw')]:
        a=tables[u];b=tables[v]
        fields={}
        for q in ('f1','soft','freq_f1','forecast','J'):
            aa,ab,ba,bb=(x[y][q] for x,y in [(a,u),(b,u),(a,v),(b,v)])
            if None in (aa,ab,ba,bb):continue
            r=((ab-bb)+(aa-ba))/2
            g=((ba-bb)+(aa-ab))/2
            assert abs(aa-bb-r-g)<1.e-10
            fields.update({q+'_'+k:w for k,w in dict(delta=aa-bb,response=r,catalog=g,
                base_fix=ab-bb,new_fix=aa-ba,interaction=(aa-ba)-(ab-bb)).items()})
        marks.append(dict(tag,method=u,base=v,**fields))
    return marks
def evaluate(job):
    label,bank,F,X,ref0,phys=job
    result=[];modes=[];res=[];checks=[];links=[]
    for a,b,h in (p.folds if ref0 is None else p.folds[:1]):
        ids=[a,b];tg=dict(label,holdout=h)
        hold=p.weighted(X,F,[h]);ref=p.detect(hold) if ref0 is None else ref0
        Y={m:np.stack([[bank[j,k][m] for k in ids] for j in range(4)]) for m in arms}
        H={m:p.weighted(y,F[:,ids],(0,1)) for m,y in Y.items()}
        G={m:p.detect(z) for m,z in H.items()}
        target=p.weighted(X,F,ids)
        outputs={}
        for m,src in G.items():
            tag=dict(tg,fit='pooled',catalog=m,nom=-1,fit_hit=-1)
            outputs[m]=assess(H,src,ref,target,hold,F[:,h],phys,tag,modes,result)
            m0=p.score(ref,src)[0]
            checks.append(dict(tg,method=m,digest=p.sha_bytes(H[m]),**m0))
        res+=contrast(tg,outputs)
        if ref0 is not None:
            tag=dict(tg,fit='known',catalog='physics',nom=-1,fit_hit=-1)
            assess(H,ref0,ref,target,hold,F[:,h],phys,tag,modes,result)
        mb=p.pair(ref,G['MU'],8);ma=p.pair(ref,G['M'],8);ab=p.pair(G['MU'],G['M'],8)
        for i,mod in enumerate(ref):
            k=mb.get(i);l=ma.get(i)
            fl=abs(p.hz-mod['f'])<=8
            mm=H['M'][:,:,fl];mu=H['MU'][:,:,fl]
            links.append(dict(tg,mode=i,fd=mod['f'],zeta=mod['z'],weak=mod.get('weak'),near=mod.get('near'),
                MU=k,M=l,aligned=int(k is not None and l is not None and ab.get(k)==l),
                nMU=sum(abs(r['f']-mod['f'])<=8 for r in G['MU']),nM=sum(abs(r['f']-mod['f'])<=8 for r in G['M']),
                fh_mac=p.mac(mm,mu),fh_change=norm(mm-mu)/norm(mu),n_bin=int(fl.sum()),
                fh_amp=norm(mm)/norm(mu)-1))
        for k,t in ((0,1),(1,0)):
            nom=p.detect(p.weighted(Y['raw'],F[:,ids],[k]))
            HH={m:p.weighted(y,F[:,ids],[t]) for m,y in Y.items()}
            tar=p.weighted(X,F,[ids[t]])
            for choice in ('split','force'):
                tag=dict(tg,fit=choice,catalog='raw',nom=ids[k],fit_hit=ids[t])
                W=None if choice=='split' else F[:,ids[t]]
                assess(HH,nom,ref,tar,hold,F[:,h],phys,tag,modes,result,W)
    return result,modes,res,checks,links

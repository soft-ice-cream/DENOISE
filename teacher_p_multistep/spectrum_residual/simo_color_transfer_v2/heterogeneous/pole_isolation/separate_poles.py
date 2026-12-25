"""A controlled, single conjugate-pair swap. No denoiser or optimizer here."""
from collections import defaultdict
import numpy as np
from numpy.linalg import norm
from polefit import basis, roots, freq
from ippt_plscf import mac
from readout_wh import shape,mag
from cross_validation import solve,grade
from chains import trace
from known_system import factors,fs
import paired as p

w=2*np.pi
s=1j*w*freq
sources=['CC','Wjoint','raw','clean']
cells=['base','freq','decay','both','full']
checks=defaultdict(float)
def verify(label,a,b,limit=2.e-8):
    a,b=np.broadcast_arrays(a,b)
    assert np.all(np.isfinite(a)) and np.all(np.isfinite(b)),label
    if not a.size:return
    e=float(np.max(abs(a-b)/np.maximum(1.,abs(b))))
    assert e<=limit,(label,e,limit)
    checks[label]=max(checks[label],e)
def rel(x,v):
    return norm(x-v)/norm(v)
def rels(x,y):
    return norm((x-y).reshape(len(x),-1),axis=1)/norm(y)
def pair_value(r,l,f):
    return r/(1j*w*f-l)+r.conj()/(1j*w*f-l.conjugate())

def truths(uid,ref,phys):
    # Independently form the continuous and untruncated first-order-hold FRFs.
    _,pole,B,_,_=p.structure(uid//8,uid%8)
    v=pole[:,None]
    coeff=v**2/(v-v.conj())
    h=s**2/((s-v)*(s-v.conj()))
    verify('continuous',h,1+coeff/(s-v)+coeff.conj()/(s-v.conj()),1e-11)
    E,a,b=factors(v,fs)
    delay=np.exp(-s/fs)
    z=1+coeff*(b+a*delay)/(1-E*delay)+coeff.conj()*(b.conj()+a.conj()*delay)/(1-E.conj()*delay)
    verify('oracle pole',roots(ref),pole[:len(ref)],1e-12)
    verify('oracle residue',phys,(coeff[:,:,None]*B.transpose(0,2,1))[:len(ref)],1e-12)
    return tuple(np.einsum('mij,mf->ijf',B,x) for x in [h,z])

def table_modes(H,ref,phys,method,tag,out,cat=None,audit=None):
    # Reuse fixed catalogue assignments, including missed references.
    if cat is None:
        modes=trace(H,freq,False)[0]
    else:
        modes=[dict(f=v.fd,z=v.z) for v in cat]
    fit,R,defect=solve(H,freq,modes)
    est=[dict(d,shape=shape(r)) for d,r in zip(modes,R,strict=True)]
    metrics,assignment,aff,hit=grade(ref,est,8)
    if cat is not None:
        assert assignment=={int(v.matched):v.j for v in cat if np.isfinite(v.matched)},(tag,method)
        if len(cat):verify('mac_'+method,[aff[int(v.matched)] for v in cat if np.isfinite(v.matched)],
                            [v.mac for v in cat if np.isfinite(v.matched)])
        for c in ['P','paired','J','f1','freq_f1']:verify('nomination',metrics[c],getattr(audit,c))
    z=roots(ref);zz=roots(est)
    for k,m in enumerate(ref):
        j=assignment.get(k)
        row=dict(tag,method=method,mode=k,weak=m['weak'],near=m['near'],f=m['f'],z=m['z'],db_mode=m['db'],
                 end_ratio=m['speed'],pred_count=len(est),defect=defect,paired=int(j is not None),joint=int(k in hit))
        if j is not None:
            R0=phys[k];r=R[j];br=zz[j].real/z[k].real;rr=mag(r)/mag(R0)
            known=pair_value(R0,z[k],m['f']);y=pair_value(r,zz[j],m['f'])
            row.update(j=j,f_hat=est[j]['f'],z_hat=est[j]['z'],zratio=est[j]['z']/m['z'],width=br,
                       df=est[j]['f']-m['f'],mac=aff[k],res=rr,own=rr/br,pair=mag(y)/mag(known),cpx=rel(y,known))
        out.append(row)

def fit_many(P,Y,back,hold,force):
    # Six 3x4 matrix RHS stacks and two isolated columns for each true pole.
    # Only the latter diagnostic columns contain known components. LS solves
    # each column independently; the original fit is verified separately.
    n=len(P)
    X=basis(P)
    B=np.vstack([X.real,X.imag])
    d=norm(B,axis=0)
    assert np.min(d)>0
    coef,_,rk,sing=np.linalg.lstsq(B/d,np.vstack([Y.real,Y.imag]),rcond=1.e-10)
    coef/=d[:,None]
    co=coef[:n]+1j*coef[n:2*n]
    R=co[:,:72].reshape(n,6,4,3).transpose(0,1,3,2)
    H=(X@coef[:,:48]).T.reshape(4,4,3,len(freq))
    diag=dict(columns=len(d),rank=int(rk),smin=sing[-1],cond=sing[0]/max(sing[-1],1e-250),
              rankloss=int(len(d)-rk),ill=int(sing[-1]<=sing[0]*1e-6))
    return R,co[:,72:],H,rels(H,back),rels(H*force,hold),diag

def changed(P,j,q,action):
    a=P.copy()
    v=P[j]
    a[j]=complex(q.real if action in ['decay','both'] else v.real,
                 q.imag if action in ['freq','both'] else v.imag)
    assert np.array_equal(np.delete(a,j),np.delete(P,j))
    if action=='freq':assert a[j].real==v.real
    if action=='decay':assert a[j].imag==v.imag
    return a

def item_rows(data,mats,tag,k,j,peers,original,plan,stage,ref,phys,Z,P,back,rr,matching,Rbase):
    R,I,H,fr,pred,diag=plan
    f=ref[k]['f'];r0=phys[k];truth=pair_value(r0,Z[k],f)
    nm=len(Z); l=P[j];v=R[j]
    self_fit=I[j,k]*r0.real+I[j,k+nm]*r0.imag
    # Self, all remaining continuous poles (including the out-of-band part),
    # force interpolation, end truncation, injected noise, then processing.
    parts=[self_fit-r0,v[4]-self_fit,v[5]-v[4],v[3]-v[5],v[2]-v[3]]
    if stage in ('both','full') and not diag['rankloss']:verify('isolated_at_truth',self_fit,r0,1e-7)
    keys=['self','rest','foh','window','noise','process']
    cell=dict(tag,mode=k,cell=stage,weak=ref[k]['weak'],near=ref[k]['near'],fd=f,zeta=ref[k]['z'],
              true_alpha=-Z[k].real,j_orig=original,j_fit=j,f0=rr[original].imag/w,alpha0=-rr[original].real,
              fhat=l.imag/w,alpha=-l.real,zratio=-l.real/abs(l)/ref[k]['z'],width=l.real/Z[k].real,
              df=l.imag/w-f,mode_db=ref[k]['db'],**diag)
    hj=peers[0]
    hn=peers[1]
    # Nearest proposed pole in the baseline and nearest other assigned physical mode.
    # The latter identity stays fixed even when the true list contains extra poles.
    cell.update(neighbor_j=hj,neighbor_k=hn,spacing=abs(rr[hj].imag-rr[original].imag)/w if hj is not None else None,
                min_spacing=np.min(abs(np.delete(P,j).imag-l.imag))/w if len(P)>1 else None)
    cell['matrix_row']=len(mats['fit'])
    mats['fit'].append(v)
    mats['isolated'].append(self_fit)
    near_vec=np.zeros_like(v[:4])
    if hn is not None:
        nh=hn if stage=='full' else matching[hn]
        near_vec=R[nh,:4]
    mats['neighbor'].append(near_vec)
    use=abs(freq-f)<=8.
    vcomp=pair_value(v[:4],l,f)
    magrat=mag(v[:4])/mag(r0)
    amp=mag(vcomp)/mag(truth)
    local=rels(H[...,use],back[...,use])
    for i,key in enumerate(sources):
        est=v[i];q=magrat[i];a=amp[i];resp=vcomp[i]
        row=dict(cell,readout=key,res=q,res_err=abs(q-1),own=q/cell['width'],own_err=abs(q/cell['width']-1),
                 pair=a,pair_err=abs(a-1),cpx=rel(resp,truth),rmat=rel(est,r0),mac=mac(shape(est),ref[k]['shape']),
                 projection=np.vdot(r0,est).real/norm(r0)**2,frf=fr[i],forecast=pred[i],local=local[i])
        if hn is not None:
            row['nb_matrix']=rel(near_vec[i],phys[hn])
            row['nb_res']=abs(mag(near_vec[i])/mag(phys[hn])-1)
        if stage!='full' and hj is not None:
            row['neighbor_drift']=norm(R[hj,i]-Rbase[hj,i])/norm(r0)
        comps=parts[:4]+([parts[4],est-v[2]] if i<3 else [np.zeros_like(r0),np.zeros_like(r0)])
        verify('linear_identity',sum(comps),est-r0,1e-9)
        for name,u in zip(keys,comps,strict=True):
            row[name+'_proj']=np.vdot(r0,u).real/norm(r0)**2
            row[name+'_norm']=norm(u)/norm(r0)
        verify('signed_identity',sum(row[k+'_proj'] for k in keys),row['projection']-1,1e-9)
        data.append(row)

def audit_entry(tag,bank,base,ref,phys,X,F,meta,prior,arrays,logs,mat):
    i,h,t=p.folds[0]
    assert (i,h,t)==(0,1,2)
    H={k:p.weighted(m,F,[0,1]) for k,m in bank.items()}
    clean,continuous,foh=base
    H['clean']=clean
    for method in ['raw','MC','MI','MU','M','CC','Wjoint']:
        table_modes(H[method],ref,phys,method,tag,logs['tracks'],meta[method],prior[method])
    # CC poles come from archived catalogues, not a new search.
    ls=[dict(f=v.fd,z=v.z) for v in meta['CC']]
    P=roots(ls);Z=roots(ref)
    idx={int(r.matched):r.j for r in meta['CC'] if np.isfinite(r.matched)}
    HH=np.stack([H[m] for m in sources]+[continuous,foh])
    Y=np.c_[HH.reshape(72,-1).T,basis(Z)[:,:2*len(ref)]]
    def fit(u):
        return fit_many(u,Y,clean,X[:,t],F[:,t,None])
    start=fit(P);finish=fit(Z)
    assert not start[-1]['rankloss'] and not finish[-1]['rankloss']
    names=['CC','CC_W','CC_raw']
    verify('true_vectors',phys.reshape(-1,12),arrays['ref'],1e-11)
    for l,name in enumerate(names):
        verify('full_vectors',finish[0][:,l].reshape(-1,12),arrays['fixed_'+sources[l]])
        verify('pass_frf',start[3][l],prior[name].modal_frf)
        verify('pass_forecast',start[4][l],prior[name].forecast)
        refit,R,d=solve(H[sources[l]],freq,ls)
        assert not d
        verify('solver_R',R,start[0][:,l]);verify('solver_fit',refit,start[2][l])
        for k,j in idx.items():
            verify('pass_vectors',start[0][j,l].ravel(),arrays['free_'+name][k])
    for k,j in sorted(idx.items()):
        nearest=min((b for b in range(len(P)) if b!=j),key=lambda b:abs(P[b].imag-P[j].imag),default=None)
        nearby=min((b for b in idx if b!=k),key=lambda b:abs(Z[b].imag-Z[k].imag),default=None)
        for stage in cells:
            if stage=='base':new,plan=P,start
            elif stage=='full':new,plan=Z,finish
            else:
                new=changed(P,j,Z[k],stage)
                plan=fit(new)
            item_rows(logs['swaps'],mat,tag,k,k if stage=='full' else j,(nearest,nearby),j,plan,
                      stage,ref,phys,Z,new,clean,P,idx,start[0])

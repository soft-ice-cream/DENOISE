"""One blind pole extraction per method, then assigned readout sources, then reference scoring."""
from paired_sources import *
from cross_validation import solve,grade,err
from chains import trace,deficit
from ippt_plscf import mac
from readout_wh import shape,mag
from collections import defaultdict

CATS=['CC','Wjoint','MC','M','MI','MU','raw']
ARMS={m:(m,m) for m in CATS}
ARMS.update(CC_W=('CC','Wjoint'),CC_raw=('CC','raw'),W_CC=('Wjoint','CC'),
            MC_W=('MC','Wjoint'),M_W=('M','Wjoint'),M_raw=('M','raw'))
PRIMARY=['CC','CC_W','CC_raw','Wjoint','W_CC','MC','MC_W','M_W']
FIXED=['CC','Wjoint','raw','MC','M']
def avg(u):return float(np.mean(u)) if len(u) else None

def residue_metrics(est,truth):
    v=mag(est)/mag(truth)-1.
    dot=np.vdot(truth,est)/norm(truth)**2
    return float(v),float(dot.real),float(np.angle(dot,deg=True)),float(err(est,truth))

def catalog(H,f,frame):
    # No independent measurements, true poles or simulator metadata supplied.
    choices={name:trace(H[name],f,frame) for name in CATS}
    fits={};poles={}
    for name,(pr,src) in ARMS.items():
        original=choices[pr][0]
        fit,r,d=solve(H[src],f,original)
        assert d==0 and np.isfinite(r).all() and np.isfinite(fit).all()
        ls=[dict(m,shape=shape(v)) for m,v in zip(original,r,strict=True)]
        ph=digest(np.asarray([(k['f'],k['z'],k['order'],k['orders'],k['chain']) for k in ls],float).reshape(-1,5))
        if pr in poles:assert ph==poles[pr]
        else:poles[pr]=ph
        fits[name]=(fit,r,ls,ph)
    return choices,fits

def measure(tag,bank,X,F,truth,phys,f,folds,rows,matrices):
    sim=truth is not None;frame=tag['panel']=='F'
    tol=.50 if frame else 8.
    for i,j,h in folds:
        anchor=dict(tag,holdout=h)
        hf=F[:,h,None,:];hx=X[:,h]
        H={m:p.weighted(bank[m],F,[i,j]) for m in CATS}
        choices,fits=catalog(H,f,frame)
        # Only now build references and use the third hit, never a source of LSFD coefficients.
        target=p.weighted(X,F,[i,j]);hold=p.weighted(X,F,[h])
        if sim:ref=truth;truthR=phys
        else:
            ref=trace(hold,f,frame)[0]
            _,truthR,d=solve(hold,f,ref);assert not d
        assert len(ref)==len(truthR)>0 and np.min(mag(truthR))>0
        fixed={}
        for m in CATS:
            _,r,d=solve(H[m],f,ref)
            assert not d
            fixed[m]=r
        tables={};idxs={};joints={};reasons={}
        for name,(pr,src) in ARMS.items():
            fitted,R,ls,sig=fits[name];ht=H[src];hp=H[pr]
            raw,series=choices[pr]
            rec,idx,vals,joint=grade(ref,ls,tol)
            assert rec['f1'] is not None
            if name==pr:
                _,old_idx,_,old_joint=grade(ref,raw,tol)
                assert idx==old_idx and joint==old_joint
                reasons[pr]=dict(deficit(ref,ls,series,tol,idx,vals,joint))
            else:
                assert idxs[pr]==idx and sig==tables[pr]['pole_digest']
                for key in ('P','R','paired','df','dz','freq_f1'):assert rec[key]==tables[pr][key]
            idxs[name]=idx;joints[name]=joint
            fixed_err=[];free_err=[];miss=[];fmac=[];dproj=[];free_proj=[];cost=[]
            norm_free=[];allmiss=[];allfixed=[];allpaired=[]
            anchor2=dict(anchor,method=name)
            rev={value:key for key,value in idx.items()}
            if name==pr:
                for a,v in enumerate(ls):
                    rows['catalogs'].append(dict(anchor2,j=a,fd=v['f'],z=v['z'],order=v['order'],chain=v['chain'],
                        length=v['orders'],matched=rev.get(a),mac=vals.get(rev.get(a)),s1=mag(R[a]),pole_digest=sig))
            for k,item in enumerate(ref):
                a=idx.get(k)
                v=fixed[src][k];base=truthR[k]
                fixed_amp,fproj,fa,fe=residue_metrics(v,base);fm=mac(shape(v),item['shape'])
                if a is None:
                    actual=None;u=proj=angle=err_mat=None;vfree=np.zeros_like(base)
                else:
                    actual=ls[a];vfree=R[a]
                    u,proj,angle,err_mat=residue_metrics(vfree,base);allpaired.append(abs(u))
                free1=abs(u) if a is not None else 1.
                allmiss.append(free1);allfixed.append(abs(fixed_amp))
                if not sim or item['weak']:
                    fixed_err.append(fixed_amp);fmac.append(fm);miss.append(free1);dproj.append(fproj)
                    if a is not None:free_err.append(u);free_proj.append(proj)
                    norm_free.append(err_mat if a is not None else 1.)
                    cost.append(fe)
                if name in PRIMARY:
                    r0=reasons[pr][k]
                    row=dict(anchor2,mode=k,fd=item['f'],zeta=item['z'],weak=item.get('weak'),near=item.get('near'),
                        ref_amp=mag(base),j=a,matched=int(a is not None),joint=int(k in joint),
                        assigned=actual['f'] if actual else None,damping=actual['z'] if actual else None,
                        selection=('joint' if k in joint else 'mac' if a is not None else r0['reason']),
                        paths=r0['paths'],longest=r0['longest'],stable=r0['stable'],
                        free_mac=vals.get(k),free_bias=u,free_abs=abs(u) if u is not None else None,
                        free_projection=proj,free_phase=angle,free_matrix=err_mat,missed1=free1,
                        fixed_bias=fixed_amp,fixed_abs=abs(fixed_amp),fixed_mac=fm,fixed_projection=fproj,
                        fixed_angle=fa,fixed_matrix=fe)
                    rows['modes'].append(row)
            table=dict(anchor2,nominate=pr,fit_source=src,pole_digest=sig,**rec,
                direct_frf=err(ht,target),nom_frf=err(hp,target),modal_frf=err(fitted,target),
                direct=err(ht*hf,hx),nom_direct=err(hp*hf,hx),forecast=err(fitted*hf,hx),
                held_frf=err(ht,hold),modal_held=err(fitted,hold),
                fixed_abs=avg(np.abs(fixed_err)),fixed_bias=avg(fixed_err),fixed_mac=avg(fmac),fixed_projection=avg(dproj),
                fixed_matrix=avg(cost),free_abs=avg(np.abs(free_err)),free_bias=avg(free_err),
                free_projection=avg(free_proj),free_matrix1=avg(norm_free),free_missed1=avg(miss),
                n_amp=len(free_err),n_selected=len(fixed_err),all_free_missed1=avg(allmiss),
                all_free_abs=avg(allpaired),all_fixed_abs=avg(allfixed),complex_hash=digest(R))
            tables[name]=table
            rows['scores'].append(table)
        for name,(pr,src) in ARMS.items():
            for col in ('fixed_abs','fixed_bias','fixed_mac','fixed_matrix','direct','direct_frf','held_frf'):
                assert tables[name][col]==tables[src][col],(name,col)
        assert len(idxs['CC'])==len(idxs['CC_W'])
        for k,item in enumerate(ref):
            key=dict(anchor,mode=k,fd=item['f'],zeta=item['z'],weak=item.get('weak'),near=item.get('near'),
                     vector_idx=len(matrices['ref']))
            matrices['ref'].append(truthR[k].reshape(-1))
            for meth in FIXED:matrices['fixed_'+meth].append(fixed[meth][k].reshape(-1))
            for meth in PRIMARY:
                a=idxs[meth].get(k)
                key[meth+'_j']=a;key[meth+'_joint']=int(k in joints[meth])
                pr=ARMS[meth][0]
                key[meth+'_state']='joint' if k in joints[meth] else 'mac' if a is not None else reasons[pr][k]['reason']
                vec=fits[meth][1][a] if a is not None else np.zeros_like(truthR[k])
                matrices['free_'+meth].append(vec.reshape(-1))
            rows['references'].append(key)
        delta=lambda z:tables['CC_W'][z]-tables['CC'][z]
        rows['pairs'].append(dict(anchor,P=tables['CC']['P'],R=len(ref),paired=len(idxs['CC']),
                 won=len(joints['CC_W']-joints['CC']),lost=len(joints['CC']-joints['CC_W']),
                 same=len(joints['CC_W']&joints['CC']),df1=delta('f1'),dforecast=delta('forecast'),
                 dmac=delta('shape') if len(idxs['CC']) else None,
                 fixed_advantage=delta('fixed_abs') if tables['CC']['fixed_abs'] is not None else None,
                 Wjoint_identity=tables['CC_W']['fixed_abs']==tables['Wjoint']['fixed_abs']))

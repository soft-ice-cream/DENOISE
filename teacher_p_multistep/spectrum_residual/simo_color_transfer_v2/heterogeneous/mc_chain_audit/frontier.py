"""Trace a retained chain back through order-wise assignments. Mechanistic flags can co-occur."""
from aggregate import *
from edges import track
from scipy.optimize import linear_sum_assignment

def across(now,old,limit,damping=True):
    if not now or not old:return {},[]
    u,v=np.asarray(now),np.asarray(old)
    fm=limit-abs(u[:,None,0]-v[None,:,0])
    zm=np.maximum(.005,.3*u[:,None,1])-abs(u[:,None,1]-v[None,:,1])
    ok=(fm>=0)&((zm>=0) if damping else True)
    x,y=linear_sum_assignment(np.where(ok,limit-fm,1e6))
    match={i:j for i,j in zip(x,y) if ok[i,j]}
    return match,[(i,j,fm[i,j],zm[i,j],match.get(i)==j) for i,j in zip(*np.where(ok))]

def project(before,after,lim):
    seen={};votes={}
    for (o,_,old,_),(p,_,now,_) in zip(before,after,strict=True):
        assert o==p
        ix,edges=across(now,old,lim)
        alt,_=across(now,old,lim,False)
        for i,(f,z,k) in enumerate(now):
            w=old[ix[i]] if i in ix else None
            seen.setdefault(k,[]).append((o,w,i in alt,any(a==i for a,b,*_ in edges)))
            if w is not None:votes.setdefault(k,set()).add(w[2])
    return seen

def classify(path,c,ln):
    frame=c.panel.iat[0]=='F'
    lim=.25 if frame else 4.
    keep=ln.loc[(ln.added==1)&(((ln.arm=='dose')&(ln.assigned==0))|ln.arm.isin(['bridge','finish']))]
    rows=[]
    with np.load(path/'roots.npz') as z:
        for (case,h),q in c.groupby(['case','holdout']):
            start=q[q.arm=='end'].set_index('method').id.to_dict()
            buf={}
            def get(s):
                if s not in buf:buf[s]=track(z[s],frame)
                return buf[s]
            last={}
            subset=keep[(keep['case']==case)&(keep.holdout==h)]
            groups={k:a for k,a in subset.groupby('trace_id')}
            for v in q[q.arm.isin(['dose','bridge','finish'])].itertuples():
                key=(v.origin,v.method)
                prev=last.get(key,start[v.origin]);last[key]=v.id
                if v.id not in groups:continue
                for style,a in [('base',start[v.origin]),('step',prev)]:
                    pairs=project(get(a),get(v.id),lim)
                    leaders=z[a+'leaders']
                    for r in groups[v.id].itertuples():
                        flags=[];min_f=[];min_z=[];prior=None
                        for o,w,alt,has in pairs[r.chain]:
                            flag=None
                            if w is None:
                                flag='same_order_competition' if has else 'same_order_damping' if alt else 'no_neighbor'
                            elif prior is not None and w[2]!=prior[2]:
                                fm=lim-abs(w[0]-prior[0])
                                zm=max(.005,.3*w[1])-abs(w[1]-prior[1])
                                min_f.append(fm);min_z.append(zm)
                                flag='frequency' if fm<0 else 'damping' if zm<0 else 'competition'
                            if flag:flags.append((o,flag))
                            prior=w
                        parent=r.parent if style=='base' else r.prev_id
                        status=r.status if style=='base' else r.prev_state
                        old=leaders[int(parent)] if pd.notna(parent) else None
                        rows.append(dict(panel=v.panel,uid=v.uid,site=v.site,case=case,holdout=h,origin=v.origin,
                             method=v.method,arm=v.arm,alpha=v.alpha,trace_id=r.trace_id,j=r.j,chain=r.chain,
                             assigned=r.assigned,joint=r.joint,style=style,source=status,from_trace=a,
                             parent=parent,length=r.length,old_length=old[4] if old is not None else None,
                             shift=r.hz-old[1] if old is not None else None,first=flags[0][1] if flags else status,
                             flags='|'.join(str(i)+'/'+s for i,s in flags),f_margin=min(min_f,default=None),
                             z_margin=min(min_z,default=None)))
    return rows

def breakdown(lines,flags):
    u=pd.concat(lines,ignore_index=True)
    u['model']=family(u.method)
    u['from_model']=family(u.origin)
    u['role']=np.select([u.joint==1,u.assigned==1,u.added==1],['hit','rejected','new_unmatched'],'shared_unmatched')
    u['region']=np.select([u.width<=1,u.width<=3],['core','shoulder'],'far')
    a=u.loc[(u.role=='new_unmatched')&(u.panel=='Q')&(u.arm=='dose')]
    k=['model','alpha','status','freq_only','region']
    emit('geometry',a.groupby(k,dropna=False).size().reset_index(name='n'))
    k=['panel','arm','alpha','from_model','model','role']
    emit('geometry_summary',u.groupby(k).agg(n=('j','size'),length=('length','median'),jitter=('jitter','median'),
         damping=('damp','median'),dz=('dz','median'),edge=('edge','mean'),residue=('res','median'),
         delta=('delta','median'),local=('local','median'),distance=('df','median'),rho1=('rho1','mean'),
         jump=('jump','mean'),overlap=('overlap','mean')).reset_index())
    f=pd.DataFrame(flags)
    save(S,'breakpoints',f)
    f['model']=family(f.method);f['from_model']=family(f.origin)
    k=['panel','arm','alpha','from_model','model','style','source','first']
    emit('breakpoint_counts',f.groupby(k,dropna=False).size().reset_index(name='n'))
    f=f[(f.arm=='finish')&(f['style']=='base')]
    emit('bridges_site',f.groupby(['panel','site','from_model','model','source','assigned']).size().reset_index(name='n'))

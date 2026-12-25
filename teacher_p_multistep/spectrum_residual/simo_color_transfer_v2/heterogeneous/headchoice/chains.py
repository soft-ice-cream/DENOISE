"""Trace the existing center-tied paths, without changing pole filtering or matching."""
from sealed import np,p,norm,digest
from ippt_plscf import poles,pair,residues,mac
from stable_ties import median_member
from cross_validation import solve,grade
from scipy.signal import find_peaks

def trace(h,f,small):
    H=h.transpose(2,1,0)
    steps,limit=(range(8,41,2),.25) if small else (range(16,65,4),4)
    runs=[];prev=[];idx=[]
    for order in steps:
        z=poles(H,f,order//H.shape[2])
        pts=[dict(f=v.imag/(2*np.pi),z=-v.real/abs(v)) for v in z]
        update=pair(pts,prev,limit,True)
        ids=[]
        for j,v in enumerate(z):
            if j in update:k=idx[update[j]]
            else:k=len(runs);runs.append([])
            runs[k].append((v,order));ids.append(k)
        prev,idx=pts,ids
    accepted=[];tags={};leaders={}
    for k,q in sorted(enumerate(runs),key=lambda ix:-len(ix[1])):
        v,o=median_member(q);leaders[k]=(v,o)
        if len(q)<3:tags[k]='short'
        elif any(abs(v.imag-z.imag)<=limit*2*np.pi for z,*_ in accepted):tags[k]='merged'
        else:
            tags[k]='kept'
            accepted.append((v,len(q),o,k))
    modes=residues(H,f,np.array([z for z,*_ in accepted]))
    sel=sorted([dict(m,orders=n,order=o,chain=k) for m,(_,n,o,k) in zip(modes,accepted,strict=True)],key=lambda u:u['f'])
    return sel,(runs,tags,leaders)

def fields(series):
    runs,tags,leaders=series
    for k,q in enumerate(runs):
        for z,o in q:
            yield dict(chain=k,n=len(q),status=tags[k],order=o,hz=z.imag/(2*np.pi),zeta=-z.real/abs(z),
                       pole_real=z.real,pole_imag=z.imag,representative=int(leaders[k][1]==o))

def check_null(tag,ref,h,z,f):
    a=np.arange(h.size).reshape(h.shape)
    tiny=np.nextafter(h.real,np.where(a%2,np.inf,-np.inf))+1j*np.nextafter(h.imag,np.where((a//2)%2,np.inf,-np.inf))
    assert norm(tiny-h)/norm(h)<5e-16
    original=p.detect(h)
    assert [(u['f'],u['z'],u['order'],u['orders']) for u in original]==[(u['f'],u['z'],u['order'],u['orders']) for u in z]
    score,ix,mm,joint=grade(ref,z,8)
    for op,ht in [('reverse',h[:,::-1,:].copy()),('ulp',tiny)]:
        t=p.detect(ht)
        if op=='reverse':t=[dict(v,shape=v['shape'][::-1]) for v in t]
        c,d,_,j=grade(ref,t,8)
        yield dict(tag,op=op,rel=norm(tiny-h)/norm(h) if op=='ulp' else 0.,
                dP=c['P']-score['P'],dpair=c['paired']-score['paired'],dJ=c['J']-score['J'],
                df1=c['f1']-score['f1'],pair_flip=int(d!=ix),joint_flip=int(j!=joint),
                order_flip=int([(q['orders'],q['order']) for q in t]!=[(q['orders'],q['order']) for q in z]),
                max_df=max([abs(a['f']-b['f']) for a,b in zip(z,t)],default=0) if len(z)==len(t) else None)

def db(x):return 20*np.log10(np.maximum(x,1e-40))
def spectrum(H):
    v=H.transpose(2,1,0)
    return dict(top=db(np.linalg.svd(v,compute_uv=False)[:,0]),frob=db(norm(v,axis=(1,2))))
def classify(v,i,f,tol):
    def events(y):
        peaks,info=find_peaks(y,prominence=3.,wlen=17)
        if not len(peaks):return None,None
        ix=np.argmin(abs(f[peaks]-f[i]))
        return f[peaks[ix]],info['prominences'][ix]
    hi,a=events(v);lo,b=events(-v)
    local=np.ptp(v[max(0,i-2):i+3])
    return dict(val=v[i],hi=hi,prom=a,lo=lo,depth=b,span=local)
def anchor(hz,i,f,tol,w):
    r={}
    for name,v in w.items():
        a=classify(v,i,f,tol)
        pos=a['hi'] is not None and abs(hz-a['hi'])<=tol
        neg=a['lo'] is not None and abs(hz-a['lo'])<=tol
        r[name]='mixed' if pos and neg else 'peak' if pos else 'valley' if neg else 'flat' if a['span']<3 else 'slope'
        r.update({name+'_'+k:v0 for k,v0 in a.items()})
    return r
def shape_fields(a):
    # Principal axis alignment of a complex shape, invariant to a global phase.
    return dict(mpc=abs(a.T@a)**2/norm(a)**4,**{pre+str(j):getattr(q,attr) for j,q in enumerate(a) for pre,attr in [('re','real'),('im','imag')]})
def phase(a,b):
    v=np.vdot(a,b)/(norm(a)*norm(b)+1e-30)
    return np.angle(v,deg=True),abs(v)
def nearest(hz,ms):
    return min(range(len(ms)),key=lambda k:abs(hz-ms[k]['f'])) if ms else None

def deficit(ref,cat,chain,tol,idx,mm,yes):
    rr,ts,lead=chain
    roots=np.array([(z.imag/(2*np.pi),k) for k,q in enumerate(rr) for z,_ in q]).reshape(-1,2)
    for k,r in enumerate(ref):
        hz=r['f'];ix=set(roots[abs(roots[:,0]-hz)<=tol,1].astype(int))
        stable={m for m in ix if len(rr[m])>=3}
        inrange={m for m in stable if abs(lead[m][0].imag/(2*np.pi)-hz)<=tol}
        nearby=sum(abs(z['f']-hz)<=tol for z in cat)
        reason=('joint' if k in yes else 'mac' if k in idx else 'assignment' if nearby else
            'merged' if inrange else 'median_out' if stable else 'short' if ix else 'no_roots')
        yield k,dict(reason=reason,paths=len(ix),stable=len(stable),longest=max([len(rr[m]) for m in ix],default=0),
                representatives=len(inrange),kept=nearby,mac=mm.get(k),paired=k in idx,joint=k in yes)
def fold_audit(tag,hs,lookup,ref,watch,tol,f,native,anchor0,rows,store):
    keys=['MC','MI']
    if tag['panel']=='T':keys+=['raw','Wjoint']
    choices={m:lookup(hs[m])[0] for m in keys}
    ids=pair(choices['MC'],choices['MI'],tol)
    inverse={b:a for a,b in ids.items()}
    records={}
    def put(name,z):store[tag['group']+'_'+str(tag['holdout'])+'_'+name]=z
    if tag['panel']=='T':
        put('ref',np.array([[u['f'],u['z'],*u['shape']] for u in ref],complex))
    for name,q in choices.items():
        t=dict(tag,method=name)
        refmet,ix,mm,yes=grade(ref,q,tol)
        rev={j:k for k,j in ix.items()}
        series=lookup(hs[name])[1]
        _,R,rk=solve(hs[name],f,q);assert rk==0
        records[name]=dict(deficit(ref,q,series,tol,ix,mm,yes))
        if name not in ('MI','MC'):continue
        if tag['panel']=='T':
            rows['nulls'].extend(check_null(t,ref,hs[name],q,f))
            put(name+'_h1',hs[name])
            put(name+'_residues',R)
            put(name+'_poles',np.array([[m['f'],m['z'],m['chain'],m['order'],m['orders'],*m['shape']] for m in q],complex))
        if tag['panel']!='S':
            for a in fields(series):rows['paths'].append(dict(t,**a))
        other='MI' if name=='MC' else 'MC'
        links=ids if name=='MC' else inverse
        otherq=choices[other]
        for j,m in enumerate(q):
            hz=m['f'];i=np.argmin(abs(f-hz));k=rev.get(j)
            near=nearest(hz,otherq)
            rnear=nearest(hz,ref)
            others=q[:j]+q[j+1:]
            dr=abs(ref[rnear]['f']-hz)
            dist=abs(hz-otherq[near]['f']) if near is not None else None
            adj=min([abs(u['f']-hz) for u in others],default=np.inf)
            repeat=sum(any(abs(hz-a['f'])<=tol for a in v) for b,v in watch[name].items() if b!=tag['holdout'])
            reassigned=any(abs(hz-r['f'])<=tol and any(abs(r['f']-a['f'])<=tol for a in others) for r in ref)
            pi,coh=phase(hs['MC'][:,:,i],hs['MI'][:,:,i]);pn,rho=phase(native[:,:,i],hs[name][:,:,i])
            r=dict(t,id=j,hz=hz,zeta=m['z'],chain=m['chain'],orders=m['orders'],order=m['order'],fraction=m['fraction'],
                strength=m['strength'],norm_res=norm(R[j]),other_pair=links.get(j),common=int(j in links),
                other_close=int(dist is not None and dist<=tol),other_hz=otherq[near]['f'] if near is not None else None,
                other_dist=dist,other_mac=mac(m['shape'],otherq[near]['shape']) if near is not None else None,
                nearest_alignment=mac(m['shape'],ref[rnear]['shape']),nearest_ref=rnear,nearest_dr=dr,
                ref_id=k,ref_hz=ref[k]['f'] if k is not None else None,ref_mac=mm.get(k),paired=int(k is not None),
                joint=int(k in yes),near_ref=int(dr<=tol),weak=ref[k].get('weak') if k is not None else None,
                multiple=int(reassigned),adjacent=adj if np.isfinite(adj) else None,repeat=repeat,
                bin_hz=f[i],mi_phase=pi,mi_coherence=coh,native_phase=pn,native_coh=rho,
                **shape_fields(m['shape']),**anchor(hz,i,f,tol,anchor0))
            rows['nominations'].append(r)
    for k,v in enumerate(ref):
        r=dict(tag,k=k,f=v['f'],zeta=v['z'],weak=v.get('weak'),near=v.get('near'))
        for name,z in records.items():r.update({name+'_'+a:b for a,b in z[k].items()})
        rows['reference'].append(r)
    rows['transitions'].append(dict(tag,mc=len(choices['MC']),mi=len(choices['MI']),common=len(ids),
             add=len(choices['MI'])-len(ids),drop=len(choices['MC'])-len(ids),net=len(choices['MI'])-len(choices['MC'])))

"""Re-link only the adjacent-order cost. No model loading or updates."""
from cache import *
import inspect, gzip
from scipy.linalg import lstsq
zgrid=np.exp(2j*np.pi*freq/512)
def ident(r):return str(r['order'])+':'+str(r['pole_index'])
def proto(r):
    w=2*np.pi*r['frequency_Hz']
    fd=r['frequency_Hz']*math.sqrt(1-r['damping']**2)
    p=np.exp((-r['damping']*w+2j*np.pi*fd)/512)
    return fd,p,complex(r['residue_real'],r['residue_imag'])
def H(v,z):
    f,p,r=v
    return r/(z-p)+r.conjugate()/(z-p.conjugate())
def err(a,b):
    ab=max(np.linalg.norm(a),np.linalg.norm(b))
    return float(np.linalg.norm(a-b)/ab) if ab>0 else np.inf
def check_partial(n,d,z):
    rr=np.roots(d);der=np.polyval(np.polyder(d),rr)
    assert min(abs(der))>0
    res=np.polyval(n,rr)/der
    part=n[0]/d[0]+(res/(z[:,None]-rr)).sum(1)
    direct=np.polyval(n,z)/np.polyval(d,z)
    return float(np.linalg.norm(part-direct)/np.linalg.norm(direct)),float(min(abs(der)))
def controls():
    p=.98*np.exp(.77j);r=.3-.2j
    den=np.poly([p,p.conjugate()]).real;num=.6*den+np.r_[0,2*r.real,-2*(r*p.conjugate()).real]
    z=zgrid[40:881]
    synthetic=max(check_partial(num,den,z)[0],err(.6+H((0,p,r),z),np.polyval(num,z)/np.polyval(den,z)))
    assert synthetic<1e-10
    # Independent polynomial identity audit only; these roots never enter the four readers.
    file=selected()[0];a=np.load(file);info=info_for(read(out/'parents.json')['dev-1-00']['impulse'])
    mask=info['mask'];h=rd.conform(a['P4'][0],info)[mask];v=info['v'];w=info['w']
    s=rms(h);hn=h/s;b=-np.r_[hn.real,hn.imag];vg=np.r_[v.real,v.imag];hv=hn[:,None]*v;dv=np.r_[hv.real,hv.imag]
    result=[]
    for k in old.ORDERS:
        design=np.column_stack((dv[:,1:k+1],-vg[:,:k+1]));denom=np.ones(len(h))
        for _ in range(3):
            wt=np.tile(w/denom,2);aw=np.asfortranarray(design*wt[:,None]);sc=np.linalg.norm(aw,axis=0)
            coeff=lstsq(aw/sc,b*wt,cond=max(aw.shape)*np.finfo(float).eps,lapack_driver='gelsd',check_finite=False)[0]/sc
            d=np.r_[1.,coeff[:k]];val=abs(v[:,:k+1]@d);denom=np.maximum(val,np.sqrt(np.finfo(float).eps)*val.max())
        n=s*coeff[k:];rr=np.roots(d);e,der=check_partial(n,d,zgrid[mask])
        result.append(dict(order=k,error=e,min_derivative=der,real=int(sum(rr.imag==0)),outside=int(sum(abs(rr)>=1)),tiny=int(sum(abs(np.polyval(n,rr)/np.polyval(np.polyder(d),rr)/rr)<1e-8*max(abs(h))))))
    return dict(synthetic=synthetic,first_record=file.name,arm='P4',orders=result)
# Specialize the exact frozen function, never modifying its merge condition or global module.
assert sha(Path(arc.__file__))==read(audit/'INPUTS.json')['sources']['modal.py']
text0=inspect.getsource(original)
def relink(roots,distance):
    used=set()
    tag='prev[i].append(curr[j]);'
    needle='dist = pole_distance(chain[-1], candidate)'
    assert text0.count(tag)==text0.count(needle)==1
    code=text0.replace(needle,'dist = distance(chain[-1], candidate)').replace(tag,'used_edges.add((ident(prev[i][-1]),ident(curr[j]))); '+tag)
    env=dict(vars(arc),distance=distance,ident=ident,used_edges=used)
    exec(compile(code,'frozen_adjacent_only','exec'),env)
    return env['stable_chains'](roots,'sweep'),used

def select(ps,join,threshold=cut):
    ordered=sorted([i for i,p in enumerate(ps) if p['eligible'] and p['score']>=threshold],key=lambda i:(-ps[i]['score'],i))
    if not join:return sorted(ordered),[]
    keep=[];groups={};log=[]
    for i in ordered:
        p=ps[i];orders=set(p['steps'])
        for j in keep:
            a=ps[j];aa=a['steps']
            if abs(p['fd']-a['fd'])>.25 or not 2/3<=p['alpha']/a['alpha']<=1.5:continue
            split=max(orders)<min(aa) or min(orders)>max(aa)
            merge=split and not orders.intersection(groups[j])
            log.append(dict(lower=i,rep=j,delta=abs(p['fd']-a['fd']),ratio=p['alpha']/a['alpha'],action='merge' if merge else 'protect_overlap'))
            if merge:
                groups[j].update(orders)
                break
        else:
            keep.append(i);groups[i]=orders
    return sorted(keep),log

def blind(h,info,roots,orig):
    # No method, parent ID, clean signal, second record or label is available here.
    v={ident(t):proto(t) for t in roots};by=defaultdict(list)
    for t in roots:by[t['order']].append(t)
    base,oldlinks=relink(roots,arc.pole_distance)
    assert base==original(roots,'sweep')
    stable={m for c in base for m in c['member_poles'].split(',')}
    edges={};rejects=Counter()
    def local(a,b):
        f=arc.relative(a['frequency_Hz'],b['frequency_Hz']);d=arc.relative(a['damping'],b['damping'])
        A,B=ident(a),ident(b);u,t=v[A],v[B];dr=arc.relative(u[2],t[2])
        if f>.005 or d>.1:
            rejects['freq_damping' if f>.005 and d>.1 else 'freq' if f>.005 else 'damping']+=1
            return None
        center=(u[0]+t[0])/2
        mask=info['mask']&(abs(freq-center)<=3)
        zz=zgrid[mask];ha,hb=H(u,zz),H(t,zz)
        dh=err(ha,hb);fallback=len(zz)<5 or not np.isfinite(dh)
        if fallback:dh=dr
        def group(x,anchor,hh):
            keys=[ident(q) for q in by[x['order']] if abs(v[ident(q)][0]-anchor[0])<=.5 and q is not x]
            return hh+sum(H(v[k],zz) for k in keys),keys
        aa,ka=group(a,u,ha);bb,kb=group(b,t,hb)
        dc=err(aa,bb)
        edges[A,B]=dict(a=A,b=B,center=center,n=len(zz),df=f,dz=d,dr=dr,dh=dh,fallback=int(fallback),
            cluster=dc if np.isfinite(dc) else '',neighbors_a='|'.join(ka),neighbors_b='|'.join(kb),
            both_long=int(any(k in stable for k in ka) and A in stable or any(k in stable for k in kb) and B in stable))
        if dh<=.15:return f/.005+d/.1+dh/.15
        return None
    alt,newlinks=relink(roots,local)
    for k,e in edges.items():e.update(old=int(k in oldlinks),new=int(k in newlinks))
    outputs={}
    for lab,cc,po in [('0',base,orig),('1',alt,poles(alt,h,info))]:
        ps=[dict(p,steps=[int(x) for x in c['orders'].split(',')],members=c['member_poles'],eligible=bool(rd.eligible([p['fd']],info['mask'],'full')[0])) for c,p in zip(cc,po,strict=True)]
        outputs[lab]=ps
        for j in [0,1]:
            use,log=select(ps,j)
            outputs['R'+lab+str(j)]=dict(use=use,merges=log)
    return outputs,list(edges.values()),rejects

def blind_path(f):return work/('blind_'+f.stem+'.json')
def job(args):
    f,rows=args;dst=blind_path(f)
    if dst.exists():return read(dst)['stats']
    tic=time.time();data=read(roots_file(f))['data']; arr=dict(np.load(f))
    vals={};count=Counter();nr=0
    with gzip.open(work/('edges_'+f.stem+'.csv.gz'),'wt',encoding='utf8',newline='',compresslevel=2) as stream:
        writer=None
        for m,imp in rows:
            k=m['uid'];src=data[k];info=info_for(imp)
            h=rd.conform(arr[m['arm']][m['i']],info)
            values,edges,c=blind(h,info,src['roots'],src['poles'])
            count.update(c);vals[k]=values
            for e in edges:
                if writer is None:
                    writer=csv.DictWriter(stream,fieldnames=['uid']+list(e));writer.writeheader()
                writer.writerow(dict(uid=k,**e));nr+=1
    stats=dict(file=f.name,seconds=time.time()-tic,rejected=dict(count),edges=nr,unique=len(vals))
    write(dst,dict(data=vals,stats=stats))
    return stats

def do_blind():
    assert (run/'REPLAY.json').exists()
    parents=read(out/'parents.json');cat=catalog()
    ct=controls()
    save(run/'POLYNOMIAL_CHECK.json',ct)
    args=[(f,[(m,parents[m['pid']]['impulse']) for m in cat[f.name] if m['owner']]) for f in selected()]
    with ProcessPoolExecutor(max_workers=8) as pool:
        log=[]
        for row in pool.map(job,args):
            print(row['file'],row['unique'],round(row['seconds'],1),flush=True);log.append(row)
    # Reverse input sequence with no metadata visible to the reader.
    for f,rows in args[:2]:
        z=np.load(f);src=read(roots_file(f))['data'];vs=read(blind_path(f))['data']
        for m,impulse in reversed(rows):
            k=m['uid'];t=src[k];info=info_for(impulse)
            b=blind(rd.conform(z[m['arm']][m['i']],info),info,t['roots'],t['poles'])[0]
            assert b==vs[k]
    dest=run/'REPORT_LISTS.jsonl'
    idx={}
    with dest.open('w',encoding='utf8',newline='\n') as s:
        for f in selected():
            reps=read(blind_path(f))['data']
            idx.update(reps)
            for m in cat[f.name]:
                s.write(json.dumps(dict(**m,blind=idx[m['uid']]),ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
    save(run/'BLIND_SEAL.json',dict(hash=sha(dest),time_utc=time.strftime('%FT%TZ',time.gmtime()),stats=log,reverse_invariance=sum(len(r) for _,r in args[:2]),code=sha(Path(__file__))))
if __name__=='__main__':do_blind()

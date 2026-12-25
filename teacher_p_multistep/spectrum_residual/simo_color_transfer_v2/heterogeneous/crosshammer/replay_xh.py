"""P0 and P1. Replay historical conditions in their original batches, with no parameter update."""
from probes_xh import *
import paired as p
import polefit as pf
import time
from scipy.signal import lfilter

def fft(x):return np.fft.rfft(x,axis=-1)[...,bins]
def parts(F,G,x):
    _,poles,coeff,_,truth=G
    E,b0,b1=p.factors(poles,p.fs)
    total=np.zeros_like(x);components={}
    for i,v in enumerate(poles):
        q=lfilter([b1[i],b0[i]],[1.,-E[i]],F,axis=-1)
        projected=F+2*np.real(q*(v**2/(v-v.conjugate())))
        w=p.resample(coeff[i][:,None,:,None]*projected[:,:,None,:],2048,axis=-1)
        total+=w
        if i<len(truth) and truth[i]['weak']:components[i]=w
    assert norm(total-x)/norm(x)<1e-12
    return components
def metric(r,t):
    cmp=pf.compare(pf.factors(r),pf.factors(t))
    return dict(amp=cmp['amp'],abs=abs(cmp['amp']),mac=cmp['rmac'],phase=cmp['phase_mae'],
        signed=np.vdot(t,r).real/norm(t)**2,ratio=norm(r)/norm(t))
def dot(x,y):return np.vdot(x,y).real/norm(x)**2
def score_weak(tag,k,truth,ref,data,flags,weak):
    # H: force-pooled estimates, remove: same sensor noise and forces after subtracting one physical mode.
    U=data['MU'];M=data['M'];d=M-U
    dg=data['Q'];da=data['A'];u=data['u'+str(k)];m=data['m'+str(k)];t=data['t'+str(k)]
    local=abs(hz-truth[k]['f'])<=8
    assert np.any(local)
    H=[U,M,u,m,t,dg,da,d]
    keys=['head','space','background','window','in_phase','direct']
    def parallel(y,v):
        z=np.sum(v.conj()*y,axis=1,keepdims=True)/np.maximum(1.e-40,np.sum(abs(v)**2,axis=1,keepdims=True))
        return z*v,z.real*v
    ca,ra=parallel(d,U)
    a1=[dg,ca,m-u,d*local,ra,data['DC']]
    for a in a1:H.extend((U+a,M-a))
    V,_,cond=pf.fit(np.stack(H),truth);assert cond['deficient']==0
    V=V[:,k]
    U1,M1,u1,m1,t1,q1,a1,d1=V[:8]
    a=metric(U1,ref);b=metric(M1,ref)
    rec=dict(tag,mode=k,fd=truth[k]['f'],zeta=truth[k]['z'],near=truth[k]['near'],level=truth[k]['db'],
        same_window=norm(t1)/norm(ref),q_round=norm(q1+a1-d1)/norm(ref),
        MU_inc=dot(t1,U1-u1),M_inc=dot(t1,M1-m1),MU_inc_physical=dot(ref,U1-u1),M_inc_physical=dot(ref,M1-m1),
        MU_local_inc=dot(t[...,local],(U-u)[...,local]),M_local_inc=dot(t[...,local],(M-m)[...,local]),
        MU_background=dot(ref,u1),M_background=dot(ref,m1),short_truth=dot(ref,t1),
        local_mu=norm(U[...,local]),local_m=norm(M[...,local]),local_delta=norm(d[...,local]),
        common_e=norm(ca[...,local])**2,common_inphase=norm(ra[...,local])**2,
        orth_e=norm((d-ca)[...,local])**2,nominal_e=norm(U[...,local])**2,
        extra_e=norm((d-ca)[...,local])**2/norm(U[...,local])**2,
        mac_local=p.mac(M[...,local],U[...,local]),qnorm=norm(q1)/norm(ref),anorm=norm(a1)/norm(ref))
    assert abs(rec['common_e']+rec['orth_e']-rec['local_delta']**2)<1e-10*rec['nominal_e']
    for e in a:rec['MU_'+e]=a[e];rec['M_'+e]=b[e];rec['delta_'+e]=b[e]-a[e]
    for j,key in enumerate(keys):
        first=metric(V[8+2*j],ref);last=metric(V[9+2*j],ref)
        for e in a:
            rec[key+'_left_'+e]=.5*((first[e]-a[e])+(b[e]-last[e]))
            rec[key+'_right_'+e]=.5*((last[e]-a[e])+(b[e]-first[e]))
            assert abs(rec[key+'_left_'+e]+rec[key+'_right_'+e]-rec['delta_'+e])<1e-9
    if tag['spectrum']=='W':assert np.array_equal(M,U) and np.array_equal(m,u) and norm(d)==0
    weak.append(rec)

def join(o,keys):return tuple(str(o[k]) for k in keys.split())
ki='dataset identity drive rep db spectrum';ks='dataset id holdout db spectrum method'
def run(name):
    out=D/name;i=int(name[1:]);case=p.ip.sf.CASES[i];t=time.time()
    net,heads=p.models()
    old=p.verify(p.site/'clockrepeat')
    reg=p.ip.take(case);F=p.load_forces(p.ip,case,reg)
    native=np.stack([v[1] for v in reg]).reshape(4,3,3,2048)
    fd=p.resample(F,2048,axis=-1);ff=fft(fd)
    err={};oldfiles={};examined=nb=nh=0;profiles=[];measures=[];weak=[];ss={};ids=[];mismatches=[]
    for j,b in enumerate('TKQ'):
        place=p.site/f'{b}{i:02d}';previous=p.verify(place)
        oldfiles[place.name]=sha(place/'OK.json')
        assert oldfiles[place.name]==old['inputs'][place.name]
        assert previous['teacher']==p.TEACHER and previous['bs']==p.bsh and previous['drive']==p.sha_bytes(fd)
        for path,h in previous['source'].items():assert sha(repo/path)==h
        phys={int(w['cell']):w for w in p.rows(place/'physics.csv')}
        with gzip.open(place/'identity.csv.gz','rt') as f:ident={join(v,ki):v for v in csv.DictReader(f)}
        hist={join(o,ks):o for o in p.rows(place/'scores.csv') if o['method'] in ['raw','Wjoint','MU','M'] and
                o['anchor']==('held' if o['dataset']=='field' else 'physical') and o['spectrum']=='W'}
        for cell in [-1,*range(8)]:
            real=cell<0
            if real:
                x=native;idx=9100+100*j+i;seed=277131+200*j;rid=uid=i;truth=None;components={}
            else:
                G=p.structure(100*j+i,cell);meta,v,B,vec,truth=G
                x,f,_,check=p.response(F,G)
                for c in ['force','clean','eigen','shape']:assert check[c]==phys[cell][c]
                assert np.array_equal(f,fd)
                rid=8*i+cell;uid=48*j+rid;idx=17200+1000*j+rid;seed=277121+200*j
                components=parts(F,G,x)
                R=(v[:,None,None]**2/(v[:,None,None]-v[:,None,None].conj()))*B.transpose(0,2,1)
                flags=np.any([abs(hz-truth[k]['f'])<=8 for k in components],axis=0) if components else None
            tag=dict(dataset='field' if real else 'sim',case=case,cell=cell,batch=b,uid=uid,id=rid)
            X=fft(x)
            tap=Tap(net,heads,bool(components))
            bank=defaultdict(dict)
            for dr in range(4):
                for rep in range(3 if real else 2):
                    jobs=[];labels=[];lab=dict(tag,identity=idx,drive=dr,rep=rep)
                    for db in (0,5):
                        for sp in p.ip.specs:
                            job,_,r=p.ip.perturb(x[dr,rep],bins,idx,3*dr+rep,sp,db,seed)
                            jobs.append(job);labels.append(dict(lab,db=db,spectrum=sp,**r))
                    out0=tap.apply(jobs)
                    minus={k:tap.apply([(y-w[dr,rep],K) for y,K in jobs]) for k,w in components.items()}
                    for l,((y,K),info,(v,views,odd)) in enumerate(zip(jobs,labels,out0,strict=True)):
                        sp=info['spectrum'];db=info['db'];ref=ident.pop(join(info,ki))
                        v.update(raw=y,Wjoint=mn.joint(y,K))
                        for arm in ('raw','Wjoint','MU','M'):info[arm]=p.sha_bytes(v[arm])
                        for key in ['Y','K','innovation','diagonal','raw','Wjoint','MU','M']:
                            if info[key]!=ref[key]:
                                assert key in ['MU','M']
                                mismatches.append(dict(lab,spectrum=sp,db=db,key=key,historical=ref[key],new=info[key]))
                            nh+=1
                        ids.append(info)
                        if sp=='W':
                            assert np.array_equal(v['MU'],v['M'])
                            for o,(T,L,ps) in enumerate(views):
                                orig=.03*(T@x[dr,rep])
                                for c,r in enumerate(profile(orig,odd['Z'][o*3:o*3+3],.03)):
                                    profiles.append(dict(lab,db=db,view=o,sensor=c,original_sd=info['sd'],**r))
                        if sp!='W' and not components:continue
                        if components:
                            phase_curve(x[dr,rep],views,odd,flags,(db,sp),ss)
                            for k,w in components.items():
                                zero=minus[k][l][0]
                                v['t'+str(k)]=w[dr,rep];v['m'+str(k)]=zero['M'];v['u'+str(k)]=zero['MU']
                            # The identity basis alone, inverse transformed with its own L.
                            v['DC']=views[0][1]@(odd['M'][:3]-odd['U'][:3])/.03/4
                        bank[db,sp][dr,rep]={k:fft(z) for k,z in v.items()}
            for k,v in tap.err.items():err[k]=max(err.get(k,0.),v)
            nb+=tap.count
            for (db,sp),w in bank.items():
                for a,c,h in (p.folds if real else p.folds[:1]):
                    t1=dict(tag,db=db,spectrum=sp,holdout=h)
                    orig=p.weighted(X,ff,[a,c]);hold=p.weighted(X,ff,[h])
                    ref=p.detect(hold) if real else truth
                    H={}
                    for key in w[0,0]:
                        vv=np.stack([[w[jj,ll][key] for ll in (a,c)] for jj in range(4)])
                        H[key]=p.weighted(vv,ff[:,[a,c]],[0,1])
                        if sp!='W' or key in ('A','Q','DC') or key[0].islower() or key=='M':continue
                        r=H[key];met=p.score(ref,p.detect(r))[0];tg=dict(t1,method=key)
                        if key in ('raw','Wjoint','MU'):
                            oldrec=hist.pop(join(tg,ks))
                            if key=='MU':assert hist.pop(join(dict(tg,method='M'),ks))['J']==oldrec['J']
                            assert all(int(oldrec[k])==met[k] for k in ('R','P','J','paired','rejected'))
                            assert abs(float(oldrec['f1'])-met['f1'])<1e-10
                            examined+=1
                        measures.append(dict(tg,**met,frf=norm(r-orig)/norm(orig),frf_hold=norm(r-hold)/norm(hold),
                            pred=norm(r*ff[:,h,None,:]-X[:,h])/norm(X[:,h]),direct=norm(vv-X[:,[a,c]])/norm(X[:,[a,c]]),
                            peak=norm(r)/norm(orig),delay0=int(np.argmax(abs(fd[0,a]))),H=p.sha_bytes(r)))
                    if components:
                        for kk in components:score_weak(t1,kk,truth,R[kk],H,flags,weak)
            print('progress',name,idx,len(measures),len(weak),nb,round(time.time()-t,2),flush=True)
        assert not ident and not hist
    assert examined==198 and nh==3*608*8
    for key,l in dict(branches=measures,domain=profiles,identity=ids,weak=weak,curves=format_curves(ss),mismatches=mismatches).items():
        if len(l):table(out/(key+'.csv.gz'),l)
    p.verify_net(net)
    finish(out,case=case,teacher=p.TEACHER,heads=p.bsh,archive=oldfiles,checked=nh,mismatches=len(mismatches),
        white_checked=examined,bill=nb,errors=err,weak_rows=len(weak),seconds=time.time()-t)
if __name__=='__main__':run(sys.argv[1])

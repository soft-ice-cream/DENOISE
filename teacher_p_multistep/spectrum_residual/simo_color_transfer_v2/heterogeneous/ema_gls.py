"""Condition both SIMO responses on the same force-normalized transfer. Post hoc stress test."""
from ema_ippt import *
from numpy.linalg import norm

def adj(a):return a.conj().swapaxes(-1,-2)
def pools(Y,f,K):
    # Y[2,bins,C], f[2,bins], K[2,bins,C,C]; all frequency-wise solves.
    m,b,c=Y.shape
    assert m==2 and f.shape==(2,b) and (abs(f)>0).all()
    design=f[:,:,None,None]*np.eye(c)
    def stack(x):return np.concatenate([x[0],x[1]],axis=1)
    L=np.linalg.cholesky(K)
    X=stack(np.linalg.solve(L,design))
    rhs=stack(np.linalg.solve(L,Y[...,None]))
    Q,R=np.linalg.qr(X,mode='reduced')
    H=np.linalg.solve(R,adj(Q)@rhs)[...,0]
    A=np.linalg.solve(R,adj(Q))
    V=A@adj(A)
    D=(abs(f)**2).sum(axis=0)
    ordinary=(Y*f.conj()[:,:,None]).sum(axis=0)/D[:,None]
    W=(abs(f)[:,:,None,None]**2*K).sum(axis=0)/D[:,None,None]**2
    iderr=np.max(abs(A@X-np.eye(c)))
    resid=rhs-X@H[...,None]
    normal=norm(adj(Q)@resid)/max(norm(rhs),1e-30)
    loss=np.min(np.linalg.eigvalsh(W-V))/np.max(abs(W))
    # The noise covariance of GLS minus the reference can also be obtained by direct linear propagation.
    standard_A=np.concatenate([f[i,:,None,None].conj()*L[i]/D[:,None,None] for i in range(2)],axis=-1)
    cerr=norm((standard_A-A)@adj(standard_A-A)-(W-V))/norm(W)
    assert max(iderr,normal,cerr)<1e-8 and loss>=-1e-9
    return dict(gls=(H,V),pre=(ordinary,W)),dict(identity=iderr,normal=normal,closure=cerr,min_psd=loss,
                                 theory_ratio=np.trace(V,axis1=1,axis2=2).real.sum()/np.trace(W,axis1=1,axis2=2).real.sum())
def control():
    v=np.random.default_rng(275082)
    Y=v.normal(size=(2,45,3))+1j*v.normal(size=(2,45,3))
    f=v.normal(size=(2,45))+1j*v.normal(size=(2,45))
    S=v.normal(size=(45,3,3))+1j*v.normal(size=(45,3,3))
    K=S@adj(S)+.02*np.eye(3)
    res,e=pools(Y,f,np.stack((K,K)))
    for x,y in zip(res['pre'],res['gls']):np.testing.assert_allclose(x,y,rtol=1e-9,atol=1e-10)
    H=Y[0]
    res,u=pools(f[...,None]*H,f,np.stack((K,K*.25)))
    np.testing.assert_allclose(res['gls'][0],H,rtol=1e-9,atol=1e-10)
    return [e,u]
def filt(net,heads,inputs):
    out,n=adapt(net,heads,inputs,.03)
    for u,(y,K) in zip(out,inputs,strict=True):
        u.update(raw=y,Wjoint=ip.joint(y,K))
    return out,n
def evaluate(tag,x,ref,results):
    def detect(H):return stable(H.transpose(2,1,0),np.arange(40,301)*4)
    def calc(H,h,H0,A,B):
        fit=pair(A,B,8);poles=[]
        for a,b in fit.items():
            u=A[a];v=B[b]
            z=v['z']-u['z']
            poles.append(dict(target=a,estimate=b,mac=mac(u['shape'],v['shape']),
                 mpc_est=mpc(v['shape']),mpc_ref=mpc(u['shape']),df=abs(u['f']-v['f']),
                 dz_signed_pp=z*100,dzpp=100*abs(z),dz_rel=z/u['z']))
        total=len(A)+len(B)
        assert total>0
        j=sum(p['mac']>=.8 for p in poles)
        return dict(refs=len(A),reported=len(B),matches=len(fit),extra=len(B)-len(fit),joint=j,
                joint_f1=2*j/total,f1=2*len(fit)/total,
                frf=norm(H-h)/norm(h),same_frf=norm(H-H0)/norm(H0),
                **{k:np.mean([p[k] for p in poles]) if poles else None for k in
                    ('mac','mpc_est','mpc_ref','df','dz_signed_pp','dzpp','dz_rel')}),poles
    scores=[];links=[]
    for d in range(5):
        sel=slice(d,d+1) if d<4 else slice(None)
        key=dict(tag,layout='SIMO' if d<4 else 'multi_ref',drive=f'E{d+1}Z' if d<4 else 'E1-4')
        r=ref[sel];truth=detect(r)
        for method,H in results.items():
            sig=dict(key,arm=method)
            m,p=calc(H[sel],r,x[sel],truth,detect(H[sel]))
            links.extend(dict(sig,**v) for v in p)
            scores.append(dict(sig,**m))
    return scores,links
def run(tag):
    st=control()
    out=D/tag;idx=int(tag[1:]);case=ip.sf.CASES[idx]
    reg=ip.take(case)
    G={(p['point'],int(p['rep'])):(i,p,x,F,bins,other,same) for i,(p,x,F,bins,other,same) in enumerate(reg)}
    points=('E1Z','E2Z','E3Z','E4Z')
    net,heads=models();bill=0;data=[];measure=[];scores=[];links=[]
    queue=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for db in (0,5):
            for sp in ip.specs:
                label=dict(case=case,db=db,spectrum=sp)
                jobs={}
                for k,r in G.items():
                    b,p,x,F,bins,_,_=r
                    job,_,h=ip.perturb(x,bins,9100+idx,b,sp,db,275081)
                    jobs[k]=job
                    data.append(dict(label,impact=p['impact'],**h))
                v,n=filt(net,heads,list(jobs.values()));bill+=n
                post=dict(zip(jobs,v,strict=True))
                for i,j,h in ((1,2,3),(2,3,1),(3,1,2)):
                    a=dict(label,holdout=h)
                    H0=np.array([G[d,h][5][0] for d in points])
                    ref=np.array([G[d,h][6][0] for d in points])
                    kept=defaultdict(list)
                    combos=[]
                    for d in points:
                        tags=[(d,i),(d,j)]
                        f=np.stack([G[k][3] for k in tags])
                        Y=np.array([fft(jobs[k][0]) for k in tags])
                        K=np.array([jobs[k][1] for k in tags])
                        outputs,check=pools(Y[:,:,bins].transpose(0,2,1),f,K[:,bins])
                        for key,(H,V) in outputs.items():
                            for r in range(2):
                                T=Y[r].copy();T[:,bins]=(f[r,:,None]*H).T
                                P=K[r].copy();P[bins]=abs(f[r,:,None,None])**2*V
                                combos.append((d,key,r,(inv(T),P)))
                        d0=norm(outputs['pre'][0]-outputs['gls'][0])/norm(outputs['pre'][0])
                        measure.append(dict(a,drive=d,shift=d0,**check))
                    zz,n=filt(net,heads,[item[3] for item in combos]);bill+=n
                    pre={(d,m,r):z for (d,m,r,_),z in zip(combos,zz,strict=True)}
                    for d in points:
                        tags=[(d,i),(d,j)]
                        F=np.stack([G[k][3] for k in tags])[:,None,:]
                        for version in ('post','pre','gls'):
                            for met in ('raw','MU','M','Wjoint'):
                                name=version+'_'+met
                                H=combine(np.array([np.fft.rfft((post[k] if version=='post' else pre[d,version,r])[met])[:,bins]
                                                        for r,k in enumerate(tags)]),F)
                                if name=='pre_raw':
                                    np.testing.assert_allclose(H,kept['post_raw'][-1],rtol=1e-9,atol=1e-10)
                                    H=kept['post_raw'][-1]
                                kept[name].append(H)
                    results={k:np.array(v) for k,v in kept.items()}
                    queue.append(pool.submit(evaluate,a,H0,ref,results))
                    if len(queue)>3:
                        s,r=queue.pop(0).result();scores+=s;links+=r
                print(label,bill,flush=True)
        for task in queue:
            s,r=task.result();scores+=s;links+=r
    verify_net(net)
    assert bill==8*60*24 and len(scores)==8*3*5*12
    for file,val in [('scores',scores),('links',links),('algebra',measure),('exposure',data)]:tab(out/(file+'.csv'),val)
    write_ok(out,source=code('orientation.py','heterogeneous/fixture.py','heterogeneous/marginal_noise.py',
        'heterogeneous/structure_files.py','heterogeneous/truss.py','heterogeneous/ema_ippt.py',
        'heterogeneous/GLS_DESIGN.md','heterogeneous/ema_gls.py','../../../scripts/ippt_plscf.py','../../../scripts/ippt_audit.py'),
        updates=0,nfe=bill,teacher=TEACHER,bs=bsh,case=case,seed=275081,control=st)
if __name__=='__main__':run(sys.argv[1])

"""Multi-sensor analytical Gaussian mixture for conversion vs white-teacher attribution."""
from crio import *
from methods import *
from scipy.special import logsumexp
import torch,train
N=2048
SIGMA=.071431078
def apply(y,k):
    a=y.shape
    return filt(y.reshape(-1,2*(len(k)-1)),k).reshape(a)
class Mix:
    """Rows x = coefficient @ B, shared block-circulant K. Equal component priors."""
    def __init__(self,bases,k):
        V=[];U=[];counts=[];logdet=[]
        for B in bases:
            W=apply(B,1/k)
            L=np.linalg.cholesky(np.eye(len(B))+W@B.T)
            L1=np.linalg.solve(L,W)
            U.append(L1);V.append(np.linalg.solve(L,B));logdet.append(np.log(np.diag(L)).sum())
            counts.append(len(B))
        self.k=k
        self.u=np.vstack(U);self.v=np.vstack(V)
        self.ix=np.cumsum(counts)-counts
        self.rep=np.repeat(np.arange(len(counts)),counts)
        self.log=np.array(logdet)
    def eval(self,y):
        z=y@self.u.T
        logits=.5*np.add.reduceat(z*z,self.ix,axis=1)-self.log
        l=logsumexp(logits,axis=1)
        r=np.exp(logits-l[:,None])
        assert np.max(np.abs(r.sum(1)-1))<1e-8
        m=(z*r[:,self.rep])@self.v
        return m,r,l-.5*np.sum(y*apply(y,1/self.k),axis=1)-np.log(len(self.log))
    def __call__(self,y,s=None):
        return self.eval(y)[0]
def check():
    rng=np.random.default_rng(273011);x=rng.normal(size=(5,24))
    B=[rng.normal(size=(i,24))*.17 for i in [3,4,7]]
    k=np.geomspace(.03,.75,5);K=apply(np.eye(24),k);C=np.stack([z.T@z for z in B])
    op=Mix(B,k);m,r,lp=op.eval(x)
    z=np.linalg.solve(C+K,x.T).transpose(2,0,1)
    ll=-.5*(np.linalg.slogdet(C+K)[1]+np.sum(z*x[:,None],2))
    dp=np.exp(ll-logsumexp(ll,1,keepdims=True))
    direct=np.sum(dp[:,:,None]*np.einsum('bjf,jfk->bjk',z,C),1)
    v=rng.normal(size=x.shape);h=1e-5
    diff=(op.eval(x+h*v)[2]-op.eval(x-h*v)[2])/(2*h)
    errs=dict(mean=np.max(abs(m-direct)),resp=np.max(abs(r-dp)),dlog=np.max(abs(diff-np.sum(v*apply(m-x,1/k),1))))
    assert max(errs.values())<1e-6,errs
    # One-component Gaussian with noncommuting K and C. One full time series per row here.
    k=np.geomspace(.03,.75,13);M=Mix([B[0]],k);s=np.full(len(x),.4)
    K=apply(np.eye(24),k)
    comm=np.linalg.norm(K@C[0]-C[0]@K)
    assert comm>1e-2
    D=Mix([B[0]],np.full_like(k,.4**2))
    v,track=ce(x,s,k/.4**2,D,(1,2,4,8,64,256))
    delta={a:float(np.linalg.norm(g-M(x))/np.linalg.norm(M(x))) for a,g in v.items()}
    assert delta['CE256']<1e-10
    v,_=ce(x,s,np.ones_like(k),D,(8,))
    err=max(abs(v['CE8']-D(x)).flat)
    assert err<1e-11
    return dict(dense=errs,commutator=comm,relative=delta,white_fixed=err)
def bank():
    pdir=archive/'artifacts/S00'
    verify(pdir)
    ps=read(pdir/'parents.json')
    with np.load(pdir/'waves.npz') as z:
        clean=z['clean'];ix=z['offsets']
    rows=[];B=[]
    for i in [8,9,10,11,16,17,18,19,24,25,26,27]:
        p=ps[i];w=clean[ix[i]:ix[i+1]]
        # Rebuild spatially coupled acceleration bases. mass at node i = 1+0.2 i.
        fd=np.array(p['fd_hz']);c=np.array(p['shape'])
        assert c.shape==(len(fd),3) and p['nodes'][-1]==p['drive']
        direct=mech.G/mech.SCALE*c*c[:,2,None]
        for factor in [1.,1.1,.9]:
            pole=-factor*np.array(p['alpha'])+2j*np.pi*fd
            r=direct/(4j*np.pi*fd[:,None])
            u=mech.acquisition()[7]
            modes=2*np.real((pole[:,None]**2*r)[:,:,None]*mech.filtered_states(pole)[:,None,:])+direct[:,:,None]*u
            if factor==1:
                delta=mech.relative(p['impulse']*modes.sum(0),w)
                assert delta<2.e-6
            b=np.concatenate((np.sqrt(.9)*modes.sum(0,keepdims=True),np.sqrt(.1)*modes))
            B.append(b*(SIGMA*10**(3/20)*np.sqrt(3*N)/np.linalg.norm(b)))
            rows.append(dict(id=p['id'],factor=factor,closure=delta))
    return B,rows
def run():
    folder=out/'control';net=init();test=check();B,ps=bank()
    rng=np.random.default_rng(273010)
    x=np.stack([rng.normal(size=(4,len(b)))@b.reshape(len(b),-1) for b in B]).reshape(-1,3,N)
    z=rng.normal(size=x.shape);s=np.full(len(x)*3,SIGMA);base=[b[:,i] for b in B for i in range(3)]
    white=Mix(base,np.full(N//2+1,SIGMA**2))
    bill=0
    def D(y,sd):
        nonlocal bill
        bill+=len(y);return net.predict(y,sd)
    results=[];sig={};per=[]
    for ni,(n,d) in enumerate(zip('WDL',train.shapes())):
        k=SIGMA**2*d
        truth=Mix(base,k);jointref=Mix([b.reshape(len(b),-1) for b in B],k)
        y=x+SIGMA*filt(z,np.sqrt(d));t=y.reshape(-1,N)
        m,prob,_=truth.eval(t)
        mj=jointref(y.reshape(len(y),-1)).reshape(-1,N)
        def inner(a,b):
            return np.stack([(a*b).mean(-1)/SIGMA**2,(apply(a,1/k)*b).mean(-1)],1).reshape(len(x),3,2).mean(1)
        exact=white(t);netp=D(t,s).astype(float)
        if n=='W':assert np.max(abs(m-exact))<1.e-9
        methods={'P1':(exact,netp)}
        if n!='W':
            variants=(1,2,4,8,32)
            v,_=ce(t,s,d,white,variants,exact)
            q,_=ce(t,s,d,D,(2,4,8),netp)
            for a in q:methods[a]=(v[a],q[a])
            for mode,pair in [('P4C',[(white,exact),(D,netp)])]:
                pred=[]
                for f,w in pair:
                    u,which=p4c(t,s,d,f,np.ones(len(t),bool),w,[273012,ni,0])
                    assert np.all(which=='C')
                    pred.append(u)
                methods[mode]=tuple(pred)
            methods['Whiten']=(whiten(t,s,d,white),whiten(t,s,d,D))
            sig[n+'_CE32_exact_white_only']=inner(v['CE32']-m,v['CE32']-m).mean(0)
        snr=10*np.log10(np.sum(x*x,(1,2))/np.sum((y-x)**2,(1,2)))
        sig[n]=dict(snr10_med90=np.percentile(snr,[10,50,90]),marginal_bayes_risk=inner(m-x.reshape(t.shape),m-x.reshape(t.shape)).mean(0),
          joint_bayes_risk=inner(mj-x.reshape(t.shape),mj-x.reshape(t.shape)).mean(0),max_probability=np.mean(prob.max(1)),
          dmin=d.min(),dmax=d.max(),sha_inputs=sha_bytes(t),sha_marginal=sha_bytes(m),sha_joint=sha_bytes(mj))
        for name,(a,b) in methods.items():
            err=a-m;sub=b-a
            terms=dict(algorithm=inner(err,err),substitution=inner(sub,sub),
                       cross=2*inner(err,sub),total=inner(b-m,b-m),actual_risk=inner(b-x.reshape(t.shape),b-x.reshape(t.shape)))
            closure=np.max(np.abs(terms['total']-terms['algorithm']-terms['substitution']-terms['cross']))
            assert closure<1e-8
            for j,metric in enumerate(['mse_over_sd2','whitened_score']):
                results.append(dict(noise=n,arm=name,metric=metric,**{k:v[:,j].mean() for k,v in terms.items()},closure=closure))
                for r in range(len(x)):
                    per.append(dict(noise=n,arm=name,metric=metric,draw=r%4,**ps[r//4],**{k:v[r,j] for k,v in terms.items()}))
        print(n,sig[n],bill,flush=True)
    tab(folder/'errors.csv',results);tab(folder/'per_draw.csv',per)
    assert train.weight_hash(net)==TEACHER
    save(folder/'control.json',dict(checks=test,source=ps,metrics=sig))
    write_ok(folder,source=source('control.py','control.md'),seed=273010,teacher=TEACHER,nfe=bill,updates=0,parents=len(B),draws=len(x))
if __name__=='__main__':run()

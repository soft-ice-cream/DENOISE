"""Independent noise and structure draws for fixed, non-deployable risk probes."""
from ema_physics import *
from ema_views import wpool_loo
from collections import defaultdict
from split_inference import noise
def dot(a,b):return np.vdot(a,b).real
def inspect(t,y,K,a,sp,db,rep,out):
    B,_=roots(K)
    c=len(y);mult=np.full(1025,2.)
    mult[[0,-1]]=1.
    bins=t['bins']; force=t['info']['spectrum'][bins]
    scale=np.sqrt(np.sum(np.trace(K[bins].real,axis1=1,axis2=2)/abs(force)**2))
    def inner(z):return apply(B,fft(z))*np.sqrt(mult/(c*N))
    def frf(z):return fft(z)[:,bins]/force/scale
    err={}
    for met,T in [('Q',inner),('FRF',frf)]:
        tag=dict(t['meta'],rep=rep,spectrum=sp,db=db,metric=met)
        r={k:T(v-t['x']) for k,v in dict(a,Y=y).items()}
        err[met]=r
        def score(key,base,v,step):
            z=r[base]
            a0=-dot(z,v);b0=dot(v,v)
            direct=dot(z,z)-dot(z+step*v,z+step*v)
            g=2*step*a0-step**2*b0
            assert abs(g-direct)<1.e-10*max(1.,dot(z,z))
            out.append(dict(tag,name=key,ref=base,step=step,risk=dot(z,z),projection=a0,length2=b0,gain=g))
            return g
        for key in (['U','MU'] if sp=='W' else ['M']):
            v=r[key]-r['Y']
            for sign,label in ((1,'longer'),(-1,'shorter')):
                score(key+'_'+label,key,v,sign/32)
            score(key+'_pool',key,r['Wpool']-r[key],.25)
        u=r['MU']-r['Y'];d=r['M']-r['MU']
        side=u*(dot(u,d)/dot(u,u)) if dot(u,u) else 0*u
        orth=d-side
        assert abs(dot(orth,side))<1e-10*max(1.,dot(d,d))
        if sp=='W':
            assert np.all(d==0)
        else:
            full=score('color','MU',d,1.)
            along=score('parallel','MU',side,1.)
            extra=score('orthogonal','MU',orth,1.)
            assert abs(full-along-extra)<1.e-10
            score('extra_more','M',orth,.25)
            score('extra_less','M',orth,-.25)
    return err

def infer(net,heads,t,i,db,out,log,bias):
    count=0
    for sp in ('W','R'):
        (_,K),h=contaminate(t,db,sp)
        rolls=[]
        for rep in (0,1):
            seed=[275071,100+i,rep]
            z,digest=noise(K,np.random.default_rng(seed))
            y=t['x']+z
            ar,n=adapt(net,heads,[(y,K)],.03)
            count+=n
            a=ar[0]
            if sp=='W':
                assert np.array_equal(a['MU'],a['M'])
                sd=np.sqrt(np.diag(zero_lag(K)))
                p=net.predict(.03*y/sd[:,None],np.full(len(y),.03))
                a['U']=p.astype(float)*sd[:,None]/.03
                count+=len(y)
            a['Wpool']=wpool_loo(y,K)
            assert all(v.shape==y.shape and np.isfinite(v).all() for v in a.values())
            rolls.append(inspect(t,y,K,a,sp,db,rep,out))
            log.append(dict(t['meta'],db=db,rep=rep,spectrum=sp,innovation=digest,observation=sha_bytes(y),
                            psd=h['K'],clean=sha_bytes(t['x']),band=10*np.log10(power(t['x'],t['bins'])/power(z,t['bins'])),
                            **{k:sha_bytes(v) for k,v in a.items()}))
        for mt in rolls[0]:
            for key in rolls[0][mt]:
                e,f=[r[mt][key] for r in rolls]
                risk=(dot(e,e)+dot(f,f))*.5;hold=dot(e,f);var=dot(e-f,e-f)*.5
                assert abs(risk-hold-var)<1.e-10*max(1.,risk)
                bias.append(dict(t['meta'],db=db,spectrum=sp,metric=mt,method=key,risk=risk,
                                  bias_cross=hold,noise_variance=var))
    return count

def stats(risk,bias,out):
    pairs=defaultdict(lambda:defaultdict(list))
    for r in risk:pairs[r['metric'],r['spectrum'],r['name']][r['id']].append(r)
    keys=sorted(pairs.keys())
    assert all(len(x)==48 and all(len(v)==2 for v in x.values()) for x in pairs.values())
    def col(k,key):return [np.mean([a[key] for a in pairs[k][i]]) for i in range(100,148)]
    G=np.array([col(k,'gain') for k in keys]).T
    ids=np.arange(48)
    rng=np.random.default_rng(275073)
    W=np.zeros((12000,48))
    for t in range(4):
        ix=ids[t::4]
        W[:,ix]=rng.multinomial(len(ix),np.full(len(ix),1./len(ix)),len(W))
    dist=W@G/48; ave=G.mean(0);se=dist.std(0,ddof=1)
    assert min(se)>0
    c=np.percentile(np.max(abs(dist-ave)/se,axis=1),95)
    s=[]
    for j,k in enumerate(keys):
        mt,sp,name=k
        s.append(dict(metric=mt,spectrum=sp,probe=name,parents=48,mean=ave[j],lo=ave[j]-c*se[j],
                     hi=ave[j]+c*se[j],se=se[j],critical=c,positive=int(sum(G[:,j]>0)),
                     projection=np.mean(col(k,'projection')),length2=np.mean(col(k,'length2')),
                     base_risk=np.mean(col(k,'risk'))))
    tab(out/'tests.csv',s)
    pool=defaultdict(list)
    for r in bias:pool[r['metric'],r['spectrum'],r['method']].append(r)
    summary=[]
    for (mt,sp,name),data in sorted(pool.items()):
        assert len(data)==48
        line=dict(metric=mt,spectrum=sp,method=name)
        for field in ('risk','bias_cross','noise_variance'):
            line[field]=np.mean([r[field] for r in data])
        summary.append(line)
    tab(out/'risk_parts.csv',summary)
    return dict(tests=len(keys),simultaneous=float(c))

def run(tag):
    out=dest/tag
    assert verify(dest/'emacheck')['updates']==0
    net,heads=models()
    log=[];risk=[];bias=[];bill=0
    for i in range(48):
        t=simulate(structure(100+i),i//4%2)
        bill+=infer(net,heads,t,i,5*(i//8%2),risk,log,bias)
        if i%4==3:print(i+1,bill,flush=True)
    verify_net(net)
    assert bill==48*21*34 and len(log)==192 and len(set(x['innovation'] for x in log))==96
    s=stats(risk,bias,out)
    tab(out/'cases.csv',log);tab(out/'probes.csv',risk);tab(out/'two_stream.csv',bias)
    write_ok(out,updates=0,nfe=bill,teacher=TEACHER,bs=bsh,stream=275071,bootstrap=275073,
        **s,source=code('orientation.py','heterogeneous/fixture.py','heterogeneous/ema_physics.py',
        'heterogeneous/marginal_noise.py','heterogeneous/ema_views.py','heterogeneous/split_inference.py',
        'heterogeneous/ema_risk.py','heterogeneous/ARRAY_RISK_DESIGN.md'))
if __name__=='__main__':run(sys.argv[1])

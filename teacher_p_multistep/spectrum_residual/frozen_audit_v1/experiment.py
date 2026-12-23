"""Frozen Stage A. One independent replica per job. No gradient, no stage B."""
from modal import *
import torch,zlib,base64
from scipy.signal import welch,periodogram
from scipy.ndimage import gaussian_filter1d
from train import Head,shapes,color,weight_hash,load_model,ROOT,N,digest
from infer import trajectory,SEED,DRAWS,predict
from teacher_p.model import SIGMA_MIN,SIGMA_MAX
W,D,L=shapes()
B=freq.clip(10,220)
def unpack(s,dt):return np.frombuffer(zlib.decompress(base64.b64decode(s)),dtype=dt)
def avg(x):return (2*x.sum(-1)-x[...,0]-x[...,-1])/N
def norm(d):return d/avg(d)[...,None]
def dev(d):return np.sqrt(avg(np.log(d)**2))
LF=unpack((here/'LF.b64').read_text(),'<f8')
lib=dict(W=W,D=D,L=L,M=np.array([.2,.35,.45])@np.stack([W,D,L]),PINK=norm(1/B),HF=norm(B),
         LF=LF,COMB=norm(D+20*sum(np.exp(-np.log(2)*((freq-f)/.75)**2) for f in [50,100,150])),REAL=LF)
gamma=np.arctanh(.98)/np.mean([dev(D),dev(L)])
def gate(d):return np.tanh(gamma*dev(d))
def estimate(d,rep,name,n):
    # Independent quiet noise. Underlying spectrum interpolated in physical Hz.
    seed=[ROOT,93,rep,list(lib).index(name),n]
    rng=np.random.default_rng(seed)
    fk=np.fft.rfftfreq(n,1/512)
    z=np.fft.irfft(np.fft.rfft(rng.standard_normal((64,n)))*np.sqrt(np.interp(fk,freq,d)),n=n)
    if n==4096:
        f,p=welch(z,fs=512,nperseg=1024,noverlap=512,window='hann')
    else:
        f,p=periodogram(z,fs=512,window='hann')
    lp=np.stack([np.interp(freq,f[1:],np.log(np.maximum(v[1:],1e-24))) for v in p])
    lp=gaussian_filter1d(lp,4 if n==4096 else 16,axis=1,mode='reflect')
    if n==256:
        b=np.stack([np.ones(len(freq)),np.log(B)],1)
        trend=b@np.linalg.lstsq(b,lp.T,rcond=None)[0]
        lp=.5*(lp+trend.T)
    return norm(np.maximum(.02,norm(np.exp(lp))))

def paired4(model,y,s,d,rep,p1):
    valid=(s>=SIGMA_MIN)&(s<=SIGMA_MAX)
    active=valid&(s>.015)
    good=active&(s*d.max()**.5<=1.)
    fb=active&~good
    result=p1.copy()
    paths=[]
    idx=ROOT+rep
    def apply(z,t):return model.predict(z,t[:,0])
    # Innovations generated on all parent slots before indexing, common to spectra.
    sd=s[:,None].astype(float)
    for draw in range(DRAWS):
        e0=np.random.default_rng([ROOT,41,rep,draw]).standard_normal((1,64,N),dtype=np.float32)
        e=np.random.default_rng([SEED,idx,draw]).standard_normal((3,64,N),dtype=np.float32)
        eps=np.concatenate((e0,e)).astype(float)
        v=p1.copy().astype(float)
        for subset,kind in [(good,'C'),(fb,'P4')]:
            if subset.any():
                de=np.tile(d,(int(subset.sum()),1))
                v[subset]=trajectory(y[subset].astype(float),sd[subset],de,eps[:,subset],kind,apply)
        paths.append(v)
    result[active]=np.mean(paths,0)[active]
    route=np.where(~valid,'raw',np.where(~active,'P1',np.where(fb,'P4','C')))
    return result,route,int(active.sum())*16

def bench(t):
    p,a=t
    z,_,n=one((p,a,False))
    return z,n

@torch.inference_mode()
def run(part):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    tick=time.time()
    parents=check()
    rep=int(part[-1]);kind=part[:-1]
    dst=out/part;dst.mkdir(exist_ok=True)
    assert not (dst/'OK.json').exists()
    man=read(src/'manifest.json')
    training=read(ref/'training_manifest.json')
    for p,h in training['source'].items():assert sha(base/p)==h
    assert sha(base/'templates.json')==training['templates']
    ck=torch.load(ref/'weights_0512.pt',map_location='cpu',weights_only=True)
    heads={k:Head().eval() for k in ck['heads']}
    for k,m in heads.items():
        m.load_state_dict(ck['heads'][k]);assert weight_hash(m)==man['head_sha'][k]
    # Teacher asset paths are relative to repo root.
    import os
    os.chdir(here.parents[2])
    teacher=load_model('cpu') if kind!='ID' else None
    if teacher:assert weight_hash(teacher)==man['teacher']
    fixed=man['sigma']
    X=np.load(src/'waves_D_0.npz')['clean']
    assert digest(X)==man['clean']
    e=np.random.default_rng([ROOT,40,rep]).standard_normal(X.shape)
    def tensor(x):return torch.as_tensor(x,dtype=torch.float32)
    groups=(['W','M','D','L'] if kind=='ID' else [kind])
    records=[];calib=[];bill=Counter();nfits=0;pending=[];cached={};rechecks={}
    def gather(payload):
        name,level,metadata,jobs=payload
        total=0
        for info,job in zip(metadata,jobs,strict=True):
            sc,n=job.result();total+=n
            for method,v in sc.items():
                if method=='clean':continue
                for lab,z in v.items():
                    records.append(dict(noise=name,level=level,rep=rep,method=method,reader=lab,**info,**z))
        return total
    with ProcessPoolExecutor(max_workers=2) as pool:
        for name in groups:
            d=lib[name]
            assert abs(avg(d)-1)<1e-10 and min(d)>0
            ds=np.tile(d,(64,1))
            noise=color(e,d)
            if kind=='REAL':
                a=read(here/'real.json')
                n=unpack(a['scaled_noise_first_two_f4_zlib_b64'],'<f4').reshape(2,N)[rep].astype(float)/a['sigma'][rep]
                assert abs(n.std()-1)<1e-6
                noise=np.tile(n,(64,1))
            levels=['fix'] if kind=='ID' else ['fix','10'] if kind=='REAL' else ['fix','0','5','10','15']
            for level in levels:
                sigma=np.full(64,fixed) if level=='fix' else np.sqrt(np.mean(X.astype(float)**2,1))*10**(-int(level)/20)
                y=(X+sigma[:,None]*noise).astype('f4')
                s=sigma.astype('f4');g=gate(ds)
                valid=(s>=SIGMA_MIN)&(s<=SIGMA_MAX)
                arr={'raw':y}
                if kind=='ID':
                    with np.load(src/f'waves_{name}_{rep}.npz') as q:
                        assert np.allclose(y,q['raw'],atol=1e-7,rtol=1e-6)
                        arr={k:q[k] for k in ['raw','P1','P4C','Spectrum','Fraction']}
                    y=arr['raw'];p1=arr['P1']
                    route=np.full(64,'cached')
                else:
                    p1=teacher.predict(y,s)
                    bill['P1']+=int(valid.sum())
                    arr['P1']=p1
                    arr['P4C'],route,nfe=paired4(teacher,y,s,d,rep,p1)
                    bill['P4C']+=nfe
                def infer(label,di,gi,f=False):
                    h=heads['Fraction' if f else 'Spectrum']
                    pred=h(*map(tensor,(y,p1,s,np.ones_like(di) if f else di,gi))).numpy()
                    pred[~valid]=y[~valid]
                    assert np.isfinite(pred).all()
                    arr[label]=pred
                    bill['head']+=64
                if kind=='ID':
                    gg=np.full(64,man['weights'][name][1]+man['weights'][name][2])
                    infer('Repeat',ds,gg)
                    rerun=arr.pop('Repeat')
                    prior=arr['Spectrum']
                    dif=rerun.astype(float)-prior
                    rr=np.linalg.norm(dif,axis=1)/np.maximum(np.linalg.norm(prior.astype(float)-X,axis=1),1e-15)
                    rechecks[name]=dict(max_abs=float(np.max(abs(dif))),max_rel_to_error=float(rr.max()),
                        exact=bool(np.array_equal(prior,rerun)),rms=float(np.sqrt(np.mean(dif**2))),count=int(np.count_nonzero(dif)))
                    print('exact replay check',name,rechecks[name],flush=True)
                    assert rr.max()<1e-4 and (name!='W' or np.array_equal(prior,rerun))
                    infer('Floor',ds,1-ds.min(1))
                    infer('Always',ds,np.ones(64))
                infer('Spec',ds,g)
                infer('Frac',ds,g,True)
                if name=='W':
                    assert all(np.array_equal(p1,arr[k]) for k in ['Spec','Frac','Floor'])
                if level=='fix' and name not in ['REAL','M']:
                    for secs,nn in [('8',4096),('05',256)]:
                        de=estimate(d,rep,name,nn)
                        ge=gate(de)
                        infer('Spec'+secs,de,ge)
                        infer('Frac'+secs,de,ge,True)
                        cached[name+secs]=de
                        for j,p in enumerate(parents):
                            calib.append(dict(id=p['id'],noise=name,rep=rep,seconds=nn/512,g=ge[j],logrmse=dev(de[j]/d)))
                suffix=name+'_'+level
                np.savez_compressed(dst/(suffix+'.npz'),**arr,sigma=s,d=d)
                metadata=[];jobs=[]
                for j,p in enumerate(parents):
                    info=dict(id=p['id'],st=p['stratum'],sigma=s[j],route=route[j],g=g[j],floor=1-d.min(),
                        snr=20*np.log10(np.linalg.norm(X[j].astype(float))/np.linalg.norm(y[j].astype(float)-X[j])))
                    metadata.append(info)
                    aa=dict(clean=X[j],**{k:v[j] for k,v in arr.items()})
                    jobs.append(pool.submit(bench,(p,aa)))
                pending.append((name,level,metadata,jobs))
                print('shape=',suffix,'NFE ',bill,'elapsed',round(time.time()-tick,2),flush=True)
        for batch in pending:
            nfits+=gather(batch)
            print('Finished',batch[:2],nfits,round(time.time()-tick,2),flush=True)
    if teacher:assert weight_hash(teacher)==man['teacher']
    for k,m in heads.items():assert weight_hash(m)==man['head_sha'][k]
    if cached:np.savez_compressed(dst/'estimates.npz',**cached)
    table(dst/'metrics.csv',records);table(dst/'calibration.csv',calib)
    done(dst,part=part,rechecks=rechecks,bill=dict(bill),rows=len(records),fits=nfits,gamma=gamma,
        teacher=man['teacher'],weights=man['checkpoint']['sha256'])
if __name__=='__main__':run(sys.argv[1])

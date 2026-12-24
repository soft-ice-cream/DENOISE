"""Prespecified out-of-template noise and cross-sensor correlation stress."""
from orientation import *
from views import check_ids
from scipy.ndimage import uniform_filter1d

ARMS=['raw','U','BS','GB','GU','Wiener','Wjoint']
def unexpected(st,index):
    W,D,L=train.shapes()
    rng=np.random.default_rng([274117,st,index])
    w=rng.uniform()
    f=np.fft.rfftfreq(N,1/512)
    freq1,freq2=rng.uniform(12,218,2)
    width1,width2=rng.uniform(1.5,6.5,2)
    b=rng.uniform(-1.,1.)
    slope=b*np.log(np.maximum(f,10)/80)
    peak=np.exp(-.5*((f-freq1)/width1)**2)
    notch=np.exp(-.5*((f-freq2)/width2)**2)
    d=np.exp(w*np.log(D)+(1-w)*np.log(L)+slope+np.log(8)*peak-np.log(5)*notch)
    d=np.clip(d,.02,30.)
    return d/avg(d),dict(mix=w,slope=b,peak=freq1,notch=freq2,wp=width1,wn=width2)
def spatial(z,rho,power):
    n=len(z)
    v=np.full((n,n),1/n)
    return ((1-rho)**power*(np.eye(n)-v)+(1+(n-1)*rho)**power*v)@z
def process(tag):
    dest=data/tag;q=int(tag[1:])
    split=274103;seed=274116
    x,ps,ix=new_panel(q*12,q*12+12,split)
    save(dest/'parents.json',ps)
    for ref in ['devsummary','simstats']:check_ids(ps,read(data/ref/'parents.json'))
    ids=[np.arange(i,j) for i,j in zip(ix,ix[1:])]
    net,bs=models();cases=[];meta=[];digest=[];bill=0
    for db in (0,5):
        Y=np.empty_like(x);corr=np.empty_like(x);standard=np.empty_like(x)
        std=np.empty(len(x));estimated=np.empty_like(std)
        D=np.empty((len(x),1025));hat=np.empty_like(D)
        for p,I in zip(ps,ids):
            a,i=p['stratum'],p['draw']
            sp,pars=unexpected(a,i)
            e=np.random.default_rng([seed,a,i,db]).standard_normal(x[I].shape)
            ind,s,b=sim.views([p],[0,len(I)],x[I],seed,db,sp,noise=e)
            R=.5
            mixed=spatial(e,R,.5)
            C,t,c=sim.views([p],[0,len(I)],x[I],seed,db,sp,noise=mixed)
            assert np.array_equal(s,t)
            XW=spatial(C,R,-.5)
            quiet=np.random.default_rng([274118,a,i,db]).standard_normal((8*len(I),N))
            quiet=s[0]*filt(quiet,np.sqrt(sp))
            floor=np.mean(abs(fft(quiet))**2,0)
            scale=np.sqrt(avg(floor))
            smooth_power=smooth(floor)
            assert smooth_power.min()>0
            dhat=smooth_power/avg(smooth_power)
            meta.append(dict(**b[0],**pars,known_hash=sha_bytes(sp),estimate_hash=sha_bytes(dhat),
                noise_scale_relative=scale/s[0],quiet=sha_bytes(quiet),correlated=c[0]['observation'],
                log_spectrum_rmse=np.sqrt(np.mean(np.log(dhat/sp)**2)),corr_band=c[0]['band'],corr_full=c[0]['full']))
            Y[I]=ind;corr[I]=C;standard[I]=XW
            D[I]=sp;hat[I]=dhat;std[I]=s;estimated[I]=scale
            assert np.allclose(spatial(XW,R,.5),C,atol=1.e-10)
        def solve(y,s,shape):
            nonlocal bill
            waves,cost=infer(net,bs,y,s,shape,ids,keep=NAMES)
            bill+=cost
            return {k:waves[k] for k in ARMS}
        known=solve(Y,std,D);noisy=solve(Y,estimated,hat)
        plain=solve(corr,std,D);decor=solve(standard,std,D)
        for k,w in decor.items():
            for j in ids:w[j]=spatial(w[j],.5,.5)
        # Only estimator outputs are remixed, never the raw observation used by other arms.
        assert np.allclose(decor['raw'],corr)
        for scene,ref,alt in [('novel',known,noisy),('spatial',plain,decor)]:
            z={**ref,**{'alt_'+k:v for k,v in alt.items() if k!='raw'}}
            for m,v in z.items():digest.append(dict(db=db,scene=scene,method=m,digest=sha_bytes(v)))
            for p,j in zip(ps,ids):
                cases.append((p,dict(clean=x[j],rep=db,sd=std[j[0]],active=noise_domain(std)[j[0]],waves={(scene,k):v[j] for k,v in z.items()})))
        print(tag,db,len(cases),bill,flush=True)
    tab(dest/'digests.csv',digest);tab(dest/'input.csv',meta)
    rec=assess_all(dest,cases)
    assert bill==8*4*2*len(x) and len(rec)==4*len(ps)*13
    verify_net(net)
    write_ok(dest,nfe=bill,updates=0,teacher=TEACHER,bs=bsh,seed=seed,shape_seed=274117,calibration_seed=274118,split=split,
             code=code('stress.py','orientation.py','ORIENTATION.md','GB_CONFIRM.md','sim.py'))
if __name__=='__main__':process(sys.argv[1])
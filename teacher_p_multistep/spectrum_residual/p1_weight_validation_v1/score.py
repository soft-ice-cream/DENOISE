"""Exactly one complex FRF per record and core. Alter only pre-SK residual weights."""
from common_w import *
from concurrent.futures import ProcessPoolExecutor
import reader as rd, mechanical as mech,sys
from threadpoolctl import threadpool_info
def w(info,k):
    mask=info['mask'];d=k/np.fft.irfft(k)[0];eps=np.finfo(float).eps
    wt=np.zeros_like(d)
    wt[mask]=abs(info['spectrum'][mask])/np.sqrt(np.maximum(d[mask],eps*d[mask].max()))
    wt[mask]/=np.sqrt(np.mean(wt[mask]**2))
    return wt[mask]
def worker(item):
    p,k,est,obs,truth,n,core=item
    info=rd.setup(*(u*p['impulse'] for u in mech.acquisition()[7:9]))
    mask=info['mask']
    T=rd.conform(truth,info)
    weights=[info['w'],w(info,k),w(info,est)]
    assert np.allclose(w(info,np.ones_like(k)),info['w'],atol=1e-14,rtol=1e-14)
    a=10*np.log10(est[mask]/k[mask])
    pwr=dict(id=p['id'],spectrum=n,st=p['stratum'],mad_db=np.median(abs(a)),rmse_db=np.sqrt(np.mean(a**2)),p95_db=np.quantile(abs(a),.95),
        floor_lines=np.sum(est[mask]<np.finfo(float).eps*est[mask].max()))
    rec=[];chains=[]
    for rep,y in enumerate(obs):
        h=rd.conform(y.astype(float),info)
        h.setflags(write=False)
        row=dict(id=p['id'],st=p['stratum'],order=p['order'],spectrum=n,rep=rep,core=core,
                 mse=np.mean((y.astype(float)-truth)**2),frf=mech.relative(h[mask],T[mask]))
        raw={}
        for rule,v in zip(arm,weights):
            q=rd.detect(h,dict(info,w=v))[0]
            assert all(np.isfinite([c['fd'],c['score'],c['alpha']]).all() for c in q)
            raw[rule]=q
            z,pairs,_,_=rd.score_modes(p,q,mask,'full',rd.HISTORICAL_CUT)
            z['f1']=2*z['hits']/(z['n_eligible']+z['reported'])
            z['targets']='|'.join(map(str,sorted(k for k,_ in pairs)))
            z['nullwin']=int(z['extra_near_removed']>0)
            rec.append(dict(row,rule=rule,**z))
        chains.append(dict(id=p['id'],spectrum=n,rep=rep,poles=raw))
    return rec,chains,pwr
def run(tag,core):
    d=dest(tag);meta=read(d/'freeze.json');P=read(d/'parents.json')
    assert meta['parents']==sha(d/'parents.json') and meta['waves']==sha(d/'observations.npz')
    assert meta['code']==source() and meta['teacher']==TEACHER
    threads=threadpool_info()
    nm=[v['architecture'] for v in threads if v['internal_api']=='openblas']
    assert len(nm)>=2 and all(v.lower()==dict(H='haswell',S='sandybridge')[core] for v in nm),nm
    print('P1W',core,nm,flush=True)
    metrics=[];psd=[]
    with np.load(d/'observations.npz') as ar,ProcessPoolExecutor(max_workers=2) as pool,gzip.open(d/f'chains_{core}.jsonl.gz','wt',compresslevel=4) as f:
        assert ar['ids'].tolist()==[p['id'] for p in P]
        x=ar['clean']
        for n in 'DL':
            k=ar[n+'k'];e=ar[n+'hat']
            y=[ar[n+str(r)+'P1'] for r in range(2)]
            it=[(p,k,e[i],(y[0][i],y[1][i]),x[i],n,core) for i,p in enumerate(P)]
            for t,chains,z in pool.map(worker,it,chunksize=2):
                metrics.extend(t);psd.append(z)
                for r in chains:f.write(json.dumps(r,separators=(',',':'),allow_nan=False,default=lambda x:x.tolist())+'\n')
            print('P1W',core,n,len(metrics),flush=True)
    assert len(metrics)==len(P)*12
    tab(d/f'scores_{core}.csv',metrics)
    if core=='H':tab(d/'psd.csv',psd)
    save(d/f'blas_{core}.json',threads)
if __name__=='__main__':run(*sys.argv[1:])

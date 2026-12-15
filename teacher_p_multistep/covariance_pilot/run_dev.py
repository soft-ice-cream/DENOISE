from core import *
import pilot_teacher as p
from pilot_teacher import ds,real,charge
import traceback
names=list(ds)
parents=read(out/'parents.json')
xs=dict(np.load(out/'clean.npz'))
fixed=read(out/'protocol.json')['fixed_sigma']
spectra={k:abs(ft(x.astype(float)))**2 for k,x in xs.items() if parents[k]['st']<5}
total=sum(spectra.values())
def record(pid,r,name,b):
    st=parents[pid]['st'];i=parents[pid]['draw']
    x=xs[pid].astype(float);idx=110000+1000*st+2*i+r
    sd=fixed if b=='fixed' else rms(x)*10**(-int(b)/20)
    d=ds['L-LF' if name=='L-REAL' else name]
    gen=rng(1,5,st,i,r)
    n=sd*(real[r] if name=='L-REAL' else inv(ft(gen.normal(size=N))*np.sqrt(d)))
    y=(x+n).astype('f4')
    meta=dict(pid=pid,st=st,order=parents[pid]['order'],branch=parents[pid]['branch'],rep=r,spec=name,db=str(b),sigma=sd,
        actual_db=20*np.log10(rms(x)/rms(n)),idx=idx,raw_sha=sha(y),clean_sha=sha(xs[pid]),quant=rms(x+n-y),max_sd=sd*np.sqrt(d.max()))
    for label,k in [('band',(freq>=10)&(freq<=220)),('low',freq<10),('high',freq>220)]:
        meta[label+'_db']=20*np.log10(rms(ft(x)[k])/rms(ft(n)[k]))
    meta['local_db']=[20*np.log10(rms(ft(x)[abs(freq-f)<=3])/rms(ft(n)[abs(freq-f)<=3])) for f in parents[pid]['conditions']['nominal']['fd_hz']]
    return meta,x,y,d,n
def est(m):
    j=names.index(m['spec'])+1
    d=ds[m['spec']]
    a=np.array([inv(ft(rng(1,6,m['st'],parents[m['pid']]['draw'],0,j*10+k).normal(size=N))*np.sqrt(d)) for k in range(2)])
    f,s=signal.welch(a,512,window='hann',nperseg=1024)
    dd=norm(smoothed(f,s.mean(0)))
    m['spectral_err']=np.sqrt(np.average(np.log(dd/d)**2,weights=np.r_[1,np.full(1023,2),1]))
    m['max_sd_est']=np.sqrt(dd.max())*m['sigma']
    return dd
def process(path,batch,main,extra):
    if path.exists():return
    meta,x,y,d,n=map(list,zip(*batch))
    x,y,d,n=map(np.array,(x,y,d,n))
    idx=np.array([m['idx'] for m in meta]);seeds=[(1,7,m['st'],parents[m['pid']]['draw'],m['rep']) for m in meta]
    sd=np.array([m['sigma'] for m in meta],dtype='f4')
    valid=(sd>=.003)&(sd<=1);active=valid&(sd>.015)
    result=dict(raw=y,clean=x)
    spec=(total-np.array([spectra.get(m['pid'],np.zeros_like(d[0])) for m in meta]))/(63 if main else 64)
    result['Wiener']=inv(ft(y.astype(float))*spec/(spec+sd[:,None].astype(float)**2*d))
    tracks={}
    def bill(arm,k):charge('dev/'+path.stem+'/'+arm,k)
    bill('P1',valid.sum());result['P1']=p.model.predict(y,sd)
    variants=[('P4','P4',d)]
    if main and meta[0]['db']!='fixed' and meta[0]['spec'] not in ('L-REAL','L-LF'):
        variants+= [('W','W',d),('R','R',d)]
    variants.append(('C','C',d))
    if extra:
        dp=d.copy();dp[:,1:-1]=d[:,1:-1][:,::-1]
        de=np.array([est(m) for m in meta]);tracks['est_d']=de
        variants.extend([('perm','C',dp),('est','C',de)])
    for arm,mode,dd in variants:
        ok=active.copy()
        if mode in ['C','R']:ok&=(sd*np.sqrt(dd.max(1))<=1)
        for j,m in enumerate(meta):
            m[arm+'_route']='four' if ok[j] else 'P4_back' if active[j] else 'one' if valid[j] else 'outside'
        fallback=result['P4'] if 'P4' in result else result['P1']
        a=fallback.copy()
        track=np.zeros((len(a),4,5))
        if ok.any():
            if meta[0]['spec']=='W' and arm!='P4':
                a[ok]=result['P4'][ok];track[ok]=tracks['track_P4'][ok]
            else:
                bill(arm,16*ok.sum())
                a[ok],track[ok]=p.four(y[ok],sd[ok],dd[ok],idx[ok],[q for q,b in zip(seeds,ok) if b],mode)
        tracks['track_'+arm]=track;result[arm]=a
    assert all(np.isfinite(a).all() for a in result.values())
    tmp=path.with_suffix('.tmp.npz.part')
    with tmp.open('wb') as f:np.savez(f,**result,**tracks,noise=n,arms=list(result),meta=[json.dumps(m,default=cast) for m in meta])
    tmp.replace(path)
def run():
    p.model=p.load_model('cuda')
    (out/'waves').mkdir(exist_ok=True)
    config=[(n,b,True) for b in (10,0,5,15) for n in ['W','D-PSD','L-PSD','D92','L85','PINK']]
    config+=[(n,10,True) for n in ['L-LF','L-REAL']]+[(n,'fixed',True) for n in names[4:6]]+[(n,10,False) for n in names[4:6]]
    for no,(name,b,main) in enumerate(config):
        start=time.time()
        panel=[record(pid,r,name,b) for pid in parents if (parents[pid]['st']<5)==main for r in range(2)]
        for offset in range(0,len(panel),32):
            path=out/'waves'/f'{no:02d}_{name}_{b}_{offset:03d}.npz'
            process(path,panel[offset:offset+32],main,main and name in names[4:6] and b in [5,10])
        print(no,name,b,round(time.time()-start,2),time.ctime())
    save(out/'GPU_DONE.json',dict(files=len(list((out/'waves').glob('*.npz')))))
if __name__=='__main__':
    try:run()
    except Exception:
        save(out/'GPU_ERROR.json',dict(error=traceback.format_exc()))
        raise

"""Common-reference EMA on IPPT. Fixed operational definitions from ippt_modal.py."""
from pathlib import Path
from ippt_plscf import check,stable,pair,mac
import numpy as np,csv,hashlib,json,os,itertools
from scipy.signal import wiener
root=Path('outputs/ippt/injected')
root.mkdir(parents=True,exist_ok=True)
cache=Path('cache')
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
def write(name,rows):
    with (root/name).open("w") as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
lab=root.parent/'predict'/'lab.npz'
assert sha(lab)=='ac017da65856ae4b2f76f4491f1d32cd8b17cd76b5a34cdd077960550802c142'
D=np.load(lab)
Y=D['raw']
assert Y.shape==(252,2048)
manifest={'lab':sha(lab),'control':check(),'inference':{},'eval':os.environ['GITHUB_SHA']}
keys=['D-PSD','L-PSD','W'];levels=[0,5,10,15,20,30]
arms=['noisy','P1','P4','PC','Wiener']
norm=np.linalg.norm
def fft(y):
    return np.fft.rfft(y.reshape(3,4,21,2048))[...,40:301]
f=np.arange(160,1201,4)
F=fft(D['force'])
assert (abs(F)/abs(F).max(-1,keepdims=True)).min()>.1
H=fft(Y)/F
def get(X,i,j,a,b):
    return X[i,j:j+1,a:b,:].transpose(2,1,0) if j>=0 else X[i,:,a:b,:].transpose(2,1,0)
def avg(l):return float(np.mean(l)) if len(l) else None
def group(i,j,a,b):
    return dict(kind='SIMO' if j>=0 else 'MIMO',test=i+1,hammer=j+1,outputs=b-a)
groups=[(i,j,a,b) for i in range(3) for j in range(4) for a,b in [(0,12),(12,21)]]+[(i,-1,0,21) for i in range(3)]
refdict={};refrows=[];rows=[];matches=[];poles=[];shapes={};snrs=[];tracks=[]
def estimate(h,uid):
    q=stable(h,f)
    if q:shapes[uid]=np.stack([m['shape'] for m in q])
    for ix,m in enumerate(q):
        poles.append(dict(uid=uid,index=ix,**{k:v for k,v in m.items() if k!='shape'}))
    return q
h1=np.array([(fft(Y)[np.arange(3)!=i]*F[np.arange(3)!=i].conj()).sum(0)/(abs(F[np.arange(3)!=i])**2).sum(0) for i in range(3)])
for l,g in enumerate(groups):
    i,j,a,b=g
    if j>=0:assert np.all(F[i,j,a:b]==F[i,j,a])
    for name,mat in [('same',H),('repeat',h1)]:
        v=get(mat,*g)
        refdict[l,name]=(v,estimate(v,f'{l}_{name}'))
def assess(tag,db,est):
    spectra={m:fft(x)/F for m,x in est.items()}
    for l,g in enumerate(groups):
        base=dict(profile=tag,db=db,**group(*g))
        h={m:get(x,*g) for m,x in spectra.items()}
        ids={m:f'{l}_{tag}_{db}_{m}' for m in est}
        T={m:(estimate(x,ids[m]) if m!='base' else refdict[l,'same'][1]) for m,x in h.items()}
        for name in ['same','repeat']:
            R,r=refdict[l,name]
            for tol in [8,4]:
                links={m:pair(r,t,tol) for m,t in T.items()}
                refarm='noisy' if 'noisy' in T else 'base'
                def metrics(j,m):
                    u=T[m][links[m][j]];v=r[j]
                    return np.array([abs(u['f']-v['f']),100*abs(u['z']-v['z']),mac(u['shape'],v['shape'])])
                for m,t in T.items():
                    a=links[m];both=sorted(set(a)&set(links[refarm]))
                    def av(li):return np.mean(li,axis=0) if len(li) else [None]*3
                    df,dz,sm=av([metrics(j,m) for j in a])
                    ddf,ddz,dmac=av([metrics(j,m)-metrics(j,refarm) for j in both])
                    n=len(a);good=sum(int(metrics(j,m)[2]>=.8) for j in a)
                    rr=dict(**base,ref=name,tol=tol,method=m,nref=len(r),est=len(t),hit=n,miss=len(r)-n,extra=len(t)-n,
                        consistent=good,f1=2*n/max(1,len(r)+len(t)),frf=norm(h[m]-R)/norm(R),
                        hf=norm(h[m][160:]-R[160:])/norm(R[160:]),df=df,dz_pp=dz,mac=sm,common=len(both),ddf=ddf,ddz_pp=ddz,dmac=dmac)
                    rows.append(rr)
                    if tol==8:
                        for k,z in a.items():
                            matches.append(dict(uid=ids[m] if m!='base' else f'{l}_same',reference=f'{l}_{name}',refindex=k,index=z,mac=metrics(k,m)[2]))
assess('original',-1,{'base':Y})
rawbank={}
for tag in keys:
    for db in levels:
        src=cache/f'{tag}_{db}.npz'
        job=(cache/f'job_{db}.txt').read_text().split()
        assert job[0]==os.environ['UPSTREAM_SHA'] and job[1]==os.environ['UPSTREAM_RUN']
        manifest['inference'][src.name]=dict(sha=sha(src),job=job)
        with np.load(src,allow_pickle=False) as z:
            assert np.array_equal(D['names'],z['names'])
            est={m:z[m].astype(float) for m in arms[:-1]}
            std=z['std']
            if tag=='W':assert np.array_equal(est['PC'],est['P4'])
            template=z['eigenvalues']
        E=est['noisy']-Y
        np.testing.assert_allclose(std,E.std(1),rtol=1e-5,atol=0)
        if db==0:rawbank[tag]=E
        assert max(norm(E*10**(db/20)-rawbank[tag],axis=1)/norm(rawbank[tag],axis=1))<1e-5
        est['Wiener']=np.stack([wiener(y,7,q*q) for y,q in zip(est['noisy'],std)])
        actual=20*np.log10(Y.std(1)/E.std(1))
        assert np.max(abs(actual-db))<1e-4
        band=20*np.log10(norm(fft(Y),axis=-1)/norm(fft(E),axis=-1)).ravel()
        snrs.append(dict(profile=tag,db=db,worst_deviation=max(abs(actual-db)),band_median=np.median(band),
            band_q25=np.percentile(band,25),band_q75=np.percentile(band,75),eig_min=template.min(),eig_max=template.max()))
        for m,x in est.items():
            assert np.isfinite(x).all()
            ds=20*np.log10(norm(Y,axis=1)/norm(x-Y,axis=1))
            gain=20*np.log10(norm(E,axis=1)/norm(x-Y,axis=1))
            for j,n in enumerate(D['names']):
                tracks.append(dict(profile=tag,db=db,method=m,trace=n,sd=std[j],input_db=actual[j],band_db=band[j],out_db=ds[j],gain=gain[j]))
        assess(tag,db,est)
        print(tag,db,'OK',flush=True)
write('groups.csv',rows);write('poles.csv',poles);write('matches.csv',matches)
np.savez_compressed(root/'shapes.npz',**shapes)
write('actual.csv',snrs);write('waveform.csv',tracks)
(root/'identity.json').write_text(json.dumps(manifest,indent=2))

def partitions(rs,keys):
    d={}
    for r in rs:
        k=tuple(r[c] for c in keys)
        d.setdefault(k,[]).append(r)
    return d
tr=partitions(tracks,['profile','db','method'])
by=partitions(rows,['profile','db','ref','kind','tol','method'])
summary=[]
for (tag,db,ref,kind,tol,m),rr in by.items():
    parent=by[tag,db,ref,kind,tol,'base' if db<0 else 'noisy']
    assert len(rr)==len(parent)==(24 if kind=='SIMO' else 3)
    def total(k):return sum(x[k] for x in rr)
    def weighted(k,weight='hit'):
        return sum(x[k]*x[weight] for x in rr if x[weight])/total(weight) if total(weight) else None
    def better(k):
        d=[x[k]-y[k] for x,y in zip(rr,parent)]
        return sum(int(t>1e-10) for t in d),sum(int(t< -1e-10) for t in d)
    w,l=better('f1')
    u=tr.get((tag,db,m),[])
    summary.append(dict(profile=tag,db=db,ref=ref,kind=kind,tol=tol,method=m,groups=len(rr),
        ref_n=total('nref'),n=total('est'),hit=total('hit'),miss=total('miss'),extra=total('extra'),good=total('consistent'),
        f1=2*total('hit')/max(1,total('nref')+total('est')),shape_f1=2*total('consistent')/max(1,total('nref')+total('est')),
        f1_wins=w,f1_losses=l,frf=total('frf')/len(rr),hf=total('hf')/len(rr),frf_wins=better('frf')[1],
        df=weighted('df'),dz=weighted('dz_pp'),mac=weighted('mac'),paired=total('common'),
        ddf=weighted('ddf','common'),ddz=weighted('ddz_pp','common'),dmac=weighted('dmac','common'),
        gain=np.median([x['gain'] for x in u]) if u else None,rec_wins=sum(int(x['gain']>0) for x in u)))
assert len(summary)==728
assert len(tracks)==252*90
write('summary.csv',summary)
for x in summary:
    if x['kind']=='SIMO' and x['ref']=='repeat' and x['tol']==8 and x['profile']!='W':
        print(x['profile'],x['db'],x['method'],x['hit'],x['n'],x['good'],round(x['f1'],3),round(x['frf'],4),round(x['mac'] or 0,3),round(x['gain'] or 0,3))

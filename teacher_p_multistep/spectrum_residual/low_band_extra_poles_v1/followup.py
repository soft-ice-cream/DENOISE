"""Post-hoc paired tabulation only. No new identification or threshold tuning."""
from replay import *
dest=out/'followup'
dest.mkdir()
ref=check()
summary=m.read(out/'summary'/'OK.json')
metrics=[];spectra=defaultdict(list)
for noise in 'DL':
    for rep in '01':
        tag=noise+rep
        d=out/tag
        assert m.sha(d/'OK.json')==summary['swap'][tag]
        for name,hsh in m.read(d/'OK.json')['files'].items():assert m.sha(d/name)==hsh
        rs={(r['id'],r['arm']):r for r in m.rows(d/'swap.csv')}
        es=defaultdict(list)
        for e in m.rows(d/'events.csv'):es[e['id'],e['arm']].append(e)
        for block in range(4):
            shard=tag+str(block)
            k=np.load(source/shard/'waves.npz')['k']
            for key,p,h,info,old,ev,goals in archive(shard,ref):
                t=np.asarray(p['fd_hz']);u=key['id']
                y=h['x']
                loc=(abs(freq[:,None]-t[None,:]).min(1)<=3)&info['mask']
                a=h['P1'];b=h['CO']
                for label in ('raw','P1','OO','CC'):
                    # Power of output error / power of input noise in a unitary Fourier basis.
                    power=abs((h[label]-y)*info['spectrum'])**2/2048
                    spectra[noise,label].append(np.stack([k,power,power/k]))
                w=(1-np.cos(np.pi*np.clip((21-freq)/2,0,1)))/2
                hit={}
                for arm,z in {'PP':a,'CC':b,'CP':np.where(band,b,a),'PC':np.where(band,a,b),
                         'CPsoft':a+w*(b-a),'PCsoft':b-w*(b-a)}.items():
                    r=rs[u,arm]
                    hit[arm]={int(e['target']) for e in es[u,arm] if int(e['target'])>=0}
                    assert len(hit[arm])==int(r['hits'])
                    lowtruth={j for j in goals if low(t[j])}
                    hightruth={j for j in goals if t[j]>=20}
                    assert lowtruth|hightruth==set(goals)
                    norm=np.linalg.norm
                    met={n:float(r[n]) for n in ('f1','extras','extra10','weak_hit','strong_hit','near_pairs_both','replay_diff')}
                    met.update(true_low=len(lowtruth&hit[arm]),true_high=len(hightruth&hit[arm]),
                        above20_changed_vs_CC=0,above20_records_vs_CC=0,
                        frf=norm(z-y)/norm(y),local=norm((z-y)[loc])/norm(y[loc]))
                    if arm in ('PP','CC'):
                        assert abs(met['frf']-float(old['P1' if arm=='PP' else 'CC']['frf']))<1e-10
                    metrics.append(dict(**key,arm=arm,**met))
                # The two data blocks are spliced only in frequency. No pole has been refit here.
                for r in metrics[-6:]:
                    sw=(hit[r['arm']]^hit['CC'])&hightruth
                    r.update(above20_changed_vs_CC=len(sw),above20_records_vs_CC=int(bool(sw)))
m.table(dest/'metrics.csv',metrics)
spec=[]
for (n,lab),v in spectra.items():
    k,power,ratio=np.mean(v,0)
    for j,f in enumerate(freq):
        if 10<=f<20:spec.append(dict(noise=n,method=lab,frequency=f,k=k[j],error=power[j],relative=ratio[j]))
m.table(dest/'spectrum.csv',spec)
peak=[]
for n in 'DL':
    for lab in ['raw','P1','OO','CC']:
        z=[r for r in spec if r['noise']==n and r['method']==lab]
        top=[r for r in z if 12<=r['frequency']<14];other=[r for r in z if r not in top]
        for f in ['k','error','relative']:
            peak.append(dict(noise=n,method=lab,metric=f,max_hz=max(z,key=lambda r:r[f])['frequency'],
             at_peak=np.mean([r[f] for r in top]),elsewhere=np.mean([r[f] for r in other]),
             ratio=np.mean([r[f] for r in top])/np.mean([r[f] for r in other])))
m.table(dest/'spectrum_summary.csv',peak)
rng=np.random.default_rng(271608)
W=np.hstack([rng.multinomial(32,np.ones(32)/32,10000) for i in range(4)])/128
total=[];pairs=[]
for n in ['D','L','DL']:
    x={}
    for arm in ('PP','CC','PC','PCsoft','CP','CPsoft'):
        rows=[r for r in metrics if r['arm']==arm and r['noise'] in n]
        assert [r['id'] for r in rows]==[f'271602-{s}-{i:03d}' for s in range(1,5) for i in range(32)]*(len(n)*2)
        x[arm]={k:np.array([r[k] for r in rows]).reshape(-1,128).mean(0) for k in met}
        total.append(dict(noise=n,arm=arm,**{k:(v.mean() if k in ('f1','frf','local') else int(round(v.mean()*len(rows)))) for k,v in x[arm].items()}))
    for arm,refname in [('PC','PP'),('PCsoft','PP'),('PC','CC'),('PCsoft','CC')]:
        for k in ('f1','frf','local','true_low','true_high','strong_hit','weak_hit','near_pairs_both','extras'):
            v=x[arm][k]-x[refname][k]
            ci=np.quantile(W@v,[.025,.975])
            pairs.append(dict(noise=n,method=arm,base=refname,metric=k,delta=v.mean(),lo=ci[0],hi=ci[1]))
m.table(dest/'stats.csv',total);m.table(dest/'pairs.csv',pairs)
m.done(dest,reader_calls=0,nfe=0,source=m.sha(out/'summary'/'OK.json'),code=m.sha(Path(__file__)))
print('Done',len(metrics))

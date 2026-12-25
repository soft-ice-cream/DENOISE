"""Second physical specimen. Read the published hammer and acceleration files, never train."""
from cross_validation import *
from probes_xh import Tap
from ippt_plscf import poles,residues
import io,zipfile,subprocess,re,time
from openpyxl import load_workbook
from scipy import signal
from fixture import spectrum,unexpected,draw,power
import marginal_noise as mn
def stable(H,f):
    runs=[];prev=[];idx=[]
    for n in range(8,41,2):
        pp=poles(H,f,n)
        now=[dict(f=v.imag/(2*np.pi),z=-v.real/abs(v)) for v in pp]
        links=pair(now,prev,.25,True)
        keys=[]
        for j,d in enumerate(now):
            if j in links:key=idx[links[j]]
            else:key=len(runs);runs.append([])
            runs[key].append((pp[j],n));keys.append(key)
        prev,idx=now,keys
    cand=[]
    for run in sorted(runs,key=lambda a:-len(a)):
        if len(run)<3:continue
        ff=np.median([v.imag for v,n in run])
        v,n=min(run,key=lambda a:abs(a[0].imag-ff))
        if all(abs(v.imag-q[0].imag)>.5*np.pi for q in cand):cand.append((v,len(run),n))
    modes=residues(H,f,np.array([q[0] for q in cand]))
    return sorted([dict(m,orders=length,order=n) for m,(_,length,n) in zip(modes,cand)],key=lambda x:x['f'])

def read_source():
    old=repo/'outputs/mandi/pilot'
    source=get(old/'source.json')
    assert sha(old/'measurements.npz')==source['sha']=='a84cd3d0378e4f254a11ae02d03dd9e60a251783aff23683f0d11346fa306512'
    orig=np.load(old/'measurements.npz')
    items={}
    for a in p.rows(old.parent/'inventory.csv'):
        i=int(re.search(r'position(\d+)_',a['source'])[1])
        if i not in [1,3,4,5]:continue
        assert a['has_background']=='True' and int(a['peaks'])==3
        items[a['source']]=(a,i)
    assert len(items)==16
    path=Path(os.environ['RUNNER_TEMP'])/'mandi-xh.zip'
    assert source['url']=='https://data.mendeley.com/public-api/zip/bxmd7c78zf/download/4'
    ret=subprocess.run(['curl','-fsSL','--proto','=https','--max-time','420','--retry','2',source['url'],'-o',str(path)])
    arc=zipfile.ZipFile(path) if ret.returncode==0 and zipfile.is_zipfile(path) else None
    if not arc:print('No additional archive; two verified internal series only.',flush=True)
    for h,(name,(a,location)) in enumerate(sorted(items.items())):
        code='U' if name.startswith('Undamaged') else 'D'+name.split('/')[0][-1]
        if arc:
            data=arc.read(next(n for n in arc.namelist() if n.endswith('/'+name)))
            assert hashlib.sha256(data).hexdigest()==a['sha']
            book=load_workbook(io.BytesIO(data),read_only=True,data_only=True)
            cells=book['Data1'].values;cols=next(cells);units=next(cells)
            Y=np.array(list(cells),dtype=float);book.close()
            acc=[cols.index('A'+str(i)) for i in range(1,13)]
            ff=cols.index('F');fs=500
            assert np.max(abs(np.diff(Y[:,0])-1/fs))<.0001 and all(units[i]=='g' for i in acc) and units[ff]=='N'
            y=Y[:,acc].T*9.80665;force=Y[:,ff]
            js=np.rint(fs*np.array(a['times'].split('|'),float)).astype(int)
            assert len(js)==3 and min(np.diff(js))>7*fs
            A=[];B=[]
            for n in js:
                pre=slice(n-1125,n-125);seg=slice(n-20,n+1980)
                u=y[:,seg]-y[:,pre].mean(1,keepdims=True)
                v=force[seg]-np.median(force[pre]);v[:5]=0;v[46:]=0
                assert u.shape==(12,2000) and np.argmax(abs(v))==20
                A.append(signal.resample(u,2048,axis=-1));B.append(signal.resample(v,2048))
            x=np.array(A);F=np.array(B)
        if name in source['ids']:
            j=source['ids'].index(name)
            X=orig['raw'][3*j:3*j+3];fr=orig['force'][3*j:3*j+3]
            if arc:assert err(x,X)<1e-11 and err(F,fr)<1e-11
            x=X;F=fr
        elif not arc:continue
        yield h,code,location,name,a['sha'],x,F

def expose(x,bins,idx,h,db,sp,seed):
    c=len(x);W,T,L=p.ip.train.shapes()
    v=np.random.default_rng([274312,idx,h,4401])
    if sp=='W':d=np.ones((c,1025))
    elif sp=='Mx':d=np.stack([T,L]*(c//2))[v.permutation(c)]
    else:d=np.stack([unexpected(idx,h,i)[0] for i in range(c)])
    rho=.55 if sp=='R' else 0.
    sd=np.sqrt(power(x,bins)*10**(-db/10)/(2*d[:,bins].sum()))
    e=np.random.default_rng([seed,idx,h,db]).normal(size=(c+1,2048))
    K=sd**2*spectrum(d,rho)
    noise=sd*draw(d,e,rho)
    assert abs(10*np.log10(power(x,bins)/(2*np.trace(K[bins].real,axis1=1,axis2=2).sum()))-db)<1e-10
    q=x+noise
    return (q,K),dict(identity=idx,seed=seed,rep=h,db=db,spectrum=sp,sd=sd,
        band=10*np.log10(power(x,bins)/power(noise,bins)),Y=digest(q),K=digest(K),innovation=digest(e))

def run(name):
    out=D/name
    t=time.time()
    net,heads=p.models();tap=Tap(net,heads,False)
    sources=[];logs=[];domain=[];stages=[];data=[[],[],[],[]]
    ctr=controls()
    for gid,state,pos,source,filehash,x,fr in read_source():
        freq=np.fft.rfftfreq(2048,1/512)
        force=np.fft.rfft(fr)
        ok=(freq>=2)&(freq<=80)
        bins=np.flatnonzero(ok & (abs(force)>=.1*np.max(abs(force[:,ok]),axis=1,keepdims=True)).all(0))
        assert len(bins)>156
        f=freq[bins]
        def detect(H):return stable(H.transpose(2,1,0),f)
        def tx(y):return np.fft.rfft(y,axis=-1)[...,bins]
        H=tx(x)[None];F=tx(fr)[None]
        gr=dict(dataset='frame',case=state+f'_p{pos}',uid=gid,state=state,position=pos)
        sources.append(dict(gr,source=source,file_sha=filehash,force_sha=digest(fr),response_sha=digest(x),
                bins=len(bins),mask='|'.join(map(str,bins))))
        for a,b,h in p.folds:
            before=p.weighted(H,F,[a,b]);ref=p.weighted(H,F,[h])
            met=grade(detect(ref),detect(before),.5)[0]
            stages.append(dict(gr,db=-1,batch='none',spectrum='native',method='native',holdout=h,
                   frf=err(before,ref),**met))
        for j,batch in enumerate('JLN'):
            idx=37100+100*j+gid;seed=281431+200*j
            bank={(db,sp):[] for db in [0,5] for sp in p.ip.specs}
            info=dict(gr,batch=batch)
            for h,u in enumerate(x):
                obs=[expose(u,bins,idx,h,db,sp,seed) for db,sp in bank]
                rec=[]
                for start in range(0,len(obs),2):
                    rec+=tap.apply([job for job,row in obs[start:start+2]])
                for ((y,K),row),(r,views,odd) in zip(obs,rec,strict=True):
                    db=row['db'];sp=row['spectrum']
                    arms=dict(raw=y,Wjoint=mn.joint(y,K),**r)
                    if sp=='W':
                        assert np.array_equal(r['M'],r['MU'])
                        for channel,v in enumerate(profile(.03*u/row['sd'],.03*y/row['sd'],.03)):
                            domain.append(dict(info,rep=h,db=db,sensor=channel,original_sd=row['sd'],**v))
                    logs.append(dict(info,**row,**{m:digest(z) for m,z in arms.items()}))
                    bank[db,sp].append(dict(K=K[bins],**{m:tx(z) for m,z in arms.items()}))
            for (db,sp),items in bank.items():
                entry=dict(info,db=db,spectrum=sp)
                waves={k:np.stack([u[k] for u in items])[None] for k in items[0]}
                result=evaluate((entry,waves,F,H,None,None,f,detect,.50,p.folds))
                for target,source_rows in zip(data,result,strict=True):target.extend(source_rows)
                if sp=='W':
                    for a,b,h in p.folds:
                        ref=p.weighted(H,F,[h]);truth=detect(ref)
                        for method in ['raw','Wjoint','C','I','U','OU','MU']:
                            q=p.weighted(waves[method],F,[a,b])
                            stages.append(dict(entry,method=method,holdout=h,frf=err(q,ref),**grade(truth,detect(q),.50)[0]))
            print('progress',gr['case'],j,tap.count,round(time.time()-t,1),flush=True)
    p.verify_net(net)
    assert len(sources) in (2,16) and tap.count==len(sources)*3*8*3*96
    assert len(data[0])==len(sources)*3*8*3*12
    for k,rows in zip(['scores','single','pooled','modes','keys','source','branches','domain'],
                           [*data,logs,sources,stages,domain],strict=True):table(out/(k+'.csv.gz'),rows)
    finish(out,teacher=p.TEACHER,heads=p.bsh,controls=ctr,nfe=tap.count,cases=len(sources),errors=dict(tap.err),
            seconds=time.time()-t,identity=sha(repo/'outputs/mandi/inventory.csv'),
            archive=sha(repo/'outputs/mandi/pilot/measurements.npz'))
if __name__=='__main__':run(sys.argv[1])

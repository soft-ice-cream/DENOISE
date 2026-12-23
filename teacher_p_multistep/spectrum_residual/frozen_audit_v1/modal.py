"""No network imports. Evaluate the four archived chain rules on identical fitted roots."""
from pathlib import Path
import numpy as np
import hashlib,csv,sys,json,math,inspect,time
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import reader as rd, stable as arc, mechanical as mech
here=Path(__file__).resolve().parent
base=here.parent
ref=base/'run01'
src=ref/'infer'
out=here/'artifacts'
old=arc
freq=mech.FREQ
cut=rd.HISTORICAL_CUT
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def save(f,v):f.write_text(json.dumps(v,indent=1,allow_nan=False,default=lambda x:x.tolist()))
def table(f,r):
    if not r:return
    with f.open('w',newline='') as s:
        w=csv.DictWriter(s,fieldnames=list(dict.fromkeys(k for row in r for k in row)))
        w.writeheader();w.writerows(r)
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def done(dst,**kw):
    save(dst/'OK.json',dict(**kw,files={p.name:sha(p) for p in dst.iterdir() if p.suffix in ('.csv','.npz','.png','.json') and p.name!='OK.json'}))
def check():
    m=read(src/'manifest.json')
    assert m['checkpoint']['sha256']==sha(ref/'weights_0512.pt')=='fb8c7f5dbf320b14816ac1587fcb3d3986303441625350a5997bcb1cbc3f9f39'
    assert m['test_parents']==sha(src/'test_parents.json')
    for p,h in m['hashes'].items():assert sha(src/p)==h
    v=read(ref/'score/verification.json')
    assert sha(src/'manifest.json')==v['manifest']
    for p,h in v['source'].items():assert sha(base/p)==h
    assert sha(ref/'score/by_record.csv')==v['results']['by_record']
    return read(src/'test_parents.json')
legacy=base.parent/'covariance_pilot/modal_readout_pair'
original=arc.stable_chains
text0=inspect.getsource(original)
def port(name,st,en):
    t=(legacy/name).read_text()
    x=t.index(st)
    exec(compile(t[x:t.index(en,x)],name,'exec'),globals())
port('cache.py','def poles(','def roots_file(')
port('blind.py','zgrid=','def check_partial(')
port('blind.py','def relink(','def blind_path(')
def grab(roots,name):
    grab.roots=roots
    return original(roots,name)
arc.stable_chains=grab

def one(task):
    p,arr,trace=task
    info=rd.setup(*(k*p['impulse'] for k in mech.acquisition()[7:9]))
    valid=info['mask']
    fd=np.array(p['fd_hz'])
    loc=(np.min(abs(freq[:,None]-fd[None,:]),1)<=3)&valid
    x=arr['clean'].astype(float)
    hc=rd.conform(x,info)
    norm=np.linalg.norm
    memo={};res={};history={}
    for k,z in arr.items():
        key=z.tobytes()
        if key in memo:
            res[k],history[k]=memo[key];continue
        w=z.astype(float)
        h=rd.conform(w,info)
        grab.roots=[]
        ps=rd.detect(h,info)[0]
        roots=grab.roots
        bb,edges,counts=blind(h,info,roots,ps)
        dr=h-hc
        v=dict(mse=np.mean((w-x)**2),frf=norm(dr[valid])/norm(hc[valid]),local=norm(dr[loc])/norm(hc[loc]),
          high_abs=norm(dr[valid&(freq>=160)]),boundary_mse=np.mean((w-x)[np.r_[:64,1984:2048]]**2))
        power=abs(np.fft.rfft(w-x))**2/2048**2
        power[1:-1]*=2
        for i,(a,b) in enumerate([(0,10),(10,30),(30,100),(100,160),(160,220.01),(220.01,257)]):
            v['b'+str(i)]=np.sum(power[(freq>=a)&(freq<b)])
        assert abs(sum(v['b'+str(i)] for i in range(6))-v['mse'])<1e-10
        rr={}
        for lab in ('R00','R01','R10','R11'):
            po=[bb[lab[1]][j] for j in bb[lab]['use']]
            m,links,targets,indices=rd.score_modes(p,po,valid,'full',cut)
            assert len(po)==len(indices)
            rr[lab]=dict(**v,**m,f1=2*m['hits']/(m['reported']+m['n_eligible']),recall=m['hits']/m['n_eligible'],
                high_hit=sum(fd[i]>=160 for i,j in links),matched='|'.join(str(i) for i,j in links))
        case={}
        if trace:
            case=dict(roots=[dict(**q,fd=proto(q)[0]) for q in roots if 190<=proto(q)[0]<=210],
             chains=bb,edges=[e for e in edges if 190<=e['center']<=210],freq=fd,local_error=norm(dr[(freq>=195)&(freq<=205)])/norm(hc[(freq>=195)&(freq<=205)]))
        memo[key]=(rr,case)
        res[k],history[k]=rr,case
    return res,history,len(memo)

def replay(part):
    parents=check()
    dst=out/part
    hist={(r['id'],r['noise'],int(r['rep']),r['method']):r for r in rows(ref/'score/by_record.csv')}
    tasks=[(p,{},p['id']=='22-1-010') for p in parents]
    for n in ['D','L','W','M']:
        for r in [0,1]:
            with np.load(src/f'waves_{n}_{r}.npz') as q:
                assert list(q['ids'])==[p['id'] for p in parents]
                for k in q.files:
                    if k=='ids':continue
                    for (_,a,_),w in zip(tasks,q[k],strict=True):
                        a[n+'_'+str(r)+'_'+k]=w
                        if k=='clean':a['clean']=w
    res=[];nfits=0;t=time.time();delta=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for i,(rr,history,n) in enumerate(pool.map(one,tasks)):
            p=parents[i]
            if history['clean']:save(dst/'focus.json',history)
            nfits+=n
            for key,vv in rr.items():
                if key=='clean':continue
                noise,r,method=key.split('_')
                prior=hist[p['id'],noise,int(r),method]
                for lab,v in vv.items():
                    if lab=='R00':
                        for key0 in ['f1','hits','weak_hit','extras','near_pairs_both','mse','frf']:
                            delta.append(abs(float(prior[key0])-v[key0]))
                    res.append(dict(id=p['id'],st=p['stratum'],noise=noise,rep=r,method=method,reader=lab,**v))
            if i%8==7:print(i+1,round(time.time()-t,2),max(delta),flush=True)
    table(dst/'replay.csv',res)
    assert len(res)==4*len(hist)==16384 and max(delta)<1e-10
    done(dst,nfe=0,rows=len(res),fits=nfits,R00_delta=max(delta),legacy={f:sha(legacy/f) for f in ['cache.py','blind.py']})
if __name__=='__main__':replay(sys.argv[1])

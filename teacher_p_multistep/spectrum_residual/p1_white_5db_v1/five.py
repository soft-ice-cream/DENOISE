from dbio import *
import sys,reader as rd,mechanical as mech,joint
from concurrent.futures import ProcessPoolExecutor
def worker(item):
    p,a=item
    info=rd.setup(*(u*p['impulse'] for u in mech.acquisition()[7:9]))
    mask=info['mask'];t=a['clean'].astype(float)
    def frf(x):return np.stack([rd.conform(c,info) for c in x])
    T=frf(t);rec=[];chains=[];matches=[]
    def assess(y,n,rep,method):
        h=frf(y);H=h[:,mask]
        row=dict(id=p['id'],st=p['stratum'],order=p['order'],spectrum=n,rep=rep,method=method,
          mse=np.mean((y-t)**2),frf=mech.relative(H,T[:,mask]))
        def score(q,rule):
            single=rule=='SISO'
            assert all(np.isfinite([c['fd'],c['score'],c['alpha']]).all() for c in q)
            z,links,goals,use=rd.score_modes(p,q,mask,'full',rd.HISTORICAL_CUT)
            z.update(f1=2*z['hits']/(z['n_eligible']+z['reported']),
                targets='|'.join(map(str,sorted(k for k,_ in links))),nullwin=int(z['extra_near_removed']>0))
            m=0
            for i,j in links:
                mac=None
                if not single:
                    v=q[j]['shape_re']+1j*q[j]['shape_im'];u=np.asarray(p['shape'][i])
                    mac=float(abs(np.vdot(u,v))**2/max(np.vdot(u,u)*np.vdot(v,v).real,1e-250))
                    assert 0<=mac<=1+1.e-10
                    m+=int(mac>=.8)
                matches.append(dict(row,rule=rule,mode=i,chain=j,mac=mac,df=abs(q[j]['fd']-p['fd_hz'][i]),
                    dzpp=100*abs(q[j]['zeta']-p['zeta'][i])))
            if not single:z.update(mac80=m,shape_f1=2*m/(z['n_eligible']+z['reported']))
            rec.append(dict(row,rule=rule,**z))
            chains.append(dict(row,rule=rule,q=q,selected=use,pairs=links))
        W=joint.weights(info,np.ones(H.shape))
        assert np.allclose(W,info['w'][None,:])
        score(joint.detect(H,W,info),'R00')
    for n in 'DL':
        for rep in range(1):
            for method in ('raw','P1'):assess(a[n+str(rep)+method].astype(float),n,rep,method)
    return rec,chains,matches

def run(tag):
    from frequency_fusion_confirmation_v1 import simulate as ref
    import train,torch
    d=dest(tag);prev=archive/'artifacts'/tag
    old=verify(prev);P=read(prev/'parents.json')
    assert old['source']['joint.py']==sha(archive/'joint.py')=='07d9a47f399849b08feed7c3d5c98201e30ed13781efebbfb00053c704025e2e'
    cfg=read(prev/'frozen.json');assert cfg['teacher']==TEACHER
    assert read(archive/'artifacts/summary/OK.json')['inputs'][tag]==sha(prev/'OK.json')
    ref.locked();net,_,_=ref.init('D')
    from teacher_p.model import SIGMA_MIN,SIGMA_MAX
    d0=prevroot/'artifacts'/tag;verify(d0)
    assert read(prevroot/'artifacts/summary/OK.json')['inputs'][tag]==sha(d0/'OK.json')
    P=[p for p in P if p['stratum']<5]
    keys=[(p['stratum'],p['draw'],c) for p in P for c in p['nodes']]
    assert len(P)==32 and len(keys)==88
    book=[];raw={};bill=0
    with np.load(prev/'waves.npz') as a,np.load(d0/'white.npz') as olddata,torch.inference_mode():
        ix=a['offsets'][:len(P)+1]
        assert np.array_equal(ix,olddata['offsets'][:len(P)+1]) and ix[-1]==len(keys)
        assert [p['id'] for p in P]==olddata['ids'][:len(P)].tolist()==a['ids'][:len(P)].tolist()
        X=a['clean'][:len(keys)].astype(float)
        slices=[slice(i,j) for i,j in zip(ix,ix[1:])]
        sds=np.array([np.sqrt(np.mean(X[s]**2))*10**(-.25) for s in slices])
        vector=np.repeat(sds,np.diff(ix))
        active=(vector.astype('f4')>=SIGMA_MIN)&(vector.astype('f4')<=SIGMA_MAX)
        for no,n in enumerate('DL',1):
            z=np.array([np.random.default_rng([272204,no,0,*kk]).standard_normal(2048) for kk in keys])
            assert np.max(abs(X+z*olddata['sigma']-olddata[n+'0raw'][:len(keys)]))<1e-12
            y=X+z*vector[:,None]
            pred=np.vstack([net.predict(y[i:i+32],vector[i:i+32]) for i in range(0,len(y),32)]).astype('<f4')
            assert pred.shape==y.shape and np.isfinite(pred).all()
            assert np.array_equal(pred[~active],y[~active].astype('f4'))
            bill+=int(active.sum());raw[n+'0raw']=y;raw[n+'0P1']=pred
            for i,(p,s) in enumerate(zip(P,slices)):
                def db(v):return float(20*np.log10(np.linalg.norm(X[s])/np.linalg.norm(X[s]-v[s])))
                a0,a1=db(y),db(pred.astype(float))
                ch=20*np.log10(np.linalg.norm(X[s],axis=1)/np.linalg.norm(y[s]-X[s],axis=1))
                book.append(dict(id=p['id'],st=p['stratum'],stream=n,sigma=sds[i],active=int(active[s.start]),
                  snr=a0,out_snr=a1,gain=a1-a0,low_channel=ch.min(),high_channel=ch.max(),channels=len(ch)))
    assert train.weight_hash(net)==TEACHER and all(p.grad is None for p in net.parameters())
    np.savez_compressed(d/'predictions.npz',offsets=ix,ids=np.array([p['id'] for p in P]),sigma=sds,**raw)
    raw['clean']=X
    data=[(p,{k:v[s] for k,v in raw.items()}) for p,s in zip(P,slices)]
    rec=[];ma=[]
    with ProcessPoolExecutor(max_workers=4) as pool,gzip.open(d/'chains.jsonl.gz','wt') as fh:
        for part,chains,mat in pool.map(worker,data):
            rec.extend(part);ma.extend(mat)
            for c in chains:fh.write(json.dumps(c,allow_nan=False,default=lambda a:a.tolist())+'\n')
    assert len(rec)==128
    tab(d/'records.csv',rec);tab(d/'matched.csv',ma);tab(d/'snr.csv',book)
    write_ok(d,source=source(),reference=sha(prev/'OK.json'),white=sha(d0/'OK.json'),nfe=bill,teacher=TEACHER,
             updates=0,checks=joint.sanity(),records=len(rec),parents=len(P),limits=[float(SIGMA_MIN),float(SIGMA_MAX)])
if __name__=='__main__':run(sys.argv[1])

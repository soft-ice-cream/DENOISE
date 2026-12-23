from whiteio import *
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
        for rep in range(2):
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
    raw={};log=[];bill=0
    keys=[(p['stratum'],p['draw'],c) for p in P for c in p['nodes']]
    with np.load(prev/'waves.npz') as a,torch.inference_mode():
        assert a['ids'].tolist()==[p['id'] for p in P]
        ix=a['offsets'];X=a['clean'].astype(float)
        assert len(X)==len(keys)==160
        for no,n in enumerate('DL',1):
            sig=cfg['psd'][n]['sigma'];assert sig==cfg['psd']['D']['sigma']
            for rep in range(2):
                label=n+str(rep)
                z=np.array([np.random.default_rng([272204,no,rep,*kk]).standard_normal(2048) for kk in keys])
                err=abs(X+ref.filt(z,np.sqrt(a[n+'k']))-a[label+'raw']).max()
                assert err<1.e-11
                y=X+sig*z
                pred=np.vstack([net.predict(y[j:j+32],sig) for j in range(0,len(y),32)]).astype('<f4')
                assert np.isfinite(pred).all() and pred.shape==y.shape
                bill+=len(y);raw[label+'raw']=y;raw[label+'P1']=pred
                # Exact reconstruction from immutable inputs, including channel order and drive.
                for i,p in enumerate(P):
                    s=slice(ix[i],ix[i+1]);c=z[s]
                    log.append(dict(id=p['id'],st=p['stratum'],stream=n,rep=rep,sd=sig,max_reconstruction=err,
                         power=np.mean(c*c),lag1=np.mean(c[:,1:]*c[:,:-1]),c01=np.mean(c[0]*c[1]),
                         snr_db=20*np.log10(np.linalg.norm(X[s])/np.linalg.norm(sig*c))))
    assert train.weight_hash(net)==TEACHER and bill==640
    np.savez_compressed(d/'white.npz',ids=np.array([p['id'] for p in P]),offsets=ix,sigma=sig,**raw)
    raw['clean']=X
    data=[(p,{k:v[ix[i]:ix[i+1]] for k,v in raw.items()}) for i,p in enumerate(P)]
    print('SIMO paired',tag,bill,flush=True)
    rec=[];ma=[]
    with ProcessPoolExecutor(max_workers=4) as pool,gzip.open(d/'chains.jsonl.gz','wt') as fh:
        for i,(part,chains,mat) in enumerate(pool.map(worker,data)):
            rec.extend(part);ma.extend(mat)
            for c in chains:fh.write(json.dumps(c,allow_nan=False,default=lambda a:a.tolist())+'\n')
    assert len(rec)==56*8
    tab(d/'records.csv',rec);tab(d/'matched.csv',ma);tab(d/'noise.csv',log)
    write_ok(d,source=source(),reference=sha(prev/'OK.json'),nfe=bill,teacher=TEACHER,updates=0,
             checks=joint.sanity(),records=len(rec),parents=len(P))
if __name__=='__main__':run(sys.argv[1])

from core import *
import torch
from teacher_p import load_model
from teacher_p_multistep import sampler
from teacher_p.model import _inference_context
ph,rd,ac,data=physics()
ds,real,fir=templates()
ledger=out/'NFE_LEDGER.jsonl'
def charge(tag,n):
    oldrows=[json.loads(x) for x in ledger.read_text().splitlines()] if ledger.exists() else []
    used=sum(r['n'] for r in oldrows if r['tag'].split('/')[0]==tag.split('/')[0])
    assert used+n<={'engineering':8192,'replay':2048,'dev':235072,'chain':4096}[tag.split('/')[0]],(tag,used,n)
    with ledger.open('a') as f:f.write(json.dumps(dict(tag=tag,n=int(n),time=time.time()))+'\n')
def innovation(idx,draw,seed):
    e=np.random.default_rng(np.random.SeedSequence([202601,int(idx),draw])).standard_normal((3,1,N),dtype=np.float32)
    return np.vstack([rng(*seed,draw).standard_normal((1,N),dtype=np.float32),e[:,0]])
def teacher(z,s):
    with _inference_context(model.templates.device):
        return model(torch.as_tensor(z,dtype=torch.float32,device='cuda'),torch.as_tensor(s[:,0],dtype=torch.float32,device='cuda'))[-1].cpu().numpy()
def four(y,s,d,idx,seeds,arm):
    logs=[];ans=[]
    for j in range(4):
        eps=np.stack([innovation(i,j,k) for i,k in zip(idx,seeds)],axis=1)
        ans.append(trajectory(y.astype(float),s[:,None].astype(float),d,eps,arm,teacher,logs))
    ans=np.mean(ans,axis=0,dtype=np.float64).astype('f4')
    assert np.isfinite(ans).all()
    return ans,np.mean(np.array(logs).reshape(4,4,len(y),5),axis=0).transpose(1,0,2)
def info_for(parent):
    force=ac.force_options(4.,parent['impulse'])['true']
    return ac.prepare(force['main'],force['pre'],4.,N,0.)
def engineer():
    checks={}
    for folder in [old,old/'predictions']:
        for f,h in read(folder/'SEAL.json')['files'].items():
            assert sha(folder/f)==h
    assert sha(repo/'teacher_p_multistep/sampler.py')=='b3b36eb9234a0469f6ed19d66172f75daeabb7d5dfd0fb706a594dd102584f28'
    law=ph.SOURCE.Law()
    data.rng=lambda module,split,purpose,index,replica=0:rng(4,data.USES[purpose],1,index,replica)
    *_,p=data.geometry('A3','engineering',dict(order=3,branch='global',draw=0,tier='test',spacing='natural'),law)
    for imp in (1.,-2.3):
        x=ac.response(p,imp,4.)
        info=info_for({'impulse':imp})
        h=rd.conform(x,info)
        fit=rd.complex_fit(h[info['mask']],p['fd'],-p['pole'].real,info)
        k=2j*p['pole'].imag*p['rx']
        assert max(fit[2],rel(k,fit[0]))<1e-8
        checks[str(imp)]=dict(FRF=fit[2],residue=rel(k,fit[0]),ode=rel(ac.independent_response(p,imp,4.),x),fp32=rel(x.astype('f4'),x))
    sd=np.array([.0029,.003,.015,.0151,.10,1,1.001],dtype='f4')
    obs=(x+sd[:,None]*rng(4,5).normal(size=(7,N))).astype('f4')
    charge('engineering/official',50)
    ref,nfe=zip(*(sampler.predict(model,y,s,rng_index=i,return_nfe=True) for i,(y,s) in enumerate(zip(obs,sd))))
    assert list(nfe)==[0,1,1,16,16,16,0]
    assert np.array_equal(np.array(ref)[[0,6]],obs[[0,6]])
    checks['nfe']=nfe
    def trial(arm,ids):
        charge('engineering/'+arm,len(ids)*16)
        est,_=four(obs[ids],sd[ids],np.ones((len(ids),1025)),ids,[(4,7,0,i,0) for i in ids],arm)
        return rel(est,np.array(ref)[ids])
    for arm in ['P4','W','R','C']:
        checks[arm]=trial(arm,[3,4,5])
        checks[arm+'_single']=[trial(arm,[i])[0] for i in (3,4,5)]
    edge=np.ones((1,1025));edge[0,:5]=[0,1,4,.01,.25]
    charge('engineering/edge',16)
    edgeout,_=four(obs[4:5],sd[4:5],edge,[4],[(4,7,0,4,0)],'C')
    checks['zero_bin']=abs(ft(edgeout.astype(float))[0,0]-ft(obs[4].astype(float))[0])
    save(out/'ENGINEERING.json',checks)
    print(checks)
    assert max(np.max(v) for k,v in checks.items() if k[0] in 'PWRC')<=1e-4 and checks['zero_bin']<1e-5
    for j,b in enumerate((10,5,15)):
        for color in ['colored','white']:
            path=out/f'replay_{b}_{color}.npz'
            if path.exists():continue
            rows=read(old/'RECORDS.json')
            ids=[i for i,row in enumerate(rows) if row['module']=='C1' and row['tier']=='colored' and row['snr']==b and row['condition'].startswith(color)]
            assert len(ids)==20
            o=np.load(old/'OBSERVATIONS.npz');hist=np.load(old/'predictions/WAVES.npz')
            y=o['raw'][ids];s=o['sigma'][ids]
            assert all(ph.digest(v)==rows[i]['raw_sha256'] for i,v in zip(ids,y))
            charge('replay/'+path.stem,17*len(ids))
            P1=np.vstack([model.predict(y[i:i+16],s[i:i+16]) for i in (0,16)])
            err=rel(P1,hist['wave'][1,ids])
            P4,calls=sampler.predict(model,y,s,rng_index=j,return_nfe=True)
            np.savez(path,ids=ids,P1=P1,P4=P4,err=err,calls=calls,raw=y)
            print(path.name,err.max(),calls.sum())
    assert max(np.load(p)['err'].max() for p in out.glob('replay_*.npz'))<2e-5
    save(out/'PASS.json',dict(checks=True,replay=120))
if __name__=='__main__':
    model=load_model('cuda')
    engineer()

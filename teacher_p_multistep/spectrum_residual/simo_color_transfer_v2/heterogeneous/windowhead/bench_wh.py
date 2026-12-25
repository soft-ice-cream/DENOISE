"""Generate matched observations, run many models from one frozen pass, retain scalar sufficient audits."""
from store_wh import *
from probe_wh import HeadProbe
from readout_wh import evaluate
import paired as p
import frame_pairs as fr
from fixture import power
from numpy.linalg import norm

def tx(x,b):return np.fft.rfft(x,axis=-1)[...,b]
def actual(G):
    _,v,B,_,truth=G
    m=len(truth);v=v[:m]
    return truth,(v[:,None,None]**2/(v[:,None,None]-v[:,None,None].conj()))*B[:m].transpose(0,2,1)
def profile(u,e,bins,K):
    w=u*u;tail=w[:,-205:].sum(1)/w.sum(1)
    kb=2*np.trace(K[bins].real,axis1=1,axis2=2).sum()
    kt=2*np.trace(K.real,axis1=1,axis2=2).sum()-np.trace(K[[0,-1]].real,axis1=1,axis2=2).sum()
    return dict(tail10=np.median(tail),t10=w[:,-205:].sum()/w.sum(),t25=w[:,-512:].sum()/w.sum(),
        fraction=power(u,bins)/w.sum(),nominal=10*np.log10(power(u,bins)/kb),full=10*np.log10(w.sum()/kt),
        actual=10*np.log10(power(u,bins)/power(e,bins)),actual_full=20*np.log10(norm(u)/norm(e)))
def controlled(x,bins,clip=True):
    B=np.zeros(1025,bool);B[bins]=True
    spec=np.fft.rfft(x)
    s=2*np.sum(abs(spec[...,B])**2,axis=(-2,-1))/2048
    o=np.sum(x*x,axis=(-2,-1))-s
    ratio=np.sqrt(.25*s/o)
    if clip:ratio=np.minimum(1.,ratio)
    spec[...,~B]*=ratio[...,None,None]
    c=np.fft.irfft(spec,n=2048)
    assert norm(tx(c,bins)-tx(x,bins))<1e-12*norm(tx(x,bins))
    return c
def ippt(i):
    key=p.ip.sf.CASES[i]
    reg=p.ip.take(key);force=p.load_forces(p.ip,key,reg)
    fd=p.resample(force,2048,axis=-1)
    prev=p.verify(p.site/f'T{i:02d}')
    assert prev['drive']==p.sha_bytes(fd) and prev['case']==key
    native=np.stack([a[1] for a in reg]).reshape(4,3,3,2048)
    return key,force,fd,native

class Study:
    def __init__(self,part,monitor):
        self.start=time.time()
        self.part=part
        self.out=D/part
        prep=verify(D/'whprep')
        self.archive=sha(D/'whprep/OK.json')
        for name,h in get(D/'whprep/sources.json')['files'].items():assert sha(repo/name)==h
        assert p.TEACHER==teacher and p.bsh==heads
        self.net,hs=p.models()
        self.tap=HeadProbe(self.net,hs,monitor)
        self.scores=[];self.modes=[];self.inputs=[];self.history=[];self.checks={}
    def progress(self,k):
        print('progress',self.part,k,len(self.scores),len(self.inputs),self.tap.count,round(time.time()-self.start,2),flush=True)
    def calc(self,tag,x,fd,idx,seed,truth=None,R=None,control=None,head=False,split=True,bins=p.bins):
        # x[drive,hit,channel,n]. Reference is used only in simulation of the input and for grading.
        sim=truth is not None;frame=tag['dataset']=='frame'
        nr=2 if sim else 3
        freqs=bins*(.25 if frame else 4.)
        tol=.50 if frame else 8
        detect=(lambda H:fr.stable(H.transpose(2,1,0),freqs)) if frame else p.detect
        F=tx(fd,bins);X=tx(x,bins)
        spec=p.ip.specs if split else ['W']
        bank={(db,s):{} for db in (0,5) for s in spec}
        for dr,row in enumerate(x):
            for h,u in enumerate(row[:nr]):
                meta=dict(tag,idx=idx,seed=seed,drive=dr,hit=h)
                obs=[]
                anchor=control[dr,h] if control is not None else u
                for db,sp in bank:
                    if frame:(y,K),record=fr.expose(anchor,bins,idx,h,db,sp,seed)
                    else:(y,K),_,record=p.ip.perturb(anchor,bins,idx,3*dr+h,sp,db,seed)
                    e=y-anchor
                    if control is not None:
                        y=u+e
                        assert norm(y-u-e)<1e-12*norm(e)
                    info=dict(meta,db=db,spectrum=sp,innovation=record['innovation'],sd=record['sd'],
                        K=record['K'],base=record['Y'],Y=p.sha_bytes(y),u=p.sha_bytes(u),noise=p.sha_bytes(e),
                        **profile(u,e,bins,K))
                    obs.append(((y,K),info))
                for a in range(0,len(obs),2 if frame else 8):
                    group=obs[a:a+(2 if frame else 8)]
                    jobs=[w for w,r0 in group]
                    # Interventions run only in white jobs. Zero vector applied to unaffected rows of a mixed batch.
                    xx=[u if r['spectrum']=='W' else np.zeros_like(u) for _,r in group] if head else None
                    outputs=self.tap.run(jobs,xx)
                    for (ans,extras),(_,r) in zip(outputs,group,strict=True):
                        if not split:
                            ans={k:v for k,v in ans.items() if k!='M'}
                        key=(r['db'],r['spectrum'])
                        self.inputs.append(dict(r,**extras,**{k:p.sha_bytes(y) for k,y in ans.items()}))
                        bank[key][dr,h]={k:tx(v,bins) for k,v in ans.items()}
        for (db,sp),w in bank.items():
            arms={k:np.stack([[w[j,h][k] for h in range(nr)] for j in range(len(x))]) for k in w[0,0]}
            scr,modes=evaluate(dict(tag,db=db,spectrum=sp),arms,F,X,truth,R,freqs,detect,tol,p.folds[:1] if sim else p.folds,split)
            self.scores.extend(scr);self.modes.extend(modes)
    def close(self,**meta):
        p.verify_net(self.net)
        for f,rows in [('scores',self.scores),('modes',self.modes),('inputs',self.inputs),('physics',self.history)]:
            if rows:table(self.out/(f+'.csv.gz'),rows)
        assert self.tap.count==sum(96 if q['dataset']=='frame' else 24 for q in self.inputs)
        assert all(not row['deficiency'] and row['f1'] is not None for row in self.scores)
        finish(self.out,history=self.archive,scores=len(self.scores),modes=len(self.modes),nfe=self.tap.count,
            extra_head_views=self.tap.per_only,inputs=len(self.inputs),errors=dict(self.tap.err),seconds=time.time()-self.start,**meta)
        self.progress('finished')

"""One frozen pass with branch-level counterfactuals. No force or reference fed to a model."""
from sealed import *
from probe_wh import roll
from probes_xh import Tap
from teacher_p.model import _add_band
import marginal_noise as mn
import torch
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

class Streams(Tap):
    def __init__(self,net,models):
        super().__init__(net,models,False)
        self.cost=Counter()
    @torch.inference_mode()
    def predict(self,y,s):
        # Observe the exact two first-convolution outputs of the unmodified forward.
        head=self.net.physical_input
        spectral=[];dictionary=[]
        def spec(layer,arg,out):spectral.append((arg[0],out))
        def dic(layer,arg,out):dictionary.append(out)
        hooks=[head.net[0].register_forward_hook(spec),head.extra.register_forward_hook(dic)]
        try:c,i,u=self.net.predict_stages(y,s).values()
        finally:
            for h in hooks:h.remove()
        assert len(c)==sum(len(a) for a,_ in spectral)
        t=dict(C=c,I=i,U=u,Z=y)
        self.cost['teacher']+=len(c)
        if self.white:
            pos=0
            out={k:[] for k in ('S','D','Z0','Dctx')}
            for (q,S),D in zip(spectral,dictionary,strict=True):
                part=slice(pos,pos+len(q));pos+=len(q)
                a=torch.tensor(c[part],dtype=torch.float32);v=torch.tensor(s[part],dtype=torch.float32)
                def tail(h):
                    z=head.net[1:](h)
                    return _add_band(a,v,torch.complex(z[:,0],z[:,1])).numpy()
                assert np.array_equal(tail(S+D),i[part])
                k=q.clone();k[:,:6].zero_()
                for key,x in zip(out,(S,D,torch.zeros_like(S),head.net[0](k)+D),strict=True):
                    out[key].append(tail(x))
            for name,r in out.items():t[name]=np.concatenate(r)
            self.cost['head_tail_recheck']+=len(c)
            self.cost['head_tail_ablations']+=4*len(c)
            self.cost['context_convolution']+=len(c)
        self.traces.append(t)
        return u
    def observe(self,y,b,s,d):
        t=self.traces[-1];assert np.array_equal(b,t['U'])
        for key,out in [('C','CC'),('I','IC'),('U','M')]:
            z=self.heads(y,t[key],s,d).astype('f4')
            self.cost['color_'+key]+=len(z)
            if self.white:assert np.array_equal(z,t[key])
            t[out]=z
        return t['M']
    def infer(self,bundle,white):
        self.white=white
        ans=self.apply(bundle)
        for (y,K),(f,views,odd) in zip(bundle,ans,strict=True):
            assert len(views)==4
            out=dict(Wjoint=mn.joint(y,K),MC=roll(odd['C'],views),MI=roll(odd['I'],views),MU=f['MU'],
                     M=f['M'],CC=roll(odd['CC'],views),IC=roll(odd['IC'],views))
            assert np.array_equal(roll(odd['M'],views),out['M'])
            if white:
                assert np.array_equal(out['MC'],out['CC']) and np.array_equal(out['MI'],out['IC'])
                assert np.array_equal(out['M'],out['MU'])
                for k in ['S','D','Z0','Dctx']:out[k]=roll(odd[k],views)
                err=norm(out['Z0']-out['MC'])/norm(out['MC'])
                self.err['both_zero']=max(err,self.err['both_zero'])
                assert err<1.e-5
            else:
                out['Transfer']=out['MC']+(out['M']-out['MU'])
            for k,z in out.items():assert z.shape==y.shape and np.isfinite(z).all(),k
            yield out
def work(job):
    no,suites=job;t0=time.time()
    net,head=p.models();probe=Streams(net,head)
    log=[];rows=[]
    for panel,uid,case,x,fd,truth in suites:
        bins=np.arange(8,321) if panel=='F' else p.bins
        for tag,j in jobs(panel,uid,case,x):
            targets=[];step=2 if panel=='F' else 8
            for start in range(0,len(j),step):
                sub=j[start:start+step]
                for pred,((y,k),m) in zip(probe.infer([t[0] for t in sub],tag['spectrum']=='W'),sub,strict=True):
                    if m['matched_arm']=='replay':
                        part=f'B{uid%4:02d}' if panel=='F' else f'A{(uid//8 if panel=="S" else uid):02d}'
                        old=indexed(part).loc[(uid,m['batch'],m['db'],m['spectrum'],m['drive'],m['hit'])]
                        assert old['Wjoint']==digest(pred['Wjoint'])
                        for arm in ('MC','MI','MU','M'):
                            m[arm+'_byte_equal']=int(digest(pred[arm])==old[arm])
                    m['nfe']=8*len(y)
                    for k,v in pred.items():m[k]=digest(v)
                    rows.append(m)
                    targets.append({k:tx(y0,bins) for k,y0 in pred.items()})
            data={k:np.stack([q[k] for q in targets]) for k in targets[0]}
            if tag['spectrum']=='W':
                for k in ('CC','IC','M'):data.pop(k)
            path=temp/(tag['group']+'.npz')
            np.savez(path,**data)
            log.append(dict(tag,length=len(targets),sha256=sha(path),bytes=path.stat().st_size,
                       banks=','.join(data),force=digest(fd),source=digest(x)))
        print('cached',no,panel,uid,probe.count,round(time.time()-t0),flush=True)
    p.verify_net(net)
    assert probe.count==probe.cost['teacher']==sum(x['nfe'] for x in rows)
    return rows,log,dict(unit=no,seconds=time.time()-t0,cost=dict(probe.cost),err=dict(probe.err))
def run():
    t0=time.time();dst=result/'hcinputs';temp.mkdir(exist_ok=False)
    source=audit();save(dst/'sources.json',source)
    pool=sources()
    # Validate all identities before any network call.
    counts=Counter();samples=Counter();groups=Counter()
    for jobs0 in pool:
        for panel,i,name,x,fd,G in jobs0:
            for tag,sub in jobs(panel,i,name,x):
                groups[panel]+=1;samples[panel]+=len(sub)
                counts[panel]+=sum(8*len(pair0[0]) for pair0,r in sub)
    assert dict(counts)==dict(T=20736,F=36864,S=9216)
    print('input verification passed',counts,samples,groups,flush=True)
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as e:
        stats=list(e.map(work,enumerate(pool)))
    rows=[x for arr,_,_ in stats for x in arr]
    cache=[x for _,arr,_ in stats for x in arr]
    assert sum(r['nfe'] for r in rows)==66816 and len(cache)==sum(groups.values())==len({z['group'] for z in cache})
    assert len(rows)==1632
    table(dst/'inputs.csv.gz',rows)
    csvfile(dst,'manifest',cache)
    c=sum((Counter(z['cost']) for _,_,z in stats),Counter())
    assert c['teacher']==66816
    finish(dst,['sealed.py','input_heads.py'],nfe=66816,workers=[q for a,b,q in stats],head_calls=dict(c),
           seconds=time.time()-t0,counts=dict(counts),samples=dict(samples),groups=dict(groups),
           cache_bytes=sum(x['bytes'] for x in cache))
if __name__=='__main__':run()

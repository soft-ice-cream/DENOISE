"""Paired multi-drive simulation and field injection. No modality labels in infer."""
from known_system import *
from stable_ties import stable_ties
from ippt_plscf import pair
from crio import rows,tab,sha,verify,TEACHER,write_ok
from adapter import models,verify_net,bsh,code,mech
from marginal_noise import adapt
import truss as ip
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from arrays import gztab
import sys
root=Path(__file__).resolve().parent
site=root/'artifacts'
arms=['raw','Wjoint','MU','M','shiftMU','shiftM']
folds=[(0,1,2),(1,2,0),(2,0,1)]
def detect(h):
    return stable_ties(h.transpose(2,1,0),hz)
def weighted(x,f,ids):
    rows0=list(ids)
    return np.sum(x[:,rows0]*f[:,rows0,None,:].conj(),axis=1)/np.sum(abs(f[:,rows0])**2,axis=1)[:,None,:]
def score(ref,pred):
    matching=pair(ref,pred,8);mm={}
    for i,j in matching.items():mm[i]=mac(ref[i]['shape'],pred[j]['shape'])
    yes={k for k,m in mm.items() if m>=.8}
    size=len(ref)+len(pred)
    def avg(a):return float(np.mean(a)) if len(a) else None
    hit=dict(R=len(ref),P=len(pred),J=len(yes),paired=len(matching),unmatched=len(pred)-len(matching),
             rejected=len(matching)-len(yes),miss=len(ref)-len(yes),
             f1=2*len(yes)/size if size else None,soft=2*sum(mm.values())/size if size else None,
             freq_f1=2*len(matching)/size if size else None,
             loss=(size-2*len(yes))/len(ref) if ref else None,
             df=avg([abs(ref[i]['f']-pred[j]['f']) for i,j in matching.items()]),
             dz=avg([abs(ref[i]['z']-pred[j]['z'])*100 for i,j in matching.items()]),
             shape=avg(list(mm.values())))
    if ref and 'weak' in ref[0]:
        hit.update(weak=sum(x['weak'] for x in ref),weak_joint=sum(ref[i]['weak'] for i in yes),
                   near_both=int(sum(ref[i]['near'] for i in yes)==2) if sum(x['near'] for x in ref) else None)
    return hit,matching,mm,yes
def reference_check(group,cell,case,F):
    G=structure(group,cell);meta,_,_,_,truth=G
    x,f,h,checks=response(F,G)
    spec=np.fft.rfft(f,axis=-1)[...,bins]
    clean=weighted(np.fft.rfft(x,axis=-1)[...,bins],spec,[0,1])
    hold=weighted(np.fft.rfft(x,axis=-1)[...,bins],spec,[2])
    k={'infinite':h,'short':clean,'held':hold}
    records=[]
    for name,z in k.items():
        v=detect(z)
        met=score(truth,v)[0]
        records.append(dict(meta,case=case,control=name,**met,gap_to_infinite=norm(z-h)/norm(h)))
    return (dict(meta,case=case,**checks),records,truth,x,f)
def infer(net,heads,x,idx,ref_peak,mapping,seed,imps,dataset):
    waves=defaultdict(dict)
    dig=[];cost=0
    for j,k in imps:
        key=3*j+k
        jobs=[];labels=[]
        move=ref_peak-mapping[j,k]
        for db in (0,5):
            for sp in ip.specs:
                job,_,r=ip.perturb(x[j,k],bins,idx,key,sp,db,seed)
                y,K=job
                labels.append(dict(dataset=dataset,identity=idx,drive=j,rep=k,db=db,spectrum=sp,
                        move=move,peak=mapping[j,k],**r))
                jobs.append(job)
        u,n=adapt(net,heads,jobs,.03)
        v,bill=adapt(net,heads,[(np.roll(y,move,axis=-1),K) for y,K in jobs],.03)
        cost+=n+bill
        for (y,K),a,b,d in zip(jobs,u,v,labels,strict=True):
            b={k:np.roll(z,-move,axis=-1) for k,z in b.items()}
            q=dict(raw=y,Wjoint=ip.joint(y,K),**a,shiftM=b['M'],shiftMU=b['MU'])
            if d['spectrum']=='W':
                assert np.array_equal(q['MU'],q['M']) and np.array_equal(q['shiftMU'],q['shiftM'])
            assert all(np.isfinite(r).all() for r in q.values())
            dig.append(dict(d,**{m:sha_bytes(z) for m,z in q.items()}))
            waves[d['db'],d['spectrum']][j,k]={m:np.fft.rfft(z,axis=-1)[:,bins] for m,z in q.items()}
    assert cost==len(imps)*8*48
    return waves,dig,cost
def evaluate(args):
    label,rows0,f,x,chosen,truth=args
    stats=[];detail=[];traces=[]
    for a,b,h in chosen:
        ids=[a,b]
        Hsame=weighted(x,f,ids)
        Href=weighted(x,f,[h])
        hold=detect(Href);pre=detect(Hsame)
        targets={'held':hold}
        if truth is not None:targets['physical']=truth
        dsets={};found={}
        for m in ['clean']+arms:
            if m=='clean':
                H=Hsame;est=pre
            else:
                raw=np.stack([[rows0[j,k][m] for k in ids] for j in range(4)])
                H=weighted(raw,f[:,ids],(0,1))
                est=detect(H)
            tag=dict(label,holdout=h,method=m)
            field=norm(H-Hsame)/norm(Hsame)
            for anchor,target in targets.items():
                metrics,index,macs,yes=score(target,est)
                entry=dict(tag,anchor=anchor,rel=field,held_frf=norm(H-Href)/norm(Href),digest=sha_bytes(H),**metrics)
                stats.append(entry)
                if anchor!='physical':continue
                found[m]=yes;dsets[m]=metrics
                for p,r in enumerate(truth):
                    z=est[index[p]] if p in index else None
                    detail.append(dict(tag,mode=p,fd=r['f'],zeta=r['z'],weak=r['weak'],level=r['db'],
                       observability=r['particip'],mixing=r['mixing'],near_mode=r['near'],tail=r['speed'],
                       paired=int(p in index),joint=int(p in yes),mac=macs.get(p),freq=z['f'] if z else None,
                       damping=z['z'] if z else None))
        if truth is not None:
            g={k:v['loss'] for k,v in dsets.items()}
            ctrl=g['clean'];noisy=g['raw']-ctrl;white=g['MU']-g['raw'];color=g['M']-g['MU']
            assert abs(ctrl+noisy+white+color-g['M'])<1e-12
            for x0,y in [('MU','raw'),('M','MU'),('M','Wjoint'),('shiftM','M'),('shiftMU','MU'),('shiftM','shiftMU')]:
                traces.append(dict(label,first=x0,second=y,control=ctrl,noise=noisy,white=white,spectral=color,L=g['M'],
                    win=len(found[x0]-found[y]),loss=len(found[y]-found[x0]),both=len(found[x0]&found[y]),
                    clean_win=len((found[x0]-found[y])&found['clean']),clean_loss=len((found[y]-found[x0])&found['clean'])))
    return stats,detail,traces
def run(tag):
    out=site/tag;group=int(tag[1:])
    finished=root.parent/'spatial'/'artifacts'/'vecclose'
    prior=verify(finished)
    assert prior['updates']==0 and prior['sample_equivalents']==147456
    case=ip.sf.CASES[group]
    reg=ip.take(case);F=load_forces(ip,case,reg)
    native=np.stack([a[1] for a in reg]).reshape(4,3,3,2048)
    fd=resample(F,2048,axis=-1)
    spec=np.fft.rfft(fd,axis=-1)[...,bins]
    mapping=np.argmax(abs(fd),axis=-1);assert np.all((mapping>=37)&(mapping<=38))
    ref_peak=int(np.argmax(abs(mech.acquisition()[7])))
    assert 0<=ref_peak<8
    records=[];controls=[];physics=[];sets=[];status=[];details=[];trace=[];bill=0
    print('Verifying measured drive, recurrence and poles before inference',case,flush=True)
    for cell in range(8):
        meta,ctrl,truth,x,f=reference_check(group,cell,case,F)
        assert np.allclose(f,fd,rtol=1.e-13,atol=1.e-13)
        physics.append(meta);controls+=ctrl
        label={k:meta[k] for k in ('id','cell','nmode','near','high','case')}
        sets.append((dict(label,dataset='sim'),17200+meta['id'],truth,x))
    sets.append((dict(id=group,cell=-1,nmode=None,near=None,high=None,case=case,dataset='field'),9100+group,None,native))
    tab(out/'physics.csv',physics);tab(out/'controls.csv',controls)
    print('Dynamic and short-window control complete',max(r['foh_time'] for r in physics),ref_peak,flush=True)
    net,heads=models()
    q=[]
    def done(a):
        s,d,t=a.result();status.extend(s);details.extend(d);trace.extend(t)
    with ProcessPoolExecutor(max_workers=2) as pool:
        for tag0,idx,truth,x in sets:
            imp=[(j,k) for j in range(4) for k in range(3 if truth is None else 2)]
            jobs,inputs,n=infer(net,heads,x,idx,ref_peak,mapping,277131 if truth is None else 277121,imp,tag0['dataset'])
            records.extend(inputs);bill+=n
            X=np.fft.rfft(x,axis=-1)[...,bins]
            for (db,sp),bank in jobs.items():
                q.append(pool.submit(evaluate,(dict(tag0,db=db,spectrum=sp),bank,spec,X,folds if truth is None else folds[:1],truth)))
                if len(q)>3:done(q.pop(0))
            print('Finished input',idx,bill,len(status),flush=True)
        for a in q:done(a)
    verify_net(net)
    assert len(records)==608 and len(status)==(8*8*2+8*3)*7 and len(trace)==8*8*6 and bill==29184
    assert len(details)==8*8*8*7
    tab(out/'scores.csv',status);tab(out/'changes.csv',trace)
    gztab(out/'modes.csv.gz',details);gztab(out/'identity.csv.gz',records)
    src=code('orientation.py','heterogeneous/fixture.py','heterogeneous/marginal_noise.py','heterogeneous/truss.py',
          'heterogeneous/structure_files.py','../../../scripts/ippt_plscf.py','../../../scripts/ippt_audit.py',
          'heterogeneous/spatial/stable_ties.py','heterogeneous/spatial/arrays.py',
          'heterogeneous/timing/paired.py','heterogeneous/timing/PROTOCOL.md','heterogeneous/timing/known_system.py')
    write_ok(out,teacher=TEACHER,bs=bsh,nfe=bill,updates=0,source=src,case=case,reference=ref_peak,
       previous=sha(finished/'OK.json'),count=len(status),inputs=len(records),drive=sha_bytes(fd),freq=bins.tolist())
if __name__=='__main__':run(sys.argv[1])

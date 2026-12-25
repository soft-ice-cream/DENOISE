"""Sealed two-hit comparison on matched new simulated parents and new low-SNR draws on the truss."""
from cross_validation import *
from marginal_noise import joint,adapt
from concurrent.futures import ProcessPoolExecutor
import time

def fft(z):return np.fft.rfft(z,axis=-1)[...,p.bins]
def main(part):
    t=time.time();i=int(part[1:]);case=p.ip.sf.CASES[i]
    out=D/part
    check=controls()
    reg=p.ip.take(case)
    F=p.load_forces(p.ip,case,reg)
    fd=p.resample(F,2048,axis=-1)
    spec=fft(fd)
    native=np.stack([a[1] for a in reg]).reshape(4,3,3,2048)
    old=p.verify(p.site/('T%02d'%i))
    assert old['drive']==p.sha_bytes(fd) and old['case']==case
    net,heads=p.models()
    results=[[],[],[],[]]
    identities=[];physics=[];counts=0
    queue=[]
    def drain():
        for rows,src in zip(results,queue.pop(0).result(),strict=True):rows.extend(src)
    with ProcessPoolExecutor(max_workers=2) as jobs:
        for j,b in enumerate('JLN'):
            for cell in ([-1,*range(8)] if j<2 else [-1]):
                real=cell==-1
                if real:
                    x=native;truth=R=None;idx=19100+100*j+i;seed=281331+200*j;uid=i
                else:
                    group=300+j*100+i;uid=48*j+8*i+cell
                    G=p.structure(group,cell);meta,v,coeff,vec,truth=G
                    x,f,Z,checks=p.response(F,G)
                    assert np.array_equal(f,fd)
                    m=len(truth)
                    R=(v[:m,None,None]**2/(v[:m,None,None]-v[:m,None,None].conj()))*coeff[:m].transpose(0,2,1)
                    physics.append(dict(uid=uid,group=group,case=case,**meta,**checks))
                    idx=27200+1000*j+8*i+cell;seed=281321+200*j
                tag=dict(case=case,uid=uid,batch=b,dataset='field' if real else 'sim',cell=cell)
                # Sim: keep third measurement completely out of estimators. Truss: rotate the holdout.
                nr=3 if real else 2
                bank={(db,sp):{} for db in (0,5) for sp in p.ip.specs}
                for dr in range(4):
                    for rep in range(nr):
                        feed=[];tags=[]
                        for db,sp in bank:
                            job,_,row=p.ip.perturb(x[dr,rep],p.bins,idx,3*dr+rep,sp,db,seed)
                            feed.append(job)
                            tags.append(dict(tag,identity=idx,drive=dr,rep=rep,db=db,spectrum=sp,**row))
                        estimate,n=adapt(net,heads,feed,.03)
                        counts+=n
                        for (y,K),raw,tg in zip(feed,estimate,tags,strict=True):
                            arms=dict(raw=y,Wjoint=joint(y,K),**raw)
                            if tg['spectrum']=='W':assert np.array_equal(arms['M'],arms['MU'])
                            identities.append(dict(tg,**{key:p.sha_bytes(z) for key,z in arms.items()}))
                            bank[tg['db'],tg['spectrum']][dr,rep]=dict(K=K[p.bins],**{key:fft(z) for key,z in arms.items()})
                for (db,sp),rows in bank.items():
                    Y={k:np.stack([[rows[d,r][k] for r in range(nr)] for d in range(4)]) for k in rows[0,0]}
                    queue.append(jobs.submit(evaluate,(dict(tag,db=db,spectrum=sp),Y,spec,fft(x),truth,R,
                                      p.hz,p.detect,8,p.folds if real else p.folds[:1])))
                    if len(queue)>3:drain()
                print('progress',part,idx,len(results[0]),counts,round(time.time()-t,2),flush=True)
    while queue:drain()
    p.verify_net(net)
    stats,singles,cat,modes=results
    assert len(stats)==(16+3*3)*8*4*3
    assert all(not r['defect'] for r in stats)
    assert len(identities)==(16*8+3*12)*8 and counts==len(identities)*24
    assert len(cat)==sum(r['P'] for r in stats if r['stage']=='base')
    assert len(modes)==sum(r['R'] for r in stats)
    assert all(r['drop']==0 and r['lost']==r['won']==0 for r in stats if r['stage']=='base')
    for k,rows in zip(('scores','single','pooled','modes','keys','systems'),[*results,identities,physics],strict=True):
        table(out/(k+'.csv.gz'),rows)
    finish(out,teacher=p.TEACHER,heads=p.bsh,case=case,force=p.sha_bytes(fd),controls=check,sensor=p.sha_bytes(native),
           inputs=len(identities),nfe=counts,rows=len(stats),seconds=time.time()-t)
if __name__=='__main__':main(sys.argv[1])

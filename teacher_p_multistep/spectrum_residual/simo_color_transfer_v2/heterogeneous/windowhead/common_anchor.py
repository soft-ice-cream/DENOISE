"""Post-audit on one arm only. Use the exact native reference, separate roundoff on either side."""
from bench_wh import *
from cross_validation import grade
from numpy.linalg import cond
from statistics_wh import load

def relative(a,b):return norm(a-b)/norm(b)
def raw_grid(q,rep,ref0,ref1,X0,X1,HR0,HR1,f,h,read):
    p0,p1=read(HR0),read(HR1)
    out=dict(q,holdout=h,ref_error=relative(X1,X0),obs_error=relative(HR1,HR0),R0=len(ref0),R1=len(ref1),
             P0=len(p0),P1=len(p1))
    for i,u in enumerate([ref0,ref1]):
        for j,v in enumerate([p0,p1]):
            met=grade(u,v,.5)[0]
            key=f'{i}{j}'
            for m in ['f1','J','paired','freq_f1','shape']:out[m+key]=met[m]
    rep.append(out)
def execute(part):
    t=time.time();i=int(part[1:])
    v=verify(D/f'B{i:02d}')
    assert v['cases']==4
    out=D/part;net,models=p.models();tap=HeadProbe(net,models,True)
    scores=[];paired=[];entries=[];checks=[];modes=[]
    bins=np.arange(8,321);f=.25*bins
    def fft(z):return tx(z,bins)
    def read(H):return fr.stable(H.transpose(2,1,0),f)
    for gid,state,pos,path,fh,signal,force in fr.read_source():
        if gid%4!=i:continue
        x=signal[None];fd=force[None]
        variant=controlled(x,bins)
        X=fft(x);Z=fft(variant);F=fft(fd)
        desc=dict(dataset='frame',uid=gid,case=state+f'_p{pos}',state=state,cell=pos,tail=-1,domain='band80')
        refs={}
        for h in range(3):
            r0,r1=p.weighted(X,F,[h]),p.weighted(Z,F,[h])
            refs[h]=read(r0),read(r1),r0,r1
        for j,b in enumerate('JLN'):
            idx=37100+100*j+gid;seed=281431+200*j
            bank={(db,s):[] for db in [0,5] for s in p.ip.specs}
            for h,u in enumerate(signal):
                base=[fr.expose(u,bins,idx,h,db,sp,seed) for db,sp in bank]
                for start in range(0,8,2):
                    ss=base[start:start+2]
                    jobs=[(variant[0,h]+(y-u),K) for (y,K),info in ss]
                    for (v,g),((y,K),info),(w,_) in zip(tap.run(jobs),ss,jobs,strict=True):
                        key=(info['db'],info['spectrum'])
                        assert relative(fft(y),fft(w))<1e-11
                        entries.append(dict(uid=gid,batch=b,hit=h,db=key[0],spectrum=key[1],Y=digest(w),K=digest(K),
                                           base=digest(y),**{m:digest(a) for m,a in v.items()}))
                        bank[key].append(dict(unchanged=fft(y),**{m:fft(a) for m,a in v.items()}))
            for (db,sp),items in bank.items():
                q=dict(desc,batch=b,db=db,spectrum=sp)
                waves={k:np.stack([u[k] for u in items])[None] for k in items[0]}
                canon=waves.pop('unchanged')
                # Same predictions, original two-arm scoring and corrected common measurement reference.
                archival,_=evaluate(q,waves,F,Z,None,None,f,read,.5,p.folds,True)
                checks+=archival
                for a,c,h in p.folds:
                    raw_grid(q,paired,*refs[h],p.weighted(canon,F,[a,c]),p.weighted(waves['raw'],F,[a,c]),f,h,read)
                waves['raw']=canon
                scr,mode=evaluate(q,waves,F,X,None,None,f,read,.5,p.folds,True)
                scores+=scr
                modes+=[r for r in mode if r['method'] in ('M','M_W','M_raw','MC','MI','Wjoint','raw')]
            print('completed',part,gid,b,len(scores),round(time.time()-t,1),flush=True)
    p.verify_net(net)
    assert len(entries)==576//2 and tap.count==27648 and len(scores)==3024
    assert max(max(r['ref_error'],r['obs_error']) for r in paired)<1e-11
    assert all(not r['deficiency'] for r in scores)
    conds=[]
    for order in range(8,41,2):
        z=np.exp(2j*np.pi*f[:,None]*(.5/(f[-1]+4))*np.arange(order+1))
        conds.append(cond(np.vstack([z.real,z.imag])))
    for k,u in [('scores',scores),('original_rule',checks),('inputs',entries),('roundoff',paired),('ref_modes',modes)]:
        table(out/(k+'.csv.gz'),u)
    finish(out,source=sha(D/f'B{i:02d}/OK.json'),inputs=len(entries),nfe=tap.count,orders=list(range(8,41,2)),
           real_basis_condition=conds,seconds=time.time()-t,errors=dict(tap.err))
if __name__=='__main__':execute(sys.argv[1])

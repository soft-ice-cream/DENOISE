"""Null controls on the white-spectrum raw and Wjoint inputs only, no network evaluation."""
from bench_wh import ippt,p,norm,tx,fr
import marginal_noise as mn
from cross_validation import grade
from statistics_wh import D,verify,sha,finish,pd,sys,np,csvout,load
from pathlib import Path
from functools import lru_cache

root=Path(__file__).resolve().parent
out=root/'out'

@lru_cache(None)
def basis(frame,n):
    f=np.arange(8,321)*.25 if frame else p.hz
    z=np.exp(2j*np.pi*f[:,None]*(.5/(f[-1]+4))*np.arange(n+1))
    x=np.vstack([z.real,z.imag])
    return z,np.linalg.qr(x,mode='reduced')[0],np.linalg.cond(x)

records=[];singular=[];reference=[];inputs=0

def readouts(h,t):
    frame=t['dataset']=='frame'
    def solve(H):
        return fr.stable(H.transpose(2,1,0),np.arange(8,321)*.25) if frame else p.detect(H)
    base=solve(h)
    # The same residualization and left side as ippt_plscf.poles(). Report, never change the solver.
    H=h.transpose(2,1,0)
    k,no,nr=H.shape
    for n in (range(8,41,2) if frame else range(4,17)):
        z,Q,c=basis(frame,n)
        row=[]
        for o in range(no):
            a=(z[:,:,None]*H[:,o,None,:]).reshape(k,-1)
            y=np.vstack([a.real,a.imag])
            row.append(y-Q@(Q.T@y))
        b=np.vstack(row)
        m=b[:,:-nr]
        v,_,rank,s=np.linalg.lstsq(m,-b[:,-nr:],rcond=1e-11)
        singular.append(dict(t,order=n,degree=n*nr,basis_cond=c,cond=s[0]/s[-1],cols=m.shape[1],rank=rank,
                         loss=m.shape[1]-rank,relative_min=s[-1]/s[0],residual=norm(m@v+b[:,-nr:])/norm(b[:,-nr:])))
    # Deterministic and signal-independent perturbation at most one float64 spacing per real component.
    a=np.arange(h.size).reshape(h.shape)
    tiny=np.nextafter(h.real,np.where(a%2,np.inf,-np.inf))+1j*np.nextafter(h.imag,np.where((a//2)%2,np.inf,-np.inf))
    assert tiny.shape==h.shape and norm(tiny-h)/norm(h)<5e-16
    back=solve(h[:,::-1,:].copy())
    back=[dict(v,shape=v['shape'][::-1]) for v in back]
    q={'same':base,'reverse':back,'ulp':solve(tiny)}
    return q,norm(tiny-h)/norm(h)

def compare(uid,name,frame,fd,x):
    global inputs
    data='frame' if frame else 'truss'
    part=f'B{uid%4:02d}' if frame else f'A{uid:02d}'
    verify(D/part)
    def panel(k):
        t=load(D/part,k)
        return t[(t.dataset==data)&(t.uid==uid)&(t.domain=='native')&(t.spectrum=='W')]
    orig=panel('scores').set_index(['db','batch','holdout','method'])
    known=panel('inputs').set_index(['db','batch','hit','drive'])
    bins=np.arange(8,321) if frame else p.bins
    tol=.5 if frame else 8
    X=tx(x,bins);F=tx(fd,bins)
    info=dict(dataset=data,uid=uid,case=name)
    anchors=[]
    for h in range(3):
        v=p.weighted(X,F,[h])
        tag=dict(info,holdout=h,method='ref',db=-1,batch='none')
        ref,err=readouts(v,tag);anchors.append(ref)
        for k,a in ref.items():
            if k!='same':
                score=grade(ref['same'],a,tol)[0]
                reference.append(dict(tag,op=k,relative=err if k=='ulp' else 0,**score))
    for j,b in enumerate('JLN'):
        idx=(37100 if frame else 19100)+100*j+uid
        seed=(281431 if frame else 281331)+200*j
        for db in [0,5]:
            bank={'raw':np.empty_like(x),'Wjoint':np.empty_like(x)}
            for i in range(len(x)):
                for h in range(3):
                    if frame:
                        (y,K),_=fr.expose(x[i,h],bins,idx,h,db,'W',seed)
                    else:
                        (y,K),_,_=p.ip.perturb(x[i,h],bins,idx,3*i+h,'W',db,seed)
                    u=known.loc[db,b,h,i]
                    assert p.sha_bytes(y)==u.Y and p.sha_bytes(K)==u.K
                    bank['raw'][i,h]=y
                    bank['Wjoint'][i,h]=mn.joint(y,K)
                    assert p.sha_bytes(bank['Wjoint'][i,h])==u.Wjoint
                    inputs+=1
            for method,val in bank.items():
                w=tx(val,bins)
                for a,c,h in p.folds:
                    tag=dict(info,db=db,batch=b,holdout=h,method=method)
                    ref=anchors[h]
                    trial,err=readouts(p.weighted(w,F,[a,c]),tag)
                    anchor=grade(ref['same'],trial['same'],tol)[0]
                    hist=orig.loc[db,b,h,method]
                    # Audit even if a hosted numerical backend differs. Never select a CPU using its score.
                    for k in ['reverse','ulp']:
                        for r,s in [(1,0),(0,1),(1,1)]:
                            sc=grade(ref[k if r else 'same'],trial[k if s else 'same'],tol)[0]
                            records.append(dict(tag,op=k,reference=r,measurement=s,relative=err if k=='ulp' else 0,
                                    anchor=anchor['f1'],archived=hist.f1,base_delta=anchor['f1']-hist.f1,
                                    dP=sc['P']-anchor['P'],dR=sc['R']-anchor['R'],dJ=sc['J']-anchor['J'],
                                    df1=sc['f1']-anchor['f1'],**sc))
    print('done',data,name,len(records),len(singular),flush=True)

def run():
    verify(D/'whrelease')
    for i in range(6):
        name,_,fd,x=ippt(i)
        compare(i,name,False,fd,x)
    for gid,state,pos,path,fh,x,fd in fr.read_source():
        compare(gid,state+f'_p{pos}',True,fd[None],x[None])
    assert inputs==432+288 and len(records)==(6+16)*2*3*2*3*6 and len(reference)==132
    r=pd.DataFrame(records);b=pd.DataFrame(singular);ref=pd.DataFrame(reference)
    for df,key in [(r,'pairs'),(b,'singular')]:
        df.to_csv(out/(key+'.csv.gz'),index=False,compression={'method':'gzip','mtime':0},float_format='%.13g')
    csvout(out,'anchors',ref)
    t=r.assign(changed=r.df1.abs()>1e-9,absdelta=r.df1.abs(),old=r.base_delta.abs()>1e-9,changedJ=r.dJ!=0,
               changedP=r.dP!=0,changedR=r.dR!=0)
    tab=pd.concat([t,t.assign(db=-1)]).groupby(['dataset','db','method','op','reference','measurement']).agg(
          n=('changed','size'),different=('changed','sum'),mean=('df1','mean'),absmean=('absdelta','mean'),
          maxabs=('absdelta','max'),new_j=('changedJ','sum'),new_p=('changedP','sum'),new_r=('changedR','sum'),
          old_diff=('old','sum'),maxrel=('relative','max')).reset_index()
    csvout(out,'effect',tab)
    b['dropped']=b.loss>0
    cur=pd.concat([b,b.assign(order=-1)])
    bb=cur.groupby(['dataset','method','order']).agg(n=('cond','size'),med=('cond','median'),worst=('cond','max'),
           rank_loss=('dropped','sum'),basis=('basis_cond','max'),drop_max=('loss','max'),resid=('residual','median'))
    csvout(out,'system',bb.reset_index())
    print(tab.query("db==-1 and reference==1 and measurement==1").to_string(index=False))
    print(bb.reset_index().query("order==-1").to_string(index=False))
    finish(out,nfe=0,registry=sha(D/'whrelease/OK.json'),program=sha(Path(__file__)),plan=sha(root/'PLAN.md'),
           observations=inputs,unique_controls=len(r)//6,conditions=len(b),references=len(reference)//2)
    verify(out)
if __name__=='__main__':run()

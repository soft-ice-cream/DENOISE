"""Observe the original solver without replacing any assignment, threshold or LSFD step."""
from book import *
from numpy.linalg import norm
from scipy.optimize import linear_sum_assignment
import ippt_plscf as alg
import chains
from mfscore import estimate_modes
from cross_validation import grade,err,solve
from edges import track

def signs(h):
    center=np.median(h)
    return float(np.median(abs(h-center)))

def details(series):
    runs,state,leaders=series
    by={};out=[]
    for j,r in enumerate(runs):
        fz=np.array([[v.imag/(2*np.pi),-v.real/abs(v)] for v,o in r])
        v,o=leaders[j]
        out.append(dict(id=j,hz=v.imag/(2*np.pi),damp=-v.real/abs(v),order=o,length=len(r),
                     state=state[j],jitter=signs(fz[:,0]),dz=signs(fz[:,1])))
        for (z,order),(f,d) in zip(r,fz):
            by.setdefault(order,[]).append(dict(f=f,z=d,id=j))
    for t in by.values():t.sort(key=lambda a:a['f'])
    return by,out

def trace(h,f,store=None,idx=None,verify=False):
    eig=alg.eigvals
    raw=[]
    def record(a):
        v=eig(a)
        raw.append(v.copy())
        return v
    if store is not None:alg.eigvals=record
    try:L,series=chains.trace(h,f,f[0]==2)
    finally:alg.eigvals=eig
    if store is not None:
        disk=np.concatenate(raw)
        store[idx]=disk
        if verify:
            for o,labels,nodes,edges in track(disk,f[0]==2):
                z=sorted([(v.imag/(2*np.pi),j) for j,r in enumerate(series[0]) for v,b in r if b==o])
                assert [(p[0],p[2]) for p in nodes]==z
    return L,series

def ancestry(A,B,lim,damping=True):
    a,x=A;b,y=B
    overlap=np.zeros((len(x),len(y)),int)
    for o in a.keys()&b.keys():
        for j,i in alg.pair(b[o],a[o],lim,damping).items():
            overlap[a[o][i]['id'],b[o][j]['id']]+=1
    I,J=linear_sum_assignment(-overlap)
    links={j:i for i,j in zip(I,J) if overlap[i,j]}
    out={}
    for j in range(len(y)):
        before=np.flatnonzero(overlap[:,j])
        i=links.get(j)
        split=any(np.count_nonzero(overlap[k,:])>1 for k in before)
        status='none' if not len(before) else 'ambiguous' if len(before)>1 or split or i is None else x[i]['state']
        out[j]=(status,i,'|'.join(f'{k}:{overlap[k,j]}' for k in before))
    return out

def local_stats(e):
    a=e.reshape(-1,e.shape[-1])
    out={}
    for k in [1,2,4]:
        x,y=a[:,:-k],a[:,k:]
        c=(x.conj()*y).sum(axis=0)
        d=norm(x)*norm(y)
        out['rho'+str(k)]=abs(c.sum())/d if d else np.nan
        out['arg'+str(k)]=np.angle(c.sum()) if abs(c.sum()) else np.nan
        if k==1:
            out['jump']=float(abs(np.angle(c))@abs(c)/abs(c).sum()) if abs(c).sum() else np.nan
            n=norm(x,axis=0)*norm(y,axis=0)
            out['coh']=np.mean(abs(c[n>0])/n[n>0]) if (n>0).any() else np.nan
    return out

class Fold:
    def __init__(self,tag,H,f,ref,X,F,book,store,smoke):
        self.H=H;self.f=f;self.ref=ref;self.X=X;self.F=F
        self.tag=tag;self.book=book;self.store=store;self.smoke=smoke
        self.tol=.5 if f[0]==2 else 8.
        self.prev={};self.models={};self.serial=0

    def evaluate(self,name,h,kind='end',alpha=1.,rep=-1,origin='raw',previous=None,detail=True):
        id0=f"{self.tag['case']}_{self.tag['holdout']}_{self.serial}"
        self.serial+=1
        tag=dict(self.tag,id=id0,method=name,arm=kind,alpha=alpha,rep=rep,origin=origin)
        L,S=trace(h,self.f,self.store if detail else None,id0,self.smoke)
        full,R,L=estimate_modes(L,self.f,h)
        desc=details(S)
        if detail:
            self.store[id0+'leaders']=np.array([[v['id'],v['hz'],v['damp'],v['order'],v['length'],['short','merged','kept'].index(v['state'])] for v in desc[1]],float)
        if name=='raw' and kind=='end':self.models['raw']=(L,desc)
        orig,base=self.models[origin]
        link=ancestry(base,desc,self.tol/2)
        if detail:
            freq=ancestry(base,desc,self.tol/2,False)
            last=ancestry(previous,desc,self.tol/2) if previous is not None else link
        paired=alg.pair(orig,L,self.tol)
        new=set(range(len(L)))-set(paired.values())
        # Lock all nomination and fitting steps before using reference or held-out data.
        z,ix,mm,yes=grade(self.ref,L,self.tol)
        inv={j:i for i,j in ix.items()}
        extra=new-set(inv)
        src=[link[L[j]['chain']][0] for j in extra]
        states=[s['state'] for s in desc[1]]
        e=h-self.H[origin]
        row=dict(tag,P=len(L),J=len(yes),nref=len(self.ref),unmatched=z['unmatched'],rejected=z['rejected'],
            f1=z['f1'],held=err(full*self.F,self.X),add=len(new),remove=len(orig)-len(paired),
            extra=len(extra),seeds=src.count('short'),merged=src.count('merged'),none=src.count('none'),
            ambiguous=src.count('ambiguous'),kept=src.count('kept'),short=states.count('short'),
            swap=int(len(L)==len(orig) and len(new)>0),nchains=len(states),rel=norm(e)/norm(self.H[origin]),
            weak=sum(int(self.ref[i].get('weak',0)) for i in yes),**local_stats(e),
            **{'base_'+k:v for k,v in local_stats(self.H[origin]).items()})
        self.book['counts'].append(row)
        if kind=='end':self.models[name]=(L,desc)
        if detail:
            tag2=dict(self.tag)
            for j,m in enumerate(L):
                k=m['chain'];d=desc[1][k];i=inv.get(j)
                pos=np.argmin([abs(v['f']-m['f']) for v in self.ref]) if self.ref else None
                close=self.ref[pos] if pos is not None else None
                df=abs(close['f']-m['f']) if close else np.nan
                units=df/(close['z']*close.get('fn',close['f'])) if close and close['z']>0 else np.nan
                loc=abs(self.f-m['f'])<=self.tol
                audit=dict()
                if kind in ('end','dose') and name in ('MC','Tune0','Tune1','raw','Wjoint','A0','A1'):
                    minus,_,defect=solve(h,self.f,L[:j]+L[j+1:])
                    assert defect==0
                    changes=(abs(minus*self.F-self.X)**2-abs(full*self.F-self.X)**2)/norm(self.X)**2
                    audit=dict(delta=changes.sum(),local=changes[...,loc].sum())
                self.book['lineage'].append(dict(tag2,**d,j=j,chain=k,trace_id=id0,
                    parent=link[k][1],status=link[k][0],edges=link[k][2],freq_only=freq[k][0],
                    prev_state=last[k][0],prev_id=last[k][1],prev_edges=last[k][2],
                    added=int(j in new),ref=i,assigned=int(i is not None),joint=int(i in yes),mac=mm.get(i),
                    df=df,grid=df*2/self.tol,width=units,edge=int(min(m['f']-self.f[0],self.f[-1]-m['f'])<=self.tol),
                    overlap=sum(abs(v['f']-m['f'])<=self.tol for v in self.ref),res=norm(R[j]),
                    **audit,**local_stats(e[...,loc])))
        return desc,row

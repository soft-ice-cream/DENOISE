"""Reconstruct filter decisions and all admissible cross-order edges from complex eigenvalues."""
import numpy as np
from scipy.optimize import linear_sum_assignment

def track(disk,frame):
    seq,lim=(range(8,41,2),.25) if frame else (range(16,65,4),4)
    f0,f1=(2,80) if frame else (160,1200)
    dt=.5/(f1+4)
    steps=[];prior=[];off=0;nc=0
    for o in seq:
        raw=disk[off:off+o]
        off+=o
        z=np.full(len(raw),complex(np.nan,np.nan))
        pos=(raw.imag>0)&(abs(raw)<1)
        z[pos]=np.log(raw[pos])/dt
        f=z.imag/(2*np.pi)
        damp=-z.real/abs(z)
        labels=np.select([raw.imag<=0,abs(raw)>=1,f<f0,f>f1,damp>=.12],['side','outside','low','high','damping'],'keep')
        ok=np.where(labels=='keep')[0]
        now=ok[np.argsort(f[ok])]
        nodes=[(f[i],damp[i]) for i in now]
        links=[];prev={}
        if prior and nodes:
            a=np.array(nodes)
            df=abs(a[:,None,0]-np.array([p[0] for p in prior]))
            margin=np.maximum(.005,.3*a[:,None,1])-abs(a[:,None,1]-np.array([p[1] for p in prior]))
            feasible=(df<=lim)&(margin>=0)
            ii,jj=linear_sum_assignment(np.where(feasible,df,1e6))
            prev={i:j for i,j in zip(ii,jj) if feasible[i,j]}
            links=[(int(i),int(j),lim-df[i,j],margin[i,j],prev.get(i)==j) for i,j in zip(*np.where(feasible))]
        current=[]
        for i,(hz,zeta) in enumerate(nodes):
            if i in prev:chain=prior[prev[i]][2]
            else:chain=nc;nc+=1
            current.append((hz,zeta,chain))
        steps.append((o,labels,current,links))
        prior=current
    assert len(disk)==off
    return steps

if __name__=='__main__':
    import sys
    with np.load(sys.argv[1],allow_pickle=False) as archive:
        for order,labels,nodes,links in track(archive[sys.argv[2]],sys.argv[3]=='F'):
            print(order,labels,nodes,links)

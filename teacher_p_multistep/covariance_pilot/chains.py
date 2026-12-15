from core import *
import pilot_teacher as p
from pilot_teacher import ds,real,charge
from run_dev import parents,record
def ess(x):
    y=x-x.mean()
    c=np.correlate(y,y,'full')[len(x)-1:]
    if c[0]==0:return [None,None]
    r=c/c[0]
    k=next((j for j in range(1,len(x)) if r[j]<=0),len(x))
    return [r[1],len(x)/(1+2*r[1:k].sum())]
def run():
    p.model=p.load_model('cuda')
    results=[];archive={}
    for name in ['D-PSD','L-PSD']:
        d=ds[name]
        sigma=read(out/'protocol.json')['fixed_sigma']
        tau=np.sqrt(d.min())*sigma
        eig=np.sqrt(np.maximum(0,sigma**2*d-tau**2))
        if not .003<=tau<=1:continue
        ids=[k for k,m in parents.items() if m['st']<5 and m['draw']<2]
        Y=np.repeat(np.stack([record(i,0,name,'fixed')[2] for i in ids]),4,0).astype(float)
        streams=[rng(1,8,parents[i]['st'],parents[i]['draw'],0,100*(list(ds).index(name)+1)+k) for i in ids for k in range(4)]
        def sample():return np.stack([a.normal(size=N) for a in streams])
        def L(w):return inv(ft(w)*eig)
        h=.5/(1+(eig.max()/tau)**2)/np.tile([1,1,2,2],len(ids))[:,None]
        w=sample();draws=[]
        charge('chain/'+name,len(ids)*4*64)
        for it in range(64):
            z=Y-L(w)
            D=p.teacher(z,np.full((len(w),1),tau)).astype(float)
            grad=-w-L((D-z)/tau**2)
            assert np.isfinite(grad).all()
            w+=h*grad+np.sqrt(2*h)*sample()
            draws.append(D)
        arr=np.asarray(draws).reshape(64,len(ids),4,N)
        archive[name]=arr.astype('f4')
        for pid,vals in zip(ids,arr[32:].transpose(1,2,0,3)):
            v=vals.mean(1)
            F=ft(vals)
            stats={}
            for a,b in [(0,10),(10,100),(100,160),(160,221)]:
                band=(freq>=a)&(freq<b)
                stats[str(a)]=[ess(x) for x in rms(F[:,:,band])]
            results.append(dict(pid=pid,spec=name,tau=tau,step_h=h[0,0],steps_rel=rel(v[:2].mean(0),v[2:].mean(0)),
                chains_rel=[rel(v[0],v[1]),rel(v[2],v[3])],lag1_ess=stats))
    np.savez(out/'P4_S_LOCAL.npz',**archive)
    save(out/'P4_S_DIAGNOSTICS.json',results)
if __name__=='__main__':run()

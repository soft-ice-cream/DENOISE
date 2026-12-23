from simio import *
import sys,reader as rd,mechanical as mech,joint
from concurrent.futures import ProcessPoolExecutor
def worker(item):
    p,a=item
    info=rd.setup(*(u*p['impulse'] for u in mech.acquisition()[7:9]))
    mask=info['mask'];t=a['clean'].astype(float)
    def frf(x):return np.stack([rd.conform(c,info) for c in x])
    T=frf(t);rec=[];chains=[];matches=[]
    def assess(y,n,rep,method):
        h=frf(y);H=h[:,mask]
        row=dict(id=p['id'],st=p['stratum'],order=p['order'],spectrum=n,rep=rep,method=method,
          mse=np.mean((y-t)**2),frf=mech.relative(H,T[:,mask]))
        def score(q,rule):
            single=rule=='SISO'
            assert all(np.isfinite([c['fd'],c['score'],c['alpha']]).all() for c in q)
            z,links,goals,use=rd.score_modes(p,q,mask,'full',rd.HISTORICAL_CUT)
            z.update(f1=2*z['hits']/(z['n_eligible']+z['reported']),
                targets='|'.join(map(str,sorted(k for k,_ in links))),nullwin=int(z['extra_near_removed']>0))
            m=0
            for i,j in links:
                mac=None
                if not single:
                    v=q[j]['shape_re']+1j*q[j]['shape_im'];u=np.asarray(p['shape'][i])
                    mac=float(abs(np.vdot(u,v))**2/max(np.vdot(u,u)*np.vdot(v,v).real,1e-250))
                    assert 0<=mac<=1+1.e-10
                    m+=int(mac>=.8)
                matches.append(dict(row,rule=rule,mode=i,chain=j,mac=mac,df=abs(q[j]['fd']-p['fd_hz'][i]),
                    dzpp=100*abs(q[j]['zeta']-p['zeta'][i])))
            if not single:z.update(mac80=m,shape_f1=2*m/(z['n_eligible']+z['reported']))
            rec.append(dict(row,rule=rule,**z))
            chains.append(dict(row,rule=rule,q=q,selected=use,pairs=links))
        for r in (['R00'] if n=='none' else arm):
            k={'R00':lambda:np.ones(H.shape),'WK':lambda:np.broadcast_to(a[n+'k'][mask],H.shape),
                'WE':lambda:a[n+'hat'][:,mask]}[r]()
            W=joint.weights(info,k)
            score(joint.detect(H,W,info),r)
            if r=='WE':score(rd.detect(h[0],dict(info,w=W[0]/mech.rms(W[0])))[0],'SISO')
    assess(t,'none',0,'clean')
    for n in 'DL':
        for rep in range(2):
            for method in ('raw','P1'):assess(a[n+str(rep)+method].astype(float),n,rep,method)
    return rec,chains,matches
def run(tag):
    d=dest(tag);f=read(d/'frozen.json')
    assert f['waves']==sha(d/'waves.npz') and f['parents']==sha(d/'parents.json') and f['source']==source()
    P=read(d/'parents.json');test=joint.sanity()
    with np.load(d/'waves.npz') as z:a={k:z[k] for k in z.files}
    assert a['ids'].tolist()==[p['id'] for p in P]
    data=[]
    for i,p in enumerate(P):
        l,r=a['offsets'][i:i+2]
        data.append((p,{k:(v if k in ['Dk','Lk'] else v[l:r]) for k,v in a.items() if v.ndim==2 or k in ['Dk','Lk']}))
    rec=[];ma=[]
    with ProcessPoolExecutor(max_workers=4) as pool,gzip.open(d/'chains.jsonl.gz','wt') as fh:
        for i,(part,chains,mat) in enumerate(pool.map(worker,data)):
            rec.extend(part);ma.extend(mat)
            for c in chains:fh.write(json.dumps(c,allow_nan=False,default=lambda a:a.tolist())+'\n')
            if i%8==7:print(tag,i+1,len(rec),flush=True)
    assert len(rec)==56*33
    tab(d/'records.csv',rec);tab(d/'matched.csv',ma)
    write_ok(d,source=source(),nfe=f['nfe'],updates=0,checks=test,records=len(rec),parents=len(P))
if __name__=='__main__':run(sys.argv[1])

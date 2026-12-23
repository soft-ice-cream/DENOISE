"""Post-hoc orthogonal error accounting. No net, covariance fitting, tuning or new samples."""
from shared import *
from collections import defaultdict
dst=out/'span'
wet=root.parent/'white_error_transfer_v1/artifacts'
xx=root.parent/'train_v2/artifacts/fit/verified.npy'
anchor=verify(out/'anchor')
assert sha(xx)==read(out/'AD0/OK.json')['train_file']
_,s,V=np.linalg.svd(np.load(xx).astype(float)/np.sqrt(512.),full_matrices=False)
assert np.max(abs(V@V.T-np.eye(len(V))))<1.e-10
data=[];close=0.;bound=0.
sq=lambda z:np.mean(z*z,axis=1)
for n in 'DL':
    for rep in range(4):
        tag=n+str(rep);d=out/('A'+tag);orig=wet/tag
        ok=verify(d)
        assert sha(d/'OK.json')==anchor['source']['A'+tag] and sha(orig/'OK.json')==ok['src']
        assert sha(orig/'waves.npz')==read(orig/'OK.json')['files']['waves.npz']
        with np.load(orig/'waves.npz') as u,np.load(d/'predictions.npz') as a:
            target=u['oracle'].astype(float)
            for r,methods in [(128,['Lin128','GP128_8']),(256,['Lin256','GP256_8','GP256_center','Floor256_8','P1','LMMSE','AS0','BS0']),(512,['LinAll'])]:
                Q=V[:r]
                proj=lambda z:(z@Q.T)@Q
                floor=sq(target-proj(target))
                for k in methods:
                    x=(a[k] if k in a else u[k]).astype(float)
                    err=x-target
                    parallel=proj(err)
                    inside=sq(parallel);outside=sq(err-parallel);total=sq(err)
                    close=max(close,float(np.max(abs(inside+outside-total))))
                    if k.startswith('Lin'):
                        bound=max(bound,float(np.max(abs(floor-outside))))
                    for i in range(len(x)):
                        data.append(dict(n=n,rep=rep,i=i,block=i//2,rank=r,method=k,distance=total[i],inside=inside[i],outside=outside[i],span_only_floor=floor[i]))
assert max(close,bound)<1.e-10
tab(dst/'by_record.csv',data)
M=matrix(4,271902);result=[]
for noise in ['DL','D','L']:
    pool=defaultdict(list)
    for u in data:
        if u['n'] in noise:pool[u['rank'],u['method']].append(u)
    for (r,k),rows1 in pool.items():
        row=dict(noise=noise,rank=r,method=k)
        ids=np.array([q['block'] for q in rows1]);counts=np.bincount(ids)
        assert len(counts)==16 and counts.min()==counts.max()
        for label in ['inside','outside','distance','span_only_floor']:
            v=np.bincount(ids,weights=[q[label] for q in rows1])/counts
            add(row,label,interval(v,M))
        base=next(t for t in read(out/'anchor/brief.json')['metrics'] if t['method']==k and t['n']==noise)
        assert abs(row['distance']-base['distance'])<1.e-10
        row['outside_fraction']=row['outside']/row['distance']
        result.append(row)
tab(dst/'summary.csv',result)
done(dst,script=sha(Path(__file__)),source=sha(out/'anchor/OK.json'),closure=close,bound_check=bound,nfe=0,updates=0)
print('part complete',close,bound)

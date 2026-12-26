"""Within-fold transition-band coverage for every changed and unchanged center."""
from book import *

def coverage(path,g):
    tables=[]
    f=np.arange(2,80.01,.25) if g.panel.iat[0]=='F' else np.arange(160,1201,4)
    tol=2*(f[1]-f[0])
    with np.load(path/'roots.npz') as z:
        for (case,h),t in g.groupby(['case','holdout']):
            arr=z[f'{case}_gate']
            ids=[i for i in range(arr.shape[2]) if i!=h]
            assert len(ids)==2
            s,b=arr[0][:,ids],arr[1][:,ids]
            transition=(s>12)&(s<20)
            lo=np.searchsorted(f,t.hz-tol)
            hi=np.searchsorted(f,t.hz+tol,side='right')
            block=t.copy()
            block['coverage']=transition.mean()
            db=abs(np.diff(b,axis=-1)).mean(axis=(0,1))
            cs=np.r_[0,db.cumsum()]
            block['adjacent']=(cs[hi-1]-cs[lo])/(hi-lo-1)
            block['excess']=block.exposure-block.coverage
            tables.append(block)
    return pd.concat(tables)

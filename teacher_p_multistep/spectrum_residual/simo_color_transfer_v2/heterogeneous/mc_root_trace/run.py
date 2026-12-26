"""One immutable input scan, two independent archive computations and no model imports."""
from records import *
from cross import field_one,bounds,patterns
from trajectory import trace_one,match,margins,ORD,DT,diagram
from concurrent.futures import ProcessPoolExecutor,as_completed
from itertools import product
import traceback

def test():
    assert pair([],[],8)=={} and pair([0],[8],8)=={0:0} and not pair([0],[8.01],8)
    assert margins(1j)[2].startswith('outside') and margins(0j)[2]=='side'
    empty=diagram(np.zeros(sum(ORD),complex))
    assert not empty['kept']
    x=np.array([.5+.2j,.6+.2j,.8+.1j])
    assert match(x,x[::-1])[2].all()
    assert not match(x,np.conj(x))[2].any()
    assert not match(x,np.array([x[0],x[0],x[1]]))[2][0]
    assert not match(x,x+.055j)[2][0]
    # Endpoints taken alone can connect different indices than composed near-neighbor steps.
    a=np.array([.1+.2j,.3+.2j]);b=a+.065;c=b+.065
    assert match(a,b)[2].all() and match(b,c)[2].all() and not match(a,c)[2].all()
    for m,n in product(range(4),repeat=2):
        for j,k in product(range(m+1),range(n+1)):
            for s in range(min(m,n)+1):
                sol=[list(zip(x[:s],y[:s])) for x in product([0,1],repeat=m) for y in product([0,1],repeat=n) if sum(x)==j and sum(y)==k]
                for a in [0,1]:
                    r=bounds(a,m,n,j,k,s)
                    for label,bits in patterns(a).items():
                        u=[v.count(bits) for v in sol]
                        assert min(u)==r[label+'_lo'] and max(u)==r[label+'_hi']
    print('::notice::Passed roots, interval boundaries, permutation and exhaustive small tables')

def anchors(keys):
    # Historical anchor checks before evaluating new associations.
    x=[]
    for v in keys:
        if not v['part'].startswith('Q'):continue
        p=A/'artifacts'/v['part']/str(v['uid'])
        rows=csv(p,'counts');g=rows[(rows.arm=='dose')&(rows.alpha==.01)]
        u=csv(p,'lineage')
        x.append(u[u.added.eq(1)&u.assigned.eq(0)].merge(g[['id','method']],left_on='trace_id',right_on='id'))
    e=pd.concat(x)
    for name,old in [('MC',[72,4,12,56,48]),('Tune',[126,32,31,63,60])]:
        t=e[e.method.str.startswith(name)]
        assert [len(t),*(sum(t.status==k) for k in ['short','ambiguous','none']),sum(t.status.eq('none')&t.freq_only.eq('none'))]==old
    print('::notice::Confirmed historical 72 and 126, including 56 and 63 without matched predecessors')

def main():
    D.mkdir()
    test()
    keys=inputs()
    anchors(keys)
    failures=[]
    with ProcessPoolExecutor(4) as pool:
        jobs={pool.submit(trace_one if k['part'].startswith('Q') else field_one,k):k for k in keys}
        for future in as_completed(jobs):
            k=jobs[future]
            try:
                out=future.result()
                labels=['events','members','cases'] if k['part'].startswith('Q') else ['reference','bounds','groups','effects','missing']
                root=D/k['part']/str(k['uid'])
                root.mkdir(parents=True)
                for label,v in zip(labels,out,strict=True):
                    if v:save(str(root/label),v)
                print(k['part'],k['uid'],[len(y) for y in out],flush=True)
            except Exception as ex:
                if len(failures)<3:
                    msg=str(ex.__cause__ or traceback.format_exc()).replace('\n',' / ')[-900:]
                    print(f"::error::{k['part']} {k['uid']} {msg}",flush=True)
                failures.append(k['uid'])
    assert not failures,failures[:10]
if __name__=='__main__':main()

"""Read-only reconciliation of hashed shards with the four decision rows.
No new inference, identification, window selection or LSFD fits.
"""
import sys
from vcommon import (RUN, RES, PIN, BOUNDARY, require, require_pass, sha, save, read, work,
                     gate, rows, digest)
from d431 import (A4, FIT, TESTS, R4, INPUTS, PAIR, IA, IS, IT, IH, pool_map, fingerprint)
from edge_stats import GATES, METHODS, BASES, FIDX, EDGE, inputs, windows, validate_fit_archive
from geometry import phys
import numpy as np
import eth_ref_check as ref
import eth_score

CANDIDATE='B11.s0'


def sample(args):
    i,s,group_values=args
    key=f'T{i:02}_{INPUTS[s]}'
    refs=windows(i)[1]
    data=inputs(i,s)
    q=(i-1)*6+s
    rng=np.random.default_rng(298021+q)
    edge=int(rng.integers(1680))
    a,small,big,h=EDGE[edge]
    require(small in PAIR[big] and set(PAIR[big]).isdisjoint(A4[a]) and
            h not in A4[a] and h not in PAIR[big],key)
    max_error=0.
    paired_ids=[]
    ref.CALLS.clear()
    for j,name in enumerate(R4):
        r=refs[j][a]
        with np.load(work()/'fixed'/f'{key}_{name}.npz',allow_pickle=False) as z:
            v=z['root_fit'][a,:len(r)]
            require(np.allclose(v+ref.WINDOWS['exp20'],phys(r),rtol=0,atol=1.e-10),'mapped roots')
            fids=z['fit_ids'][a]
            require(len(set(fids))==18 and all(set(FIT[idx][1]).isdisjoint(A4[a])
                    for idx in fids),'fixed provenance')
            require(all(len(FIT[idx][1])==1 or FIT[idx][0]=='Raw' for idx in fids),'fixed pair')
        for g,gn in enumerate(GATES):
            with np.load(work()/'free'/f'{key}_{gn}_{name}.npz',allow_pickle=False) as z:
                require(np.array_equal(z['edge'],EDGE),key)
                pos=z['root_pos']
                tab={m:z[m] for m in ('f1','J','U','rejected','loh')}
                for m in (CANDIDATE,*BASES):
                    k=FIDX[m][edge]
                    ref_ids=pos[a,k,:len(r)]
                    p=data['modes'][g][k]
                    expected=ref.pair(r,p,2*ref.DF)
                    actual={j:int(z) for j,z in enumerate(ref_ids) if z>=0}
                    require(expected==actual,('mapping',key,m,j,g))
                    paired_ids.append((j,gn,m,int(k),ref_ids.tolist()))
                    if not r:continue
                    metrics,_,_=eth_score.metric(r,p,data['fit'][g,k],data['held'][[h]])
                    for col,src in tab.items():
                        err=abs(metrics[col]-src[METHODS.index(m),edge])
                        require(err<1e-10,('raw edge',key,gn,m,col,err))
                        max_error=max(max_error,err)
                # An independent plain mean is valid for the full primary 280 x 6 only.
                if j==0:
                    for m in METHODS:
                        for metric,v in tab.items():
                            values=v[METHODS.index(m)]
                            if np.isfinite(values).all():
                                expected=group_values[str(gn),m,metric]
                                err=abs(float(np.mean(values))-expected)
                                require(err<1e-10,('published group',key,m,gn,metric,err))
                                max_error=max(max_error,err)
    require(not ref.CALLS,'audit fit calls')
    return dict(key=key,edge=edge,pairing_hash=fingerprint(paired_ids),checks=len(paired_ids),
                maximum=max_error)


def main():
    require_pass(RES/'aggregate.json')
    refs=validate_fit_archive()
    ix={}
    for gn in GATES:
        table=rows(RES/f'groups_gate{gn}.csv')
        for row in table:
            group=ix.setdefault((int(row['test']),row['exposure']),{})
            for m in ('f1','J','U','rejected','loh'):
                group[str(gn),row['method'],m]=float(row[m]) if row[m] else None
    jobs=[(i,s,ix[i,e]) for i in TESTS for s,e in enumerate(INPUTS)]
    results=sorted(pool_map(sample,jobs,int(sys.argv[1]),'audit',16),key=lambda t:t['key'])
    require(len({z['key'] for z in results})==192 and sum(r['checks'] for r in results)==3840,
            'reconciliation coverage')
    path=work()/'reduction'/'sampled_identity.json'
    save(path,results)
    save(RES/'atomic_audit.json',dict(**BOUNDARY,passed=True,plan=PIN,seed_base=298021,
        source=refs,sample=sha(path),pLSCF=0,LSFD=0,model_calls=0,shards=len(results),
        vector_max_abs=max(z['maximum'] for z in results),pairing_checks=sum(z['checks'] for z in results),
        note='One deterministic nested edge per Test and stream, two gates and two R4s, '
             'five methods. All eligible primary group score means compared to the stored edge bank.'))
    print('Read-only sample verified',len(results),flush=True)


if __name__=='__main__':
    gate('V1.reconciliation',main)

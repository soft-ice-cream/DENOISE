"""Same CPU, same waveform comparison of the historical inference wrapper and the new batched wrapper.
No additional parents, no labels or pole calculations. This runs after the blinded benchmark.
"""
from mfmodel import *
from input_heads import Streams
import pandas as pd
import platform
def run():
    dest=ROOT/sys.argv[1]
    cpu()
    net,old=frozen()
    prev=Streams(net,old)
    verify_net(net)
    hist=ps.BASE/'artifacts/crscores/T'
    bank=pd.read_csv(hist/'bank_inputs.csv.gz').set_index(['group','drive','hit'])
    scores=pd.concat([pd.read_csv(ROOT/'T'/f'inputs{j}.csv.gz') for j in range(4)]).set_index(['group','drive','hit'])
    site,F,fd,x=ps.ippt(0)
    rows=[];count=0
    for batch in ['O','V']:
        tag,shots=ps.bundle('T',0,site,x,batch,5,'X')
        for offset in [0,8]:
            subs=shots[offset:offset+8]
            jobs=[v for v,r in subs]
            a=list(prev.infer(jobs,False))
            b,n=infer(net,old,{},jobs)
            count+=2*n
            for j,((y,K),r) in enumerate(subs):
                ident=(r['group'],r['drive'],r['hit'])
                past,now=bank.loc[ident],scores.loc[ident]
                for col in ('observation','noise','CSD','base'):assert now[col]==past[col]==r[col]
                for m in ['MC','CC','M','Wjoint']:
                    u,v=a[j][m],b[m][j]
                    raw=ps.digest(tx(u,BINS));current=ps.digest(tx(v,BINS))
                    rows.append(dict(batch=batch,drive=r['drive'],hit=r['hit'],method=m,
                       input=r['observation'],equal=np.array_equal(u,v),max_abs=np.max(abs(u-v)),rel=norm(u-v)/norm(u),
                       old_wrapper_sha=raw,new_wrapper_sha=current,old_archive=past[m],new_archive=now[m],
                       same_old=raw==past[m],same_new=current==now[m]))
    verify_net(net)
    t=pd.DataFrame(rows)
    t.to_csv(dest/'wrapper_pairs.csv',index=False)
    audit=t.groupby('method').agg(n=('rel','size'),eq=('equal','sum'),relative=('rel','max'),
        max_abs=('max_abs','max'),exact_old=('same_old','sum'),exact_new=('same_new','sum')).reset_index()
    audit.to_csv(dest/'wrapper_summary.csv',index=False)
    # Pin direct modal replay differences by method across all four historical archives.
    diffs=[]
    for p0 in ['T','F','SL','SR']:
        old_dir=ps.BASE/'artifacts/crscores'/p0
        def rd(folder):
            return pd.concat([pd.read_csv(folder/f'scores{j}.csv.gz',low_memory=False) for j in range(4)])
        key=['group','holdout','method']
        initial=rd(old_dir)
        after=rd(ROOT/p0).rename(columns={'frf':'direct_frf'})
        for m in sorted(set(after.method)&set(initial.method)):
            a,b=[v[v.method.eq(m)].set_index(key).sort_index() for v in [initial,after]]
            assert a.index.equals(b.index)
            vals=['R','P','J','paired','unmatched','rejected','f1','forecast','modal_frf','direct_frf']
            z=(a[vals]-b[vals]).abs()
            diffs.append(dict(part=p0,method=m,n=len(z),different_counts=int(z[vals[:6]].ne(0).any(axis=1).sum()),
                   different_f1=int(z.f1.gt(1e-10).sum()),**z.max().to_dict()))
    pd.DataFrame(diffs).to_csv(dest/'replay_delta.csv',index=False)
    print('wrapper comparisons',audit.to_dict('records'))
    seal(dest,BASE_FILES+['mfcompare.py','mfscore.py','mfbench.py'],teacher_forwards=count,updates=0,
       summaries=audit.to_dict('records'),archived_history=sha(hist/'OK.json'),current=sha(ROOT/'T/OK.json'),
       capability=torch.backends.cpu.get_cpu_capability(),machine=platform.machine())
if __name__=='__main__':run()

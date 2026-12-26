"""Separate frequency-matched movements and status switches from new or missing nominations."""
from book import *
from scipy.optimize import linear_sum_assignment
def compare(c,ln,path):
    out=[]
    grouped={k:list(a.sort_values('j').itertuples()) for k,a in ln.groupby('trace_id')}
    for (case,h),q in c.groupby(['case','holdout']):
        first=q[q.arm=='end'].set_index('method').id.to_dict()
        for v in q[q.arm.isin(['dose','bridge','finish','end'])].itertuples():
            if v.method=='raw':continue
            a=grouped.get(first[v.origin],[]);b=grouped.get(v.id,[])
            df=abs(np.subtract.outer([w.hz for w in a],[w.hz for w in b]))
            ok=df<=(.5 if v.panel=='F' else 8.)
            i,j=linear_sum_assignment(np.where(ok,df,1.e6))
            sel=[(a[x],b[y]) for x,y in zip(i,j) if ok[x,y]]
            # The archived original assignment controls boundary rounding of displayed frequencies.
            assert len(sel)==len(b)-v.add==len(a)-v.remove
            ix=lambda t:-1 if not t.assigned else t.ref
            name=(v.origin+'-'+v.method).replace('0','').replace('1','')
            out.append(dict(panel=v.panel,uid=v.uid,site=v.site,case=case,holdout=h,arm=v.arm,
                pair=name,method=v.method,alpha=v.alpha,common=len(sel),trace_id=v.id,
                multi=int((ok.sum(0)>1).sum()+(ok.sum(1)>1).sum()),
                df=np.mean([abs(x.hz-y.hz) for x,y in sel]) if sel else None,
                dz=np.mean([abs(x.damp-y.damp) for x,y in sel]) if sel else None,
                new=v.add,gone=v.remove,changed_ref=sum(ix(x)!=ix(y) for x,y in sel),
                changed_hit=sum(x.joint!=y.joint for x,y in sel),
                unpaired_now=sum(x.assigned and not y.assigned for x,y in sel),
                rejected_now=sum(x.joint and y.assigned and not y.joint for x,y in sel)))
    return out

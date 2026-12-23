"""Field-only precision sensitivity. No denoising, cache replacement or retuning."""
from simio import *
import sys,os
from threadpoolctl import threadpool_info
d=dest("numerics")
def probe(core,reduce):
    import field_precision as field
    assert core==os.environ['OPENBLAS_CORETYPE']
    nm=[v["architecture"] for v in threadpool_info() if v["internal_api"]=="openblas"]
    assert all(core.lower()==v.lower() for v in nm) and len(nm)>=2,nm
    r=d/(core+'_'+reduce);r.mkdir()
    field.d=r
    if reduce=="einsum":
        def h1(name,tag,f,F,Y,y,pre=None,rate=None,seconds=None):
            # Recompute identical reference with explicit contraction. Only change data-independent arithmetic order.
            original(name,tag,f,F,Y,y,pre,rate,seconds,h1_contract=True)
        original=field.assess
        field.assess=h1
    field.run();field.summary()
    assert read(r/'OK.json')['measurements']==read(dest('field')/'OK.json')['measurements']
def collect():
    verify(dest('field'));rs=[];changes=[]
    for k in ['main','Haswell_einsum','Sandybridge_sum','Sandybridge_einsum']:
        p=dest('field') if k=='main' else d/k
        verify(p)
        t=rows(p/'summary.csv')
        rs.extend(dict(variant=k,**v) for v in t)
        for old in t:
            if old['method']!='raw':continue
            new,=[z for z in t if z['method']!='raw' and z['site']==old['site'] and z['rule']==old['rule']]
            changes.append(dict(variant=k,site=old['site'],rule=old['rule'],nref=old['nref'],
                 **{c:float(new[c])-float(old[c]) for c in ('matched','mac80','reported','f1','shape_f1','frf')}))
    tab(d/'sensitivity.csv',rs);tab(d/'deltas.csv',changes)
    write_ok(d,updates=0,nfe=0,source=sha(root/'precision.py'))
if __name__=='__main__':
    if len(sys.argv)>1:probe(*sys.argv[1:])
    else:collect()

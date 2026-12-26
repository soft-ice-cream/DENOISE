"""Read-only audit. Redirect historical reduction writes to a temporary tree."""
from pathlib import Path
import tempfile
import records as r
import run, verify
import numpy as np
from cross import patterns

def controls():
    run.test()
    u=np.eye(3,dtype=complex)
    v=u[:,[2,0,1]]*np.exp(.73j)
    assert np.array_equal(abs(u.T@v).argmax(0),[2,0,1])
    assert np.linalg.lstsq(np.diag([1.,1.01e-11,.99e-11]),u,rcond=1e-11)[2]==2
    assert not np.linalg.norm(u-u)
    for bit in (0,1):
        assert len(set(patterns(bit).values()))==4

if __name__=='__main__':
    controls()
    ids=r.read(Path('INPUTS.json'))
    for p,h in ids['blobs'].items():assert r.blob(Path(p))==h,p
    m=r.read(r.B/'MANIFEST.json')
    for k in ['code','files']:
        for p,h in m[k].items():assert r.sha(r.B/p)==h,p
    with tempfile.TemporaryDirectory() as tmp:
        r.D=Path(tmp)
        keys=r.inputs()
        run.anchors(keys)
        stats=dict(**verify.qn(),**verify.field())
        assert stats==m['totals']
        print('::notice::'+str(stats))

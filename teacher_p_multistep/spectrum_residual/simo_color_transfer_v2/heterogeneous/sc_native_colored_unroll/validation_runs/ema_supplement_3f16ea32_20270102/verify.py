"""Verify a stopped run without reading untracked inputs or loading research libraries."""
import hashlib,json
from pathlib import Path
here=Path(__file__).resolve().parent
def read(name):return json.loads((here/name).read_bytes())
def verify():
    assert __debug__
    seal=read('SEAL.json')
    for name,h in seal['sha256'].items():
        p=(here/name).resolve()
        assert p.is_relative_to(here) and hashlib.sha256(p.read_bytes()).hexdigest()==h,name
    assert seal['status']=='HOLD' and seal['third_specimen_sealed'] and not seal['third_specimen_accessed']
    assert read('G0_hash/flightcheck.json')['passed'] and read('G0_model/flightcheck.json')['passed']
    hold=read('HOLD.json')
    loc=read('G0_numeric/localization.json')
    bad=[x for x in loc['rows'] if x['final_error']>=hold['limit_exclusive']]
    assert len(bad)==1 and bad[0]['index']==hold['row']==3 and bad[0]['final_error']==hold['actual']
    assert loc['worst']['exact_zero_by_window_support'] and loc['worst']['support_identical']
    assert read('decision.json')['status']==seal['status'] and hold['stage']=='G0_numeric'
    assert seal['training']==seal['pLSCF']==seal['LSFD']==0
    print('HOLD verified',len(seal['sha256']),hold['actual'])
if __name__=='__main__':verify()

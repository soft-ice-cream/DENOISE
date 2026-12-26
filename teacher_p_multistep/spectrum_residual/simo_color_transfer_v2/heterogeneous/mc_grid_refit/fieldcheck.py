"""Recover all assignments and continuous MAC independently from archived vectors."""
from book import *
from cross import mac,pair,patterns
import sys

ROOT=Path(__file__).resolve().parent
def check_field(part):
    n=0
    for d in (ROOT/'artifacts'/part).iterdir():
        if not d.is_dir():continue
        x=load(d,'references')
        y=load(d,'fits')
        old=OLD/'artifacts'/part/d.name
        tol=8 if part[0]=='T' else .5
        assert len(y)==18*21 and len(y[y.t==0])==126
        assert len(x)==len(load(BASE.parent/'mc_root_trace'/'results'/part/d.name,'reference'))
        assert not x.duplicated(['case','holdout','seed','ref']).any()
        with np.load(old/'complex.npz') as p,np.load(d/'fits.npz') as a:
            for (case,h,seed),block in x.groupby(['case','holdout','seed']):
                prefix=f'{case}_{h}_';W='Wjoint';U='Tune'+str(seed)
                r=p[prefix+'held_p'][:,0];v=p[prefix+'held_v']
                assert len(r)==len(block)
                for cell,A,B in [('WW',W,W),('WU',W,U),('UW',U,W),('UU',U,U)]:
                    match=pair(r,p[prefix+A+'_p'][:,0],tol)
                    key=A if A==B else A+'@'+B
                    for t,suffix in [(0,''),(1,'plus'),(-1,'minus')]:
                        vec=a[prefix+key+'_'+str(t)+'_v']
                        z=np.array([mac(v[i],vec[match[i]]) if i in match else np.nan for i in range(len(r))])
                        np.testing.assert_allclose(z,block.sort_values('ref')[cell+suffix],atol=1e-12,equal_nan=True)
                        total=y[(y['case']==case)&(y.holdout==h)&(y.cell==key)&(y.t==t)].J.item()
                        assert sum(z>=.8)==total
                        if not t:assert np.array_equal(z>=.8,block.sort_values('ref')[cell+'hit'])
                n+=1
        assert load(d,'candidates').planned.sum()==len(load(d,'switches'))
        print('::notice::'+str((part,d.name,len(x),len(y),int(y.compatible.sum()),len(load(d,'switches')))))
    assert n==36*len(list((OLD/'artifacts'/part).glob('*/ledger.json'))),n
if __name__=='__main__':check_field(sys.argv[1])

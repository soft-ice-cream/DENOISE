"""Preflight only. No test output is available to the methods."""
from store_wh import *
import paired as p
import cross_validation as cv
import frame_pairs as fr
import teacher_p.model as t
def run(out):
    checked={k:checkpast(k) for k in ['xhframe']+[z+f'{i:02d}' for z in 'HJ' for i in range(6)]}
    assert p.TEACHER==teacher and p.bsh==heads
    net,_=p.models();p.verify_net(net)
    assert t.SAMPLES==2048 and t.BAND==slice(40,881)
    assert p.ip.specs==['W','Mx','X','R']
    old_set=[(j,i,c,k) for j in range(3) for i in range(6) for c in range(8)
                 for k,u in enumerate(p.structure(100*j+i,c)[-1]) if u['weak']]
    print('Weak modes',len(old_set),'parents',len(set(x[:3] for x in old_set)))
    assert len(old_set)==38
    z=repo/'outputs/mandi'
    assert sha(z/'pilot/measurements.npz')==get(old/'artifacts/xhframe/OK.json')['archive']
    assert sha(z/'inventory.csv')==get(old/'artifacts/xhframe/OK.json')['identity']
    ps=[old,here.parent/'timing',here.parent/'residue',repo/'teacher_p',here.parent/'spatial']
    files=[p for sub in ps for p in sub.glob('*.py')]+[here.parent/k for k in
            ['marginal_noise.py','structure_files.py','fixture.py','truss.py']]+[repo/'scripts/ippt_plscf.py']
    src={str(q.relative_to(repo)):sha(q) for q in files}
    print('Sealed',len(checked),'sets,',len(src),'modules',teacher,heads)
    save(out/'sources.json',dict(archives=checked,files=src,weak=old_set))
    finish(out,archives=checked,nfe=0)
if __name__=='__main__':run(D/sys.argv[1])

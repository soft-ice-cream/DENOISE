"""Recover the already computed 0520094 artifacts after the parents metadata collision. No model forward."""
import sys,ast,re
from pathlib import Path
import simulate as sim
import numpy as np
from simulate import m,c,tr,lb,N
here=Path(__file__).resolve().parent
def recover(tag):
    folder=here/'artifacts'/tag
    code=here/'simulate.py'
    prev='0520094a6e62e067fcde78bf73f5b8562dd7e30f'
    assert (folder/'source.txt').read_text().split()==[prev,'51303959356']
    assert not (folder/'OK.json').exists()
    prior=(here/'sim_source.original').read_text()
    assert code.read_text()==prior.replace('rep=rep,parents=16','rep=rep,geometries=16')
    rep=int(tag[1]);n=tag[0]
    info=(folder/'console.log').read_text().splitlines()
    start=next(s for s in info if s.startswith('Background control, old and corrected')).split()
    counts=next(s for s in info if s.startswith('network and conditional simulation '+n+' '+str(rep)))
    calls=ast.literal_eval(re.search('{.*}',counts).group())
    assert calls==dict(center=32,iid=3072,marginal=32,white=33792)
    assert any("multiple values for keyword argument 'parents'" in r for r in info)
    net,k,meta=c.init(n)
    assert tr.weight_hash(net)==c.SHA and all(p.grad is None for p in net.parameters())
    co,sha=lb.frozen()
    assert sha=='65f6656add8e9c057c3939141ab47f004ffb2dd1aa0edd57229b37e09ccefc49'
    rec=m.read(m.base/'train_v2/artifacts/fit/OK.json')
    cksha=m.sha(m.base/'train_v2/artifacts/fit/weights_0512.pt')
    assert cksha==rec['checkpoints'][-1]['sha256']
    meta.update(heads=cksha,head_seeds=rec['seeds'])
    ps,B,rel=c.template_bank()
    z=np.load(folder/'waves.npz');w=np.load(folder/'white.npz')
    x,truth=sim.draw(ps,B,rep)
    for row,tgt in zip(m.read(folder/'truth.json'),truth,strict=True):
        for key in ('id','stratum','template','impulse','hidden_index'):assert row[key]==tgt[key]
        assert np.array_equal(row['loading'],tgt['loading'])
        for key in ('fd_hz','alpha','isolated_h_peak'):
            assert np.allclose(row[key],tgt[key],rtol=1e-11,atol=1e-10)
    assert np.allclose(x,z['x'],atol=1e-11,rtol=1e-10) and np.array_equal(k,z['k'])
    x=z['x']
    y=x+c.filt(np.random.default_rng([271801,2,rep]).standard_normal(x.shape),np.sqrt(k))
    u=x+np.sqrt(k.min())*np.random.default_rng([271801,5,rep]).standard_normal(x.shape)
    assert np.max(abs(y-z['raw']))<1e-12 and np.max(abs(u-w['u']))<1e-12
    y=z['raw'];u=w['u']
    assert len(z.files)==25 and len(w.files)==8 and all(np.isfinite(z[q]).all() for q in z.files)
    color=c.Oracle(B,k);white=c.Oracle(B,np.full(1025,k.min()))
    exact,post,_=color(y,True)
    assert np.max(abs(post-z['post']))<1e-10 and np.max(abs(exact-z['oracle']))<1e-10
    assert np.max(abs(white(u)-w['wo']))<1e-9
    check=float(abs(sim.fast(white)(y)-white(y)).max())
    t=k.min()
    def err(axis):
        return max(float(abs(color(y+c.filt(axis*sg*magnitude*np.sqrt(N)/np.sqrt(t),k-t))-exact).max())
                   for sg in (-1,1) for magnitude in [.01,.03,.05,.10,.20,.40])
    old=err(w['old_axis']);new=err(w['null'])
    assert new<1e-8 and abs(old-float(start[-2]))<1e-9 and abs(new-float(start[-1]))<1e-9
    for p,rows in [('metrics',704),('white',32),('terms',96),('bias',2048)]:
        assert len(m.rows(folder/(p+'.csv')))==rows
    cls=[code,here/'PROTOCOL.md',Path(c.__file__),Path(lb.__file__),Path(tr.__file__),Path(m.mech.__file__),
         Path(m.rd.__file__),Path(m.arc.__file__),Path(sim.ex.__file__),Path(__file__)]
    m.done(folder,**meta,protocol=m.sha(here/'PROTOCOL.md'),calls=calls,spectrum=n,rep=rep,geometries=16,
           files_used={str(q.relative_to(m.base)):m.sha(q) for q in cls},frozen=sha,alpha=co['scales'][n]['alpha'],
           packed=check,null_error=new,old_null_error=old,tests=c.testmath(),tilt=sim.confirm_tilt(),
           superposition=rel,updates=0,origin=prev,origin_code=m.sha(here/'sim_source.original'),recovery_nfe=0,
           log=m.sha(folder/'console.log'),run=51303959356,network_seconds=float(counts.split()[-1]))
    print('Recovered verified arrays',tag,old,new,calls,flush=True)
if __name__=='__main__':recover(sys.argv[1])

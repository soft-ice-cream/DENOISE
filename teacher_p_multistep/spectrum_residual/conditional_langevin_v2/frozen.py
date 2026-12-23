"""Frozen source and reader. No teacher import."""
from pathlib import Path
import numpy as np
import modal as m
from scipy.optimize import linear_sum_assignment
from concurrent.futures import ProcessPoolExecutor
root=Path(__file__).resolve().parent
up=m.base/'white_transfer_v1'/'artifacts'
out=root/'artifacts'
def chk(file):
    assert m.sha(file)==m.read(file.parent/'OK.json')['files'][file.name],file
    return file
def inputs(tag):
    ps=m.check()
    n=tag[:-1];rep=tag[-1]
    old=m.out/(('ID' if n in ('D','L','W') else n)+rep)
    orig=chk(old/(n+'_fix.npz'))
    aux=chk(up/tag/'outputs.npz');trace=chk(up/tag/'chain0.npz')
    assert m.read(up/tag/'OK.json')['source']==m.sha(orig)
    clean=m.src/'waves_D_0.npz'
    info=np.load(clean)
    ids=np.array([p['id'] for p in ps])
    assert np.array_equal(info['ids'],ids)
    prev=chk(up/('v'+tag)/'metrics.csv')
    oldrows={(r['id'],r['model'],r['reader']):r for r in m.rows(prev)}
    source={str(k.relative_to(m.base)):m.sha(k) for k in [orig,aux,trace,clean,prev,m.here/'modal.py',m.base/'reader.py',m.base/'stable.py']}
    a=np.load(orig);z=np.load(aux);c=np.load(trace)
    assert np.array_equal(z['ids'],ids) and np.array_equal(c['idx'],np.arange(64))
    assert np.array_equal(z['Langevin'],c['mean'])
    assert np.allclose(c['means'].astype(float).mean(0),c['mean'],atol=3e-6,rtol=3e-6)
    return ps,a,z,c,info['clean'],oldrows,source
def match(f,g):
    d=abs(np.asarray(f)[:,None]-np.asarray(g)[None,:])
    a,b=linear_sum_assignment(np.where(d<=1,d,1e6))
    return {i:j for i,j in zip(a.tolist(),b.tolist()) if d[i,j]<=1}
def get(ps,metric,name):
    return [dict(p) for p in ps if p.get(metric)==name]
def identify(p,w,info,detail):
    h=m.rd.conform(w.astype(float),info)
    m.grab.roots=[]
    po=m.rd.detect(h,info)[0]
    roots=m.grab.roots
    base=m.original(roots,'scan')
    assert len(base)==len(po)
    stats,links,goals,use=m.rd.score_modes(p,po,info['mask'],'full',m.cut)
    assert all(i in goals and j in use for i,j in links)
    reported={j:i for i,j in links}
    weak=np.array(p['isolated_h_peak']);weak=weak<=.2*weak.max()
    chains=[]
    for j,(t,b) in enumerate(zip(po,base,strict=True)):
        if not detail and j not in use:continue
        state='below' if j not in use else 'extra' if j not in reported else 'weak' if weak[reported[j]] else 'strong'
        chains.append(dict(**t,orders_seq=b['orders'],members=b['member_poles'],state=state,target=reported.get(j,-1),margin=t['score']-m.cut))
    if detail:
        b,_,_=m.blind(h,info,roots,po)
        assert b['R00']['use']==use
        pp=[b['1'][i] for i in b['R11']['use']]
        alt,_,_,_=m.rd.score_modes(p,pp,info['mask'],'full',m.cut)
    else:pp=[];alt={}
    return chains,stats,goals,pp,alt

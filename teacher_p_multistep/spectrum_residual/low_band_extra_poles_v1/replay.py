"""Audit only archived single-channel complex responses. Never call a denoising model."""
import sys, json, itertools, hashlib
from pathlib import Path
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import linear_sum_assignment
import modal as m
here=Path(__file__).resolve().parent
out=here/'artifacts'
orig=here.parent/'low_frequency_calibration_v1'
source=orig/'artifacts'
freq=m.freq
band=(freq>=10)&(freq<20)
base='833026b98070a443fbb0d164e542179a6af381ec'
codes={"spectrum_residual/frozen_audit_v1/modal.py":"87c2e71fb7eed5eb546c6db2a1f94b0f69f0982cda76597901eddf430c63e750","spectrum_residual/mechanical.py":"3f5d39ccda14047a0d56ab2e3c123eaa2829ab86bdf3f23c670684aa87613ccd","spectrum_residual/reader.py":"3193e28de163f2e64842473621d8f224e555bd4c49a75ec4b6a13c0f6ca058ba","spectrum_residual/stable.py":"bc60745a2125b13a13dbab6ae79f601b77e1ee34b8d5054f3929c5fa1f1ae8f0","covariance_pilot/modal_readout_pair/blind.py":"fc9c7da7c598bbebde8dc2d4f1f325f1b57fe11594d05980553c1d26ec0325f8","covariance_pilot/modal_readout_pair/cache.py":"90858453f429acf126d24b10426f2f7996410cdf3625a7ad2cc441857fe94fce"}
def check():
    for file,h in codes.items():assert m.sha(here.parents[1]/file)==h,file
    meta=source/'summary'/'OK.json'
    assert m.sha(meta)=='fb361c2f6c92864b331641ade4b405818473a8809413e0866c32fdcb89bbf892'
    ref=m.read(meta)
    for fn,h in ref['source'].items():assert m.sha(orig/fn)==h
    return ref
def archive(tag,ref):
    for t in (tag,'s'+tag):
        p=source/t
        assert m.sha(p/'OK.json')==ref['inputs'][t]
        for fn,h in m.read(p/'OK.json')['files'].items():assert m.sha(p/fn)==h
    ps=m.read(source/tag/'parents.json')
    z=np.load(source/tag/'waves.npz')
    assert z['ids'].tolist()==[p['id'] for p in ps]
    rows=m.rows(source/('s'+tag)/'records.csv')
    old={(r['id'],r['method']):r for r in rows}
    assert len(rows)==len(old)==6*len(ps)
    es=defaultdict(list)
    for e in m.rows(source/('s'+tag)/'events.csv'):
        es[e['id'],e['method']].append(dict(fd=float(e['fd']),alpha=float(e['alpha']),score=float(e['score']),
                                                target=int(e['target']),orders=int(e['orders'])))
    waves={k:z[k].astype(float) for k in ('x','raw','P1','OO','CO','CC')}
    for i,p in enumerate(ps):
        u=p['id'];assert p['hidden_index'] is None
        assert hashlib.sha256(waves['x'][i].astype('<f4').tobytes()).hexdigest()==p['clean']
        w={k:v[i] for k,v in waves.items()}
        info=m.rd.setup(*(k*p['impulse'] for k in m.mech.acquisition()[7:9]))
        h={k:m.rd.conform(v,info) for k,v in w.items()}
        assert np.linalg.norm(h['CC']-h['CO'])<1e-10*np.linalg.norm(h['x'])
        methods=('raw','P1','OO','CC')
        ev={k:es[u,old[u,k]['reader_source']] for k in methods}
        rs={k:old[u,k] for k in methods}
        for k in methods:
            r=rs[k]
            assert r['noise']==tag[0] and r['rep']==tag[1] and int(r['st'])==p['stratum']
            st,links,goals,ix=m.rd.score_modes(p,ev[k],info['mask'],'full',m.cut)
            labels={j:t for t,j in links}
            assert len(ix)==len(ev[k]) and [labels.get(j,-1) for j in ix]==[e['target'] for e in ev[k]]
            for a in st:assert st[a]==int(r[a]),(u,k,a)
            assert abs(float(r['f1'])-2*st['hits']/(st['n_eligible']+len(ix)))<1e-12
            assert sum(low(e['fd']) and e['target']<0 for e in ev[k])==int(r['extra10'])
            assert abs(np.linalg.norm(h[k]-h['x'])/np.linalg.norm(h['x'])-float(r['frf']))<1e-10
        yield dict(id=u,st=p['stratum'],noise=tag[0],rep=int(tag[1])),p,h,info,rs,ev,goals
def low(f):return 10<=f<20
def identify(p,H,info):
    m.grab.roots=[]
    result=m.rd.detect(H,info)[0]
    bb,_,_=m.blind(H,info,m.grab.roots,result)
    used=[bb['0'][j] for j in bb['R00']['use']]
    st,links,goals,ix=m.rd.score_modes(p,used,info['mask'],'full',m.cut)
    assert len(ix)==len(used)
    lab={j:i for i,j in links}
    rows=[dict(fd=v['fd'],alpha=v['alpha'],orders=v['orders'],score=v['score'],target=lab.get(j,-1)) for j,v in enumerate(used)]
    return dict(f1=2*len(links)/(len(goals)+len(ix)),extra10=sum(low(e['fd']) and e['target']<0 for e in rows),
            hit10=sum(low(e['fd']) and e['target']>=0 for e in rows),**st),rows
def pair(task):
    key,p,h,info,rs,ev,_=task
    # CO is archived as CC's R00 source and has the same effective FRF up to round-off.
    a=h['P1'];b=h['CO'];delta=b-a
    t=np.clip((21-freq)/2,0,1);t=(1-np.cos(np.pi*t))/2
    hh={'PP':a,'CC':b,'CP':np.where(band,b,a),'PC':np.where(band,a,b),
        'CPsoft':a+t*delta,'PCsoft':b-t*delta}
    rows=[];events=[]
    for k,z in hh.items():
        st,e=identify(p,z,info)
        d=0
        if k in ('PP','CC'):
            r=rs['P1' if k=='PP' else 'CC']
            d=int(any(abs(float(r[f])-st[f])>1e-12 for f in ('f1','extra10','extras','strong_hit','weak_hit','near_pairs_both','hit10')))
        rows.append(dict(**key,arm=k,replay_diff=d,**st))
        events.extend(dict(**key,arm=k,**v) for v in e)
    return rows,events

def run(part):
    ref=check();dest=out/part;rows=[];events=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for j in range(4):
            for r,e in pool.map(pair,archive(part+str(j),ref)):
                rows+=r;events+=e
    assert len(rows)==128*6
    m.table(dest/'swap.csv',rows);m.table(dest/'events.csv',events)
    m.done(dest,source=base,code=m.sha(Path(__file__)),reader=m.cut,replay_diff=sum(r['replay_diff'] for r in rows),nfe=0)
    print('Finished',part,len(rows),len(events),sum(r['replay_diff'] for r in rows))
if __name__=='__main__':run(sys.argv[1])

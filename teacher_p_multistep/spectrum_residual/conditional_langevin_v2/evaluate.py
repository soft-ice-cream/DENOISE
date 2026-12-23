"""Common reader for archived/later waveforms. All truth use is confined to scoring."""
import sys
from frozen import *
def score(t):
    p,arr=t
    res,h,_=m.one((p,arr,True))
    rows=[];events=[]
    info=m.rd.setup(*(k*p['impulse'] for k in m.mech.acquisition()[7:9]))
    for k in arr:
        if k=='clean':continue
        for lab in ['R00','R11']:rows.append(dict(method=k,reader=lab,**res[k][lab]))
        b=h[k]['chains']
        used=[b['0'][i] for i in b['R00']['use']]
        st,links,g,ix=m.rd.score_modes(p,used,info['mask'],'full',m.cut)
        assert len(ix)==len(used) and st['hits']==res[k]['R00']['hits']
        labels={j:i for i,j in links}
        for j,v in enumerate(used):
            events.append(dict(method=k,fd=v['fd'],alpha=v['alpha'],target=labels.get(j,-1),orders=v['orders'],score=v['score']))
    return rows,events
def run(part):
    tag=part[1:]
    dest=out/part
    ps,src,z,c,x,old,sources=inputs(tag)
    q=chk(out/('n'+tag)/'paired.npz')
    fresh=np.load(q)
    assert np.array_equal(fresh['ids'],z['ids'])
    bs=m.base/'train_v2'/'artifacts'/(('old' if tag[0] in ['D','L'] else 'high' if tag[:-1]=='HF' else 'side')+tag[-1])/(tag[:-1]+'_fix.npz')
    bs0=np.load(chk(bs))
    assert np.array_equal(bs0['ids'],z['ids'])
    panel={'clean':x,'P1':src['P1'],'P4C':src['P4C'],'original':z['Langevin'],
        **{k:fresh[k] for k in ['mixed','warm','warm2','cold2']},**{k:bs0[k] for k in ['BS0','BS1','BS2']}}
    assert all(w.shape==(64,2048) and np.isfinite(w).all() for w in panel.values())
    jobs=[(p,{k:v[i] for k,v in panel.items()}) for i,p in enumerate(ps)]
    rows=[];events=[];checks=[]
    with ProcessPoolExecutor(max_workers=2) as workers:
        for i,(r,e) in enumerate(workers.map(score,jobs)):
            p=ps[i]
            key=dict(id=p['id'],st=p['stratum'],noise=tag[:-1],rep=tag[-1])
            rows.extend(dict(**key,**v) for v in r)
            events.extend(dict(**key,**v) for v in e)
            for u in r:
                method=u['method'];lab=u['reader']
                if method not in ['P1','P4C','original','BS0','BS1','BS2']:continue
                oldrow=old[key['id'],'Langevin' if method=='original' else method,lab]
                for f in ['mse','frf','f1','weak_hit','hits','extras','near_pairs_both']:
                    if abs(u[f]-float(oldrow[f]))>1e-10:checks.append(dict(**key,method=method,reader=lab,field=f,prior=oldrow[f],now=u[f]))
    assert len(rows)==1280
    m.table(dest/'records.csv',rows);m.table(dest/'events.csv',events);m.table(dest/'mismatch.csv',checks)
    m.done(dest,rows=len(rows),files_in=sources,centering=m.sha(q),bs=m.sha(bs),replay_diff=len(checks),NFE=0)
    print('Finished',part,len(rows),len(checks))
if __name__=='__main__':run(sys.argv[1])

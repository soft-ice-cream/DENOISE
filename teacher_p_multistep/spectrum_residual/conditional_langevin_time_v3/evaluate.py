"""Common reader for archived/later waveforms. All truth use is confined to scoring."""
import sys
from conditional_langevin_v2.frozen import *
root=Path(__file__).resolve().parent
prev=out
out=root/'artifacts'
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
    dest=out/part
    piece=part[1:];tag=piece[:-1]
    sl=slice(0,32) if piece[-1]=='a' else slice(32,64)
    ps,src,z,c,x,old,sources=inputs(tag)
    file=chk(out/piece/'waves.npz')
    fresh=np.load(file)
    assert np.array_equal(fresh['ids'],z['ids'][sl])
    v2hist={(r['id'],r['method'],r['reader']):r for r in m.rows(chk(prev/('s'+tag)/'records.csv'))}
    bs=m.base/'train_v2'/'artifacts'/(('old' if tag[0] in ['D','L'] else 'high' if tag[:-1]=='HF' else 'side')+tag[-1])/(tag[:-1]+'_fix.npz')
    h=np.load(chk(bs))
    assert np.array_equal(h['ids'],z['ids'])
    panel={'clean':x[sl],'P1':src['P1'][sl],'P4C':src['P4C'][sl],**{k:h[k][sl] for k in ['BS0','BS1','BS2']},
           **{k:fresh[k] for k in fresh.files if k!='ids'}}
    assert len(panel)==12 and all(w.shape==(32,2048) and np.isfinite(w).all() for w in panel.values())
    jobs=[(p,{k:v[i] for k,v in panel.items()}) for i,p in enumerate(ps[sl])]
    rows=[];events=[];checks=[]
    with ProcessPoolExecutor(max_workers=2) as workers:
        for i,(r,e) in enumerate(workers.map(score,jobs)):
            p=jobs[i][0]
            key=dict(id=p['id'],st=p['stratum'],noise=tag[:-1],rep=tag[-1])
            rows.extend(dict(**key,**v) for v in r)
            events.extend(dict(**key,**v) for v in e)
            for u in r:
                method=u['method'];lab=u['reader']
                if method not in ['P1','P4C','mixed48','warm48','BS0','BS1','BS2']:continue
                prior=v2hist[key['id'],method.removesuffix('48'),lab]
                for k in ['mse','frf','f1','weak_hit','hits','extras','near_pairs_both']:
                    if abs(u[k]-float(prior[k]))>1e-10:
                        checks.append(dict(**key,method=method,reader=lab,field=k,prior=prior[k],now=u[k]))
    assert len(rows)==704
    m.table(dest/'records.csv',rows);m.table(dest/'events.csv',events);m.table(dest/'mismatch.csv',checks)
    m.done(dest,rows=len(rows),files_in=sources,paired=m.sha(file),bs=m.sha(bs),replay_diff=len(checks),
      replay_r00_f1=sum(q['field']=='f1' and q['reader']=='R00' for q in checks),NFE=0)
    print('Finished',part,len(rows),len(checks))
if __name__=='__main__':run(sys.argv[1])

"""Score paired simulations using the unmodified masked complex FRF and blind pole reader."""
from lowband import *
from concurrent.futures import ProcessPoolExecutor

def score(job):
    p,w=job
    info=m.rd.setup(*(k*p['impulse'] for k in m.mech.acquisition()[7:9]))
    norm=np.linalg.norm
    x=w['clean'].astype(float)
    hc=m.rd.conform(x,info)
    leak=max(norm(m.rd.conform(w[k+'O'],info)-m.rd.conform(w[k+'C'],info))/norm(hc) for k in 'OC')
    assert leak<1e-10
    # Reuse one pole extraction per identical observation on the supported frequency lines.
    core={k:w[k] for k in ('clean','raw','P1','OO','CO')}
    res,h,_=m.one((p,core,True))
    rows=[];events=[];maps={}
    peak=np.asarray(p['isolated_h_peak'])
    weak=peak<=.2*peak.max()
    for k in ('raw','P1','OO','CO'):
        b=h[k]['chains']
        used=[b['0'][i] for i in b['R00']['use']]
        st,links,g,ix=m.rd.score_modes(p,used,info['mask'],'full',m.cut)
        assert len(ix)==len(used) and st['hits']==res[k]['R00']['hits']
        labels={j:i for i,j in links}
        maps[k]=set(labels.values())
        for j,v in enumerate(used):
            events.append(dict(method=k,fd=v['fd'],alpha=v['alpha'],target=labels.get(j,-1),
                 orders=v['orders'],score=v['score']))
        band=set(j for j,v in enumerate(used) if 10<=v['fd']<20)
        st.update(extra10=len(band-set(labels)),hit10=len(band&set(labels)))
        for method in ([k,k[0]+'C'] if k in ('OO','CO') else [k]):
            r=res[k]['R00']
            e=w[method].astype(float)-x
            en=energy(e,e)
            if method==k: assert abs(r['mse']-en['all'])<1e-11
            rows.append(dict(method=method,reader_source=k,**{'e_'+q:z for q,z in en.items()},
                **{q:r[q] for q in ['f1','recall','local','frf','matched']},
                f1_R11=res[k]['R11']['f1'],**st))
    gains=maps['CO']-maps['OO'];losses=maps['OO']-maps['CO']
    flips=dict(gained=len(gains),lost=len(losses),weak_gained=sum(int(weak[i]) for i in gains),
              weak_lost=sum(int(weak[i]) for i in losses),changed=int(maps['CO']!=maps['OO']),frf_gap=leak)
    return rows,events,flips

def run(part):
    tag=part[1:];dest=out/part
    pth=out/tag
    ps=m.read(chk(pth/'parents.json'))
    path=chk(pth/'waves.npz')
    z=np.load(path)
    assert z['ids'].tolist()==[p['id'] for p in ps]
    waves={k:z['x' if k=='clean' else k] for k in ['clean','raw','P1','OO','OC','CO','CC']}
    assert all(w.shape==(32,N) and np.isfinite(w).all() for w in waves.values())
    jobs=[(p,{k:v[i] for k,v in waves.items()}) for i,p in enumerate(ps)]
    rows=[];events=[];flips=[]
    with ProcessPoolExecutor(max_workers=2) as workers:
        for i,(r,e,f) in enumerate(workers.map(score,jobs)):
            p=ps[i]
            key=dict(id=p['id'],st=p['stratum'],noise=tag[0],rep=tag[1])
            rows.extend(dict(**key,**v) for v in r)
            events.extend(dict(**key,**v) for v in e)
            flips.append(dict(**key,**f))
    assert len(rows)==192
    m.table(dest/'records.csv',rows);m.table(dest/'events.csv',events);m.table(dest/'matches.csv',flips)
    m.done(dest,rows=len(rows),paired=m.sha(path),NFE=0,max_frf_gap=max(r['frf_gap'] for r in flips))
    print('Finished',part,len(rows),len(events))
if __name__=='__main__':run(sys.argv[1])
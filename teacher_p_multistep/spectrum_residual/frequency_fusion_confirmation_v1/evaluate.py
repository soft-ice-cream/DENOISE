"""Independent blind modal readout on reconstructed time signals. No network calls."""
from simulate import *
from low_frequency_calibration_v1.lowband import energy
methods=['raw','P1','CC','F']
def inspect(job):
    p,w,blend=job
    info=m.rd.setup(*(k*p['impulse'] for k in m.mech.acquisition()[7:9]))
    x=w['clean'].astype(float)
    h={k:m.rd.conform(z.astype(float),info) for k,z in w.items()}
    norm=np.linalg.norm
    err=norm(h['F']-(h['P1']*blend+h['CC']*(1-blend)))/norm(h['clean'])
    assert err<1e-10
    res,history,_=m.one((p,w,True))
    fd=np.array(p['fd_hz'])
    peak=np.array(p['isolated_h_peak'])
    weak=peak<=.2*peak.max()
    rows=[];events=[];matches={}
    empty=int(not np.any((fd>=9)&(fd<=17)))
    for k in methods:
        r=res[k]['R00']
        b=history[k]['chains']
        poles=[b['0'][i] for i in b['R00']['use']]
        st,links,goals,ix=m.rd.score_modes(p,poles,info['mask'],'full',m.cut)
        assert len(ix)==len(poles) and all(r[q]==v for q,v in st.items())
        hit={i for i,j in links};lab={j:i for i,j in links};matches[k]=hit
        for j,v in enumerate(poles):
            events.append(dict(method=k,fd=v['fd'],alpha=v['alpha'],target=lab.get(j,-1),orders=v['orders'],score=v['score']))
        extra=[v['fd'] for j,v in enumerate(poles) if j not in lab]
        for name,a,bound in [('low',10,20),('other',20,np.inf),('high',21,np.inf),('twelve',12,14)]:
            tt={i for i in goals if a<=fd[i]<bound}
            st['goals_'+name]=len(tt);st['hit_'+name]=len(tt&hit)
            st['extra_'+name]=sum(a<=f<bound for f in extra)
        st.update(empty=empty,empty_false=empty*int(st['extra_twelve']>0),empty_extras=empty*st['extra_twelve'])
        assert st['goals_low']+st['goals_other']==len(goals)
        assert st['extra_low']+st['extra_other']==st['extras']
        assert st['hit_low']+st['hit_other']==len(hit)
        e=w[k].astype(float)-x
        en=energy(e,e)
        assert abs(r['mse']-en['all'])<1e-10 and abs(norm(h[k]-h['clean'])/norm(h['clean'])-r['frf'])<1e-10
        rows.append(dict(method=k,**{'e_'+z:v for z,v in en.items()},**st,
                         **{a:r[a] for a in ['f1','recall','frf','local','matched']},f1_R11=res[k]['R11']['f1']))
    d=[]
    for ref in ['P1','CC']:
        a,b=matches[ref],matches['F']
        rec=dict(reference=ref,frf_check=err)
        for name,seq in [('all',goals),('high',[i for i in goals if fd[i]>=21]),('low',[i for i in goals if fd[i]<20]),
                         ('weak',[i for i in goals if weak[i]]),('strong',[i for i in goals if not weak[i]])]:
            group=set(seq)
            rec['new_'+name]=len((b-a)&group)
            rec['lost_'+name]=len((a-b)&group)
            rec['changed_'+name]=int(bool((a^b)&group))
        d.append(rec)
    return rows,events,d

def verify(p):
    rec=m.read(p/'OK.json')
    for f,h in rec['files'].items():assert m.sha(p/f)==h
    return rec

def run_reader(tag):
    folder=out/tag;inp=out/tag[1:]
    co,digest=locked()
    rec=verify(inp)
    assert rec['code']==m.sha(here/'simulate.py') and rec['protocol']==m.sha(here/'PROTOCOL.md')
    assert rec['teacher']==SHA and rec['calibration']==digest and rec['split']==split
    ps=m.read(inp/'parents.json')
    xs=np.load(inp/'clean.npz')
    ids=[q['id'] for q in ps]
    x=xs['x'];assert ids==xs['ids'].tolist()
    for a,b in zip(ps,x,strict=True):assert a['clean']==hashlib.sha256(b.astype('<f4').tobytes()).hexdigest()
    rows=[];events=[];changes=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for n in 'DL':
            for rep in range(2):
                ar=np.load(inp/(n+str(rep)+'.npz'))
                assert ar['ids'].tolist()==ids
                batch={k:ar[k].astype(float) for k in methods}
                assert all(z.shape==(32,N) and np.isfinite(z).all() for z in batch.values())
                z,blend,gap=mix(batch['P1'],batch['CC'])
                assert abs(z-batch['F']).max()<1e-10 and np.allclose(blend,ar['weight'],rtol=0,atol=1e-13)
                jobs=[(p,dict(clean=x[i],**{k:v[i] for k,v in batch.items()}),blend) for i,p in enumerate(ps)]
                for i,(r,e,ch) in enumerate(pool.map(inspect,jobs)):
                    key=dict(id=ids[i],st=ps[i]['stratum'],noise=n,rep=rep)
                    rows.extend(dict(**key,**z) for z in r)
                    events.extend(dict(**key,**z) for z in e)
                    changes.extend(dict(**key,**z) for z in ch)
                print('scored',tag,n,rep,len(rows),flush=True)
    assert len(rows)==512 and len(changes)==256
    for f,data in [('records',rows),('events',events),('changes',changes)]:m.table(folder/(f+'.csv'),data)
    m.done(folder,source=m.sha(inp/'OK.json'),code=m.sha(here/'evaluate.py'),reader=m.cut,records=len(rows),
           max_frf_check=max(r['frf_check'] for r in changes),nfe=0)
if __name__=='__main__':run_reader(sys.argv[1])

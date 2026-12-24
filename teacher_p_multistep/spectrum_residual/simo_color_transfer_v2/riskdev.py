"""Replay v2.1 development with the two fixed SURE rules. Reference withheld until scoring."""
from rho_estimator import *
import sim,sys
from crio import assess_all,noise_domain
from concurrent.futures import ProcessPoolExecutor
def prove(net,bs):
    # Exact 2 x 2048 linear maps; deterministic Parseval check including real edges.
    y=np.arange(N*2).reshape(2,N)/N
    s=np.array([.3,1.2]);d=np.broadcast_to(train.shapes()[2],(2,N//2+1))
    ids=[np.arange(2)];M=[simweight()]
    call=lambda z:(z,.5*z,.8*z)
    e=np.random.default_rng(274130).normal(size=y.shape)
    # Fixed Fourier magnitude gives the exact trace for this commuting linear control.
    probe=s[:,None]*inv(np.sqrt(d)*phase(fft(e)))
    _,log=risk_path(y,ids,M,s,d,call,[probe,-probe])
    assert abs(log[0]['div']-.3)<1.e-11
    print('linear control',log[0]['div'])
    return log[0]
def dev(tag):
    d=data/tag;net,bs=models();control=prove(net,bs)
    q=int(tag[1:]);prev=data/f'V{q:02d}'
    old=verify(prev)
    ref={(int(r['db']),r['spectrum'],r['method']):r['hash'] for r in rows(prev/'digests.csv')}
    x,ps,ix=sim.new_panel(6*q,6*q+6,274101)
    assert all(a['clean']==b['clean'] for a,b in zip(ps,read(prev/'parents.json'),strict=True))
    ids=[np.arange(i,j) for i,j in zip(ix,ix[1:])];M=[simweight()]*len(ids)
    log=[];cases=[];nfe=0;check=[];stim=[];replay=[]
    for db in (0,5):
        for spec,noise in zip('WDL',train.shapes()):
            y,s,ex=sim.views(ps,ix,x,274111,db,noise)
            assert sha_bytes(y)==ref[db,spec,'raw']
            z,t,cost=estimate(net,bs,y,s,noise,ids,M,[274131,q,db])
            nfe+=cost
            u2,cost2=predict(net,bs,y,s,noise,ids,keep=['U','BS','WB'])
            nfe+=cost2
            for k in ('U','BS','WB'):
                assert np.array_equal(z[k],u2[k]),k
                replay.append(dict(spectrum=spec,db=db,method=k,before=ref[db,spec,k],now=sha_bytes(z[k]),
                       identical_run=1,cross_run=int(sha_bytes(z[k])==ref[db,spec,k])))
            validate(t,ids,M,s,noise,x,z)
            for r,p,ii in zip(t,ps,ids,strict=True):
                log.append(dict(id=p['id'],st=p['stratum'],rep=db,spectrum=spec,**r))
                cases.append((p,dict(clean=x[ii],sd=s[ii[0]],active=noise_domain(s)[ii[0]],rep=db,
                         waves={(spec,k):z[k][ii] for k in ('S','H','U','BS','WB')})))
            if q==0 and db==0:
                for h in [.01,.04]:
                    _,t2,cost=estimate(net,bs,y,s,noise,ids,M,[274131,q,db],h=h)
                    nfe+=cost
                    check.extend(dict(spectrum=spec,h=h,id=p['id'],delta=t1['estimated']-t0['estimated'],
                       alpha0=t0['alpha'],alpha1=t1['alpha']) for p,t0,t1 in zip(ps,t,t2))
            stim.append(dict(spectrum=spec,db=db,s=sha_bytes(z['S']),h=sha_bytes(z['H'])))
            print(tag,db,spec,nfe,flush=True)
    if check:tab(d/'resolution.csv',check)
    rec=assess_all(d,cases)
    assert len(rec)==5*len(log)
    prior={(r['id'],r['spectrum'],r['rep'],r['method']):r for r in rows(prev/'records.csv')}
    drift=[]
    for r in rec:
        if r['method'] not in ('S','H'):
            base=prior[(r['id'],r['spectrum'],str(r['rep']),r['method'])]
            delta={k:float(r[k])-float(base[k]) for k in ('shape_f1','hits','extras','weak_hit','frf','nmse','snr')}
            drift.append(dict(id=r['id'],db=r['rep'],spectrum=r['spectrum'],method=r['method'],**delta))
    tab(d/'differences.csv',drift);tab(d/'replay.csv',replay)
    tab(d/'choices.csv',log);tab(d/'digests.csv',stim)
    verify_net(net)
    write_ok(d,cpu=torch.backends.cpu.get_cpu_capability(),nfe=nfe,updates=0,teacher=TEACHER,bs=bsh,probe=274131,source=code('sim.py','riskdev.py','RISK.md','rho_estimator.py'),
             control=control,parent=sha(prev/'OK.json'))
def measured(tag):
    import measured as lab
    d=data/tag;net,bs=models();control=prove(net,bs)
    prev=data/'devlab';verify(prev)
    refs={(r['design'],int(r['rep']),int(r['db']),r['spectrum'],r['method']):r['wave'] for r in rows(prev/'digests.csv')}
    name='MANDI';x,force,g=lab.get_data(name);pan=lab.lab.prepare(name,x,g)
    ids=[v[3] for v in pan];M=[metric(v[2],v[4]) for v in pan]
    nfe=0;tr=[];log=[];hashes=[];replay=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for rep in range(2):
            e=np.random.default_rng([274121,rep]).standard_normal(x.shape)
            for design in ('band','full'):
                for db in (0,5):
                    for spec,noise in zip('WDL',train.shapes()):
                        y,s,ex=lab.noisy(x,pan,db,noise,design,e)
                        z,t,cost=estimate(net,bs,y,s,noise,ids,M,[274132,rep,db],force,.03,also=True)
                        nfe+=cost
                        assert sha_bytes(y)==refs[design,rep,db,spec,'raw']
                        u2,cost2=predict(net,bs,y,s,noise,ids,force,.03,keep=['TU','TBS','TWB'])
                        nfe+=cost2
                        for k in ('U','BS','WB'):
                            assert np.array_equal(z[k],u2['T'+k]),k
                            old=refs[design,rep,db,spec,'T'+k]
                            replay.append(dict(spectrum=spec,db=db,design=design,stream=rep,method='T'+k,
                                before=old,now=sha_bytes(z[k]),identical_run=1,cross_run=int(sha_bytes(z[k])==old)))
                        validate(t,ids,M,s,noise,x,z)
                        for r,item in zip(t,pan):log.append(dict(id=item[0],stream=rep,rep=db,design=design,spectrum=spec,**r))
                        extra=dict(S=z['S'],H=z['H'],TWU=z['WU'],TU=z['U'],TBS=z['BS'],TWB=z['WB'])
                        jobs=[(name,pan,w,rep,db,m,spec,design,x,y) for m,w in extra.items()]
                        for rec in pool.map(lab.to_pol,jobs):tr.extend(rec)
                        hashes.append(dict(spectrum=spec,rep=rep,design=design,db=db,**{k:sha_bytes(v) for k,v in extra.items()}))
                    print(tag,rep,design,db,nfe,flush=True)
    assert len(tr)==len(log)*12
    tab(d/'replay.csv',replay)
    def key(r):return tuple(str(r[k]) for k in ('group','snr','rep','arm','ref','spectrum','design'))
    prior={key(r):r for r in rows(prev/'trials.csv')}
    drift=[]
    for r in tr:
        if r['arm'] not in ('TU','TBS','TWB'):continue
        a=prior[key(r)]
        drift.append(dict(group=r['group'],db=r['snr'],stream=r['rep'],method=r['arm'],ref=r['ref'],spectrum=r['spectrum'],
            design=r['design'],**{k:float(r[k])-float(a[k]) for k in ('joint','hits','extras','frf','wave_gain')}))
    tab(d/'differences.csv',drift)
    tab(d/'choices.csv',log);tab(d/'digests.csv',hashes);tab(d/'trials.csv',tr);tab(d/'summary.csv',lab.summary(tr))
    verify_net(net)
    write_ok(d,cpu=torch.backends.cpu.get_cpu_capability(),nfe=nfe,updates=0,teacher=TEACHER,bs=bsh,probe=274132,source=code('measured.py','riskdev.py','RISK.md','rho_estimator.py'),
             control=control,parent=sha(prev/'OK.json'))
if __name__=='__main__':
    tag=sys.argv[1]
    (measured if tag=='risklab' else dev)(tag)

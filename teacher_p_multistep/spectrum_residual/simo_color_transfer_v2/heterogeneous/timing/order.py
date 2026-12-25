"""Order-only contrast. The pre-filter is estimated without targets or held hits."""
from joint_drive import *
methods=base+[k+'+P' for k in base]+['pre'+k for k in base[1:]]
turns=[('preM','M'),('preM','M+P'),('preM','preMU'),('preM','Wjoint'),('preM','preWjoint'),
       ('preM','raw+P'),('M','MU'),('M','Wjoint'),('M+P','M'),('raw+P','raw'),('preMU','MU'),
       ('preWjoint','Wjoint'),('MU','Wjoint'),('preMU','Wjoint'),('M','raw')]
def prepare(net,heads,x,idx,seed,imps,dataset):
    waves=defaultdict(dict);dig=[];cost=0
    for j,k in imps:
        key=3*j+k
        jobs=[];labels=[]
        for db in (0,5):
            for sp in ip.specs:
                job,_,r=ip.perturb(x[j,k],bins,idx,key,sp,db,seed)
                labels.append(dict(dataset=dataset,identity=idx,drive=j,rep=k,db=db,spectrum=sp,**r))
                jobs.append(job)
        u,n=adapt(net,heads,jobs,.03)
        cost+=n
        for (y,K),a,d in zip(jobs,u,labels,strict=True):
            q=dict(raw=y,Wjoint=ip.joint(y,K),**a)
            if d['spectrum']=='W':assert np.array_equal(q['MU'],q['M'])
            assert all(np.isfinite(r).all() for r in q.values())
            dig.append(dict(d,**{m:sha_bytes(z) for m,z in q.items()}))
            w={m:np.fft.rfft(z,axis=-1)[:,bins] for m,z in q.items()}
            w['K']=K[bins];w['y']=y;w['S']=K
            waves[d['db'],d['spectrum']][j,k]=w
    assert cost==len(imps)*8*24
    return waves,dig,cost


def before(net,heads,rows0,ids,f):
    # Estimate directional support only from other noisy hits.
    V,(P,e,g)=restore(rows0,ids,f)
    jobs=[];logs=[];z=[];after=[]
    for i in range(4):
        op=P[i];adj=op.conj().swapaxes(-1,-2)
        for j in ids:
            z0=rows0[i,j]
            y=z0['y'];K=z0['S']
            F=np.fft.rfft(y);A=F.copy()
            A[:,bins]=np.einsum('qij,jq->iq',op,F[:,bins])
            yp=np.fft.irfft(A,n=2048)
            kp=K.copy();kp[bins]=op@K[bins]@adj
            errh=norm(kp-kp.conj().swapaxes(-2,-1))/norm(kp)
            # Symmetrize roundoff, never alter eigenvalues by a ridge or clipping.
            kp=.5*(kp+kp.conj().swapaxes(-2,-1))
            L=np.linalg.cholesky(K[bins])
            PL=op@L
            erc=norm(kp[bins]-PL@PL.conj().swapaxes(-2,-1))/norm(kp[bins])
            i0=np.ones(1025,bool);i0[bins]=False
            errk=norm(kp[i0]-K[i0])/norm(K[i0])
            errf=norm(np.fft.rfft(yp)-A)/norm(A)
            assert max(erc,errh,errf,errk)<1e-10
            spec=np.linalg.eigvalsh(kp)
            assert spec.min()>0
            z.append(np.fft.rfft(yp)[:,bins])
            jobs.append((yp,kp))
            logs.append(dict(drive=i,rep=j,csd_error=erc,adj_error=errh,fft_error=errf,
               outside_error=errk,min_eig=spec.min(),condition=(spec[:,-1]/spec[:,0]).max(),
               data=sha_bytes(y),pre=sha_bytes(yp),K=sha_bytes(K),Knew=sha_bytes(kp),
               spread=np.std(spec)/np.mean(spec)))
    z=np.stack(z).reshape(4,2,3,len(bins))
    comm=norm(weighted(z,f,(0,1))-V['raw+P'])/norm(V['raw+P'])
    assert comm<1e-10
    pred,bill=adapt(net,heads,jobs,.03)
    for idx,(v,(yp,kp)) in enumerate(zip(pred,jobs,strict=True)):
        q=dict(v,Wjoint=ip.joint(yp,kp))
        after.append({k:np.fft.rfft(w)[:,bins] for k,w in q.items()})
        logs[idx].update(commute=comm,**{k:sha_bytes(w) for k,w in q.items()})
    for m in base[1:]:
        z=np.stack([d[m] for d in after]).reshape(4,2,3,len(bins))
        V['pre'+m]=weighted(z,f,(0,1))
    return V,P,logs,bill

def evaluate_order(args):
    label,packs,f,x,chosen,truth=args
    stats=[];modes=[];delta=[];ener=[];archive={}
    for a,b,h in chosen:
        pair0=[a,b]
        V,P=packs[h]
        if label['spectrum']=='W':
            for k in ('','+P'):assert np.array_equal(V['M'+k],V['MU'+k])
        fitted={n:detect(H) for n,H in V.items()}
        # No reference from below enters restore or pole detection on the processed FRFs.
        same=weighted(x,f,pair0)
        held=weighted(x,f,[h])
        ref={'held':detect(held),'same':detect(same)} if truth is None else {'physical':truth}
        tag=dict(label,holdout=h)
        rawerr=V['raw']-same
        ideal=apply_gate(P,same)
        projected=apply_gate(P,rawerr)
        closure=norm(V['raw+P']-ideal-projected)/norm(V['raw+P'])
        assert closure<1.e-11
        ener.append(dict(tag,closure=closure,op=sha_bytes(P),ratio=norm(projected)/norm(rawerr)))
        for anchor,target in ref.items():
            found={};reported={}
            for m in methods:
                met,ix,cm,yes=score(target,fitted[m])
                entry=dict(tag,anchor=anchor,method=m,**met,rel=norm(V[m]-same)/norm(same),
                           held_frf=norm(V[m]-held)/norm(held),digest=sha_bytes(V[m]))
                stats.append(entry);found[m]=yes;reported[m]=met
                for i,u in enumerate(target):
                    v=fitted[m][ix[i]] if i in ix else None
                    modes.append(dict(tag,anchor=anchor,method=m,mode=i,fd=u['f'],zeta=u['z'],weak=u.get('weak'),
                                   near_mode=u.get('near'),paired=int(i in ix),joint=int(i in yes),mac=cm.get(i),
                                   freq=v['f'] if v else None,damping=v['z'] if v else None))
            for x0,y in turns:
                i=reported[x0];j=reported[y]
                p=i['P']+i['R'];q=j['P']+j['R']
                j0=j['J'];j1=i['J']
                dj=(j1-j0)*(1/p+1/q) if p*q else None
                dp=(j1+j0)*(1/p-1/q) if p*q else None
                if p*q:assert abs(i['f1']-j['f1']-dj-dp)<1e-12
                delta.append(dict(tag,anchor=anchor,method=x0,base=y,hit_effect=dj,count_effect=dp,
                        gain=len(found[x0]-found[y]),lost=len(found[y]-found[x0]),both=len(found[x0]&found[y])))
    return stats,modes,delta,ener,archive
def run_order(tag):
    import gzip,csv
    d=site/tag;group=int(tag[1:])
    checks=check()
    hist=verify(site/'clockgate')
    t=site/f'K{group:02d}'
    assert hist['inputs'][t.name]==sha(t/'OK.json') and verify(t)['updates']==0
    with gzip.open(t/'identity.csv.gz','rt') as fp:old=list(csv.DictReader(fp))
    case=ip.sf.CASES[group]
    reg=ip.take(case);F=load_forces(ip,case,reg)
    native=np.stack([a[1] for a in reg]).reshape(4,3,3,2048)
    fd=resample(F,2048,axis=-1)
    spec=np.fft.rfft(fd,axis=-1)[...,bins]
    physics=[];sets=[]
    for cell in range(8):
        meta,ctrl,truth,x,f=reference_check(200+group,cell,case,F)
        meta['id']-=1600
        assert np.allclose(f,fd,rtol=1.e-13,atol=1.e-13)
        physics.append(dict(meta,structure_key=f'277101/{200+group}/{cell}',clean_f1=ctrl[1]['f1']))
        label={k:meta[k] for k in ('id','cell','nmode','near','high','case')}
        sets.append((dict(label,dataset='sim'),19200+meta['id'],truth,x))
    sets.append((dict(id=group,cell=-1,nmode=None,near=None,high=None,case=case,dataset='field'),9300+group,None,native))
    tab(d/'physics.csv',physics)
    net,heads=models()
    q=[];records=[];bill=0;metrics=[];modes=[];moves=[];energy=[];logs=[]
    def done(a):
        s,r,t,g,v=a.result();metrics.extend(s);modes.extend(r);moves.extend(t);energy.extend(g)
        if v:np.savez_compressed(d/(s[0]['dataset']+'.npz'),**v)
    with ProcessPoolExecutor(max_workers=2) as pool:
        for tag0,idx,truth,x in sets:
            imp=[(j,k) for j in range(4) for k in range(3 if truth is None else 2)]
            jobs,inputs,n=prepare(net,heads,x,idx,277531 if truth is None else 277521,imp,tag0['dataset'])
            records.extend(inputs);bill+=n
            X=np.fft.rfft(x,axis=-1)[...,bins]
            for (db,sp),bank in jobs.items():
                groups=folds if truth is None else folds[:1]
                packs={}
                for a,b,h in groups:
                    V,P,records0,n0=before(net,heads,bank,[a,b],spec[:,[a,b]])
                    bill+=n0
                    packs[h]=(V,P)
                    logs.extend(dict(tag0,db=db,spectrum=sp,holdout=h,**s) for s in records0)
                q.append(pool.submit(evaluate_order,(dict(tag0,db=db,spectrum=sp),packs,spec,X,groups,truth)))
                if len(q)>3:done(q.pop(0))
            print('Completed',idx,bill,len(metrics),flush=True)
        for a in q:done(a)
    verify_net(net)
    assert len(records)==608 and len(metrics)==(8*8+2*8*3)*11 and len(moves)==112*len(turns) and bill==31488
    assert len(energy)==88 and len(logs)==704
    gztab(d/'covariances.csv.gz',logs)
    for k in ('Y','innovation'):assert not {r[k] for r in old}&{r[k] for r in records}
    tab(d/'scores.csv',metrics);tab(d/'changes.csv',moves);tab(d/'energy.csv',energy)
    gztab(d/'modes.csv.gz',modes);gztab(d/'identity.csv.gz',records)
    src=code('orientation.py','heterogeneous/fixture.py','heterogeneous/marginal_noise.py','heterogeneous/truss.py',
          'heterogeneous/structure_files.py','../../../scripts/ippt_plscf.py','../../../scripts/ippt_audit.py',
          'heterogeneous/spatial/stable_ties.py','heterogeneous/spatial/arrays.py',
          *['heterogeneous/timing/'+k for k in ('paired.py','PROTOCOL.md','known_system.py','DRIVE_PROTOCOL.md','drive_support.py','joint_drive.py','ORDER_PROTOCOL.md','order.py')])
    write_ok(d,teacher=TEACHER,bs=bsh,nfe=bill,updates=0,source=src,case=case,checks=checks,
       previous=sha(site/'clockgate'/'OK.json'),count=len(metrics),inputs=len(records),drive=sha_bytes(fd),freq=bins.tolist())
if __name__=='__main__':run_order(sys.argv[1])

"""Fresh four-drive paired benchmark. Inference uses only raw response, force and artificial noise CSD."""
from paired import *
from drive_support import common,apply_gate,check
from crio import read
root=Path(__file__).resolve().parent
site=root/'artifacts'
base=['raw','Wjoint','MU','M']
methods=base+[k+'+P' for k in base]
turns=[('M+P','M'),('MU+P','MU'),('raw+P','raw'),('Wjoint+P','Wjoint'),('M','MU'),
       ('M+P','MU+P'),('M+P','raw+P'),('M+P','Wjoint+P'),('M+P','Wjoint'),
       ('M','Wjoint'),('MU','Wjoint'),('M','raw')]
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
            w['K']=K[bins]
            waves[d['db'],d['spectrum']][j,k]=w
    assert cost==len(imps)*8*24
    return waves,dig,cost

def restore(rows0,ids,f):
    col={m:np.stack([[rows0[j,k][m] for k in ids] for j in range(4)]) for m in base+['K']}
    matrices=common(col['raw']/f[:,:,None,:],f,col['K'])
    P,s,g=matrices
    V={m:weighted(col[m],f,(0,1)) for m in base}
    V.update({m+'+P':apply_gate(P,V[m]) for m in base})
    assert all(np.isfinite(u).all() for u in V.values())
    return V,matrices

def evaluate_drive(args):
    label,rows0,f,x,chosen,truth=args
    stats=[];modes=[];delta=[];ener=[];archive={}
    for a,b,h in chosen:
        pair0=[a,b]
        V,(P,e,g)=restore(rows0,pair0,f[:,pair0])
        if label['spectrum']=='W':
            for k in ('','+P'):assert np.array_equal(V['M'+k],V['MU'+k])
        fitted={n:detect(H) for n,H in V.items()}
        # No reference from below enters restore or pole detection on the processed FRFs.
        same=weighted(x,f,pair0)
        held=weighted(x,f,[h])
        ref={'held':detect(held),'same':detect(same)} if truth is None else {'physical':truth}
        tag=dict(label,holdout=h)
        if (label['id']%8==0 or label['dataset']=='field') and label['db']==0 and label['spectrum']=='R' and h==2:
            archive={**V,'same':same,'held':held,'g':g,'freq':hz} if truth is not None else {'g':g,'freq':hz}
        ben=norm(same)**2
        for k in base:
            H=V[k];d=H-V[k+'+P']
            linear=2*np.vdot(H-same,d).real/ben
            cost=norm(d)**2/ben
            before=norm(H-same)**2/ben;after=norm(H-d-same)**2/ben
            assert abs(linear-cost-before+after)<1.e-10
            bias=norm(same-apply_gate(P,same))**2/ben
            noise=norm(apply_gate(P,H-same))**2/ben
            cross=after-noise-bias
            direct=2*np.vdot(apply_gate(P,same)-same,apply_gate(P,H-same)).real/ben
            assert abs(cross-direct)<1.e-10
            ener.append(dict(tag,method=k,linear=linear,cost=cost,before=before,after=after,net=before-after,
               clean_distortion=bias,propagated=noise,interaction=cross,
               min_gain=g[...,0].mean(),mid_gain=g[...,1].mean(),negative=(e<0).mean(),
               matrices=sha_bytes(P)))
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
def run_drive(tag):
    import gzip,csv
    d=site/tag;group=int(tag[1:])
    checks=check()
    hist=verify(site/'clocksum')
    t=site/f'T{group:02d}'
    assert hist['inputs'][t.name]==sha(t/'OK.json') and verify(t)['updates']==0
    with gzip.open(t/'identity.csv.gz','rt') as fp:old=list(csv.DictReader(fp))
    case=ip.sf.CASES[group]
    reg=ip.take(case);F=load_forces(ip,case,reg)
    native=np.stack([a[1] for a in reg]).reshape(4,3,3,2048)
    fd=resample(F,2048,axis=-1)
    spec=np.fft.rfft(fd,axis=-1)[...,bins]
    physics=[];sets=[]
    for cell in range(8):
        meta,ctrl,truth,x,f=reference_check(100+group,cell,case,F)
        meta['id']-=800
        assert np.allclose(f,fd,rtol=1.e-13,atol=1.e-13)
        physics.append(dict(meta,structure_key=f'277101/{100+group}/{cell}',clean_f1=ctrl[1]['f1']))
        label={k:meta[k] for k in ('id','cell','nmode','near','high','case')}
        sets.append((dict(label,dataset='sim'),18200+meta['id'],truth,x))
    sets.append((dict(id=group,cell=-1,nmode=None,near=None,high=None,case=case,dataset='field'),9200+group,None,native))
    tab(d/'physics.csv',physics)
    net,heads=models()
    q=[];records=[];bill=0;metrics=[];modes=[];moves=[];energy=[]
    def done(a):
        s,r,t,g,v=a.result();metrics.extend(s);modes.extend(r);moves.extend(t);energy.extend(g)
        if v:np.savez_compressed(d/(s[0]['dataset']+'.npz'),**v)
    with ProcessPoolExecutor(max_workers=2) as pool:
        for tag0,idx,truth,x in sets:
            imp=[(j,k) for j in range(4) for k in range(3 if truth is None else 2)]
            jobs,inputs,n=prepare(net,heads,x,idx,277331 if truth is None else 277321,imp,tag0['dataset'])
            records.extend(inputs);bill+=n
            X=np.fft.rfft(x,axis=-1)[...,bins]
            for (db,sp),bank in jobs.items():
                q.append(pool.submit(evaluate_drive,(dict(tag0,db=db,spectrum=sp),bank,spec,X,folds if truth is None else folds[:1],truth)))
                if len(q)>3:done(q.pop(0))
            print('Completed',idx,bill,len(metrics),flush=True)
        for a in q:done(a)
    verify_net(net)
    assert len(records)==608 and len(metrics)==(8*8+2*8*3)*8 and len(moves)==112*len(turns) and bill==14592
    assert len(energy)==88*4
    for k in ('Y','innovation'):assert not {r[k] for r in old}&{r[k] for r in records}
    tab(d/'scores.csv',metrics);tab(d/'changes.csv',moves);tab(d/'energy.csv',energy)
    gztab(d/'modes.csv.gz',modes);gztab(d/'identity.csv.gz',records)
    src=code('orientation.py','heterogeneous/fixture.py','heterogeneous/marginal_noise.py','heterogeneous/truss.py',
          'heterogeneous/structure_files.py','../../../scripts/ippt_plscf.py','../../../scripts/ippt_audit.py',
          'heterogeneous/spatial/stable_ties.py','heterogeneous/spatial/arrays.py',
          *['heterogeneous/timing/'+k for k in ('paired.py','PROTOCOL.md','known_system.py','DRIVE_PROTOCOL.md','drive_support.py','joint_drive.py')])
    write_ok(d,teacher=TEACHER,bs=bsh,nfe=bill,updates=0,source=src,case=case,checks=checks,
       previous=sha(site/'clocksum'/'OK.json'),count=len(metrics),inputs=len(records),drive=sha_bytes(fd),freq=bins.tolist())
if __name__=='__main__':run_drive(sys.argv[1])

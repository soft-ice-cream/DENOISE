"""Known-force paired measurements. Same single measured hammer, response-only perturbation.
The inference routine accepts no clean waveform or other strike.
"""
from rho_estimator import *
import sys,json
import measured as reference
from concurrent.futures import ProcessPoolExecutor

def import_m(site,q):
    assert site=='IPPT' and q in range(1,7)
    path=home/'temporary'
    meta=read(path/'measured.json')
    fn=path/f'position{q}.npz'
    assert meta['output'][fn.name]==sha(fn) and meta['script']==sha(home/'ippt_stage.py')
    with np.load(fn,allow_pickle=False) as f:x,force,tags,names=[f[k] for k in ('y','f','tags','names')]
    assert x.shape==force.shape==(189,N)
    groups=[]
    for axis in 'XYZ':
        for num in (1,2):
            tag=f'M{q}{axis}g{num}'
            idx=np.stack([np.flatnonzero(tags==tag+'h'+str(j)) for j in (1,2,3)])
            assert idx.shape==(3,9 if num==1 else 12)
            F=np.fft.rfft(force[idx])[:,:,40:301]
            assert np.allclose(F,F[:,0:1],rtol=1.e-10,atol=1.e-10)
            good=np.min(abs(F[:,0])/abs(F[:,0]).max(1,keepdims=True),axis=0)>=.1
            assert good.sum()>=130
            groups.append((tag, np.arange(160,1201,4)[good],F[:,0,good],idx,np.arange(40,301)[good]))
    assert sorted(np.concatenate([v[3].ravel() for v in groups]))==list(range(len(x)))
    return x,force,groups

def paired(tag,name='IPPT',seed=274125,reps=(0,),designs=('band',),loader=reference.get_data,album=False):
    dest=data/tag
    net,bs=models()
    X,force,g=loader(name)
    assert X.shape==force.shape and X.shape[1]==N
    pan=reference.lab.prepare(name,X,g)
    ids=[q[3] for q in pan]
    M=[metric(v[2],v[4]) for v in pan]
    choices=[];tr=[];idsum=[];log=[];base=[];ex={};counts=0
    if album:
        ex.update(X=X[ids[0]],force=force[ids[0][0]],bins=pan[0][4],group=pan[0][0],other=pan[0][5][1][1])
    for group,f,F,I,bins,refs in pan:
        same=refs[0][1];other=refs[1][1]
        a,b=[r[2] for r in refs]
        pairs=reference.lab.pair(b,a,8 if name=='IPPT' else .5)
        good=sum(reference.lab.mac(b[i]['shape'],a[j]['shape'])>=.8 for i,j in pairs.items())
        base.append(dict(group=group,same=len(a),other=len(b),freq=len(pairs),joint=good,
            frf=np.linalg.norm(same-other)/np.linalg.norm(other),measured=sha_bytes(X[I]),force=sha_bytes(F),channels=len(I),
            bins=len(bins),fmin=min(f),fmax=max(f),peak=int(abs(force[I[0]]).argmax())))
    tab(dest/'unperturbed.csv',base)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for rep in reps:
            z=np.random.default_rng([seed,rep]).standard_normal(X.shape)
            for design in designs:
                for db in (0,5):
                    for spec,d in zip('WDL',train.shapes()):
                        y,s,t=reference.noisy(X,pan,db,d,design,z)
                        log.extend(dict(r,db=db,rep=rep,design=design,spectrum=spec) for r in t)
                        keep=['raw','U','BS','CE4','Wiener','Wjoint','TU','TBS','TWB']
                        waves,n=predict(net,bs,y,s,d,ids,force,.03,keep)
                        counts+=n
                        a,q,n=estimate(net,bs,y,s,d,ids,M,[seed+100,rep,db],force,.03,also=True)
                        counts+=n
                        for k in ('U','BS','WB'):assert np.array_equal(waves['T'+k],a[k])
                        if spec=='W':assert np.array_equal(waves['BS'],waves['U']) and np.array_equal(waves['TBS'],waves['TU'])
                        waves.update(S=a['S'],H=a['H'],TWU=a['WU'])
                        validate(q,ids,M,s,d,X,a)
                        for row,p0 in zip(q,pan):
                            choices.append(dict(id=p0[0],design=design,rep=db,stream=rep,spectrum=spec,**row))
                        if album and rep==min(reps) and design=='band':
                            ex.update({f'{spec}{db}_{m}':v[ids[0]] for m,v in waves.items()})
                        for m,v in waves.items():
                            idsum.append(dict(method=m,rep=rep,db=db,spectrum=spec,design=design,wave=sha_bytes(v)))
                        jobs=[(name,pan,w,rep,db,m,spec,design,X,y) for m,w in waves.items()]
                        for rec in pool.map(reference.to_pol,jobs):tr.extend(rec)
                        print(tag,rep,design,db,spec,len(waves),counts,len(tr),flush=True)
    if album:np.savez_compressed(dest/'examples.npz',**ex)
    assert len(tr)==2*len(pan)*len(idsum)
    assert all(np.isfinite([r['frf'],r['wave_gain']]).all() for r in tr)
    verify_net(net)
    tab(dest/'exposure.csv',log);tab(dest/'trials.csv',tr);tab(dest/'digests.csv',idsum)
    tab(dest/'summary.csv',reference.summary(tr));tab(dest/'choices.csv',choices)
    add=[]
    if name=='IPPT' and tag.startswith('M'):
        save(dest/'identity.json',read(home/'temporary'/'measured.json'))
        add=['ippt_stage.py','../../../scripts/ippt_audit.py']
    write_ok(dest,nfe=counts,seed=seed,streams=list(reps),site=name,records=len(tr),teacher=TEACHER,updates=0,bs=bsh,
        source=code('field_eval.py','measured.py','rho_estimator.py','RISK.md','CONFIRM.md','../p1_white_simo_v1/injection.py',
                       '../p1_simo_validation_v1/field.py','../../../scripts/ippt_plscf.py',*add),inventory=sha(data/'inventory/OK.json'))
if __name__=='__main__':
    tag=sys.argv[1]
    if tag.startswith('M'):
        q=int(tag[1:])
        paired(tag,seed=274140+q,loader=lambda name:import_m(name,q))
    elif tag=='ippt':
        paired(tag,seed=274125,reps=(0,1),designs=('band','full'),album=True)
    else:raise ValueError(tag)

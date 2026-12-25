"""Locked four-column FRF intervention. A different hit supplies the reference."""
from ema_ippt import *
from arrays import gztab,check,outdir
from residue_audit import FREQ,decompose,fixed_modes
import directions as dr
from ema_effects import parts
from numpy.linalg import norm
points=('E1Z','E2Z','E3Z','E4Z')
seeds=(274921,276101,276102)
folds=((1,2,3),(2,3,1),(3,1,2))
def detect(h):
    return stable(h.transpose(2,1,0),FREQ)

def scores(r,z):
    ix=pair(r,z,8)
    vals=[]
    for i,j in ix.items():
        a,b=r[i],z[j];w=mac(a['shape'],b['shape'])
        s=dr.local_shape(a['shape'],b['shape'])
        vals.append(dict(target=i,reported_index=j,ref_freq=a['f'],freq=b['f'],mac=w,passed=int(w>=.8),
                  df=abs(b['f']-a['f']),dzpp=100*abs(b['z']-a['z']),dz_signed_pp=100*(b['z']-a['z']),
                  fraction=b['fraction'],dmpc=abs(mpc(b['shape'])-mpc(a['shape'])),
                  fn_rel=abs(b['f']/a['f']*np.sqrt((1-a['z']**2)/(1-b['z']**2))-1),
                  **s))
    def avg(n):
        a=[p[n] for p in vals if p[n] is not None]
        return np.mean(a) if a else None
    n=len(r)+len(z);assert n>0
    w=sum(q['passed'] for q in vals)
    a=dict(refs=len(r),reported=len(z),matched=len(ix),joint=w,extra=len(z)-len(ix),
           joint_f1=2*w/n,f1=2*len(ix)/n,soft_f1=2*sum(q['mac'] for q in vals)/n,
           **{k:avg(k) for k in ('mac','dmpc','fraction','dzpp','dz_signed_pp','fn_rel','phase_loss')})
    return a,vals

def run_exposure(reg,tag,waves):
    G={(r[0]['point'],int(r[0]['rep'])):r for r in reg}
    bins=np.arange(40,301)
    out=[];links=[];gain=[];cross=[];flip=[];detail=[]
    assert all(np.array_equal(v[3],bins) for v in G.values())
    cache={}
    for i,j,h in folds:
        ref=np.stack([G[d,h][5][0] for d in points])
        r=detect(ref)
        for ids in [(i,),(j,),(i,j)]:
            assert h not in ids
            label=dict(tag,N=len(ids),holdout=h,rep='+'.join(map(str,ids)))
            F=np.array([[G[d,t][2] for d in points] for t in ids])[:,:,None,:]
            def matrix(arm):
                a=np.array([[waves[G[d,t][0]['impact']][arm] for d in points] for t in ids])
                return combine(np.fft.rfft(a,axis=-1)[...,bins],F)
            base=np.array([G[d,h][4][0] if len(ids)==2 else G[d,ids[0]][5][0] for d in points])
            u,m=matrix('MU'),matrix('M')
            bank,diag=dr.variants(u,m)
            bank.update(raw=matrix('raw'),Wjoint=matrix('Wjoint'))
            if tag['spectrum']=='W':assert np.array_equal(u,m)
            for arm,H in bank.items():
                key=(ids,arm if (arm in ('raw','MU','Wjoint') or tag['spectrum']!='W') else 'MU')
                if key not in cache:cache[key]=detect(H)
                cache[ids,arm]=cache[key]
            gain.append(dict(label,**diag,**dr.score_terms(base,u,m),**{'out_'+k:v for k,v in dr.score_terms(ref,u,m).items()}))
            tot,q=decompose(label,u,m,cache[ids,'MU'],cache[ids,'M'],r)
            cross.append(tot);flip.extend(q)
            matched={}
            for arm,H in bank.items():
                lab=dict(label,method=arm)
                val,vec=scores(r,cache[ids,arm])
                matched[arm]=([val[k] for k in ('refs','reported','matched','joint')],{s['target']:s['passed'] for s in vec})
                same=dr.geometry(base,H)
                held=dr.geometry(ref,H)
                out.append(dict(lab,**val,**held,**{'same_'+k:v for k,v in same.items()},**fixed_modes(H,r),digest=sha_bytes(H)))
                links.extend(dict(lab,**a) for a in vec)
            for a,b in [('M','MU'),('Norm','M'),('Norm','MU'),('Col','Norm'),('Axis','M'),('Amp','M'),('Ph','M'),('Dir','M')]:
                va,ca=matched[a];vb,cb=matched[b]
                detail.append(dict(label,first=a,second=b,**parts(va,vb,ca,cb)))
            assert abs(tot['total_pp']-detail[-8]['total_pp'])<1e-8
    return out,links,gain,cross,flip,detail

def run(tag):
    verified=check()
    idx=int(tag[1:]);out=outdir/tag
    case=ip.sf.CASES[idx]
    reg=ip.take(case)
    assert len(reg)==12
    old=D/f'F{idx:02d}';orig=D/f'L{idx:02d}'
    assert verify(old)['case']==verify(orig)['case']==case
    verify(D/f'O{idx:02d}')
    key=lambda r:(r['impact'],int(r['db']),r['spectrum'])
    prev={key(v):v for v in rows(orig/'exposure.csv')}
    old2={key(v):v for v in rows(D/f'O{idx:02d}/exposure.csv')}
    bh={key(v)+(v['method'],):v for v in rows(old/'replay.csv')}
    net,heads=models();bill=0;exposed=[];result=[[] for k in range(6)]
    def collect(task):
        for q,v in zip(result,task.result(),strict=True):q.extend(v)
    queue=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for seed in seeds:
            data=defaultdict(dict)
            for b,(p,x,F,bins,other,same) in enumerate(reg):
                jobs=[];entries=[]
                for db in (0,5):
                    for sp in ip.specs:
                        job,_,v=ip.perturb(x,bins,9100+idx,b,sp,db,seed)
                        lab=dict(case=case,db=db,spectrum=sp,impact=p['impact'],**v)
                        k=key(lab);a=prev[k];o=old2[k]
                        assert all(a[field]==lab[field]==o[field] for field in ('K','diagonal'))
                        for field in ('Y','innovation'):
                            assert (a[field]==lab[field])==(seed==seeds[0])
                            assert o[field]!=lab[field]
                        jobs.append(job);entries.append(lab)
                preds,n=adapt(net,heads,jobs,.03);bill+=n
                for (y,K),v,r in zip(jobs,preds,entries,strict=True):
                    v.update(raw=y,Wjoint=ip.joint(y,K))
                    data[r['db'],r['spectrum']][p['impact']]=v
                    for method,w in v.items():
                        h=sha_bytes(w);r[method]=h
                        if seed==seeds[0]:
                            r['exact_'+method]=int(bh[key(r)+(method,)]['hash']==h)
                    exposed.append(r)
            for (db,sp),waves in data.items():
                queue.append(pool.submit(run_exposure,reg,dict(case=case,seed=seed,db=db,spectrum=sp),waves))
                if len(queue)>3:collect(queue.pop(0))
            print(case,seed,bill,len(result[0]),flush=True)
        for task in queue:collect(task)
    verify_net(net)
    assert bill==6912 and len(exposed)==288 and len(result[0])==3*8*9*12
    assert len(set(p['Y'] for p in exposed))==288
    def lab(r):return (r['spectrum'],int(r['db']),int(r['holdout']),int(r['N']),r['rep'],r['method'])
    previous={lab(r):r for r in rows(old/'single_pairs.csv') if r['layout']=='multi_ref' and r['spectrum']!='native'}
    replay=[]
    for r in result[0]:
        if r['seed']!=seeds[0] or lab(r) not in previous:continue
        z=previous[lab(r)]
        replay.append(dict(**{k:r[k] for k in ('case','spectrum','db','holdout','N','rep','method')},
                joint_delta=r['joint_f1']-float(z['joint_f1']),same_delta=r['same_rel']-float(z['same_frf']),
                frf_delta=r['rel']-float(z['frf']),previous=z['joint_f1'],now=r['joint_f1']))
    assert len(replay)==len(previous)==288
    assert max(abs(v['same_delta']) for v in replay)<1.e-6
    for k,v in zip(('results','links','energy','factors','cubes','decomposition'),result,strict=True):
        if k in ('links','cubes'):gztab(out/(k+'.csv.gz'),v)
        else:tab(out/(k+'.csv'),v)
    tab(out/'identity.csv',exposed);tab(out/'replay.csv',replay)
    src=code('orientation.py','heterogeneous/fixture.py','heterogeneous/marginal_noise.py',
        'heterogeneous/structure_files.py','heterogeneous/truss.py','heterogeneous/ema_ippt.py',
        'heterogeneous/ema_effects.py','../../../scripts/ippt_plscf.py','../../../scripts/ippt_audit.py',
        *('heterogeneous/spatial/'+s for s in ['DESIGN.md','directions.py','arrays.py','residue_audit.py','field.py']))
    write_ok(out,updates=0,nfe=bill,operator=verified,teacher=TEACHER,bs=bsh,
             source=src,observations=len(exposed),seeds=seeds,conditions=len(result[2]),case=case,previous=sha(old/'OK.json'))

if __name__=='__main__':run(sys.argv[1])

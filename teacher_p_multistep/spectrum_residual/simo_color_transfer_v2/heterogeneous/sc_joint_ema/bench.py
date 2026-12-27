"""Shared frozen inference. No measurement labels in single.py."""
from book import *
import book,sys,traceback,multiprocessing as mp
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from sources import parent,q
from panel import preparation,shots,build_cal,conditions
from mg_extension import new_heads
from single import single,quiet,test
from chains import trace
from cross_validation import grade,err,pair
from mfscore import estimate_modes
from diagnose import vector_archive

ps=q.ps
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'artifacts'
GRID=ROOT.parent/'mc_grid_refit'
spatial=['MC','A0','A1','Tune0','Tune1']
primary=['Ws','C','SA0','SA1','ST0','ST1']
def energy(x):return np.sum(abs(x)**2)
def aligned(r,v):
    r=r/np.linalg.norm(r);v=v/np.linalg.norm(v)
    v=v*np.exp(-1j*np.angle(np.vdot(r,v)))
    ix=np.argsort(abs(r))
    d={}
    for lab,i in [('node',ix[0]),('peak',ix[-1])]:
        d[lab+'_complex']=abs(v[i]-r[i]);d[lab+'_amp']=abs(v[i])-abs(r[i])
        d[lab+'_phase']=abs(np.angle(v[i]*r[i].conj())) if min(abs(r[i]),abs(v[i]))>1e-6*max(abs(r)) else None
    return d

def score(tag,H,f,X,F,Z,D,ref,hist,rows,arr):
    sim=tag['panel']=='Q';tol=.5 if tag['panel']=='F' else 8.
    key=f"{tag['case']}_{tag['holdout']}_"
    results={}
    for m,a in H.items():
        L,_=trace(a,f,tol==.5)
        for g in [3,4]:
            modes=L if g==3 else [v for v in L if v['orders']>=4]
            results[m,g]=estimate_modes(modes,f,a)
    ref=ref()
    if sim:
        far=np.min(abs(f[:,None]-[v['f'] for v in ref]),axis=1)>8
        level=np.sqrt(np.sum(abs(H['raw'])**2,axis=(0,1)))
        mask=far&(level<=np.quantile(level[far],.25))
        gen=np.random.default_rng([299021,tag['uid'],tag['case']])
        other=gen.choice(np.flatnonzero(far&~mask),int(mask.sum()),replace=False)
    for m,a in H.items():
        if sim and m in primary:arr[key+m+'_H']=a
        for g in [3,4]:
            fit,R,L=results[m,g]
            z,ix,mm,yes=grade(ref,L,tol)
            raw=results['raw',g][2];links=pair(raw,L,tol)
            new=set(range(len(L)))-set(links.values())
            old=hist.get((tag['case'],tag['holdout'],m,g))
            if m=='raw':assert old is not None and (old.P,old.J)==(len(L),len(yes))
            near={i for i,v in enumerate(ref) if v.get('near')}
            weak={i for i,v in enumerate(ref) if v.get('weak')}
            row=dict(tag,method=m,gate=g,archive=0,**{k:z[k] for k in ['P','R','J','paired','unmatched','rejected','f1','df','dz']},
                weak=len(weak),weak_joint=len(weak&yes),near_both=int(near<=yes) if near else None,
                forecast=err(fit*F[0],X[0]),modal_frf=err(fit,X[1]),direct=err(a,X[1]),
                err_energy=D[m],paired_energy=Z,add=len(new),remove=len(raw)-len(links),extra=len(new-set(ix.values())),
                swap=int(len(L)==len(raw) and len(new)>0),old_diff=int((old.P,old.J)!=(len(L),len(yes))) if old else None)
            rows['scores'].append(row)
            if g==4:continue
            vector_archive(arr,key+m,L,R)
            row['Hhash']=ps.digest(a)
            assign={j:i for i,j in ix.items()}
            for j,v in enumerate(L):
                i=assign.get(j)
                rows['poles'].append(dict(case=tag['case'],holdout=tag['holdout'],method=m,j=j,order=v['order'],chain=v['chain'],
                    length=v['orders'],hz=v['f'],damp=v['z'],new=int(j in new),ref=i,mac=mm.get(i),hit=int(i in yes)))
            exact=estimate_modes(ref,f,a)[2] if sim else None
            for i,r in enumerate(ref):
                j=ix.get(i)
                detail=dict(case=tag['case'],holdout=tag['holdout'],method=m,ref=i,j=j,hz=r['f'],mac=mm.get(i),
                    hit=int(i in yes),weak=r.get('weak'),near=r.get('near'))
                if j is not None:detail.update(aligned(r['shape'],L[j]['shape']))
                if sim:
                    detail.update({'fixed_'+k:v for k,v in aligned(r['shape'],exact[i]['shape']).items()})
                    detail['fixed_mac']=abs(np.vdot(r['shape'],exact[i]['shape']))**2/(energy(r['shape'])*energy(exact[i]['shape']))
                rows['reference'].append(detail)
            if sim and tag['kind']=='Probe' and m in primary:
                rec=dict(tag,method=m,flat=energy((a-H['raw'])[...,mask]),total=energy(a-H['raw']),bins=int(mask.sum()),extra=row['extra'])
                for lab,loc in [('restored',mask),('control',other)]:
                    u=a.copy();u[...,loc]=H['raw'][...,loc]
                    v=trace(u,f,False)[0]
                    rec[lab]=len(set(range(len(v)))-set(pair(raw,v,tol).values())-set(pair(ref,v,tol).values()))
                rows['flat'].append(rec)
    return ref,results

def process(item,net,heads,d):
    pn,uid,site,x,force,modal,ck=item
    start=time.time();cpu=time.process_time();sim=pn=='Q'
    path=d/str(uid);path.mkdir()
    old=OLD/'artifacts'/(pn+d.name[1:])/str(uid)
    ledger=read(old/'ledger.json')
    assert ledger['raw']==ps.digest(x) and ledger['force']==ps.digest(force)
    calls=load(old,'calls')
    hist={(r.case,r.holdout,r.method,r.gate):r for r in load(old,'scores').itertuples() if r.reference==('truth' if sim else 'held')}
    archive=np.load(old/'complex.npz')
    base=x[:,:2] if sim else x
    raw=base.reshape(-1,x.shape[-2],2048)
    bins=ps.grid(pn);f=bins*(.25 if pn=='F' else 4.)
    X=ps.tx(x,bins);F=ps.tx(force,bins)
    nfe=0;arr={};rows=defaultdict(list)
    for w in q.TAGS:
        for b in 'OV':
            J,log=shots(pn,uid,site,x,b,5,w)
            cals,_=build_cal(pn,uid,b,J,log,True)
            sc=quiet(pn,uid,b,J,log)
            sc['Hot']=sc['L4']*10.**.3
            y=np.stack([v for v,k in J])
            for db,cal,kind in conditions(w):
                low=db==5 and cal=='L4'
                if sim and ((low or kind=='Probe')!=(d.name[0]=='Q')):continue
                if not sim and not low:continue
                r,=calls[(calls.spectrum==w)&(calls.batch==b)&(calls.db==db)&(calls.cal==cal)&(calls.kind==kind)].to_dict('records')
                case=int(r['case'])
                scale=10**((5-db)/20)
                Z=(y-raw)*scale
                obs=y if db==5 else raw if kind=='Probe' else raw+Z
                E,active=cals[cal]
                K=np.stack([k*scale*scale for k in E])
                assert ps.digest(obs)==r['Y'] and ps.digest(K)==r['K_used']
                S=sc[cal]*scale*scale
                sig,n=single(net,heads,obs,S);nfe+=n
                sig.update(raw=obs,Wjoint=np.stack([q.mn.joint(v,k) for v,k in zip(obs,K)]),
                    Wdiag=np.stack([q.mn.joint(v,q.mn.diagonal(k)) for v,k in zip(obs,K)]))
                live=not sim and w!='W'
                if live:
                    from factors import original
                    extra,n=original(net,heads,obs,K,active,S,pn)
                    sig.update(extra);nfe+=n
                tag=dict(panel=pn,site=site,uid=uid,cluster=ck['group'],spectrum=w,batch=b,case=case,db=db,cal=cal,kind=kind)
                rows['calls'].append(dict(tag,Y=r['Y'],K=r['K_used'],S=ps.digest(S),**{k:ps.digest(v) for k,v in sig.items()}))
                spectra={m:ps.tx(v.reshape(base.shape),bins) for m,v in sig.items()}
                noise=ps.tx(Z.reshape(base.shape),bins)
                for i,j,h in (ps.p.folds[:1] if sim else ps.p.folds):
                    ids=[i,j];stamp=dict(tag,holdout=h)
                    H={m:ps.p.weighted(v,F,ids) for m,v in spectra.items()}
                    D={m:energy(v[:,ids]-X[:,ids]) for m,v in spectra.items()}
                    def reference():
                        if sim:return modal[0]
                        k=f'{case}_{h}_held'
                        return [dict(f=a,z=b,shape=v) for (a,b),v in zip(archive[k+'_p'],archive[k+'_v'],strict=True)]
                    ref,sol=score(stamp,H,f,(X[:,h],ps.p.weighted(X,F,ids)),(F[:,h,None,:],),energy(noise[:,ids]),D,reference,hist,rows,arr)
                    if live:
                        from factors import ablate
                        ablate(stamp,H,f,ref,sol,archive,old,rows,arr,X[:,h],F[:,h,None,:])
                    for m in spatial:
                        for g in [3,4]:
                            v=hist[case,h,m,g]
                            data={k:getattr(v,k) for k in ['P','R','J','paired','unmatched','rejected','f1','weak','weak_joint','near_both','forecast','modal_frf','err_energy','paired_energy']}
                            rows['scores'].append(dict(stamp,method=('Old'+m if live else m),gate=g,archive=1,**data))
    archive.close()
    for key,t in rows.items():save(path,key,t)
    np.savez_compressed(path/'vectors.npz',**arr)
    assert max(v.stat().st_size for v in path.iterdir())<95000000
    print('::notice::'+str((pn,uid,nfe,len(rows['scores']),len(rows['targets']),round(time.time()-start,1))),flush=True)
    return dict(uid=uid,nfe=nfe,cpu=time.process_time()-cpu,seconds=time.time()-start)

def worker(args):
    part,items=args
    try:
        net,orig=q.models();q.modelcheck(net,orig)
        heads=new_heads(orig,True,False)
        src=read(OLD/'sources.json')
        assert src['heads']=={k:q.tr.weight_hash(v) for k,v in heads.items()}
        rows=[]
        for i in items:
            item=parent(80700+int(part[1:]),i) if isinstance(i,int) else i
            if isinstance(i,int):
                r=src['parents'][item[1]-645600]
                assert all(r[k]==item[-1][k] for k in ['clean','force','eigen','shape'])
            rows.append(process(item,net,heads,OUT/part))
        q.modelcheck(net,orig)
        assert src['heads']=={k:q.tr.weight_hash(v) for k,v in heads.items()}
        return rows
    except Exception:
        print('::error::'+traceback.format_exc()[-1000:].replace('\n',' / '),flush=True)
        raise

def main(part):
    cfg=read(ROOT/'INPUTS.json')
    for k,v in cfg['blobs'].items():
        data=(ROOT/k).read_bytes()
        assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==v,k
    pre=part=='check'
    key='Q00' if pre else part.replace('S','Q')
    old=OLD/'artifacts'/key
    assert sha(old/'OK.json')==read(OLD/'MANIFEST.json')['blocks'][key]
    for k,v in read(old/'OK.json')['files'].items():assert sha(old/k)==v,k
    if pre:
        net,orig=q.models();q.modelcheck(net,orig)
        heads=new_heads(orig,True,False)
        n=test(net,heads)
        assert n==18
        print('::notice::Single-input controls passed, 18 engineering rows')
        return
    dest=OUT/part;dest.mkdir(parents=True)
    items=list(range(8)) if key[0]=='Q' else preparation(part)
    n=min(len(items),4)
    with ProcessPoolExecutor(n,mp_context=mp.get_context('spawn')) as pool:
        rows=sum(pool.map(worker,[(part,items[i::n]) for i in range(n)]),[])
    bill=sum(u['nfe'] for u in rows)
    assert bill==len(items)*dict(Q=672,S=1248,T=2304,F=2304)[part[0]]
    book.BASE=ROOT
    book.seal(dest,ledger=rows,nfe=bill)
if __name__=='__main__':main(sys.argv[1])

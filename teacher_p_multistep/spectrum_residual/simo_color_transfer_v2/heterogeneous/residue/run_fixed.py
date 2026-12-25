"""Replay exactly the four unmodified estimators and keep only derived diagnostics."""
import sys,csv,gzip
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from fixed_score import evaluate,arms,np,p
from joint_drive import prepare
root=Path(__file__).resolve().parent
repo=root.parents[4]
D=root/'artifacts'
def main(key,only='TKQ',workdir=None,recordings=None):
    i=int(key[1:]);assert key=='F%02d'%i and 0<=i<6
    out=D/key if workdir is None else workdir
    old=p.verify(p.site/'clockrepeat')
    gate=p.verify(D/'rescheck')
    for path,sha in gate['code'].items():assert p.sha(root/path)==sha
    versions={u:p.sha(root/u) for u in ['polefit.py','run_fixed.py','fixed_score.py','PROTOCOL.md']}
    case=p.ip.sf.CASES[i]
    if recordings is None:
        reg=p.ip.take(case);F=p.load_forces(p.ip,case,reg)
        native=np.stack([a[1] for a in reg]).reshape(4,3,3,2048)
    else:F,native=recordings
    fd=p.resample(F,2048,axis=-1)
    spec=np.fft.rfft(fd,axis=-1)[...,p.bins]
    archive={};bill=0;hashchecks=0;verified=0;results=0;arr=0;dev=0.
    net,heads=p.models()
    def join(row,keys):return tuple(str(row[t]) for t in keys)
    with ProcessPoolExecutor(max_workers=2) as workers:
        for j,b in enumerate('TKQ'):
            if b not in only:continue
            a=p.site/f'{b}{i:02d}'
            archive[a.name]=p.sha(a/'OK.json')
            assert archive[a.name]==old['inputs'][a.name]
            prev=p.verify(a)
            assert prev['teacher']==p.TEACHER and prev['bs']==p.bsh and prev['updates']==0
            assert prev['drive']==p.sha_bytes(fd) and prev['case']==case
            for name,h in prev['source'].items():assert p.sha(repo/name)==h,(name,h)
            phys={int(w['cell']):w for w in p.rows(a/'physics.csv')}
            assert len(phys)==8
            k1=['dataset','identity','drive','rep','db','spectrum']
            k2=['dataset','id','holdout','db','spectrum','method']
            with gzip.open(a/'identity.csv.gz','rt') as f:ident={join(o,k1):o for o in csv.DictReader(f)}
            prior={join(o,k2):o for o in p.rows(a/'scores.csv') if o['method'] in arms and
                o['anchor']==('held' if o['dataset']=='field' else 'physical')}
            assert (len(ident),len(prior))==(608,352)
            scored=[];modes=[];cross=[];replayed=[];linked=[];q=[]
            def done(t):
                for dst,data in zip((scored,modes,cross,replayed,linked),t.result(),strict=True):
                    dst.extend(data)
            for cell in [*range(8),-1]:
                if cell==-1:
                    labels=dict(dataset='field',id=i,uid=i,case=case,batch=b,cell=cell)
                    truth=R=None;x=native;idx=9100+100*j+i;seed=277131+200*j
                else:
                    G=p.structure(j*100+i,cell)
                    meta,poles,coeff,vec,truth=G
                    x,f,z,ctrl=p.response(F,G)
                    for k in ('force','clean','eigen','shape'):assert ctrl[k]==phys[cell][k],(b,i,cell,k)
                    assert np.array_equal(f,fd)
                    rid=8*i+cell;m=len(truth)
                    labels=dict(dataset='sim',id=rid,uid=j*48+rid,case=case,batch=b,cell=cell)
                    idx=17200+1000*j+rid;seed=277121+200*j
                    R=(poles[:m,None,None]**2/(poles[:m,None,None]-poles[:m,None,None].conj()))*coeff[:m].transpose(0,2,1)
                    for r,g in zip(R,truth,strict=True):
                        assert p.mac(np.linalg.svd(r)[0][:,0],g['shape'])>1-1.e-11
                imp=[(u,k) for u in range(4) for k in range(3 if truth is None else 2)]
                bank,log,n=prepare(net,heads,x,idx,seed,imp,labels['dataset'])
                bill+=n
                for o in log:
                    t=ident.pop(join(o,k1))
                    for name in ['Y','K','innovation','diagonal',*arms]:
                        assert o[name]==t[name],(key,labels,join(o,k1),name,t[name],o[name])
                        hashchecks+=1
                X=np.fft.rfft(x,axis=-1)[...,p.bins]
                for (db,sp),rows in bank.items():
                    q.append(workers.submit(evaluate,(dict(labels,db=db,spectrum=sp),rows,spec,X,truth,R)))
                    if len(q)>3:done(q.pop(0))
                print('replayed',b,idx,hashchecks,bill,len(scored),flush=True)
            for t in q:done(t)
            assert not ident and len(scored)==64*36+24*32 and len(replayed)==len(cross)==352
            for v in replayed:
                t=prior.pop(join(v,k2))
                for k in ['digest','R','P','paired','J','unmatched','rejected']:
                    assert str(v[k])==t[k],(v,k,t[k])
                for k in ['soft','shape','f1','freq_f1','df','dz']:
                    if v[k] is None:assert t[k]==''
                    else:assert abs(v[k]-float(t[k]))<1e-10,(v,k,t[k])
                verified+=1
            assert not prior
            assert len(modes)==sum(o['P'] for o in scored) and len(linked)==sum(o['R'] for o in replayed if o['method']=='M')
            dev=max(dev,max(o['dev'] for o in scored))
            results+=len(scored);arr+=len(modes)
            for title,items in [('metrics',scored),('poles',modes),('cross',cross),('replayed',replayed),('links',linked)]:
                p.gztab(out/(b+'_'+title+'.csv.gz'),items)
            print('passed',key,b,verified,dev,arr,flush=True)
            del scored,modes,cross,replayed,linked
    p.verify_net(net)
    assert bill==14592*len(only) and verified==352*len(only) and hashchecks==4864*len(only) and results==3072*len(only)
    p.write_ok(out,teacher=p.TEACHER,bs=p.bsh,updates=0,nfe=bill,case=case,verified=verified,
        checks=hashchecks,records=results,modes=arr,max_mac_closure=dev,inputs=archive,source=versions,
        check=p.sha(D/'rescheck/OK.json'),repetition=p.sha(p.site/'clockrepeat/OK.json'))
if __name__=='__main__':main(sys.argv[1])

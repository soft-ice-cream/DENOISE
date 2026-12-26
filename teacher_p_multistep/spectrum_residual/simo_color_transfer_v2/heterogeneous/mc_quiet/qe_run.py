"""The field readout is never trained, calibration is independent of hammer data."""
from qe_core import *
from qe_data import shots,calibration,preparation,historical,replay_input,frame_background
from qe_eval import setup,score
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
SCRIPTS=['qe_core.py','qe_data.py','qe_truss.py','qe_weak.py','qe_eval.py','qe_run.py']
def evalcase(data,net,heads,dest,smoke=False):
    t=time.time()
    pn,uid,site,x,force,modal,ck=data
    prep=setup(pn,x,force,modal)
    part=historical(pn,uid)
    ref=old.concat(part,'inputs').set_index(['group','drive','hit'])
    assert ref.index.is_unique
    book=defaultdict(list)
    count=0;nn=0;wb=0
    root=dict(panel=pn,uid=uid,cluster=ck['group'],site=site)
    base=x[:,:2] if pn=='Q' else x
    raw=base.reshape(-1,x.shape[-2],2048)
    def apply(tag,jobs):
        nonlocal nn,count,wb
        count+=1
        extra=pn=='Q' and tag['kind']=='Added' and tag['db']==5 and tag['spectrum']!='W' and tag['cal']=='K'
        hh=heads if extra else {n:heads[n] for n in ['A0','A1']}
        sub=2 if pn=='F' else 8
        parts=[]
        for j in range(0,len(jobs),sub):
            piece,n=infer(net,hh,jobs[j:j+sub]);parts.append(piece);nn+=n
        sig={m:np.concatenate([r[m] for r in parts]).reshape(base.shape) for m in parts[0]}
        if tag['spectrum']=='W' and tag['cal']=='K':
            assert all(np.array_equal(sig['MC'],sig[m]) for m in ('A0','A1'))
            wb+=len(jobs)
        if tag['cal']=='None':assert all(np.array_equal(y,base) for y in sig.values())
        assert all(np.isfinite(q).all() for q in sig.values())
        er=norm(sig['MC'])
        book['calls'].append(dict(tag,Y=ps.digest(sig['raw']),K_used=ps.digest(np.stack([K for y,K in jobs])),
             **{m:ps.digest(q) for m,q in sig.items() if m!='raw'},
             shift0=norm(sig['A0']-sig['MC'])/er if er else None,shift1=norm(sig['A1']-sig['MC'])/er if er else None))
        score(tag,book,sig,x,prep)
    Z=np.zeros((1025,x.shape[-2],x.shape[-2]),complex)
    apply(dict(root,kind='Zero',db=-1,batch='Z',spectrum='None',cal='None'),[(y,Z) for y in raw])
    if pn=='F':
        jj,info=frame_background(uid,x)
        book['native'].append(info)
        apply(dict(root,kind='Native',db=-1,batch='Z',spectrum='Real',cal='Pre'),jj)
    for w in (['R','W'] if smoke else TAGS):
        for b in ('O' if smoke else 'OV'):
            J,Q=shots(pn,uid,site,x,b,5,w)
            E=calibration(pn,uid,b,J,Q,book,w)
            assert [(q['drive'],q['hit']) for q in Q]==[(a,h) for a in range(len(base)) for h in range(base.shape[1])]
            label=dict(root,spectrum=w,batch=b)
            for db in [5,0]:
                j,l=(J,Q) if db==5 else shots(pn,uid,site,x,b,db,w)
                d=dict(label,db=db,kind='Added')
                book['inputs'].extend(replay_input(d,j,l,ref))
                v=10**((5-db)/10)
                assert all(norm(K-v*P)<1e-10*norm(K) for (_,K),P in zip(j,E['K'],strict=True))
                for name in (['K','L4'] if smoke else E):
                    pairs=j if name=='K' else [(y,K*v) for (y,_),K in zip(j,E[name],strict=True)]
                    apply(dict(d,cal=name),pairs)
            for db in ([30] if smoke else [10,20,30]):
                a=10**((5-db)/20)
                for kind in ('Added','Probe'):
                    y=raw+a*(np.stack([q for q,_ in J])-raw) if kind=='Added' else raw
                    for name in (['L16'] if smoke else ['K','L16']):
                        apply(dict(label,kind=kind,db=db,cal=name),[(q,K*a*a) for q,K in zip(y,E[name],strict=True)])
    assert count==1+int(pn=='F')+(12 if smoke else 192)
    scores=pd.DataFrame(book['scores'])
    assert not scores.duplicated(['kind','db','spectrum','batch','cal','holdout','method','gate']).any()
    assert np.isfinite(scores[['f1','forecast','frf','wave_nmse','modal_frf']]).all().all()
    assert len(scores)==(3 if pn!='Q' else 1)*(7*(count+(8 if smoke else 32))+(2 if smoke else 12)*(pn=='Q'))
    oldtab=old.concat(part,'scores')
    scorekeys=['uid','batch','spectrum','db','method','holdout']
    orig=oldtab.set_index(scorekeys)
    t0=scores[(scores.gate==3)&(scores.kind=='Added')&(scores.cal=='K')]
    checktab=t0[(t0.spectrum!='W')|(pn=='Q')].set_index(scorekeys)
    assert orig.index.is_unique and checktab.index.is_unique
    v=orig.loc[checktab.index]
    columns=['R','J','P','paired','rejected','f1','forecast','frf','modal_frf','wave_nmse']
    delta=(v[columns]-checktab[columns]).abs()
    assert np.isfinite(delta).all().all()
    gaps=delta.max().to_dict()
    identical=int((delta.max(axis=1)<1e-8).sum())
    assert max(gaps.values())<1.e-7,(pn,uid,gaps)
    if not smoke:
        for field,rows in book.items():
            if rows:dump_table(dest,field+'_'+str(uid),rows)
    result=dict(root,raw=ps.digest(x),force=ps.digest(force),inference=count,verified=len(checktab),exact1e8=identical,
        gap=gaps,nfe=nn,white=wb,rows={k:len(v) for k,v in book.items()},seconds=round(time.time()-t,3))
    print('completed',pn,uid,count,nn,len(checktab),identical,result['seconds'],flush=True)
    return result

def worker(args):
    data,dest=args
    net,heads=models(data[0][0]=='Q');modelcheck(net,heads)
    results=[evalcase(q,net,heads,dest) for q in data]
    modelcheck(net,heads)
    return results

def run(part):
    dest=PATH/part
    check('qecontrol');verify()
    if part=='qesmoke':
        net,heads=models(True)
        results=[evalcase(preparation(p)[0],net,heads,dest,True) for p in ['Q00','T0','F0']]
        modelcheck(net,heads)
    else:
        assert part in PARTS
        data=preparation(part)
        assert len(data)==dict(Q=8,T=3,F=4)[part[0]]
        with ProcessPoolExecutor(min(4,len(data)),mp_context=mp.get_context('spawn')) as pool:
            results=sum(pool.map(worker,[(data[i::4],dest) for i in range(min(4,len(data)))]),[])
        assert len({a['uid'] for a in results})==len(data)
    dump(dest/'ledger.json',results)
    finish(dest,SCRIPTS,controls=sha(PATH/'qecontrol/OK.json'),cases=len(results),teacher=ps.teacher,
        nfe=sum(r['nfe'] for r in results),verified=sum(r['verified'] for r in results))
if __name__=='__main__':run(sys.argv[1])

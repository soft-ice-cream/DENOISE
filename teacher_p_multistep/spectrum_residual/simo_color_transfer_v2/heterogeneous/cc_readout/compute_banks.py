"""Compute the colored response banks once. No pole fitting or reference scoring here."""
from paired_sources import *
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from input_heads import Streams
import marginal_noise as mn

def cached(meta,x,F,obs,bins):
    tag=old.key(meta['panel'],meta['uid'],'J',5,meta['spectrum'])
    prev=pd.read_csv(PRE/'hcinputs/manifest.csv').set_index('group').loc[tag]
    path=old.temp/(tag+'.npz')
    assert sha(path)==prev.sha256 and digest(F)==prev.force and digest(x)==prev.source
    assert len(obs)==prev.length
    with np.load(path,allow_pickle=False) as a:bank={k:a[k] for k in BANKS}
    log=load(PRE/'hcinputs','inputs').set_index(['group','drive','hit'])
    for j,((y,K),r) in enumerate(obs):
        q=log.loc[tag,r['drive'],r['hit']]
        for k in ('observation','base','CSD','noise'):assert q[k]==r[k]
        assert np.array_equal(bank['Wjoint'][j],tx(mn.joint(y,K),bins))
    return bank

def work(args):
    no,part,suite=args
    dest=TEMP/'ccpack'/'pred'
    net,hs=p.models();runner=Streams(net,hs)
    stamps=[];specs=[];t0=time.time()
    for pn,uid,site,x,F,g in suite:
        bins=grid(pn)
        for batch,db in SCHEDULE:
            for sp in SP:
                meta,obs=bundle(pn,uid,site,x,batch,db,sp)
                reuse=pn!='S' and batch=='O' and db==5
                if reuse:bank=cached(meta,x,F,obs,bins)
                else:
                    sub=2 if pn=='F' else 8
                    vals=[]
                    for i in range(0,len(obs),sub):
                        segment=[z for z,t in obs[i:i+sub]]
                        for val in runner.infer(segment,False):
                            vals.append({k:tx(val[k],bins) for k in BANKS})
                    bank={k:np.stack([v[k] for v in vals]) for k in BANKS}
                for i,((y,K),r) in enumerate(obs):
                    hashes={k:digest(v[i]) for k,v in bank.items()}
                    stamps.append(dict(r,nfe=0 if reuse else 8*len(y),reused=int(reuse),**hashes))
                for value in bank.values():
                    assert value.shape==(len(obs),x.shape[-2],len(bins)) and np.isfinite(value).all()
                tgt=dest/(meta['group']+'.npz')
                assert not tgt.exists()
                np.savez(tgt,**bank)
                specs.append(dict(meta,n=len(obs),force=digest(F),source=digest(x),
                                  bytes=tgt.stat().st_size,sha256=sha(tgt),reused=int(reuse)))
        print('cached',part,no,uid,len(specs),runner.count,round(time.time()-t0,2),flush=True)
    p.verify_net(net)
    assert runner.count==runner.cost['teacher']==sum(s['nfe'] for s in stamps)
    return stamps,specs,dict(id=no,cost=dict(runner.cost),err=dict(runner.err),seconds=time.time()-t0)

def run(part):
    t0=time.time()
    assert part in PARTS
    dst=TEMP/'ccpack'
    (dst/'pred').mkdir(parents=True)
    book=dst/'index';book.mkdir()
    (book/'source.txt').write_text(os.environ['GITHUB_SHA']+' '+os.environ['GITHUB_RUN_ID']+' '+part+'\n')
    old_hashes=histories()
    records=cases(part)
    # Trigger input checks before evaluating any model.
    if part in ('T','F'):
        assert old.temp.is_dir()
    for pn,uid,site,x,F,g in records:
        for d in (0,5):
            b='T' if pn=='S' else 'J'
            for w in SP:
                m,t=bundle(pn,uid,site,x,'O',d,w)
                if pn!='S' and d==5:
                    assert (old.temp/(old.key(pn,uid,b,d,w)+'.npz')).is_file()
    print('validated',part,len(records),flush=True)
    packs=[(i,part,records[i::4]) for i in range(4)]
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:
        results=list(pool.map(work,packs))
    stamps=[v for s,_,_ in results for v in s];man=[v for _,m,_ in results for v in m]
    check=check_inputs(stamps)
    assert len(man)==len(set(v['group'] for v in man))==12*len(records)
    assert sum(r['nfe'] for r in stamps)==GROUP_NFE[part]
    assert sum(r['reused'] for r in stamps)==dict(T=216,F=144,SL=0,SR=0)[part]
    csvfile(book,'inputs.gz',stamps)
    csvfile(book,'banks',man)
    dump(book,part,dict(code=versions(['compute_banks.py']),inputs=old_hashes,part=part,nfe=GROUP_NFE[part],
              count=len(man),reuse=sum(t['reused'] for t in stamps),integrity=check,
              workers=[v for _,_,v in results],seconds=time.time()-t0,bytes=sum(m['bytes'] for m in man)))
    print('BANK OK',part,check,GROUP_NFE[part],time.time()-t0,flush=True)
if __name__=='__main__':run(sys.argv[1])

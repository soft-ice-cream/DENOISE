"""QN grid, numerical floor and paired random directions. No model calls."""
import book as archive
from book import *
from spectral import observe,test_side,alg,ORD,norm
from nested import nested,NODES,connect,diagram
from cross_validation import grade,err
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import traceback,sys
ROOT=Path(__file__).resolve().parent
TRACE=BASE.parent/'mc_root_trace'/'results'
ARMS=['MC','Tune0','Tune1','Wjoint']

def fingerprint(x):return hashlib.sha256(x.tobytes()).hexdigest()

def changes(book,tag,base,disk,ranks,baseline,other,orig,new,events):
    link,edges=connect(base,disk)
    ranks0,ranks1=ranks
    for t in events:
        k=baseline.get(t.chain)
        if k is None:
            book['sensitivity'].append(dict(tag,trace=t.trace,j=t.j,linked=0))
            continue
        orders=[];seps=[]
        for o,i,*_ in base['chains'][k]:
            e=edges[o];sel=np.flatnonzero((e[0]==i)&e[2])
            seps.append(float(np.min(abs(np.delete(base['raw'][o],i)-base['raw'][o][i]))))
            if len(sel)!=1 or not any(any(a==o and b==sel[0] for a,b,*_ in disk['chains'][j]) for j in disk['kept']):
                orders.append(o)
        r=next(v for v in orig if v['chain']==k)
        s=next((v for v in new if v['chain']==link.get(k)),None)
        altered=np.flatnonzero(ranks0[:,0]!=ranks1[:,0])
        book['sensitivity'].append(dict(tag,trace=t.trace,j=t.j,linked=1,retained=int(s is not None),
            representative=int(s['order']!=r['order']) if s else None,first=min(orders,default=None),
            changed_rank=len(altered),rank_first=ORD[altered[0]] if len(altered) else None,
            min_spacing=min(seps),closest_cut=np.nanmin(ranks1[:,4:6])))

def single(d):
    try:return simulate(d)
    except Exception:
        print('::error::'+traceback.format_exc()[-850:].replace('\n',' / '),flush=True)
        raise

def simulate(d):
    tic=time.time();cpu=time.process_time()
    part=d.parent.name;uid=int(d.name)
    old=BASE/'artifacts'/part/d.name
    c=load(old,'counts')
    hist=load(TRACE/part/d.name,'events')
    labels=load(OLD/'artifacts'/part/d.name,'reference')
    labels=labels[(labels.reference=='truth')&(labels.method=='raw')]
    book=defaultdict(list)
    with np.load(d/'input.npz') as data,np.load(old/'roots.npz') as prior,np.load(OLD/'artifacts'/part/d.name/'complex.npz') as truth:
        f=data['f'];X=data['heldX'];F=data['heldF'];h=int(data['holdout'])
        disks=[];ranks=[]
        for case,group in c.groupby('case'):
            r,=group[(group.arm=='end')&(group.method=='raw')].itertuples()
            tag=dict(uid=uid,cluster=uid//8,case=case,spectrum=r.spectrum,batch=r.batch,holdout=h)
            prefix=f'{case}_{h}_truth'
            near=labels[labels.case==case].sort_values('ref').drop_duplicates('ref')
            ref=[dict(f=a,z=b,shape=v,weak=w,near=n) for (a,b),v,w,n in zip(truth[prefix+'_p'],truth[prefix+'_v'],data['weak'],near.near,strict=True)]
            raw=data[f'{case}_raw'];mag=norm(raw)
            assert raw.shape[0]==4 and raw.dtype==np.complex128
            endpoints={};scales={}
            def evaluate(m,z,kind,node=0,rep=-1,energy=None,prior_row=None):
                direct=kind=='path'
                key=len(disks)
                L,fit,disk,rank,vectors=observe(z,f,direct,direct and node in [0,80])
                disks.append(disk);ranks.append(rank)
                base=L if direct and not node else endpoints['raw'][1]
                pair=alg.pair(base,L,8)
                new=set(range(len(L)))-set(pair.values())
                score,ix,mm,yes=grade(ref,L,8)
                row=dict(tag,id=key,method=m,kind=kind,node=node,rep=rep)
                entry=dict(row,hash=fingerprint(z),rel=norm(z-raw)/mag,target=energy,
                    change=norm(z-endpoints[m][0])/norm(endpoints[m][0]) if kind in ['repeat','up','down','quant'] else None,
                    P=len(L),J=len(yes),weak=sum(int(ref[i]['weak']) for i in yes),held=err(fit*F,X),unmatched=score['unmatched'],
                    add=len(new),remove=len(base)-len(pair),extra=len(new-set(ix.values())),swap=int(len(base)==len(L) and len(new)>0),
                    rank_drop=int(sum(rank[:,0]!=ORD)),mincut=np.nanmin(rank[:,4:6]),
                    proposals=json.dumps([[int(v['chain']),int(v['order']),v['f'],v['z'],int(j in new),int(j not in ix.values()),int(j in [ix[i] for i in yes])] for j,v in enumerate(L)],separators=(',',':')))
                if m in endpoints:
                    entry['rank_change']=int(np.sum(rank[:,0]!=endpoints[m][3][:,0]))
                book['tables'].append(entry)
                if prior_row is not None:
                    before=diagram(prior[prior_row.id])
                    after=diagram(disk)
                    links,_=connect(before,after)
                    assert len(after['kept'])==len(L)
                    book['history'].append(dict(row,trace=prior_row.id,paired=len(links),old=prior_row.P,current=len(L),
                        exact=int(np.array_equal(before['disk'],disk)),miss=prior_row.P-len(links),fresh=len(L)-len(links),
                        mismatch=int(any(entry[n]!=getattr(prior_row,n) for n in ['P','J','extra','add','remove','unmatched','swap','weak'])),
                        held_diff=abs(entry['held']-prior_row.held)))
                    if node in [0,80]:endpoints[m]=(z,L,after,rank,links)
                elif kind in ['repeat','up','down','quant']:
                    z0,L0,b0,r0,link=endpoints[m]
                    entry['repeat_disk']=int(np.array_equal(b0['disk'],disk))
                    entry['rank_change']=int(np.sum(rank[:,0]!=r0[:,0]))
                    if m!='raw':
                        events=hist[(hist.case==case)&(hist.method==m)&(hist.role=='added')]
                        changes(book,row,b0,diagram(disk),(r0,rank),link,None,L0,L,events.itertuples())
                return vectors
            start=evaluate('raw',raw,'path',prior_row=r)
            for m in ARMS:
                z=data[f'{case}_{m}']-raw
                rows=group[(group.method==m)&(group.arm=='dose')&(group.alpha<=.01)]
                targets={int(round(v.alpha*8000)):v for v in rows.itertuples()}
                sides=[start]
                for n in NODES[1:]:
                    y=raw+(n/8000)*z
                    sides.append(evaluate(m,y,'path',n,prior_row=targets.get(n)))
                    if n in [8,80]:scales[m,n]=norm(y-raw)
                e=hist[(hist.case==case)&(hist.method==m)]
                nested(dict(tag,method=m),sides,endpoints[m][2],diagram(prior[targets[80].id]),e.itertuples(),book,d/f'{case}_{m}.npz')
                del sides
            for m,(y,*_) in endpoints.items():
                for key,value in [('repeat',y.copy()),('up',np.nextafter(y.real,np.inf)+1j*np.nextafter(y.imag,np.inf)),
                                  ('down',np.nextafter(y.real,-np.inf)+1j*np.nextafter(y.imag,-np.inf)),('quant',y.astype('c8').astype('c16'))]:
                    evaluate(m,value,key,80 if m!='raw' else 0)
            for rep in range(8):
                rng=np.random.Generator(np.random.PCG64([299011,uid,['Mx','X','R'].index(r.spectrum),'OV'.index(r.batch),rep]))
                z=rng.normal(size=raw.shape)+1j*rng.normal(size=raw.shape)
                z/=norm(z)
                for exp in [-14,-12,-10,-8]:
                    evaluate('raw',raw+(mag*10.**exp)*z,'floor',exp,rep,10.**exp)
                for (m,n),amp in scales.items():evaluate(m,raw+amp*z,'random',n,rep,amp/mag)
    assert len(disks)==1278 and len(book['history'])==66
    np.savez_compressed(d/'disks.npz',disk=disks,rank=ranks)
    for k,v in book.items():save(d,k,v)
    size=sum(p.stat().st_size for p in d.iterdir())
    print('::notice::'+str((uid,len(disks),size,round(time.time()-tic,1))),flush=True)
    return dict(uid=uid,tables=len(disks),bytes=size,seconds=time.time()-tic,cpu=time.process_time()-cpu)

def main(part):
    test_side()
    d=ROOT/'artifacts'/part
    old=read(d/'OK.json')
    assert old['run']=='51970114482' and old['nfe']==9216
    for k,v in old['files'].items():assert sha(d/k)==v
    for k,v in old['code'].items():assert sha(ROOT/k)==v
    (d/'OK.json').rename(d/'inputs.json')
    items=sorted(p for p in d.iterdir() if p.is_dir())
    assert len(items)==8
    with ProcessPoolExecutor(4) as pool:rows=list(pool.map(single,items))
    archive.BASE=ROOT
    seal(d,nfe=old['nfe'],ledger=rows)
if __name__=='__main__':main(sys.argv[1])

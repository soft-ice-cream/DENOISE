"""Only eigenvalues from the registered solver. No waveform, fitting, or network access."""
from records import *
from edges import track
from collections import defaultdict
ORD=list(range(16,65,4))
DT=.5/1204

def diagram(disk,leaders=None):
    seq=track(disk,False)
    chains=defaultdict(list);raw={};nodes={};off=0
    for o,labels,pts,_ in seq:
        a=disk[off:off+o];off+=o;raw[o]=a
        ix=np.flatnonzero(labels=='keep')
        ix=ix[np.argsort(np.log(a[ix]).imag/DT/(2*np.pi))]
        nodes[o]=np.array(pts).reshape(-1,3)
        for i,(f,z,j) in zip(ix,pts,strict=True):chains[j].append((o,int(i),f,z))
    kept={};states={};hz={}
    for k,m in sorted(chains.items(),key=lambda x:-len(x[1])):
        fs=sorted(v[2] for v in m);n=len(fs)
        o,i,f,z=next(r for r in m if r[2] in (fs[(n-1)//2],fs[n//2]))
        state=0 if n<3 else 1 if any(abs(f-y)<=4 for y in kept.values()) else 2
        if leaders is not None:
            l=leaders[k]
            assert (l[0],l[3],l[4],l[5])==(k,o,n,state) and abs(l[1]-f)<1e-10
        states[k]=['short','merged','kept'][state];hz[k]=f
        if state==2:kept[k]=f
    if leaders is not None:assert len(chains)==len(leaders)
    return dict(raw=raw,nodes=nodes,chains=chains,states=states,hz=hz,kept=kept,disk=disk)

def ancestry(a,b,damping):
    links=defaultdict(set);back=defaultdict(set)
    for o in ORD:
        x=a['nodes'][o];y=b['nodes'][o]
        df=abs(y[:,None,0]-x[:,0])
        ok=df<=4
        if damping:ok &= abs(y[:,None,1]-x[:,1])<=np.maximum(.005,.30*y[:,None,1])
        for j,i in zip(*hungarian(np.where(ok,df,1e6))):
            if ok[j,i]:
                p=int(x[i,2]);q=int(y[j,2]);links[q].add(p);back[p].add(q)
    def state(k):
        if not links[k]:return 'none'
        if len(links[k])>1:return 'ambiguous'
        i=next(iter(links[k]))
        return a['states'][i] if len(back[i])==1 else 'ambiguous'
    return {k:state(k) for k in b['kept']}

def match(x,y):
    # Source x, destination y. The full assignment is only a consistency check.
    d=abs(y[:,None]-x)
    j,i=hungarian(d)
    dst=np.empty(len(y),int);dst[j]=i
    nn=d.argmin(1);row=np.arange(len(y));dist=d[row,nn]
    second=np.partition(d,1,axis=1)[:,1]
    other=np.partition(d,1,axis=0)[1,nn]
    def spacing(z):
        m=abs(z[:,None]-z);np.fill_diagonal(m,np.inf)
        return m.min(1)
    sep=np.minimum(spacing(x)[nn],spacing(y))
    loose=(dist<second)&(dist<other)&(d.argmin(0)[nn]==row)&(dst==nn)&(x[nn].imag>0)&(y.imag>0)
    return nn,loose,loose&(2*dist<sep),dist,second,other,sep,dst

def margins(x):
    if not x.imag>0:return np.nan,np.nan,'side'
    z=np.log(x)/DT
    f=z.imag/(2*np.pi);d=-z.real/abs(z)
    return f,d,'+'.join(n for n,v in [('outside',abs(x)>=1),('low',f<160),('high',f>1200),('damping',d>=.12)] if v) or 'keep'

def erase(b,k,mask):
    if not mask:return 'unchanged'
    x=b['disk'].copy();offset=0
    for o in ORD:
        for z,i in mask:
            if o==z:x[offset+i]=0
        offset+=o
    m=diagram(x)
    cut={(o,i) for o,i,*_ in b['chains'][k]}-mask
    overlap=[t for t in m['kept'] if any((o,i) in cut for o,i,*_ in m['chains'][t])]
    near=[t for t,f in m['kept'].items() if abs(f-b['hz'][k])<=4]
    if len(overlap)==1 and (not near or near==overlap):return 'retained'
    if not near and not overlap:return 'lost'
    return 'replacement'

def original(a,b,g,rr):
    prev=sorted(a['kept'],key=a['kept'].get)
    now=sorted(b['kept'],key=b['kept'].get)
    ix=pair([a['hz'][k] for k in prev],[b['hz'][k] for k in now],8)
    assert len(rr)==len(now)==g.P and len(now)-len(ix)==g.add and len(prev)-len(ix)==g.remove
    old=ancestry(a,b,True);freq=ancestry(a,b,False)
    for t in rr:
        assert t.chain==now[t.j] and (t.j not in ix.values())==t.added
        assert (old[t.chain],freq[t.chain])==(t.status,t.freq_only)
    assert sum(t.added and not t.assigned for t in rr)==g.extra
    assert sum(t.joint for t in rr)==g.J

def trace_one(key):
    path=A/'artifacts'/key['part']/str(key['uid'])
    c=csv(path,'counts')
    l=csv(path,'lineage')
    detail=[];events=[];checks=[]
    with np.load(path/'roots.npz') as disk:
        for case,rows in c.groupby('case'):
            def get(id):return diagram(disk[id],disk[id+'leaders'])
            start=rows[(rows.arm=='end')&(rows.method=='raw')].id.item()
            raw=get(start)
            for name in ['MC','Tune0','Tune1','Wjoint']:
                z=rows[(rows.method==name)&(rows.arm=='dose')&(rows.alpha<=.01)].sort_values('alpha')
                assert z.alpha.tolist()==([.01] if name=='Wjoint' else [.001,.003,.01])
                ids=[start]+z.id.tolist()
                states=[raw]+[get(s) for s in ids[1:]]
                b=states[-1];g=list(z.itertuples())[-1]
                rr=list(l[l.trace_id==g.id].sort_values('j').itertuples())
                original(raw,b,g,rr)
                tag=dict(**key,case=case,method=name,trace=g.id,spectrum=g.spectrum,batch=g.batch,holdout=g.holdout)
                checks.append(dict(tag,changed=int(g.add!=g.remove),swap=int(g.add==g.remove and g.add>0),extra=g.extra))
                cache={}
                for t in rr:
                    role='hit' if t.joint else 'rejected' if t.assigned else 'added' if t.added else 'shared'
                    k=t.chain;ms=b['chains'][k]
                    rec=dict(tag,j=t.j,chain=k,role=role,status=t.status,freq_only=t.freq_only,hz=t.hz,length=len(ms),ref=t.ref)
                    keep=[];conf=[];relax=[];weak=[];labels=[];direct_only=0;seg_only=0;conflict=0
                    for o,i,f,d in ms:
                        def edge(a,h,r):
                            key0=(a,h,o)
                            if key0 not in cache:cache[key0]=match(states[a]['raw'][o],states[h]['raw'][o])
                            m=cache[key0]
                            return [int(m[0][r]),int(m[1][r]),int(m[2][r]),*[float(w[r]) for w in m[3:7]],int(m[7][r])]
                        direct=edge(0,len(ids)-1,i)
                        steps=[];ix=[i]
                        for h in reversed(range(1,len(ids))):
                            e=edge(h-1,h,ix[-1]);steps.append(e);ix.append(e[0])
                        ix.reverse();steps.reverse()
                        same=ix[0]==direct[0]
                        good=all(e[2] for e in steps)
                        solid=good and direct[2] and same
                        relaxed=all(e[1] for e in steps) and direct[1] and same
                        direct_only+=int(direct[2] and not good)
                        seg_only+=int(good and not direct[2]);conflict+=int(not same)
                        v=[s['raw'][o][j] for s,j in zip(states,ix)]
                        margins0=[margins(x) for x in v]
                        u,r,reason=margins0[0]
                        why='unresolved' if not solid else 'filtered' if reason!='keep' else 'window' if abs(f-u)>4 else 'damping' if abs(d-r)>max(.005,.30*d) else 'stable'
                        labels.append(why);conf.append(solid);weak.append(relaxed)
                        if solid and reason!='keep':keep.append((o,i))
                        if relaxed and reason!='keep':relax.append((o,i))
                        if role=='added':
                            detail.append(dict(tag,j=t.j,chain=k,order=o,index=i,raw_index=ix[0],direct_index=direct[0],
                                strict=int(solid),loose=int(relaxed),cause=why,raw_reason=reason,df=abs(f-u),dz=abs(d-r),
                                fmargin=4-abs(f-u),zmargin=max(.005,.30*d)-abs(d-r),ids='|'.join(ids),
                                indices='|'.join(map(str,ix)),trajectory='|'.join(m[2] for m in margins0),
                                margins=json.dumps([[x.imag,1-abs(x),a-160,1200-a,.12-y] if x.imag>0 else [x.imag,1-abs(x),None,None,None] for x,(a,y,_) in zip(v,margins0)]),
                                direct=json.dumps(direct),steps=json.dumps(steps)))
                    result=erase(b,k,set(keep))
                    alt=erase(b,k,set(relax)) if relax!=keep else result
                    def classify(solid,mask,out):
                        if not all(solid) or out=='replacement':return 'uncertain'
                        return 'dependent' if mask and out=='lost' else 'other'
                    events.append(dict(rec,confirmed=sum(conf),weak=sum(weak),filtered=len(keep),mask=result,
                         verdict=classify(conf,keep,result),loose=classify(weak,relax,alt),direct_only=direct_only,
                         segment_only=seg_only,conflict=conflict,causes='|'.join(labels),path='direct' if name=='Wjoint' else 'segmented'))
    return events,detail,checks

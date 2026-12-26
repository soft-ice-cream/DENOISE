"""Independent walks from the common 1% endpoint. Never substitute a new event."""
from spectral import association,compare,ORD,OFF
from trajectory import diagram,erase,match,margins
from collections import defaultdict
import numpy as np
import json
NODES=[*range(9),*range(10,25,2),*range(31,81,7)]
STEPS=[8,4,2,1]
EDGES=[(0,24)]+[(i-s,i) for s in STEPS for i in range(s,25,s)]

def connect(a,b):
    # Complete identity is defined by actual order-index paths, never the chain number.
    links={o:match(a['raw'][o],b['raw'][o]) for o in ORD}
    groups={frozenset((o,i) for o,i,*_ in a['chains'][k]):k for k in a['kept']}
    out={}
    for k in b['kept']:
        z=b['chains'][k]
        key=frozenset((o,links[o][0][i]) for o,i,*_ in z)
        if key in groups and all(links[o][2][i] for o,i,*_ in z):out[groups[key]]=k
    return out,links

def collapse(z):
    return [v for i,v in enumerate(z) if not i or v!=z[i-1]]

def nested(tag,side,end,hist,rows,book,path):
    old,_=connect(hist,end)
    allkeys=set(end['kept'])
    edges={};stats=[];packed=[];want=defaultdict(set)
    for node in side:
        stats.append(np.vstack([node[o]['info'] for o in ORD]))
    for l,r in EDGES:
        bits=[]
        for o in ORD:
            v=association(side[l][o],side[r][o])
            edges[l,r,o]=v
            bits.append(v[0]+64*v[1]+128*v[2])
        packed.append(np.concatenate(bits))
    # Per-root diagnostics use binary32 only for storage. All decisions are binary64.
    store=dict(info=np.asarray(stats,'f4'),edges=np.asarray(packed,'u1'))
    for t in rows:
        k=old.get(t.chain)
        rec=dict(tag,trace=t.trace,j=t.j,role=t.role,status=t.status,old_conflict=int(t.conflict>0),
                 prior=t.verdict,linked=int(k is not None),length=t.length)
        if k is None:
            book['events'].append(dict(rec,decision='uncertain',distance='uncertain'))
            continue
        allkeys.remove(k)
        ms=end['chains'][k]
        assert len(ms)==t.length
        masks=defaultdict(set);counts=defaultdict(int)
        for o,i,f,d in ms:
            direct=edges[0,24,o]
            walks=[];scores=[];why=[];details=[];angles={}
            for step in STEPS:
                ids={24:i};good=both=True;votes=[]
                for r in range(24,0,-step):
                    l=r-step;j=ids[r]
                    nn,strict,ok,g,h,a,b=edges[l,r,o]
                    p=int(nn[j]);ids[l]=p
                    good &= bool(strict[j]);both &= bool(ok[j])
                    votes.append([float(g[j]),float(h[j]),int(strict[j]),int(ok[j])])
                    if t.role=='added' or tag['uid']%8==0:
                        want[l,o].update([p,*a[j]])
                        want[r,o].update([j,*b[p]])
                    if not ok[j] and (not side[l][o]['valid'][p] or not side[r][o]['valid'][j]):
                        angles[f'{l}-{r}']=compare(side[l][o],side[r][o],p,j)
                seq=[margins(side[u][o]['x'][ids[u]]) for u in sorted(ids)]
                states=collapse([v[2] for v in seq])
                counts['strict'+str(step)]+=good
                counts['old'+str(step)]+=int(good and direct[1][i] and ids[0]==direct[0][i])
                if walks:
                    conflict=any(ids[u]!=v for u,v in walks[-1].items()) or states!=why[-1]
                    counts['conflict'+str(step)]+=int(conflict)
                walks.append(ids);why.append(states);scores.append((good,both))
                details.append([list(reversed(list(ids.values()))),states,votes[::-1]])
            u,z,reason=margins(side[0][o]['x'][walks[-1][0]])
            window=abs(f-u)
            cause='filtered' if reason!='keep' else 'window' if window>4 else 'damping' if abs(d-z)>max(.005,.30*d) else 'stable'
            confirmed=[]
            for j,key in enumerate(['distance','decision']):
                ok=scores[-2][j] and scores[-1][j] and not conflict
                counts[key+'_n']+=int(ok);confirmed.append(int(ok))
                if ok and reason!='keep':masks[key].add((o,i))
            counts['window']+=int(confirmed[1] and cause=='window')
            counts['direct_disagree']+=int(walks[-1][0]!=direct[0][i])
            if t.role=='added' or tag['uid']%8==0:
                book['members'].append(dict(rec,order=o,idx=i,direct=direct[0][i],reason=reason,
                    cause=cause,df=window,dz=abs(d-z),within8=int(window<=8),within16=int(window<=16),
                    distance=confirmed[0],confirmed=confirmed[1],walk=json.dumps(details,separators=(',',':')),angles=json.dumps(angles)))
        for key in ['distance','decision']:
            effect=erase(end,k,masks[key])
            rec[key+'_mask']=effect;rec[key+'_filtered']=len(masks[key])
            rec[key]='uncertain' if counts[key+'_n']!=len(ms) or effect=='replacement' else 'dependent' if effect=='lost' else 'other'
        book['events'].append(dict(rec,**counts))
    for k in allkeys:book['unlinked'].append(dict(tag,chain=k,hz=end['hz'][k]))
    # A block companion is determined by its last four rows. Store the two
    # generating blocks of each eigenvector and the actual solver eigenvalue.
    for (l,o),s in want.items():
        a=side[l][o];ix=sorted(s);key=f'n{l}o{o}'
        store[key+'C']=a['C']
        store[key+'i']=np.array(ix,'u1')
        store[key+'v']=np.stack([a['V'][:4,ix],a['U'][-4:,ix]])
    np.savez_compressed(path,**store)

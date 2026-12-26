"""Reconstruct the layer-by-layer masks from archived walks, without inference."""
from book import *
from trajectory import diagram,match,erase,margins
R=Path(__file__).resolve().parent
dest=R/'layers'

def paths():
    out=[]
    for d in sorted((R/'artifacts').glob('Q*/*')):
        if not (d/'members.csv.gz').exists():continue
        seen=load(d,'members');seen=seen[seen.role=='added']
        if seen.empty:continue
        events=load(d,'events')
        counts=load(d,'tables')
        with np.load(d/'disks.npz') as npz:disk=npz['disk']
        for (trace,j),g in seen.groupby(['trace','j']):
            t,=events[(events.trace==trace)&(events.j==j)].itertuples()
            assert len(g)==t.length
            z=counts[(counts['case']==t.case)&(counts.kind=='path')]
            a=diagram(disk[z[z.node==0].id.item()])
            b=diagram(disk[z[(z.node==80)&(z.method==t.method)].id.item()])
            end={(x.order,x.idx) for x in g.itertuples()}
            k,=[n for n in b['kept'] if {(o,i) for o,i,*_ in b['chains'][n]}==end]
            tag=dict(uid=t.uid,trace=trace,j=j,model='Tune' if t.method.startswith('Tune') else t.method,
                     status=t.status,cluster=t.cluster,method=t.method,old_conflict=t.old_conflict)
            for layer in range(4):
                valid=dict(legacy=True,segment=True,paired=layer>0,vectors=layer>0)
                direct=0;step=0;alias=0;states=0;vector=0;mask=set()
                for r in g.itertuples():
                    walk=json.loads(r.walk)
                    ix,seq,votes=walk[layer]
                    edges=match(a['raw'][r.order],b['raw'][r.order])
                    assert edges[0][r.idx]==r.direct
                    ok=all(p[2] for p in votes)
                    agreement=bool(edges[2][r.idx] and r.direct==ix[0])
                    valid['legacy'] &= ok and agreement
                    valid['segment'] &= ok
                    direct+=int(not agreement);step+=int(not ok)
                    if margins(a['raw'][r.order][ix[0]])[2]!='keep':mask.add((r.order,r.idx))
                    if layer:
                        prior,old,prev=walk[layer-1]
                        alias+=int(prior!=ix[::2]);states+=int(old!=seq)
                        good=ok and all(p[2] for p in prev) and prior==ix[::2] and old==seq
                        both=all(p[3] for p in prev+votes)
                        valid['paired'] &= good
                        valid['vectors'] &= good and both
                        vector+=int(good and not both)
                result=erase(b,k,mask)
                for rule,v in valid.items():
                    if not layer and rule in ['paired','vectors']:continue
                    verdict='uncertain' if not v or result=='replacement' else 'dependent' if result=='lost' else 'other'
                    if layer==3 and rule=='vectors':assert verdict==t.decision
                    if layer==3 and rule=='paired':assert verdict==t.distance
                    if rule=='legacy':assert int(v)==int(getattr(t,'old'+str(8>>layer))==len(g))
                    out.append(dict(tag,layer=layer,rule=rule,complete=int(v),direct=int(direct>0),step=int(step>0),
                        alias=int(alias>0),reentry=int(states>0),veto=int(vector>0),mask_size=len(mask),verdict=verdict,
                        lo=int(verdict=='dependent'),hi=int(verdict!='other'),n=1))
    x=pd.DataFrame(out)
    assert len(x)==281*14
    x.to_csv(dest/'detail.csv',index=False)
    cols=['n','complete','direct','step','alias','reentry','veto','lo','hi']
    x.groupby(['model','status','layer','rule'])[cols].sum().to_csv(dest/'all.csv')
    x[x.status=='none'].groupby(['model','layer','rule'])[cols].sum().to_csv(dest/'none.csv')

def main():
    m=read(R/'MANIFEST.json')
    for part,info in m['blocks'].items():
        d=R/'artifacts'/part
        assert sha(d/'OK.json')==info['sha256']
        for f,h in read(d/'OK.json')['files'].items():assert sha(d/f)==h
    dest.mkdir()
    paths()
    stamp=dict(source=sha(R/'MANIFEST.json'),script=sha(Path(__file__)),commit=os.environ['GITHUB_SHA'],
        run=os.environ['GITHUB_RUN_ID'],nfe=0,files={p.name:sha(p) for p in dest.iterdir()})
    dump(dest/'OK.json',stamp)
    print('::notice::Verified all 281 events across 14 grid definitions each')
if __name__=='__main__':main()

"""No network inference. Two separate ledgers: reference transitions and proposals."""
import sys,subprocess
from scipy.optimize import linear_sum_assignment
from book import *

def match(u,v,tol):
    df=np.abs(np.subtract.outer([x.hz for x in u],[x.hz for x in v]))
    return {i:j for i,j in zip(*linear_sum_assignment(np.where(df<=tol,df,1e6))) if df[i,j]<=tol}

def run():
    identity()
    subprocess.run([sys.executable,str(OLD/'verify.py')],check=True)
    d=OUT/'archive'
    d.mkdir(parents=True)
    T=[];Q=[];support=[];total=0
    for folder in sorted((OLD/'artifacts').iterdir()):
        rows=[];refs=[];picks=[]
        for path in sorted(folder.glob('*/ledger.json')):
            info=read(path);p=path.parent;pn=info['panel']
            name='truth' if pn=='Q' else 'held'
            def primary(k):
                z=load(p,k)
                return z[z.reference==name]
            pole=primary('poles');rr=primary('reference')
            scored=primary('scores')
            old={(s.case,s.holdout,s.method):s for s in scored.itertuples() if s.gate==3}
            byref={};bypole={}
            for z in rr.itertuples():
                byref.setdefault((z.case,z.holdout,z.method),{})[z.ref]=z
            for z in pole.itertuples():
                bypole.setdefault((z.case,z.holdout,z.method),[]).append(z)
            if pn=='T':
                subset=pole[(pole.db==5)&(pole.spectrum!='W')&(pole.cal=='L4')&pole.method.isin(['Tune0','Tune1'])]
                support.append([len(subset[subset.paired==0]),len(subset[(subset.paired==1)&(subset.joint==0)])])
            if pn=='Q':
                v=load(p,'probe')
                t=v.groupby(['case','holdout','method','amount'])['count'].first().unstack()
                Q.extend((t['0.01']-t['0']).tolist())
            changes=load(p,'changes')
            seen=set()
            for z in changes.itertuples():
                base=(z.case,z.holdout)
                extra=[]
                if z.left=='Wjoint' and z.right.startswith('Tune'):
                    extra=[('A'+z.right[-1],z.right),('MC',z.right)]
                for a,b in [(z.left,z.right)]+extra:
                    assert (*base,a,b) not in seen
                    seen.add((*base,a,b))
                    k=(*base,a);l=(*base,b)
                    u,v=old[k],old[l]
                    ra,rb=byref[k],byref[l]
                    assert ra.keys()==rb.keys() and len(ra)==u.R==v.R
                    x,y=bypole.get(k,[]),bypole.get(l,[])
                    assert [w.j for w in x]==list(range(u.P)) and [w.j for w in y]==list(range(v.P))
                    ix=match(x,y,.5 if pn=='F' else 8.)
                    gained=dropped=0
                    da=u.P+u.R;db=v.P+v.R
                    wj=1/da+1/db;wp=-(u.J+v.J)/(da*db)
                    label=dict(panel=pn,uid=info['uid'],site=info['site'],case=z.case,kind=z.kind,
                          db=z.db,cal=z.cal,spectrum=z.spectrum,batch=z.batch,holdout=z.holdout,left=a,right=b)
                    for i,r in ra.items():
                        s=rb[i]
                        if r.joint==s.joint:continue
                        sign=1 if s.joint else -1
                        gained+=int(sign>0);dropped+=int(sign<0)
                        bad=r if sign>0 else s
                        refs.append(dict(label,ref=i,hz=r.hz,weak=r.weak,near=r.near,sign=sign,reason=bad.reason,
                            paths=bad.paths,longest=bad.longest,mac=bad.mac,j0=r.candidate,j1=s.candidate,pp=100*wj*sign))
                    add=v.P-len(ix);remove=u.P-len(ix)
                    assert gained-dropped==v.J-u.J and add-remove==v.P-u.P
                    assert abs(wj*(v.J-u.J)+wp*(v.P-u.P)-(v.f1-u.f1))<1e-10
                    if a==z.left:assert (gained,dropped,add,remove)==(z.gained,z.dropped,z.add,z.remove)
                    tag=dict(label,gained=gained,dropped=dropped,add=add,remove=remove,common=len(ix),
                        same_count_swap=int(add==remove and add>0),pp=100*(v.f1-u.f1),jpp=100*wj*(v.J-u.J),ppp=100*wp*(v.P-u.P))
                    rows.append(tag)
                    focus=(pn=='T' and z.db==5 and z.cal=='L4' and z.spectrum!='W' and a=='Wjoint' and b.startswith('Tune'))
                    if focus:T.append(tag)
                    for sign,arr,paired in [(1,y,set(ix.values())),(-1,x,set(ix))]:
                        for m in arr:
                            if m.j not in paired:
                                picks.append(dict(label,sign=sign,j=m.j,chain=m.chain,hz=m.hz,zeta=m.zeta,paired=m.paired,
                                  joint=m.joint,ref=m.ref,delta=m.delta,local=m.local,pp=100*sign*wp))
        save(d,folder.name+'_changes',rows);save(d,folder.name+'_ref',refs);save(d,folder.name+'_events',picks)
        total+=len(rows)
        print(folder.name,len(rows),flush=True)
    t=pd.DataFrame(T)
    counts=t[['dropped','gained','add','remove']].sum().tolist()
    probes=[len(Q),int(np.count_nonzero(Q)),int(sum(Q))]
    other=np.sum(support,axis=0).tolist()
    print(counts,probes,other,t.pp.mean())
    assert len(T)==216 and counts==[210,122,822,516] and abs(t.pp.mean()+9.44430525281)<1e-8
    assert probes==[1152,141,53] and other==[1020,348]
    seal(d,comparisons=total,T=counts,probe=probes,unassigned_rejected=other,nfe=0)
if __name__=='__main__':run()

"""Independent audit of the sealed ledgers before any summary or publication."""
from book import *
from edges import track
PARTS=["Q00","Q01","Q02","Q03","Q04","Q05","Q06","Q07","Q08","Q09","Q10","Q11","T0","T1","F0","F1","F2","F3"]
def inspect(path,old,smoke=False):
    c=load(path,'counts');u=load(path,'lineage');g=load(path,'gate');h=load(path,'hashes')
    panel=c.panel.iat[0]
    sim=panel=='Q'
    n=1 if smoke else 6
    nfold=n if sim else n*3
    assert len(c)==nfold*(191 if sim else 47)
    assert len(h)==19*n and h.match.count()==13*n
    assert not h.duplicated(['case','method']).any()
    assert not c.duplicated(['case','holdout','method','arm','alpha','rep','origin']).any()
    assert c.id.is_unique
    assert (c.P==c.J+c.rejected+c.unmatched).all()
    assert (c.extra==c.seeds+c.merged+c.ambiguous+c.none+c.kept).all()
    assert (c.swap==((c['add']==c.remove)&(c.remove>0))).all()
    assert np.max(abs(c.f1-2*c.J/(c.nref+c.P)))<1e-10
    assert c.history_diff.count()==13*nfold and c.history_diff.sum()==0
    chk=c[~c.arm.isin(['iid','common'])].set_index('id')
    agg=u.groupby('trace_id').agg(P=('j','size'),J=('joint','sum'),matched=('assigned','sum'),plus=('added','sum')).reindex(chk.index,fill_value=0)
    assert (chk.P==agg.P).all() and (chk.J==agg.J).all() and (chk.P-agg.matched==chk.unmatched).all()
    assert (chk['add']==agg.plus).all()
    assert (g.n==g.below+g.transition+g.above).all()
    k=['case','holdout','method']
    orig=c[c.arm=='end'].set_index(k)
    ends=c[c.arm.isin(['dose','finish'])&(c.alpha==1)].set_index(k)
    for v in ['P','J','unmatched','held','weak']:
        np.testing.assert_allclose(ends[v],orig.loc[ends.index,v],rtol=1e-10,atol=1e-12)
    if sim:
        assert c.arm.isin(['iid','common']).sum()==n*128
        for _,t in c[c.arm=='equal'].groupby(['case','alpha']):
            x=t.rel[t.rel>0]
            if len(x):np.testing.assert_allclose(x,x.mean(),atol=1e-12)
    # Compare original chain identity, polarity and numerical drift for every retained pole.
    prior=load(old,'poles')
    prior=prior.loc[(prior.reference==('truth' if sim else 'held'))&prior.case.isin(c.case)]
    ln=u.merge(c[['id','method','arm','alpha','origin']].rename(columns={'id':'trace_id'}),on='trace_id',validate='m:1')
    now=ln[(ln.arm=='end')&ln.method.isin(prior.method)]
    join=prior.merge(now,on=k+['j'],suffixes=('_then',''),validate='1:1')
    assert len(join)==len(prior)==len(now)
    for col in ['chain','length','joint']:
        assert join[col].eq(join[col+'_then']).all(),(path.name,col)
    assert join.paired.eq(join.assigned).all() and join.ref.fillna(-1).eq(join.ref_then.fillna(-1)).all()
    drift=abs(join.hz-join.hz_then).max()
    # Compare the full membership and both choices of median, not merely the selected order.
    different=join[join.order!=join.order_then]
    discrepancies=[]
    if len(different):
        paths=load(old,'paths')
        with np.load(path/'roots.npz') as data:
            for v in different.itertuples():
                a=paths[(paths.case==v.case)&(paths.holdout==v.holdout)&(paths.method==v.method)&(paths.chain==v.chain)].sort_values('order')
                b={o:(f,d) for o,_,nodes,_ in track(data[v.trace_id],panel=='F') for f,d,j in nodes if j==v.chain}
                assert list(b)==a.order.tolist() and len(b)==v.length
                assert a.loc[a.representative==1,'order'].tolist()==[v.order_then]
                match=h.loc[(h.case==v.case)&(h.method==v.method),'match'].iat[0]
                shift=max(abs(r.hz-b[r.order][0]) for r in a.itertuples())
                dz=max(abs(r.zeta-b[r.order][1]) for r in a.itertuples())
                msg=f'{panel}/{path.name} {v.case} {v.method} {v.j} order {v.order_then}->{v.order} outputMatch={match} shift={shift:.5g} dz={dz:.5g} leader={v.hz-v.hz_then:.5g}'
                print('::notice::'+msg,flush=True)
                for r in a.itertuples():
                    discrepancies.append(dict(panel=panel,uid=path.name,case=v.case,holdout=v.holdout,method=v.method,
                        chain=v.chain,j=v.j,ref=v.ref,joint=v.joint,match=match,order=r.order,old_hz=r.hz,
                        new_hz=b[r.order][0],old_z=r.zeta,new_z=b[r.order][1],was_leader=r.representative,
                        leader=int(v.order==r.order),old_mac=v.mac_then,new_mac=v.mac))
                # Reporting check only. Never modify any proposed pole, score, margin or membership.
                assert shift<.001 and dz<1e-5 and abs(v.hz-v.hz_then)<.001,msg
    # Decode independently, including empty diagrams and source order in median ties.
    norders=0
    with np.load(path/'roots.npz') as disk:
        inventory=set(disk.files)
        for name,row in chk.iterrows():
            assert name in inventory and name+'leaders' in inventory
            if not smoke and row.arm not in ['end','dose','bridge','finish']:continue
            seq=track(disk[name],panel=='F')
            chains={}
            for order,labels,nodes,edges in seq:
                norders+=1
                for f,z,j in nodes:chains.setdefault(j,[]).append((f,z,order))
            leaders=disk[name+'leaders']
            assert len(chains)==len(leaders)==row.nchains
            accepted=[]
            for j,r in sorted(chains.items(),key=lambda p:-len(p[1])):
                freq=sorted(s[0] for s in r)
                v=next(v for v in r if v[0] in (freq[(len(r)-1)//2],freq[len(r)//2]))
                state=0 if len(r)<3 else 1 if any(abs(v[0]-w)<= (.25 if panel=='F' else 4) for w in accepted) else 2
                if state==2:accepted.append(v[0])
                a=leaders[j]
                assert a[0]==j and abs(a[1]-v[0])<1e-11 and a[3]==v[2] and a[4]==len(r) and state==a[5],(name,j,v,a)
            assert len(accepted)==row.P
    return c,ln,g,dict(uid=path.name,panel=panel,changed=int((h.match==0).sum()),old_outputs=int(h.match.count()),
        max_hz=drift,forecast_max=c.history_error.max(),orders=norders,calls=len(c),matches=len(join),
        order_changes=len(different),details=discrepancies)

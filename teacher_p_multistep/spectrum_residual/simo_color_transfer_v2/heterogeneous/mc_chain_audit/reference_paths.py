"""Relate every field event to its precomputed path. Never used in selection."""
from aggregate import *
def attach(parts,lines):
    histories=[];events=[]
    data=pd.concat([t for t in lines if t.panel.iat[0]!='Q'])
    group=['panel','uid','case','holdout']
    # Empty interior sets legitimately contribute a miss.
    points=data[(data.arm=='bridge')&data.assigned.eq(1)]
    lookup={(*[getattr(t,k) for k in group],t.origin,t.method,t.alpha,t.ref):t for t in points.itertuples()}
    ends=data[data.arm=='end']
    roots={(*[getattr(t,k) for k in group],t.method,t.j):t for t in ends.itertuples()}
    finish=data[data.arm=='finish']
    links={(*[getattr(t,k) for k in group],t.origin,t.method,t.j):t for t in finish.itertuples()}
    for part in parts:
        if part.startswith('Q'):continue
        for n,out in [('ref',histories),('events',events)]:
            x=load(OUT/'archive',part+'_'+n)
            x=x[(x.db==5)&(x.spectrum!='W')&(x.cal=='L4')]
            x=x[((x.left=='Wjoint')&((x.right=='MC')|x.right.str.startswith('Tune')))|((x.left=='MC')&x.right.str.startswith('A'))|(x.left.str.startswith('A')&x.right.str.startswith('Tune'))]
            for v in x.itertuples(index=False):
                k=tuple(getattr(v,j) for j in group)
                row=v._asdict()
                if n=='ref':
                    states=['J' if v.sign<0 else 'M' if pd.notna(v.j0) else '-']
                    for a in [.25,.5,.75]:
                        r=lookup.get((*k,v.left,v.right,a,v.ref))
                        s='-' if r is None else 'J' if r.joint else 'M'
                        states.append(s)
                        if r is not None:
                            row.update({str(a)+'_hz':r.hz,str(a)+'_chain':r.chain,str(a)+'_mac':r.mac})
                    states.append('J' if v.sign>0 else 'M' if pd.notna(v.j1) else '-')
                    row['path']=''.join(states)
                    row['flips']=sum((x=='J')!=(y=='J') for x,y in zip(states,states[1:]))
                    row['margin']=v.mac-.8 if pd.notna(v.mac) else None
                    for which,method,j in [('left',v.left,v.j0),('right',v.right,v.j1)]:
                        if pd.isna(j):continue
                        event=roots[(*k,method,j)]
                        row[which+'_trace']=event.trace_id
                        row[which+'_chain']=event.chain
                else:
                    r=roots[(*k,v.right if v.sign>0 else v.left,v.j)]
                    # Identity is pinned independently in verify_chain by endpoint, chain, length,
                    # representative order, reference assignment and joint status. Retain all drift.
                    assert (r.chain,r.assigned,r.joint)==(v.chain,v.paired,v.joint),(k,v.left,v.right,v.j)
                    row.update(replay_hz=r.hz,drift_hz=abs(r.hz-v.hz),
                               drift_bins=abs(r.hz-v.hz)/(.25 if v.panel=='F' else 4.))
                    row.update(trace_id=r.trace_id,length=r.length,raw_parent=r.status)
                    if v.sign>0:
                        r=links[(*k,v.left,v.right,v.j)]
                        assert r.added,(k,v.left,v.right,v.j,r.hz,v.hz)
                        row.update(source=r.status,previous=r.prev_state,edges=r.edges)
                out.append(row)
    h=pd.DataFrame(histories);p=pd.DataFrame(events)
    for t in [h,p]:t['pair']=family(t.left)+'-'+family(t.right)
    assert len(h[(h.panel=='T')&(h.pair=='Wjoint-Tune')])==332
    assert len(p[(p.panel=='T')&(p.pair=='Wjoint-Tune')])==1338
    for panel,x in p.groupby('panel'):
        v=x.loc[x.drift_bins.idxmax()]
        msg=f"{panel} over1e-5={(x.drift_hz>1e-5).sum()} max={v.drift_hz:.8g} Hz {v.drift_bins:.6g} bins {v.uid} {v['case']} {v.holdout} {v.left}>{v.right} j={v.j}"
        print('::notice::'+msg,flush=True)
        assert v.drift_bins<.01,msg
    emit('field_drift',p[p.drift_hz>1e-5])
    save(S,'reference_paths',h);save(S,'proposal_paths',p)
    emit('flip_counts',h.groupby(['panel','pair','sign','reason','flips']).size().reset_index(name='n'))

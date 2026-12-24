"""Reconcile joint F1, fixing the same reference pole identity across arms."""
from crio import rows,tab,verify,write_ok,sha,read
from pathlib import Path
from collections import defaultdict
import numpy as np
import sys
def parts(a,b,va,vb):
    # a,b give (truth, reported, matched, joint hits), maps target ID -> bool.
    assert a[0]==b[0]
    for counts,v in [(a,va),(b,vb)]:
        assert len(v)==counts[2] and sum(v.values())==counts[3] and all(0<=t<counts[0] for t in v)
    da=sum(a[:2]);db=sum(b[:2])
    add=va.keys()-vb.keys();lost=vb.keys()-va.keys();common=va.keys()&vb.keys()
    only_a=sum(va[t] for t in add);only_b=sum(vb[t] for t in lost)
    up=sum(va[t] and not vb[t] for t in common);down=sum(vb[t] and not va[t] for t in common)
    assert only_a-only_b+up-down==a[3]-b[3]
    w=100*(1/da+1/db)
    row=dict(freq_gain=only_a,freq_loss=only_b,mac_up=up,mac_down=down,
             only_pair_pp=w*(only_a-only_b),mac_flip_pp=w*(up-down),
             reports_pp=100*(a[3]+b[3])*(1/da-1/db),total_pp=200*(a[3]/da-b[3]/db),
             matched_common=len(common),reports_delta=a[1]-b[1])
    row['error']=abs(sum(row[k] for k in ('only_pair_pp','mac_flip_pp','reports_pp'))-row['total_pp'])
    assert row['error']<1.e-10
    return row

def attribution(root,out):
    fields=('case','spectrum','db','drive','layout','holdout','N','rep')
    key=lambda r:tuple(r[k] for k in fields)
    d=verify(root/'emareal')
    ctrl={(p['layout'],p['spectrum'],p['db'],p['first'],p['second']):float(p['joint_f1']) for p in rows(root/'emareal/contrasts.csv')}
    allrows=[];checks=[];sets=defaultdict(list)
    for i in range(6):
        path=root/f'F{i:02d}';previous=root/f'L{i:02d}'
        m=verify(path);assert d['configurations'][m['case']]==sha(path/'OK.json')
        assert m['prior']==sha(previous/'OK.json')
        records=defaultdict(dict);links=defaultdict(dict)
        for r in rows(path/'single_pairs.csv'):
            if r['spectrum']!='native':records[key(r)][r['method']]=r
        for r in rows(path/'links.csv'):
            if r['spectrum']=='native':continue
            ix=key(r);v=links[ix,r['method']];t=int(r['target'])
            assert t not in v and 0<=float(r['mac'])<=1 and float(r['df'])<=8
            v[t]=r
        for ix,z in records.items():
            tag=dict(zip(fields,ix))
            assert len(z)==4
            for a,b in (('M','MU'),('M','Wjoint'),('M','raw'),('MU','Wjoint')):
                u,v=links[ix,a],links[ix,b]
                for t in u.keys()&v.keys():
                    assert all(u[t][q]==v[t][q] for q in ('z_ref','mpc_ref'))
                counts=lambda name:[int(z[name][k]) for k in ('refs','reported','matched','joint')]
                hits=lambda l:{k:float(p['mac'])>=.80 for k,p in l.items()}
                p=parts(counts(a),counts(b),hits(u),hits(v))
                assert abs(p['total_pp']-100*(float(z[a]['joint_f1'])-float(z[b]['joint_f1'])))<1.e-10
                allrows.append(dict(tag,first=a,second=b,**p))
                for spec in ([tag['spectrum']] if tag['spectrum']=='W' else [tag['spectrum'],'color']):
                    for db in (tag['db'],'both'):
                        sets[tag['layout'],spec,db,tag['N'],a,b].append(p)
        source=rows(path/'replay.csv')
        for arm in ('raw','MU','M','Wjoint'):
            q=[r for r in source if r['method']==arm]
            checks.append(dict(case=m['case'],arm=arm,total=len(q),bitwise=sum(int(r['bitwise']) for r in q),
                              max_delta=max(abs(float(r['delta_frf'])) for r in q)))
    summary=[]
    for (layout,sp,db,n,a,b),block in sorted(sets.items()):
        size=(2 if n=='1' else 1)*(4 if layout=='SIMO' else 1)*(3 if sp=='color' else 1)*(2 if db=='both' else 1)*18
        assert len(block)==size
        row=dict(layout=layout,spectrum=sp,db=db,N=n,first=a,second=b,scores=size)
        for field in block[0]:
            op=np.sum if field in ('freq_gain','freq_loss','mac_up','mac_down','matched_common') else np.mean
            row[field]=op([r[field] for r in block])
        if (layout,sp,db,a+n,b+n) in ctrl:
            assert abs(row['total_pp']-100*ctrl[layout,sp,db,a+n,b+n])<1.e-10
        if sp=='W' and a=='M' and b=='MU':assert not row['total_pp']
        summary.append(row)
    assert len(allrows)==6*8*45*4
    tab(out/'components.csv',summary);tab(out/'by_hit.csv',allrows);tab(out/'replay.csv',checks)
    write_ok(out,nfe=0,updates=0,comparisons=len(allrows),worst=max(q['error'] for q in allrows),
       parent=sha(root/'emareal/OK.json'),source=sha(Path(__file__)))
if __name__=='__main__':
    root=Path(__file__).resolve().parent/'artifacts'
    attribution(root,root/sys.argv[1])

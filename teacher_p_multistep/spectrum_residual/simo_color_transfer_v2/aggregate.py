"""Recoverable shard collation with parent-clustered paired inference."""
from crio import *
import compare
from collections import defaultdict,Counter
home=Path(__file__).resolve().parent
data=home/'artifacts'

def get_records(prefix,n):
    ledger={};out={};matched=defaultdict(dict)
    seed=split=teacher=code=None
    bill=0;hist=[];inputs={}
    for i in range(n):
        d=data/f'{prefix}{i:02d}'
        m=verify(d)
        if seed is None:seed=m['seed'];split=m['split'];teacher=m['teacher'];code=m['code']
        assert m['seed']==seed and m['split']==split and m['teacher']==teacher==TEACHER and m['code']==code
        assert m['updates']==0
        bill+=m['nfe']
        ledger[d.name]=sha(d/'OK.json')
        p=read(d/'parents.json')
        unique(p,hist);hist.extend(p)
        for r in rows(d/'exposure.csv'):
            key=r['id'],r['rep'],r['spectrum']
            assert key not in inputs
            inputs[key]=r
        for r in rows(d/'records.csv'):
            key=r['id'],r['rep'],r['spectrum']
            assert r['rule']=='R00' and abs(float(inputs[key]['sd'])-float(r['sigma']))<1.e-12
            if key not in out:out[key]=dict(id=r['id'],rep=r['rep'],st=r['st'],spectrum=r['spectrum'],active=r['active'])
            assert r['method'] not in out[key]
            out[key][r['method']]=r
        for r in rows(d/'matched.csv'):
            k=r['id'],r['rep'],r['spectrum'],r['method']
            assert r['mode'] not in matched[k]
            matched[k][r['mode']]=r
    assert set(inputs)==set(out)
    for k,r in inputs.items():assert r['innovation']==inputs[(k[0],k[1],'W')]['innovation']
    q=sorted([k for k,v in next(iter(out.values())).items() if isinstance(v,dict)])
    assert all(set(u)==set(q+['id','rep','st','spectrum','active']) for u in out.values())
    assert all(sha(home/k)==val for k,val in code.items() if '/' not in k)
    return dict(bill=bill,sources=ledger,source=code,teacher=teacher,seed=seed,split=split),hist,q,out,matched,inputs
def shortview(stats):
    grp={}
    for r in stats:
        k=r['group'],r['method']
        a=grp.setdefault(k,{v:r[v] for v in ('group','method','parents','events','base')})
        name=r['metric']
        if name in ['shape_f1','weak','strong','f1','extras','frf','snr','pairs','nmse','precision','recall','hits','reported','any_extra','n_eligible']:
            a[name]=r['value']
            if name in ['shape_f1','weak','strong','frf','snr','extras','pairs']:
                for h in ('delta','lo','hi'):a[name+'_'+h]=r[h]
    return list(grp.values())
def common(out,matched,arms,ref='BS'):
    table=[]
    for (parent,db,spec),e in out.items():
        prev=matched[parent,db,spec,ref]
        for m in arms:
            tst=matched[parent,db,spec,m]
            for k in sorted(set(prev)&set(tst)):
                a,b=prev[k],tst[k]
                table.append(dict(id=parent,st=e['st'],db=db,spectrum=spec,method=m,base=ref,mode=k,
                    **{f'{z}_{h}':v[h] for z,v in [('m',b),('b',a)] for h in ['df','dzpp','mac']}))
    return table
def assemble(dest,prefix,n,B,extra_sources=(),groups_fn=None):
    entry,hist,arms,members,matched,inputs=get_records(prefix,n)
    save(dest/'parents.json',hist)
    units=list(members.values())
    color=[u for u in units if u['spectrum'] in 'DL']
    white=[u for u in units if u['spectrum']=='W']
    assert len(color)==4*len(hist) and len(white)==2*len(hist)
    sections={'pooled':color,'W':white}
    for r in ['0','5']:
        for code in ['DL','W','D','L']:
            sections[code+r]=[u for u in units if u['spectrum'] in code and u['rep']==r]
    for st in '1234':sections['tier'+st]=[u for u in color if u['st']==st]
    for code in 'DL':sections[code]=[u for u in color if u['spectrum']==code]
    sections.update(active=[u for u in color if u['active']=='1'],outside=[u for u in color if u['active']=='0'])
    if groups_fn:sections.update(groups_fn(units))
    stats=[];parents=[];freq=[]
    for key,subset in sections.items():
        if not subset:continue
        z,p=compare.paired(key,subset,arms,'BS',274151,B=B if key in ['pooled','W'] or (B>=10000 and key[:4] in ['tier','DL0','DL5','D','L','OOD']) else 0)
        stats.extend(z);parents.extend(p)
        print(key,len(subset),len(z),flush=True)
    tab(dest/'statistics.csv',stats);tab(dest/'focus.csv',shortview(stats));tab(dest/'paired_parents.csv',parents)
    for label in ['pooled','W']:
        table=common({(p['id'],p['rep'],p['spectrum']):p for p in sections[label]},matched,arms)
        for arm in arms:
            r=[q for q in table if q['method']==arm]
            if len(r):freq.append(dict(group=label,method=arm,shared=len(r),
                **{k:np.mean([float(v[k]) for v in r]) for k in r[0] if k.startswith(('m_','b_'))}))
    tab(dest/'shared.csv',freq)
    tab(dest/'noise.csv',list(inputs.values()))
    return dict(**entry,parents=len(hist),arms=arms,cases=len(units),bootstrap=B,seed_bootstrap=274151,
              analysis=sha(Path(__file__)),pairing=sha(root/'compare.py'),extras={name:sha(home/name) for name in extra_sources})
if __name__=='__main__':
    dest=data/sys.argv[1]
    m=assemble(dest,'V',8,5000)
    assert m['parents']==192
    write_ok(dest,**m)

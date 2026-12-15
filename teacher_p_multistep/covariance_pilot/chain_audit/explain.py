"""Read-only mechanism attribution. Never modify the archived SK2 criterion or candidates."""
from replay import root,out,read,save,sha,parents,arc,rd,np
from core import table
from pathlib import Path
import csv,math,itertools,collections
def rows(n):
    with (out/n).open(encoding='utf-8-sig') as f:
        yield from csv.DictReader(f)
def freq(r):return r['frequency_Hz']*math.sqrt(1-r['damping']**2)
def res(r):return complex(r['residue_real'],r['residue_imag'])
def ratios(a,b):
    return np.array([arc.relative(a['frequency_Hz'],b['frequency_Hz']),arc.relative(a['damping'],b['damping']),arc.relative(res(a),res(b))])
def test(a,b):
    x=ratios(a,b)
    bad=x>np.array([.005,.1,.15])
    assert (not bad.any())==(arc.pole_distance(a,b) is not None)
    return ''.join(np.array(['F','D','R'])[bad]) or 'pass'
def window(roots,fd):
    return [r for r in roots if abs(freq(r)-fd)<=1]
def group(x,keys):
    z=collections.defaultdict(list)
    for a in x:z[tuple(a[k] for k in keys)].append(a)
    return z
def trace(m,a,truth,weak,hit,mode,edges,scans):
    rec=m['hybrid'][0 if a=='P4' else 7]
    info=dict(pid=m['pid'],spec=m['spec'],rep=m['rep'],mode=mode,fd=truth,weak=weak,flip=hit,arm=a)
    roots,chains=m['traces'][a]
    idx=dict(rec['linked']).get(mode)
    found=idx is not None
    if not found:
        alt=[i for i,r in enumerate(rec['poles']) if abs(r['fd']-truth)<=1]
        idx=max(alt,key=lambda i:rec['poles'][i]['score'],default=None)
    byid={str(r['order'])+':'+str(r['pole_index']):r for r in roots}
    near=window(roots,truth)
    W=group(near,['order'])
    segments=[]
    if idx is not None:
        c=chains[idx]; p=rec['poles'][idx]
        assert abs(p['fd']-truth)<=1 and (p['score']>=rd.HISTORICAL_CUT)==found
        chosen=[byid[k] for k in c['member_poles'].split(',')]
        for v in chosen:
            if not segments or v['order']!=segments[-1][-1]['order']+2:segments.append([])
            segments[-1].append(v)
        longest=max(segments,key=len)
        assert len(longest)==p['orders']
        info.update(length=len(longest),members=len(chosen),orders=c['orders'],score=p['score'],strength=p['fitted_energy_norm_ratio'],candidate_fd=p['fd'],alpha=p['alpha'])
        for side in [-1,1]:
            anchor=longest[0 if side<0 else -1]
            k=anchor['order']+2*side
            e=dict(**info,side=side,order=anchor['order'],next_order=k)
            others=[r for r in roots if r['order']==k]
            target=W.get((k,),[])
            valid=[r for r in others if arc.pole_distance(anchor,r)!=None]
            if not 2<=k<=36:kind='limit'
            elif valid:kind='other_link'
            elif not target:kind='no_nearby'
            else:kind='gap'
            def effort(r):return (max(ratios(anchor,r)/[.005,.1,.15]),abs(freq(r)-truth))
            if others:
                b=min(valid or target or others,key=effort)
                d=ratios(anchor,b)
                e.update(f_from=freq(anchor),f_to=freq(b),z_from=anchor['damping'],z_to=b['damping'],rel_fn=d[0],rel_z=d[1],rel_res=d[2],gate=test(anchor,b),n_targets=len(target),n_valid=len(valid))
            e['kind']=kind
            edges.append(e)
    else:info.update(length=0,members=0,score=None,orders='',strength=None)
    ids=set(c['member_poles'].split(',')) if idx is not None else set()
    for k in range(2,37,2):
        ls=W.get((k,),[])
        if not ls:scans.append(dict(**info,order=k,selected=0))
        for r in ls:
            key=str(k)+':'+str(r['pole_index'])
            scans.append(dict(**info,order=k,index=r['pole_index'],selected=int(key in ids),root_fd=freq(r),root_fn=r['frequency_Hz'],zeta=r['damping'],r_real=res(r).real,r_im=res(r).imag))
    info['found']=int(found);info['n_near_orders']=len(W)
    info['n_multiple']=sum(len(ls)>1 for ls in W.values())
    # Local continuity diagnostic over ALL paths inside the scoring window, no refit or re-ranking.
    # No one-to-one assignment used here. Describes potential link bottlenecks, not modified detector performance.
    for ignore in ['','F','D','R','DR','FD','FR','FDR']:
        prev=[];best=0
        for k in range(2,37,2):
            now=[]
            for u in W.get((k,),[]):
                possible=[length for v,length in prev if test(v,u)=='pass' or set(test(v,u))<=set(ignore)]
                l=1+max(possible,default=0);best=max(l,best);now.append((u,l))
            prev=now
        info['path_without_'+(ignore or 'none')]=best
    return info
def decompose(q):
    h=q['hybrid']
    base={k:q[k] for k in ['pid','spec','rep','route']}
    keys=['hits','weak','strong','extras','f1']
    res=[]
    for j,b in enumerate((1,2,4)):
        z=dict(**base,band=['10-100','100-160','160-220'][j])
        for metric in keys:
            diffs=[]
            for order in itertools.permutations([1,2,4]):
                pre=sum(order[:order.index(b)])
                diffs.append(h[pre+b][metric]-h[pre][metric])
            z[metric]=np.mean(diffs)
        z['frf_rel_sq']=q['band_energies']['C'][j]-q['band_energies']['P4'][j]
        z['only_band_delta']=h[b]['f1']-h[0]['f1']
        z['revert_band_delta']=h[7-b]['f1']-h[7]['f1']
        res.append(z)
    for key in keys:assert abs(sum(t[key] for t in res)-h[7][key]+h[0][key])<1.e-10
    return res
def main():
    data=[]
    for name,h1,h2,h3,h4 in read(root/'INPUTS.json')['shards']:
        f=root/'local'/Path(name).with_suffix('.json')
        assert sha(f)==h4
        data.extend(read(f))
    assert len(data)==256
    truth=group(list(rows('FLIPS.csv')),['pid','spec','rep'])
    scans=[];edges=[];chains=[];decs=[];mix=[];switch=[]
    for m in data:
        decs.extend(decompose(m))
        key=m['pid'],m['spec'],str(m['rep'])
        for item in truth.get(key,[]):
            k=int(item['mode']);weak=int(item['weak']);hit=item['hit'];fd=float(item['fd'])
            for arm in ['P4','C']:
                p=trace(m,arm,fd,weak,hit,k,edges,scans);chains.append(p)
                assert p['found']==int(hit[0 if arm=='P4' else 1])
            loc=1 if fd<100 else 2 if fd<160 else 4
            arr=[int(k in dict(v['linked'])) for v in m['hybrid']]
            switch.append(dict(**item,own=loc,bits=''.join(map(str,arr)),local_only_flips=int(arr[loc]!=arr[0]),outside_only_flips=int(arr[7-loc]!=arr[0])))
        for i,h in enumerate(m['hybrid']):
            v={k:h[k] for k in ('f1','extras','hits','weak','strong')}
            miss=set(h['use'])-set(dict(h['linked']).values())
            ex=[h['poles'][k]['fd'] for k in miss]
            mix.append(dict(pid=m['pid'],spec=m['spec'],rep=m['rep'],mask=i,**v,ex_low=sum(x<100 for x in ex),ex_mid=sum(100<=x<160 for x in ex),ex_hi=sum(160<=x for x in ex),ex_10_20=sum(x<20 for x in ex)))
    assert len(chains)==148 and len(switch)==74
    for name,vals in [('CANDIDATES',chains),('BOUNDARIES',edges),('ORDER_ROOTS',scans),('BAND_EFFECTS',decs),('COUNTERFACTUAL',mix),('FLIP_BANDS',switch)]:
        table(root/(name+'.csv'),vals)
    stat={}
    for (label,),q in group(decs,['band']).items():
        pp=group(q,['pid'])
        gen=np.random.default_rng(2026121509)
        ix=np.hstack([gen.integers(i,i+16,(10000,16)) for i in range(0,64,16)])
        stat[label]={}
        for key in ['f1','extras','weak','strong','hits','frf_rel_sq','only_band_delta','revert_band_delta']:
            y=np.array([np.mean([r[key] for r in pp[t]]) for t in sorted(pp)])
            stat[label][key]=dict(mean=y.mean(),sum=y.sum()*4,ci=np.percentile(y[ix].mean(1),[2.5,97.5]))
    save(root/'BAND_STATS.json',stat)
    print('Replays',sum(v['nfits'] for v in data),'max FFT error',max(v['frf_diff'] for v in data))
    for lbl in ['10','01']:
        miss='C' if lbl=='10' else 'P4'
        q=[r for r in chains if r['flip']==lbl and r['arm']==miss]
        e=[r for r in edges if r['flip']==lbl and r['arm']==miss]
        print(lbl,collections.Counter(r['length'] for r in q),collections.Counter((r['kind'],r.get('gate','')) for r in e))
        print('paths',[(k,sum(r[k]>=6 for r in q),sum(r[k]>=5 for r in q)) for k in q[0] if k.startswith('path')])
        print('swap',collections.Counter((r['local_only_flips'],r['outside_only_flips']) for r in switch if r['hit']==lbl))
    for b,z in stat.items():print(b,{k:round(v['sum'] if k not in ['f1','frf_rel_sq','only_band_delta','revert_band_delta'] else v['mean'],5) for k,v in z.items()})
    for (i,),ls in group(mix,['mask']).items():print(i,np.mean([r['f1'] for r in ls]),*[sum(r[k] for r in ls) for k in ['hits','extras','ex_low','ex_mid','ex_hi','ex_10_20']])
if __name__=='__main__':main()

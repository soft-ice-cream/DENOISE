from core import *
from collections import defaultdict,Counter
from scipy.stats import beta
def avg(vals):return float(np.mean(vals)) if len(vals) else None
def group(rows,keys):
    q=defaultdict(list)
    for r in rows:q[tuple(r[k] for k in keys)].append(r)
    return q
def mean(rows,key):return avg([r[key] for r in rows if r.get(key) is not None])
def div(a,b):return float(a/b) if b else None
def summarize(rows):
    fields='f1 recall extras any_extra complete frf frf_abs mse wave_rel early tail mid hf_off frf_10_100 frf_100_160 frf_160_221 wave_0_10 wave_10_221 actual_db band_db spectral_err'.split()
    z={k:mean(rows,k) for k in fields}
    for a,b in [('near_pairs_both','near_pairs'),('weak_hit','weak_eligible'),('strong_hit','strong_eligible'),('highest_hit','highest_eligible'),('lowest_hit','lowest_eligible')]:
        z[a+'_rate']=avg([r[a]/r[b] for r in rows if r[b]])
    for k in ['hits','n_eligible','reported','weak_hit','weak_eligible','near_pairs','near_pairs_both','extra_near_removed']:z[k]=sum(r[k] for r in rows)
    z.update(n=len(rows),n_four=sum(r.get(r['arm']+'_route')=='four' for r in rows),n_extra=sum(r['extras'] for r in rows))
    return z
def comparisons(rows,keys,arms=None):
    return [dict(zip(keys,key),**summarize(v)) for key,v in group(rows,keys).items() if not arms or key[-1] in arms]
def ci(a):
    a=a[np.isfinite(a)]
    return np.percentile(a,[2.5,97.5]).tolist() if len(a) else [None,None]
def paired(q,control,neg=False):
    by=group(q,['pid','arm'])
    ids=sorted(set(k[0] for k in by))
    n=len(ids)
    gen=rng(1,9)
    indices=[]
    for k in sorted(set(int(i.split('-')[1]) if not neg else int(parents[i]['order']>=7) for i in ids)):
        ks=[j for j,i in enumerate(ids) if (int(i.split('-')[1]) if not neg else int(parents[i]['order']>=7))==k]
        indices.append(gen.choice(ks,(10000,len(ks))))
    boot=np.column_stack(indices)
    def value(pid,a):
        v=by[pid,a]
        assert v
        m=summarize(v)
        return [m[k] for k in fields]+[int(m['extra_near_removed']>0)]
    fields=['f1','recall','extras','any_extra','complete','mse','frf','hf_off','near_pairs_both_rate','weak_hit_rate','strong_hit_rate']
    b={a:np.array([value(i,a) for i in ids],float) for a in ['C',control]}
    output={}
    for k,l in enumerate(fields+['hidden_any']):
        v=b['C'][:,k];w=b[control][:,k]
        if np.isnan(v).all():continue
        delta=v-w
        sel=boot[np.isfinite(delta[boot]).any(axis=1)]
        vb=np.nanmean(v[sel],axis=1);wb=np.nanmean(w[sel],axis=1)
        output[l]=dict(C=np.nanmean(v),ref=np.nanmean(w),delta=np.nanmean(delta),ci=ci(vb-wb),
            ratio=div(np.nanmean(v),np.nanmean(w)),ratio_ci=ci(np.divide(vb,wb,out=np.full_like(vb,np.nan),where=wb!=0)),
            up=int((delta>1e-12).sum()),down=int((delta< -1e-12).sum()),same=int((abs(delta)<=1e-12).sum()))
    return output
parents=read(out/'parents.json')
def main():
    files=sorted((out/'waves').glob('*.npz'))
    assert len(files)==114
    records=[]; index=[];poles=[];modes=[];paths=[];hashes={}
    for file in files:
        bundle=np.load(file)
        rows=read(file.with_suffix('.json'))
        hashes[file.name]=sha(file)
        for arm in bundle['arms']:
            if 'track_'+arm in bundle:
                track=bundle['track_'+arm]
                for it,row in enumerate(track.transpose(1,0,2)):
                    live=[r[arm+'_route']=='four' for r in rows if r['arm']==arm]
                    if sum(live):paths.append(dict(shard=file.stem,arm=arm,step=it,n=sum(live),**dict(zip(['below10','10_100','100_160','160_220','fraction'],row[live].mean(0)))))
        for j,r in enumerate(rows):
            i=j//len(bundle['arms'])
            key={k:r[k] for k in ['pid','spec','rep','db','arm']}
            if r['arm']=='raw':
                assert sha(bundle['raw'][i])==r['raw_sha']
                index.append({**{k:v for k,v in r.items() if k not in ['arm','n_physical'] and list(r).index(k)<list(r).index('arm')},'file':file.name,'index':i})
            truth=parents[r['pid']]['conditions']['nominal']
            for po in r['poles']:poles.append(dict(**key,**po,kept=po['candidate'] in r['reported_ids']))
            link=dict(r['linked'])
            for k in r['truth_ids']:
                f=truth['fd_hz'][k]
                z=dict(**key,k=k,fd=f,weak=int(truth['isolated_h_peak'][k]<=.2*max(truth['isolated_h_peak'])),hit=int(k in link))
                z.update(zip(['local_frf','peak_ratio','overlap'],r['local'][str(k)]))
                if k in link:
                    po=r['poles'][link[k]]
                    ref=2j*2*np.pi*f*complex(*truth['residue'][k])
                    z.update(f_error=abs(f-po['fd']),damping_error=abs(truth['zeta'][k]-po['zeta']),res_error=abs(complex(po['residue_real'],po['residue_imag'])-ref))
                modes.append(z)
            records.append({k:v for k,v in r.items() if k not in ['poles','local','local_db']})
    assert len(index)==3648 and len(set((r['pid'],r['spec'],r['rep'],r['db']) for r in index))==3648
    for name,vals in [('OBSERVATIONS_INDEX',index),('BY_RECORD',records),('POLES',poles),('MATCHED_MODES',modes),('PATHS',paths)]:table(out/(name+'.csv'),vals)
    save(out/'CACHE_SHA.json',hashes)
    pos=[r for r in records if r['st']<5]
    main=lambda r:r['spec'] in ['D-PSD','L-PSD'] and r['db']=='10'
    primary=[r for r in pos if main(r)]
    neg=[r for r in records if r['st']==5]
    summary=comparisons(pos,['spec','db','arm'])
    table(out/'SUMMARY.csv',summary)
    table(out/'BY_PARENT.csv',comparisons(pos,['pid','spec','db','arm']))
    table(out/'BY_STRATUM.csv',comparisons(primary,['st','arm']))
    table(out/'REAL_SEGMENTS.csv',comparisons([r for r in pos if r['spec']=='L-REAL'],['rep','arm']))
    table(out/'REPLAY_SUMMARY.csv',comparisons(read(out/'REPLAY.json')['rows'],['spec','snr','arm']))
    full=comparisons(primary,['arm'])
    table(out/'PRIMARY.csv',full)
    stat={a:paired(primary,a) for a in ['P4','P1','raw','R','W','perm','est','Wiener']}
    stat['null']=paired(neg,'P4',True)
    for spec in ['D-PSD','L-PSD','L-REAL','L-LF']:
        for b in (['0','5','10','15','fixed'] if spec.endswith('PSD') else ['10']):
            stat[spec+'_'+b]=paired([r for r in pos if r['spec']==spec and r['db']==b],'P4')
    for st in [1,2,3,4]:
        stat['stratum'+str(st)]=paired([r for r in primary if r['st']==st],'P4')
    save(out/'BOOTSTRAP.json',stat)
    nulls={}
    for (a,),q in group(neg,['arm']).items():
        ids=sorted(set(r['pid'] for r in q if r['extra_near_removed']))
        k=len(ids)
        nulls[a]=dict(events=k,parents=ids,ci=[beta.ppf(.025,k,17-k) if k else 0,beta.ppf(.975,k+1,16-k) if k<16 else 1],**summarize(q))
    save(out/'NEGATIVE.json',nulls)
    cross=[];joint=[]
    for key,rr in group([m for m in modes if main(m) and parents[m['pid']]['st']<5],['pid','spec','rep','k']).items():
        a={r['arm']:r for r in rr}
        b,c=a['P4'],a['C']
        cross.append(dict(pid=key[0],spec=key[1],rep=key[2],mode=key[3],weak=c['weak'],fd=c['fd'],hit=str(b['hit'])+str(c['hit'])))
        if b['hit'] and c['hit']:joint.extend([b,c])
    table(out/'PAIRED_HITS.csv',cross)
    table(out/'COMMON_PARAMETERS.csv',[dict(arm=a,n=len(q),**{f:mean(q,f) for f in ['f_error','damping_error','res_error','local_frf','peak_ratio']}) for (a,),q in group(joint,['arm']).items()])
    pairs=[]
    for key,q in group(pos,['pid','spec','rep','db']).items():
        a={r['arm']:r for r in q};b,c=a['P4'],a['C']
        pairs.append(dict(pid=key[0],spec=key[1],rep=key[2],db=key[3],f1diff=c['f1']-b['f1'],frf_diff=c['frf']-b['frf'],hit_diff=c['hits']-b['hits'],extras_diff=c['extras']-b['extras'],route=c['C_route']))
    table(out/'PAIRED_RECORDS.csv',pairs)
    stats={}
    for name in ['D-PSD','L-PSD']:
        live=[r for r in primary if r['spec']==name and r['C_route']=='four']
        stats[name]=comparisons(live,['arm'])
    save(out/'ACTIVE.json',stats)
    counts=Counter()
    for row in ledger_records():counts[row['tag'].split('/')[0]]+=row['n']
    actual=counts.copy()
    actual['replay']=sum(int(np.load(p)['calls'].sum()+np.count_nonzero(np.load(p)['calls'])) for p in out.glob('replay*.npz'))
    assert sum(counts.values())<=249408
    save(out/'NFE.json',dict(reserved=counts,used=actual,actual=sum(actual.values())))
    print(stat['P4']);print(Counter(x['hit'] for x in cross));print(counts)
def ledger_records():return [json.loads(x) for x in (out/'NFE_LEDGER.jsonl').read_text().splitlines()]
if __name__=='__main__':main()

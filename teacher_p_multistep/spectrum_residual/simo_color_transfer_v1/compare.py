"""Parent-paired statistics. The field 'sample' is the shared noise realization id."""
from crio import *
from collections import defaultdict,Counter
COLUMNS='f1 shape_f1 complete frf mse nmse snr extras n_eligible hits strong_hit strong_eligible weak_hit weak_eligible near_pairs_both near_pairs reported mac80 any_extra'.split()
RATIOS=dict(weak=('weak_hit','weak_eligible'),strong=('strong_hit','strong_eligible'),pairs=('near_pairs_both','near_pairs'),
    recall=('hits','n_eligible'),precision=('hits','reported'))
def paired(label,units,methods,ref,seed=273002,B=10000,alt=None):
    """units are aligned dict rows. Group all realizations of each parent before scoring."""
    if not units:return [],[]
    idx=defaultdict(list)
    for i,a in enumerate(units):idx[(int(a['st']),a['id'])].append(i)
    parents=sorted(idx)
    rng=np.random.default_rng(seed)
    counts=Counter(k[0] for k in parents)
    W=None
    if B:
        W=np.hstack([rng.multinomial(n,np.full(n,1./n),size=B) for n in counts.values()]).astype(float)/len(parents)
    vals={};ret=[];short=[]
    for method in methods:
        v=np.array([[float(u[method][k]) for k in COLUMNS] for u in units])
        assert np.isfinite(v).all()
        a=np.array([v[idx[p]].mean(0) for p in parents])
        if label in ['all','pooled']:short.extend(dict(id=p[1],st=p[0],method=method,**dict(zip(COLUMNS,w))) for p,w in zip(parents,a))
        q=dict(zip(COLUMNS,np.vstack([a.mean(0),W@a] if B else [a.mean(0)]).T))
        for name,(aa,bb) in RATIOS.items():
            q[name]=np.divide(q[aa],q[bb],where=q[bb]>0,out=np.full_like(q[aa],np.nan))
        vals[method]=q
    if alt:
        for k,coeff in alt.items():
            vals[k]={a:sum(c*vals[v][a] for v,c in coeff.items()) for a in vals[methods[0]]}
    for key in vals:
        base=ref.get(key) if isinstance(ref,dict) else ref
        for m,a in vals[key].items():
            if not np.isfinite(a[0]):continue
            bb=vals[base][m] if base else np.zeros_like(a)
            c=a-bb
            if not np.isfinite(c[0]):continue
            def band(z):
                return np.quantile(z[1:],[.025,.975]).tolist() if B and np.isfinite(z).all() else [None,None]
            lo,hi=band(c)
            ret.append(dict(group=label,parents=len(parents),events=len(units),method=key,metric=m,value=a[0],
                    base=base or 'zero',base_value=bb[0],delta=c[0],lo=lo,hi=hi))
    return ret,short
def summarize_dev():
    methods=['raw','P1','Wiener','Whiten','BS','P4C','CE2','CE4','CE8']
    order=['Wraw','WP1']+methods
    target=out/'dev';sha1={};nfe=0;h0=None
    records={};pairs=[];hit=defaultdict(dict)
    for i in range(16):
        tag=f'S{i:02d}';d=out/tag;w=prevroot/'artifacts'/tag
        m=verify(d);verify(w)
        assert m['source']==source('protocol.md','dev.py') and m['teacher']==TEACHER
        if h0 is None:h0=m['bs']
        assert h0==m['bs']
        for k,v in m['reference'].items():assert sha(root.parent/k/'OK.json')==v
        sha1[tag]=sha(d/'OK.json');nfe+=m['nfe']
        info={(r['id'],r['spectrum']):r for r in rows(d/'routes.csv')}
        noise={(r['id'],r['stream']):r for r in rows(w/'snr.csv')}
        for src,prefix in [(d,''),(w,'W')]:
            for r in rows(src/'records.csv'):
                k=r['id'],r['spectrum']
                if prefix:
                    y=noise[k]
                    db=y['snr' if r['method']=='raw' else 'out_snr']
                    r.update(snr=db,nmse=10**(-float(db)/10))
                    assert abs(float(info[k]['white_db'])-float(y['snr']))<1e-9
                    assert info[k]['active']==y['active']
                assert r['rule']=='R00'
                a=k+(prefix+r['method'],)
                assert a not in records
                records[a]=r
            for r in rows(src/'matched.csv'):
                hit[r['id'],r['spectrum'],prefix+r['method']][int(r['mode'])]=r
        for k,v in info.items():pairs.append(dict(v,**{a:records[k+(a,)] for a in order}))
    assert len(pairs)==1024 and len(records)==11264
    assert len({p['id'] for p in pairs})==512
    stats=[];common=[]
    select=dict(all=pairs,D=[p for p in pairs if p['spectrum']=='D'],L=[p for p in pairs if p['spectrum']=='L'],
        active=[p for p in pairs if p['active']=='1'],P4direct=[p for p in pairs if p['P4route']=='C'],
        P4fallback=[p for p in pairs if p['P4route']=='P4'],BStrainSD=[p for p in pairs if p['in_BS_sigma']=='1'],
        BSotherSD=[p for p in pairs if p['in_BS_sigma']=='0'])
    for st in range(1,5):select['tier'+str(st)]=[p for p in pairs if int(p['st'])==st]
    for g,l in select.items():
        main=g in ['all','D','L','active']
        base={a:'P1' for a in methods}
        base.update(WP1='Wraw',P1='WP1',raw='Wraw')
        vals,par=paired(g,l,order,base,B=10000 if main or g.startswith('tier') else 0,
            alt=dict(DID=dict(P1=1,WP1=-1,raw=-1,Wraw=1),P1vsRaw=dict(P1=1,raw=-1)))
        stats+=vals
        if par:tab(target/'parents.csv',par)
        for arm in order:
            both=[];diff=[]
            for e in l:
                k=(e['id'],e['spectrum'])
                r=hit[k+('P1',)];v=hit[k+(arm,)]
                shared=r.keys()&v.keys()
                both.extend([[float(c[i][u]) for c in [r,v] for u in ('df','dzpp','mac')] for i in shared])
                diff.append((len(v.keys()-r.keys()),len(r.keys()-v.keys())))
            if both:
                common.append(dict(group=g,arm=arm,shared=len(both),added=sum(x[0] for x in diff),lost=sum(x[1] for x in diff),
                     **dict(zip('P1df P1dzpp P1mac df dzpp mac'.split(),np.mean(both,axis=0)))))
    tab(target/'common.csv',common);tab(target/'paired.csv',stats)
    old=rows(prevroot/'artifacts/summary/paired.csv')
    for r in stats:
        if r['group']=='all' and r['method']=='WP1' and r['metric'] in ('f1','shape_f1','frf','weak','pairs'):
            p=next(e for e in old if e['metric']==r['metric'] and e['panel']=='all')
            assert abs(float(p['P1'])-r['value'])<1.e-10 and abs(float(p['raw'])-r['base_value'])<1.e-10
    brief=dict(active=sum(int(p['active']) for p in pairs),routes={k:dict(Counter(e['P4route'] for e in select[k])) for k in ['D','L']},
          spectrum=m['spectra'],BS_train_SD=len(select['BStrainSD']),nfe=nfe,
          medians={k:{a:np.percentile([float(p[a]['snr']) for p in select[k]],[0,10,50,90,100]) for a in order} for k in ['D','L','all']},
          CE_rms={k:[np.median([float(p['ce'+str(i)]) for p in select[k] if int(p['active'])]) for i in range(1,9)] for k in ['D','L']})
    save(target/'brief.json',brief)
    tab(target/'focus.csv',[r for r in stats if r['group'] in ('all','D','L','active','P4direct','P4fallback','BStrainSD','BSotherSD') and
        r['metric'] in ('f1','shape_f1','weak','strong','pairs','frf','snr','extras','nmse','complete')])
    print(brief,flush=True)
    write_ok(target,inputs=sha1,nfe=nfe,updates=0,bs=h0,stat=sha(root/'compare.py'),seed=273002)
if __name__=='__main__':summarize_dev()

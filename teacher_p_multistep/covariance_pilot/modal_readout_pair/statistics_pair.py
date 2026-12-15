from evaluate import *
from scipy.stats import beta
def group(items,fields):
    d=defaultdict(list)
    for item in items:d[tuple(item[k] for k in fields)].append(item)
    return d
def avg(x,k):return mean([v[k] for v in x if v[k]!=None])
def save_table(name,items):
    with (run/name).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in items for k in r)),lineterminator='\n')
        w.writeheader();w.writerows(items)
def flat(k):return [{a:b for a,b in v.items() if a not in ('ids','errors')}|dict(true_ids='|'.join(map(str,v['ids']))) for v in k]
def rows(f):
    with (run/f).open(encoding='utf8') as s:return list(csv.DictReader(s))
def summarize(x):
    fields='f1 recall precision extras complete weak strong near highest lowest any_extra frf mse fit other_loss other_rawfit ferr zerr aerr rerr four'.split()
    m={k:avg(x,k) for k in fields}
    for k in 'n_eligible hits reported weak_hit strong_hit near_pairs near_pairs_both dup far extra_near_removed repeated'.split():m[k]=sum(r[k] for r in x)
    return m|dict(n=len(x),FP=sum(r['extras'] for r in x),hidden_parents=len({r['pid'] for r in x if r['hidden']}),micro_precision=div(m['hits'],m['reported']))
def stats():
    records=[];reports=[];merges=[];deleted=[]
    for f in selected():
        v=read(outputs(f))
        for bag,name in zip([records,reports,merges,deleted],['records','cands','merges','deleted']):
            bag.extend(v[name])
    assert len(records)==8768*4
    save_table('MATCHES.csv',flat(records));save_table('REPLICA_PREDICTION.csv',reports)
    save_table('MERGE_LOG.csv',merges);save_table('DELETED.csv',deleted)
    summary=[];byparent=[];bystrata=[]
    for (g,a,b),x in group(records,['group','arm','reader']).items():
        row=dict(group=g,arm=a,reader=b)
        for (pid,),p in group(x,['pid']).items():
            byparent.append(row|dict(pid=pid,st=p[0]['st'])|summarize(p))
        summary.append(row|summarize(x))
        if g=='main':
            for key in ['spec','st','four','rep']:
                for (k,),p in group(x,[key]).items():bystrata.append(row|dict(subset=key,value=k)|summarize(p))
    save_table('SUMMARY.csv',summary);save_table('BY_PARENT.csv',byparent);save_table('STRATA.csv',bystrata)
    main=[r for r in records if r['primary']]
    neg=[r for r in records if r['negative']]
    tests={}
    for r in records:
        k=r['uid']
        assert tests.setdefault(k,(r['mse'],r['frf']))==(r['mse'],r['frf'])
    grid={(r['pid'],r['spec'],r['rep'],r['arm']+'/'+r['reader']):r for r in main+neg}
    parents=read(out/'parents.json')
    def bootstrap(ids,negative=False):
        gen=np.random.default_rng(2026121511)
        strata=defaultdict(list)
        for i,pid in enumerate(ids):strata[int(parents[pid]['order']>=7) if negative else parents[pid]['st']].append(i)
        return np.column_stack([gen.choice(ix,(10000,len(ix))) for ix in strata.values()])
    def paired(x,y,ix):
        x,y=np.array(x,float),np.array(y,float)
        ok=np.isfinite(x+y);ii=ix[np.any(ok[ix],axis=1)]
        if not ok.any():return None
        delta=np.where(ok,x-y,np.nan)
        v=np.nanmean(delta[ii],1)
        return dict(n=int(ok.sum()),a=float(x[ok].mean()),b=float(y[ok].mean()),delta=float(np.nanmean(delta)),ci=np.percentile(v,[2.5,97.5]).tolist(),positive=int(sum(delta>1e-12)),negative=int(sum(delta< -1e-12)),tie=int(sum(abs(delta)<=1e-12)))
    agg={};flips=[];pairs=[]
    for g,rr in [('main',main),('neg',neg)]:
        ids=sorted({r['pid'] for r in rr});ix=bootstrap(ids,g=='neg')
        comps=[('C/R11',b+'/R11') for b in ['P4','raw','P1']+(['R','perm','est'] if g=='main' else [])]+[('C/R11','P4/R00')]
        comps+=[(a+'/'+b,a+'/'+c) for a in ('C','P4','raw','P1') for b,c in [('R11','R00'),('R01','R00'),('R10','R00'),('R11','R10'),('R11','R01')]]
        comps+=[('C/R00','P4/R00')]
        keys=['f1','recall','extras','weak','strong','near','highest','lowest','dup','far','complete','any_extra','other_loss','other_rawfit','frf','mse','fit','precision']
        results={}
        for a,b in comps:
            pa=[];pb=[];sums=Counter()
            for pid in ids:
                aa=[];bb=[];ae=[];be=[]
                for spec in ['D-PSD','L-PSD']:
                    for rep in (0,1):
                        x=grid[pid,spec,rep,a];y=grid[pid,spec,rep,b];aa.append(x);bb.append(y)
                        u=set(x['ids']);v=set(y['ids'])
                        assert x['hits']-y['hits']==len(u-v)-len(v-u)
                        sums.update(common=len(u&v),gain=len(u-v),loss=len(v-u))
                        for j in sorted(u&v):ae.append(x['errors'][str(j)]);be.append(y['errors'][str(j)])
                        if a=='C/R11' and b in ('C/R00','P4/R11','P4/R00') or (a,b)==('C/R00','P4/R00'):
                            for k in u^v:
                                flips.append(dict(pid=pid,spec=spec,rep=rep,group=g,a=a,b=b,mode=k,fd=parents[pid]['conditions']['nominal']['fd_hz'][k],gain=int(k in u)))
                def red(items,errs):
                    z={k:avg(items,k) for k in keys}
                    for i,k in enumerate(['common_freq','common_zeta','common_alpha','common_res']):z[k]=mean([e[i] for e in errs])
                    z['hidden_any']=int(any(r['hidden'] for r in items))
                    return z
                pa.append(red(aa,ae));pb.append(red(bb,be))
            metrics={k:paired([r[k] for r in pa],[r[k] for r in pb],ix) for k in pa[0]}
            if g=='main':
                for k in ('other_loss','common_freq','common_zeta','f1','recall','extras','weak','strong','near'):
                    for p,z,t in zip(ids,pa,pb):pairs.append(dict(pid=p,a=a,b=b,metric=k,x=z[k],y=t[k]))
            if g=='neg':
                for role,l in [('new_only',[x['hidden_any'] and not y['hidden_any'] for x,y in zip(pa,pb)]),('any',[x['hidden_any'] for x in pa])]:
                    k=sum(l);n=len(ids);metrics[role]=[k,n,0 if not k else beta.ppf(.025,k,n-k+1),1 if k==n else beta.ppf(.975,k+1,n-k)]
            results[a+' - '+b]=dict(matched=dict(sums),metrics=metrics)
        if g=='main':
            def parent(k):
                return [avg([grid[p,s,r,k] for s in ('D-PSD','L-PSD') for r in (0,1)],'f1') for p in ids]
            results['interaction']=paired(np.subtract(parent('C/R11'),parent('P4/R11')),np.subtract(parent('C/R00'),parent('P4/R00')),ix)
            results['high_recall']=paired([x['recall'] for x in byparent if x['group']=='main' and x['arm']=='C' and x['reader']=='R11' and x['st']==4],
                    [x['recall'] for x in byparent if x['group']=='main' and x['arm']=='P4' and x['reader']=='R11' and x['st']==4],bootstrap([i for i in ids if parents[i]['st']==4]))
        agg[g]=results
    save(run/'PAIRED.json',agg);save_table('FLIPS.csv',flips);save_table('PARENT_CONTRASTS.csv',pairs)
    # Follow each original C miss or new hit, independent of chain numbering.
    rec=[]
    for v in flips:
        if v['group']!='main' or v['a']!='C/R00':continue
        ids=(v['pid'],v['spec'],v['rep'])
        rec.append(v|{a+b:int(v['mode'] in grid[(*ids,a+'/'+b)]['ids']) for a in ('P4','C') for b in methods})
    assert len(rec)==74
    save_table('ORIGINAL_FLIPS.csv',rec)
    # Added and removed reports by raw chain membership, match by nearest frequency for diagnostics.
    rep=group([r for r in reports if r['primary']],['pid','spec','rep','arm','reader'])
    effects=[]
    for (pid,s,replica,a),rr in group(main,['pid','spec','rep','arm']).items():
        new=rep[pid,s,replica,a,'R11'];before=rep[pid,s,replica,a,'R00']
        matched=pairmap([z['fd'] for z in new],[z['fd'] for z in before])
        for j,z in enumerate(new):
            src=before[matched[j]] if j in matched else None
            effects.append(z|dict(status='retained' if src else 'added',prior_mode=src['mode'] if src else None))
        effects.extend(z|dict(status='removed',prior_mode=z['mode']) for j,z in enumerate(before) if j not in matched.values())
    save_table('REPORT_TRANSITIONS.csv',effects)
    print('Saved paired tables',len(reports),len(deleted))
if __name__=='__main__':stats()

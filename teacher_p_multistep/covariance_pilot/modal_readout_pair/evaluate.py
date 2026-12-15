"""Open labels after sealing, compute mechanical scores and out-of-replica risks."""
from blind import *
from scipy.optimize import linear_sum_assignment
def seal():
    file=run/'REPORT_LISTS.jsonl'
    assert sha(file)==read(run/'BLIND_SEAL.json')['hash']
    q=defaultdict(list)
    with file.open(encoding='utf8') as s:
        for line in s:
            m=json.loads(line);q[m['file']].append(m)
    return q
methods=['R00','R01','R10','R11']
def div(a,b):return float(a/b) if b else None
def mean(x):return float(np.mean(x)) if len(x) else None
def basis(p,info):
    mask=info['mask'];unit=rd.physics.acquisition()[7]
    if len(p):
        z=p[:,None]**2/(1j*p[:,None].imag)*rd.physics.filtered_states(p)
        waves=np.vstack((z.real,-z.imag,unit))
    else:waves=unit[None,:]
    return np.fft.rfft(waves,axis=1)[:,mask].T/info['unit_spectrum'][mask,None]
def solve(B,H):
    A=np.vstack([B.real,B.imag]);s=np.linalg.norm(A,axis=0)
    cf=lstsq(A/s,np.vstack([H.real,H.imag]),cond=1e-10,lapack_driver='gelsd',check_finite=False)[0]/s[:,None]
    return B@cf,cf
def pairmap(a,b):
    d=abs(np.array(a)[:,None]-np.array(b))
    i,j=linear_sum_assignment(np.where(d<=1,d,1e6))
    return {int(k):int(v) for k,v in zip(i,j) if d[k,v]<=1}
def outputs(f):return work/('scored_'+f.stem+'.json')
def evaluate(args):
    f,rows=args;dst=outputs(f)
    if dst.exists():return f.name
    parents=read(out/'parents.json')
    refs=hist(f);arr=dict(np.load(f));lookup={(m['pid'],m['arm'],m['rep']):m for m in rows}
    records=[];cands=[];merges=[];diffs=[]
    for m in rows:
        i=m['i'];a=m['arm'];pid=m['pid'];parent=parents[pid];t=parent['conditions']['nominal']
        fd=np.array(t['fd_hz']);strength=np.array(t['isolated_h_peak'])
        info=info_for(parent['impulse']);mask=info['mask'];F=info['spectrum'][mask]
        raw=rd.conform(arr['raw'][i],info)[mask];hh=rd.conform(arr[a][i],info)[mask]
        assert m['rep']==i%2
        other=lookup[pid,a,1-m['rep']]
        assert other['i']==(i^1)
        obs=np.fft.rfft(arr['raw'][i^1])[mask]
        norm=float(np.linalg.norm(obs)**2)
        test=np.column_stack([hh,raw])
        ref=refs[key(m)]
        idx={k:m[k] for k in ['pid','st','spec','db','rep','arm','primary','negative']}
        idx.update(uid=m['uid'],route=ref.get('C_route',''),group='neg' if m['negative'] else ('main' if m['primary'] else m['spec']+'_'+str(m['db'])))
        done={};lists={}
        for lab in methods:
            group=idx|dict(reader=lab)
            item=m['blind'][lab];ps=m['blind'][lab[1]]
            use=item['use'];po=[ps[j] for j in use]
            for entry in item['merges']:merges.append(group|entry)
            metric,pairs,goals,ids=rd.score_modes(t,po,mask,'full',cut)
            assert ids==list(range(len(po))) and len(po)==metric['hits']+metric['extras']
            link=dict(pairs);rev={j:k for k,j in pairs}
            if lab=='R00':
                assert use==ref['reported_ids'] and [[k,use[j]] for k,j in pairs]==ref['linked']
            lists[lab]={k:use[j] for k,j in pairs}
            other_list=[other['blind'][lab[1]][j]['fd'] for j in other['blind'][lab]['use']]
            both=pairmap([p['fd'] for p in po],other_list)
            pr=np.array([-p['alpha']+2j*np.pi*p['fd'] for p in po])
            n=len(pr);sig=pr.tobytes()
            if sig not in done:
                B=basis(pr,info)
                fit,cf=solve(B,test)
                err2=abs(obs[:,None]-fit*F[:,None])**2
                gain=[]
                for j,p in enumerate(po):
                    sub=np.delete(B,[j,j+n],axis=1)
                    fit2,_=solve(sub,test)
                    diff=abs(obs[:,None]-fit2*F[:,None])**2-err2
                    win=abs(freq[mask]-p['fd'])<=3
                    gain.append([*diff.sum(0),*diff[win].sum(0)])
                done[sig]=(gain,err2.sum(0)/norm,cf,rel(fit[:,0],hh))
            gain,loss,cf,fit_error=done[sig]
            errors={};dup=far=0
            for j,p in enumerate(po):
                g=rev.get(j)
                near=min(abs(fd[goals]-p['fd']))
                if g is None:
                    dup+=int(near<=1);far+=int(near>3)
                coeff=complex(cf[j,0],cf[j+n,0])
                if g is not None:
                    true=2j*np.pi*fd[g]*complex(*t['residue'][g])
                    errors[g]=[abs(p['fd']-fd[g]),abs(p['zeta']-t['zeta'][g]),abs(p['alpha']-2*np.pi*t['zeta'][g]*t['f_hz'][g]) if 'f_hz' in t else abs(p['alpha']-2*np.pi*fd[g]*t['zeta'][g]/np.sqrt(1-t['zeta'][g]**2)),abs(coeff-true)]
                kind='weak' if g is not None and strength[g]<=.2*max(strength) else 'other' if g is not None else 'duplicate' if near<=1 else 'extra'
                cands.append(group|dict(candidate=use[j],fd=p['fd'],alpha=p['alpha'],zeta=p['zeta'],score=p['score'],res_real=coeff.real,res_imag=coeff.imag,
                    mode=g,kind=kind,opposite_index=both.get(j),B_full=gain[j][0],B_full_rawfit=gain[j][1],B_local=gain[j][2],B_local_rawfit=gain[j][3],members=p['members']))
            r=group|metric|dict(f1=2*metric['hits']/(len(po)+len(goals)),precision=div(len(link),len(po)),recall=len(link)/len(goals),
                weak=div(metric['weak_hit'],metric['weak_eligible']),strong=div(metric['strong_hit'],metric['strong_eligible']),
                near=div(metric['near_pairs_both'],metric['near_pairs']),highest=div(metric['highest_hit'],metric['highest_eligible']),
                lowest=div(metric['lowest_hit'],metric['lowest_eligible']),dup=dup,far=far,frf=ref['frf'],mse=ref['mse'],fit=float(fit_error),
                other_loss=loss[0],other_rawfit=loss[1],repeated=len(both),fn=len(goals)-len(link),four=int(idx['route']=='four'),errors=errors,
                ids=list(link),hidden=int(metric['extra_near_removed']>0))
            for k,name in enumerate(['ferr','zerr','aerr','rerr']):r[name]=mean([v[k] for v in errors.values()])
            assert r['fn']+r['hits']==len(goals)
            records.append(r)
        for b,c in [('R00','R01'),('R10','R11')]:
            for low in m['blind'][c]['merges']:
                if low['action']=='merge':
                    g=next((k for k,j in lists[b].items() if j==low['lower']),None)
                    diffs.append(idx|dict(reader=c,removed=low['lower'],matched_before=g,reassigned=int(g is not None and g in lists[c]),lost=int(g is not None and g not in lists[c])))
    write(dst,dict(records=records,cands=cands,merges=merges,deleted=diffs))
    return f.name
def budget(rows):
    parents=read(out/'parents.json');curve=[];locked=[]
    from itertools import groupby
    for a in arms(selected()[0]):
        sub=[m for m in rows if m['arm']==a]
        for lab in methods:
            seq=sorted([(p['score'],i) for i,m in enumerate(sub) for p in m['blind'][lab[1]] if p['eligible']],reverse=True)
            sums=np.zeros(5);last={};good=[]
            for threshold,event in groupby([(float('inf'),None)]+seq,key=lambda e:e[0]):
                for i in set(x[1] for x in event if x[1]!=None):
                    m=sub[i];p=parents[m['pid']];ps=m['blind'][lab[1]];use,_=select(ps,int(lab[-1]),threshold)
                    mm,_,_,_=rd.score_modes(p['conditions']['nominal'],[ps[k] for k in use],info_for(p['impulse'])['mask'],'full',threshold)
                    v=np.array([len(use),mm['extras'],mm['hits'],mm['hits']/mm['n_eligible'],2*mm['hits']/(len(use)+mm['n_eligible'])])
                    sums+=v-last.get(i,0);last[i]=v
                row=dict(arm=a,reader=lab,cut=threshold if np.isfinite(threshold) else 'empty',reported=int(sums[0]),extras=int(sums[1]),hits=int(sums[2]),recall=sums[3]/256,f1=sums[4]/256)
                curve.append(row)
                if sums[1]<=17:good.append(row)
            locked.append(max(good,key=lambda r:r['reported']))
    table(run/'FALSE_BUDGET.csv',curve);table(run/'BUDGET_LOCK.csv',locked)
if __name__=='__main__':
    q=seal()
    with ProcessPoolExecutor(max_workers=8) as pool:
        for f in pool.map(evaluate,[(f,q[f.name]) for f in selected()]):print(f,flush=True)
    budget([m for rows in q.values() for m in rows if m['primary']])

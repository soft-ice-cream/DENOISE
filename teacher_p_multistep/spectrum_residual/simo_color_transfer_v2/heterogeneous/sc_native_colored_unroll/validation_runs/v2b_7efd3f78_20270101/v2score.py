"""Reference-order paired statistics. Never identify a pole or refit a spectrum here."""
from v2kit import *
import eth_score
from edge_stats import fold_summary,mean,maskmed

TWO=np.array(d.PAIR)[d.IT]
TIME={
    'fit_first4':(TWO<4).all(1),'fit_last4':(TWO>=4).all(1),
    'held_first4':d.IH<4,'held_last4':d.IH>=4,
    'fit_early_held_late':(TWO<4).all(1)&(d.IH>=4),
    'fit_late_held_early':(TWO>=4).all(1)&(d.IH<4),
    'fit_before_held':(TWO<d.IH[:,None]).all(1),'fit_after_held':(TWO>d.IH[:,None]).all(1)}
SHAPE=('mac_Cpair','mac_Chit','phase_common','amp_common','dz_pp_Chit','df_bins_Chit',
       'df_pct_Chit','df_hz_Chit','dz_pct_Chit','phase_Chit','amp_Chit')
BASIC=('f1','loh','J','U','rejected','bad','n_pred','n_ref')
BOTH_SEEDS=('B11.s0','B11.s1')
PAIRS=[(m,b) for m in BOTH_SEEDS for b in BASES]+[(m,b) for m in HYB for b in ('B11.s0','Raw2','W-EBP')]


def input_scores(idx):
    data,est=load_fit(idx)
    c=lookup('secondary',idx)
    need(c and c['input_H1']==d.fingerprint(data['H'][:16]),'H1 prior')
    original=[[ref.serial(row) for row in q[8*ARM.index('B11.s0'):8*(ARM.index('B11.s0')+1)]] for q in est]
    need(c['source_poles']==d.fingerprint(original),'parent pole fingerprint',idx)
    p=CACHE/'secondary'/key(idx)
    extra=read(p.with_suffix('.json'))
    fits=reads(p.with_suffix('.npz'),['fit'])['fit']
    for j in range(2):
        est[j].extend(modes(r) for r in extra[j])
        for e in range(8):
            b=est[j][e+ARM.index('B11.s0')*8]
            before=[(r['orders'],r['f'],r['z']) for r in b]
            for offset in (76,84):
                need(before==[(r['orders'],r['f'],r['z']) for r in est[j][e+offset]],
                     'changed pole',idx,j,e)
    return np.concatenate((data['fit'],fits),axis=1),est,data['held']


def assign(arm,pred,fit,held,rs):
    idx=EDGES[arm]
    ai=d.IA
    ix,rev=np.unique(np.stack((ai,idx),axis=1),axis=0,return_inverse=True)
    rev=rev.reshape(-1)
    need(len(ix)==(420 if arm=='Raw2' else 280),'pairing census',arm,len(ix))
    n=max(len(x) for x in rs)
    dims=(len(ix),n)
    pos=np.full(dims,-1,int)
    mac,df,dz,df_pct,dz_pct=[np.full(dims,np.nan) for _ in range(5)]
    rr,pp=[np.empty((*dims,6),complex) for _ in range(2)]
    for t,(a,k) in enumerate(ix):
        r=rs[a]
        row=pred[k]
        need(AUG[k][0]==('Raw' if arm=='Raw2' else arm) and not set(AUG[k][1]).intersection(d.A4[a]),
             'unsupported edge',arm,k,a)
        for u in ref.compare(r,row):
            i=u['i']
            j=u['k']
            pos[t,i]=j
            mac[t,i]=u['mac']
            df[t,i]=abs(row[j]['f']-r[i]['f'])/ref.DF
            dz[t,i]=100*abs(row[j]['z']-r[i]['z'])
            df_pct[t,i]=u['df_pct']
            dz_pct[t,i]=u['dz_pct']
            rr[t,i]=r[i]['shape']
            pp[t,i]=row[j]['shape']
    ok=pos>=0
    need(all(np.isfinite(h[ok]).all() for h in (mac,df,dz,df_pct,dz_pct)),
         'legal pairs')
    hit=ok&(mac>=.8)
    phase,amp=[np.full((*dims,4),np.nan) for _ in range(2)]
    if ok.any():
        phase[ok],amp[ok],_=ratio(rr[ok],pp[ok])
    a=np.array([len(r) for r in rs])[ai]
    p=np.array([len(z) for z in pred])[idx]
    count=ok.sum(1)[rev]
    J=hit.sum(1)[rev]
    U=p-count
    need(np.all(U>=0) and np.all(J<=count) and np.all(a>0),'assignment')
    er=np.array([np.linalg.norm(fit-w,axis=(1,2))/np.linalg.norm(w) for w in held])
    loh=er[d.IH,idx]
    main=dict(f1=200*J/(a+p),loh=loh,J=J,U=U,rejected=count-J,bad=p-J,n_pred=p,n_ref=a)
    need(all(np.isfinite(v).all() for v in main.values()),'held predictor')
    h=d.IH[0]
    z,_,_=eth_score.metric(rs[ai[0]],pred[idx[0]],fit[idx[0]],held[[h]])
    need(all(abs(main[k][0]-v)<1e-10 for k,v in z.items()),'frozen cross-check')
    paired=dict(ok=ok,hit=hit,mac=mac,phase=phase,amp=amp,df=df,dz=dz,df_pct=df_pct,dz_pct=dz_pct)
    return main,{k:v[rev] for k,v in paired.items()}


def common(x,y):
    cp=x['ok']&y['ok']
    ch=x['hit']&y['hit']
    valid=np.isfinite(x['phase'])&np.isfinite(y['phase'])
    need(np.array_equal(np.isfinite(x['amp'])&np.isfinite(y['amp']),valid),'ratio support')
    def calculate(r):
        return dict(mac_Cpair=mean(np.where(cp,r['mac'],np.nan)),
                    mac_Chit=mean(np.where(ch,r['mac'],np.nan)),
                    phase_common=mean(np.where(valid,r['phase'],np.nan),(-2,-1)),
                    amp_common=mean(np.where(valid,r['amp'],np.nan),(-2,-1)),
                    dz_pp_Chit=maskmed(np.where(ch,r['dz'],np.nan)),
                    df_hz_Chit=maskmed(np.where(ch,r['df']*ref.DF,np.nan)),
                    df_pct_Chit=maskmed(np.where(ch,r['df_pct'],np.nan)),
                    dz_pct_Chit=maskmed(np.where(ch,r['dz_pct'],np.nan)),
                    phase_Chit=mean(np.where(valid&ch[:,:,None],r['phase'],np.nan),(-2,-1)),
                    amp_Chit=mean(np.where(valid&ch[:,:,None],r['amp'],np.nan),(-2,-1)),
                    df_bins_Chit=maskmed(np.where(ch,r['df'],np.nan)))
    return calculate(x),calculate(y),dict(Cpair=int(cp.sum()),Chit=int(ch.sum()),ratios=int(valid.sum()))


def one(idx):
    tic=time.monotonic()
    code,j,i=UNITS[idx]
    ref.CALLS.clear()
    fit,roots,held=input_scores(idx)
    detail=[]
    time_blocks=[]
    for gi,g in enumerate(GATES):
        short={}
        for ref_index,window in enumerate(WIN):
            rs=reference(i,window)
            label=dict(condition=code,test=i,realization=j,layout=layout(i),gate=g,reference=window)
            stats,atoms={},{}
            for m in ALL:
                stats[m],atoms[m]=assign(m,roots[gi],fit[gi],held,rs)
                if ref_index:
                    need(short[m]==sha_array(stats[m]['loh']),'reference changed LOH',m)
                else:
                    short[m]=sha_array(stats[m]['loh'])
            for a,b in PAIRS:
                sx,sy,counts=common(atoms[a],atoms[b])
                x=fold_summary({**stats[a],**sx})
                y=fold_summary({**stats[b],**sy})
                need(all(x[k][1:]==y[k][1:] for k in x) and
                     all(x[k][1:]==[1680,280] for k in BASIC),'D431 support',a,b)
                detail.append(dict(**label,candidate=a,baseline=b,x=x,y=y,**counts))
                if gi==0 and ref_index==0 and b=='Raw2' and a in BOTH_SEEDS:
                    for selection,mask in TIME.items():
                        row=fold_summary({k:stats[a][k]-stats[b][k] for k in BASIC},mask)
                        need(all(v[1]==mask.sum() and v[2]>0 for v in row.values()),'time block')
                        time_blocks.append(dict(**label,candidate=a,baseline=b,block=selection,
                                           edges=row['f1'][1],rotations=row['f1'][2],
                                           **{k:v[0] for k,v in row.items()}))
            del atoms,stats
    need(len(detail)==56 and len(time_blocks)==16 and not ref.CALLS['pLSCF'] and not ref.CALLS['LSFD'],
         'read-only edge panel')
    path=CACHE/'edges'/(key(idx)+'.json')
    save(path,dict(records=detail,temporal=time_blocks))
    return commit_shard('edges',idx,[path],seconds=time.monotonic()-tic,
                pLSCF=0,LSFD=0,contrasts=len(detail),same_held_LOH=True)


def run():
    lock()
    need(read(A/'readout.json')['passed'],'secondary inputs')
    if lookup('edges',0) is None:
        one(0)
    print('paired scoring pilot',lookup('edges',0)['seconds'])
    z=run_shards('edges',one,range(len(UNITS)),8)
    need(len(z)==384 and all(q['same_held_LOH'] for q in z),'same LOH all gates and windows')
    save(A/'edges.json',dict(**SCOPE,pLSCF=0,LSFD=0,passed=True,shards=z))


if __name__=='__main__':
    gate('V2.scoring',run)

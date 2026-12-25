"""Endpoint-only multichannel evaluation. Regressions and new sources stay in different strata."""
from mfmodel import *
from mfscore import metrics,TESTS,METHODS,DIRECT
from mftrain import restore
from collections import defaultdict
import pandas as pd
OLD={"T":"2aea09b0016def2653cfb2ef2c7120697fe2df1f325adbf2aaa35f51145c80a6","F":"9c9a6fded213b0c6df7f0e49040171ea1267c338861eebe6967475546c8a6601","SL":"32b26e43cae9d657773c651a18232f502da4ca93ac1fccf456aa29a96ee0d702","SR":"b1bbd8a86e8c6bd6781bd0fe1b32afcf6b6229ba684c8d88043973efad280eff"}
PARTS=list(OLD)+['DEV']+['Q'+str(i) for i in range(6)]
PARENT=ps.BASE/'artifacts/crscores'
def load_models():
    weights={}
    dest=ROOT/'mftrain'
    for name in TESTS:
        m,k=restore(dest/name/'weights_0512.pt')
        assert k['step']==512 and k['arm']==name[0] and k['seed']==SEEDS[int(name[1])]
        weights[name]=m.eval().requires_grad_(False)
    return weights
def historical_inputs(part):
    d=PARENT/part
    assert sha(d/'bank_inputs.csv.gz')==OLD[part]
    a=ps.validate(d,'score_'+part)
    b=pd.read_csv(d/'bank_inputs.csv.gz').set_index(['group','drive','hit'])
    assert b.index.is_unique
    return b
def new_jobs(part):
    first=80500 if part=='DEV' else 80600+2*int(part[-1])
    return [(g,c) for g in range(first,first+2) for c in range(8)]
def case(one,part):
    if part in OLD:
        pn,uid,site,x,F,modal=one
        cluster=uid//8 if pn=='S' else uid
        return pn,uid,site,x,F,modal,dict(uid=uid,group=cluster,clean=ps.digest(x),force=ps.digest(F))
    g,c=one
    x,F,modal,ck=simulate(g,c)
    return ('DEV' if part=='DEV' else 'Q',ck['uid'],str(g),x,F,modal,ck)
def worker(task):
    part,num,arr=task;cpu();t0=time.time();net,old=frozen()
    models=load_models();so=defaultdict(list);nfe=0;wcount=0
    history=historical_inputs(part) if part in OLD else None
    for one in arr:
        pn,uid,site,x,F,modal,ck=case(one,part)
        so['systems'].append(dict(ck,panel=pn,site=site))
        bins=ps.grid(pn)
        for db in [5,0]:
            for w in (ps.SP if part in OLD else ps.SP+['W']):
                mem={}
                for b in 'OV':
                    if part in OLD:
                        tag,shots=ps.bundle(pn,uid,site,x,b,db,w)
                        jobs=[u for u,_ in shots];log=[v for _,v in shots]
                        for row in log:
                            oldrow=history.loc[row['group'],row['drive'],row['hit']]
                            for k in ('seed','index','base','CSD','noise','observation'):
                                assert row[k]==oldrow[k],(k,row['group'])
                    else:
                        tag=ps.old.status(pn,uid,site,b,db,w)
                        jobs,log=expose(x,uid,b,db,w)
                    tag.update(cluster=ck['group'])
                    sub=2 if pn=='F' else 8
                    chunk=[]
                    for i in range(0,len(jobs),sub):
                        u,nn=infer(net,old,models,jobs[i:i+sub],w=='W')
                        nfe+=nn;chunk.append(u)
                        if w=='W':wcount+=len(jobs[i:i+sub])
                    signals={m:np.concatenate([v[m] for v in chunk]) for m in DIRECT}
                    for j,row in enumerate(log):
                        r=dict(row,**{k:ps.digest(tx(v[j],bins)) for k,v in signals.items()})
                        if part in OLD:
                            oldrow=history.loc[row['group'],row['drive'],row['hit']]
                            for k in ['MC','Wjoint','CC','M']:r['replay_'+k]=int(r[k]==oldrow[k])
                        so['inputs'].append(dict(r,panel=pn,site=site,group=tag['group']))
                    signals={k:v.reshape(len(x),-1,x.shape[-2],2048) for k,v in signals.items()}
                    metrics(tag,signals,x,F,bins,modal,so,mem)
                assert not mem
        print('scored',part,num,uid,len(so['scores']),nfe,round(time.time()-t0,2),flush=True)
    verify_net(net)
    for name,v in models.items():assert tr.weight_hash(v)==read(ROOT/'mftrain/OK.json')['results'][TESTS.index(name)]['events'][-1]['weights']
    for name,arr in so.items():pd.DataFrame(arr).to_csv(ROOT/part/f'{name}{num}.csv.gz',index=False,float_format='%.13g')
    return dict(seconds=time.time()-t0,nfe=nfe,white=wcount,rows={k:len(a) for k,a in so.items()})
def concat(path,field):
    return pd.concat([pd.read_csv(path/f'{field}{j}.csv.gz',low_memory=False) for j in range(4)],ignore_index=True)
def recheck(part,z):
    if part not in OLD:return {}
    cols=['P','R','J','unmatched','rejected','paired','f1','forecast','modal_frf','direct_frf']
    keys=['group','holdout','method']
    ref=concat(PARENT/part,'scores')
    curr=z.rename(columns={'frf':'direct_frf'})
    rows=set(curr.method)&set(ref.method)
    a,b=[t[t.method.isin(rows)].set_index(keys)[cols].sort_index() for t in (curr,ref)]
    assert a.index.equals(b.index) and a.index.is_unique and len(rows)==7
    delta=(a-b).abs()
    assert delta.notna().all().all()
    return dict(n=len(a),max_delta=delta.max().to_dict(),same_counts=int((delta.P+delta.J+delta.R==0).sum()),
                exact_scores_1e_8=bool(delta.max().max()<1e-8))
def main(part):
    assert part in PARTS
    dest=ROOT/part;t=time.time();train=check(ROOT/'mftrain')
    assert train['updates']==2048 and sha(ROOT/'mfpre/OK.json')==train['pre']
    ps.histories()
    cases=ps.cases(part) if part in OLD else new_jobs(part)
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:
        tasks=list(pool.map(worker,[(part,i,cases[i::4]) for i in range(4)]))
    z=concat(dest,'scores');logs=concat(dest,'inputs')
    assert len(z)==len(cases)*len(METHODS)*(12 if part in OLD else 16)*(3 if part in ('T','F') else 1)
    assert z.groupby(['group','holdout']).size().eq(len(METHODS)).all()
    assert np.isfinite(z[['f1','forecast','frf','wave_nmse','cpx1','fixed_error']]).all().all()
    assert not z.duplicated(['group','holdout','method']).any()
    assert logs.observation.nunique()==len(logs)
    ww=z[z.spectrum.eq('W')&z.method.isin(TESTS+['MC','CC'])]
    if len(ww):assert ww.groupby('group')[['f1','forecast','cpx1','wave_nmse']].nunique().eq(1).all().all()
    re=recheck(part,z)
    if part in OLD:re.update(exact_wave_spectra=logs.filter(regex='^replay_').mean().to_dict())
    print('replay',part,re)
    seal(dest,BASE_FILES+['mftrain.py','mfbench.py','mfscore.py'],updates=0,train=sha(ROOT/'mftrain/OK.json'),
         nfe=sum(u['nfe'] for u in tasks),white=sum(u['white'] for u in tasks),elapsed=time.time()-t,part=part,
         regression=re,workers=tasks,parents=len(cases),scores=len(z))
    check(dest);print('verified',part,len(z),round(time.time()-t,1))
if __name__=='__main__':main(sys.argv[1])

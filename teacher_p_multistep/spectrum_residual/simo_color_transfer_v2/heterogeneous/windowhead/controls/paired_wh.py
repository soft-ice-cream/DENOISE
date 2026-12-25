"""One fixed inference per historical key. Both scorers see the same poles before median selection."""
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from collections import Counter
import time
from tie_wh import both,root
from bench_wh import fr,p,tx,controlled,digest,table,save,HeadProbe,verify,sha,finish,D,norm,np
from statistics_wh import load,pd,csvout
from readout_wh import evaluate

out=root/'paired'
bins=np.arange(8,321);f=.25*bins
def fft(x):return tx(x,bins)
def reduce_table(d,n,z):
    z.to_csv(d/(n+'.csv.gz'),index=False,compression={'method':'gzip','mtime':0},float_format='%.14g')

def run_unit(op):
    unit,allrows=op
    begun=time.time()
    b0=D/f'B{unit:02d}';r0=D/f'R{unit:02d}'
    verify(b0);verify(r0)
    net,models=p.models();tap=HeadProbe(net,models,True)
    raw_inputs=load(b0,'inputs')
    raw_native=raw_inputs[raw_inputs.domain=='native']
    arm=load(r0,'inputs')
    dims=['uid','batch','db','spectrum','hit']
    hashed={'native':raw_native.set_index(dims),'band80':arm.set_index(dims)}
    fits=[];inp=[];chains=[];nets=Counter()
    for gid,state,pos,signal,force in allrows:
        x=signal[None];dom={'native':x,'band80':controlled(x,bins)}
        F=fft(force[None]);X=fft(x)
        for j,b in enumerate('JLN'):
            idx=37100+100*j+gid;seed=281431+200*j
            for name,u in dom.items():
                bag={(db,sp):[] for db in (0,5) for sp in p.ip.specs}
                for h,row in enumerate(signal):
                    orig=[fr.expose(row,bins,idx,h,db,sp,seed) for db,sp in bag]
                    for start in range(0,8,2):
                        pairs=orig[start:start+2]
                        jobs=[(v if name=='native' else u[0,h]+(v-row),K) for (v,K),_ in pairs]
                        for (values,aux),((base,_),info),(y,K) in zip(tap.run(jobs),pairs,jobs,strict=True):
                            db,sp=info['db'],info['spectrum']
                            rr=hashed[name].loc[gid,b,db,sp,h]
                            assert (digest(y),digest(K),digest(base),digest(values['Wjoint']))==(rr['Y'],rr['K'],rr['base'],rr['Wjoint'])
                            key=dict(uid=gid,domain=name,batch=b,hit=h,spectrum=sp,db=db)
                            for m,q in values.items():
                                if digest(q)!=rr[m]:nets[name+'_'+m]+=1
                            inp.append(dict(key,Y=digest(y),K=digest(K),**{m:digest(q) for m,q in values.items()}))
                            vals={m:fft(q) for m,q in values.items()}
                            vals['raw']=fft(base)
                            bag[db,sp].append(vals)
                for (db,sp),items in bag.items():
                    tag=dict(uid=gid,state=state,cell=pos,domain=name,batch=b,db=db,spectrum=sp)
                    waves={m:np.stack([v[m] for v in items])[None] for m in items[0]}
                    memo={}
                    def detect(H,rule):
                        key=digest(H)
                        if key not in memo:
                            tests,meta=both(H.transpose(2,1,0),f)
                            memo[key]=tests
                            chains.append(dict(tag,H=key,total=len(meta),even=sum(len(a)%2==0 for a,v,w in meta),
                                swaps=sum(v!=w for _,v,w in meta),P0=len(tests['original']),P1=len(tests['center']),
                                changes='|'.join(f'{v[1]}/{w[1]} at {v[0].imag/(2*np.pi):.9g}/{w[0].imag/(2*np.pi):.9g}' for _,v,w in meta if v!=w)))
                        return memo[key][rule]
                    for rule in ('original','center'):
                        scores,_=evaluate(dict(tag,rule=rule),waves,F,X,None,None,f,lambda H:detect(H,rule),.5,p.folds,True)
                        fits+=scores
            print('unit',unit,gid,b,len(inp),len(fits),round(time.time()-begun),flush=True)
    assert len(inp)==576 and len(fits)==12096 and tap.count==55296
    p.verify_net(net)
    assert all(x['deficiency']==0 for x in fits)
    for k,rows in [('inputs',inp),('systems',chains),('scores',fits)]:
        table(out/f'{k}{unit}.csv.gz',rows)
    meta=dict(unit=unit,seconds=time.time()-begun,nfe=tap.count,differences=dict(nets),scores=len(fits),inputs=len(inp))
    save(out/f'worker{unit}.json',meta)
    return meta

def expanded(t):
    v=pd.concat([t,t[t.spectrum!='W'].assign(spectrum='color')],ignore_index=True)
    return pd.concat([v,v.assign(db=-1)],ignore_index=True)

def collect():
    history=[];current=[]
    for i in range(4):
        n=load(D/f'B{i:02d}','scores')
        history.extend([n[n.domain=='native'],load(D/f'R{i:02d}','scores')])
        current.append(load(out,'scores'+str(i)))
    prev=pd.concat(history,ignore_index=True)
    now=pd.concat(current,ignore_index=True)
    metrics='f1 R P J freq_f1 shape fixed_repeat_abs direct_frf modal_frf direct forecast'.split()
    keys=['uid','batch','db','spectrum','domain','holdout','method']
    assert len(now)==2*len(prev)==48384
    t=prev.set_index(keys)[metrics].sort_index()
    a=now[now.rule=='original'].set_index(keys)[metrics].sort_index()
    b=now[now.rule=='center'].set_index(keys)[metrics].sort_index()
    assert a.index.equals(t.index) and a.index.equals(b.index) and t.index.is_unique
    assert np.isfinite(b.drop(columns=['shape'])).all().all()
    prep=[]
    for name,ref,val in [('replay',t,a),('ties',a,b)]:
        u=val-ref
        assert u.direct_frf.abs().max() < (1e-6 if name=='replay' else 1e-12)
        w=u.assign(change=u.f1.abs()>1e-9,peak=u.f1.abs(),absavg=u.f1.abs(),comparison=name)
        prep.append(w.reset_index())
    ds=pd.concat(prep,ignore_index=True)
    ds['J_flip']=ds.J!=0;ds['P_flip']=ds.P!=0
    ds['R_flip']=ds.R!=0
    dims=['domain','db','spectrum','method']
    delta=expanded(ds).groupby(['comparison']+dims).agg(n=('f1','size'),delta=('f1','mean'),
        f1_changed=('change','sum'),dP=('P_flip','sum'),dJ=('J_flip','sum'),dR=('R_flip','sum'),
        absolute=('absavg','mean'),worst=('peak','max'),amplitude=('fixed_repeat_abs','mean'),
        forecast=('forecast','mean')).reset_index()
    csvout(out,'deltas',delta)
    bothrules=pd.concat([now,prev.assign(rule='archive')],ignore_index=True)
    scores=expanded(bothrules)
    unit=scores.groupby(['rule','uid']+dims)[metrics].mean().reset_index()
    summary=unit.groupby(['rule']+dims)[metrics].mean().reset_index()
    csvout(out,'aggregate',summary)
    reduce_table(out,'by_setting',unit)
    pivot=summary.pivot(index=['rule','domain','db','spectrum'],columns='method',values=['f1','forecast','fixed_repeat_abs'])
    eff=pd.DataFrame(index=pivot.index)
    for field,left,right in [('f1','MI','MC'),('f1','M','Wjoint'),('f1','M_W','M'),('f1','M_W','raw'),
                       ('f1','MC','raw'),('f1','Wjoint','raw'),('forecast','M_W','M'),('fixed_repeat_abs','M_W','M')]:
        eff[field+'_'+left+'_vs_'+right]=pivot[(field,left)]-pivot[(field,right)]
    csvout(out,'contrasts',eff.reset_index())
    for rule in ['original','center']:
        u=now[(now.method=='raw')&(now.rule==rule)]
        z=u.pivot(index=[k for k in keys if k!='domain'],columns='domain',values='f1')
        assert len(z)==1152 and (z.native==z.band80).all()
    print(eff.reset_index().query("spectrum in ['W','color'] and db==-1").to_string(index=False))

def run():
    verify(D/'whrelease');verify(root/'matched')
    assert verify(root/'ties')['program']==sha(root/'tie_wh.py')
    assert verify(root/'out')['program']==sha(root/'roundoff_wh.py')
    start=time.time()
    grouping=[[] for i in range(4)]
    for gid,state,pos,src,fh,y,force in fr.read_source():
        grouping[gid%4].append((gid,state,pos,y,force))
    assert all(len(x)==4 for x in grouping)
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as pool:
        stats=list(pool.map(run_unit,enumerate(grouping)))
    assert len(stats)==4
    collect()
    finish(out,registry=sha(root/'matched/OK.json'),program=sha(Path(__file__)),plan=sha(root/'PAIRED.md'),
        nfe=sum(s['nfe'] for s in stats),scores=sum(s['scores'] for s in stats),workers=stats,
        observations=sum(s['inputs'] for s in stats),seconds=time.time()-start)
    verify(out)
if __name__=='__main__':run()

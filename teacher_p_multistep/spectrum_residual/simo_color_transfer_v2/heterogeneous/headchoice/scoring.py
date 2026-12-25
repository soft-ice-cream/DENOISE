"""Paired readout. Only the development proceedings can emit a choice; H consumes its signed digest."""
from sealed import *
from chains import trace,fold_audit,spectrum
from readout_wh import evaluate
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from cross_validation import grade

old=result/'hcinputs'
arms=('S','D','A25','A50','A75')
mix={'A25':.25,'A50':.50,'A75':.75}
score_cols=['R','P','paired','J','f1','direct_frf','modal_frf','direct','forecast']
def choose(t,subset):
    pool=t[(t.db==5)&(t.spectrum=='W')&t.batch.isin(subset)]
    assert set(pool.panel)=={'T','F'}
    r=pool.groupby(['panel','method','uid'],as_index=False).f1.mean().groupby(['panel','method']).f1.mean().unstack(0)
    x=r.loc['MC','F']+max(0.,r.loc['MI','F']-r.loc['MC','F'])*2/3
    scores=[]
    for name in arms:
        if name not in r.index:continue
        gap=[r.loc[name,'T']-r.loc['raw','T'],r.loc[name,'F']-r.loc['raw','F'],r.loc[name,'F']-x]
        scores.append(dict(method=name,truss=r.loc[name,'T'],frame=r.loc[name,'F'],
            truss_raw_margin=gap[0],frame_raw_margin=gap[1],frame_retention_margin=gap[2],minimum=min(gap),passed=bool(min(gap)>=0)))
    assert len(scores)==(1 if subset==['H'] else 5)
    pick=max(scores,key=lambda z:z['minimum'])
    assert len(pool)==22*len(subset)*3*len(r)
    return dict(groups=subset,means=r.to_dict(),frame_required=x,alternatives=scores,top=pick['method'],passed=pick['passed'])

def grab(tag,x,fd,obs,manifest,ledger,bins,sel):
    k=tag['group'];path=temp/(k+'.npz')
    rec=manifest.loc[k]
    assert sha(path)==rec.sha256 and len(obs)==rec.length and digest(fd)==rec.force and digest(x)==rec.source
    for (y,c),m in obs:
        prev=ledger.loc[(k,m['drive'],m['hit'])]
        for field in ['observation','CSD','base','noise']:assert m[field]==prev[field]
    allowed=None if sel is None else {'MC','MI','MU','Wjoint',sel}
    with np.load(path,allow_pickle=False) as z:
        assert list(z.files)==rec.banks.split(',')
        data={n:z[n] for n in z.files if allowed is None or n in allowed}
    data['raw']=np.stack([tx(y,bins) for (y,_),m in obs])
    if tag['spectrum']=='W':
        for m,a in mix.items():
            if sel is None or m==sel:data[m]=data['MC']+a*(data['MI']-data['MC'])
    else:assert {'CC','IC','M','Transfer'}.issubset(data)
    return {n:t.reshape(len(x),-1,x.shape[2],len(bins)) for n,t in data.items()}

def recurrence(tag,tol,choices):
    # Frequency and shape recurrence of *the same* net-new proposals, not just similar totals.
    from ippt_plscf import pair,mac
    mc=choices['MC']
    def novel(a):
        matched=set(pair(mc,choices[a],tol).values())
        return [i for i in range(len(choices[a])) if i not in matched]
    new={a:novel(a) for a in choices if a!='MC'}
    items={a:[choices[a][i] for i in idx] for a,idx in new.items()}
    rr={a:pair(items['MI'],z,tol) for a,z in items.items()}
    for j,m in enumerate(items['MI']):
        r=dict(tag,id=new['MI'][j],hz=m['f'])
        for a,z in items.items():
            k=rr[a].get(j)
            r['freq_'+a]=int(k is not None)
            r['shape_'+a]=int(k is not None and mac(m['shape'],z[k]['shape'])>=.8)
        yield r

def evidence(args):
    name,n,suite,sel=args
    dst=result/name;start=time.time()
    manifest=pd.read_csv(old/'manifest.csv').set_index('group')
    ledger=load(old,'inputs').set_index(['group','drive','hit'])
    rows=defaultdict(list);store={};keys=set()
    for panel,uid,case,x,fd,gg in suite:
        if panel=='S' and sel:continue
        sim=panel=='S';frame=panel=='F'
        bins=np.arange(8,321) if frame else p.bins
        f=bins*(.25 if frame else 4.)
        tol=.5 if frame else 8.
        F=tx(fd,bins);X=tx(x,bins)
        folds=p.folds[:1] if sim else p.folds
        truth,phys=gg if sim else (None,None)
        native=p.weighted(X,F,[0,1,2]);anchor=spectrum(native)
        if not sel:
            for z,hz in enumerate(f):rows['native'].append(dict(panel=panel,uid=uid,site=case,hz=hz,top=anchor['top'][z],frob=anchor['frob'][z]))
        def locate(h):
            sig=digest(h)
            if sig not in cache:cache[sig]=trace(h,f,frame)
            return cache[sig]
        def detect(h):return locate(h)[0]
        cache={}
        rr={h:(truth if sim else detect(p.weighted(X,F,[h]))) for a,b,h in folds}
        for b,db,w in schedules(panel):
            if (b=='H')!=(sel is not None):continue
            tag=status(panel,uid,case,b,db,w)
            keys.add(tag['group'])
            obs=list(tickets(panel,uid,case,x,b,db,w))
            bank=grab(tag,x,fd,obs,manifest,ledger,bins,sel)
            scores,modes=evaluate(tag,bank,F,X,truth,phys,f,detect,tol,folds,w!='W')
            assert all(u['deficiency']==0 and u['f1'] is not None for u in scores)
            rows['scores'].extend(scores);rows['modes'].extend(modes)
            hs={h:{m:p.weighted(bank[m],F,[a,k]) for m in ('MC','MI','raw','Wjoint')} for a,k,h in folds}
            watch={m:{h:detect(v[m]) for h,v in hs.items()} for m in ('MC','MI')}
            for h,v in hs.items():
                tt=dict(tag,holdout=h)
                fold_audit(tt,v,locate,rr[h],watch,tol,f,native,anchor,rows,store)
                ids={(r['method'],r['holdout']):r for r in scores}
                for m in ('MC','MI'):
                    test=grade(rr[h],watch[m][h],tol)[0]
                    assert all(test[k]==ids[m,h][k] for k in ['R','P','paired','J','f1'])
                # Descriptive support on the teacher's fixed FFT grid, never used for selection.
                mm=p.weighted(X,F,[a for a in range(3) if a!=h])
                cc=v['MC'];mi=v['MI'];dH=mi-cc
                for zone,valid in [('below',bins<40),('common',(bins>=40)&(bins<=300)),('upper',bins>300)]:
                    if not valid.any():continue
                    y0=cc[:,:,valid];u0=mm[:,:,valid];part=dH[:,:,valid];err0=y0-u0
                    factor=norm(u0)**2
                    rows['bands'].append(dict(tt,zone=zone,start=f[valid][0],end=f[valid][-1],
                        mc=norm(err0)/norm(u0),mi=norm(err0+part)/norm(u0),head=norm(part)/norm(y0),
                        fraction=norm(part)**2/max(norm(dH)**2,1e-50),level=factor/norm(mm)**2,
                        cross=2*np.vdot(err0,part).real/factor,sq=norm(part)**2/factor))
                if w=='W':
                    alts={m:detect(p.weighted(z,F,[a for a in range(3) if a!=h])) for m,z in bank.items()}
                    rows['recurrence'].extend(recurrence(tt,tol,alts))
                    for m in ['MI','S','D','Z0','Dctx','A25','A50','A75','MU']:
                        if m not in bank:continue
                        v0=v['MC'];v1=v['MI']
                        vh=p.weighted(bank[m],F,[a for a in range(3) if a!=h])
                        d=v1-v0;dm=vh-v0
                        rows['response'].append(dict(tt,method=m,rms_base=norm(v0),full_change=norm(d)/norm(v0),
                            rel_change=norm(dm)/norm(v0),projection=np.vdot(d,dm).real/max(norm(d)**2,1e-50),
                            rel_delta=norm(dm-d)/max(norm(d),1e-25)))
            if w!='W':
                a=bank['Transfer']-bank['MC'];z=bank['CC']-bank['MC']
                rows['color'].append(dict(tag,transfer_l2=norm(a)/norm(bank['MC']),cc_l2=norm(z)/norm(bank['MC']),
                        gap=norm(z-a)/norm(bank['MC']),rel_gap=norm(z-a)/max(norm(a),1e-25)))
        print(name,n,panel,uid,len(rows['scores']),round(time.time()-start),flush=True)
    for field,q in rows.items():
        if q:csvfile(dst,field+str(n)+'.gz',q)
    if store:np.savez_compressed(dst/f'polebank{n}.npz',**store)
    return dict(seconds=time.time()-start,groups=sorted(keys),tables={k:len(t) for k,t in rows.items()},npz=len(store))

def union(dst,name):
    return pd.concat([load(dst,k.stem[:-4]) for k in sorted(dst.glob(name+'[0-3].csv.gz'))],ignore_index=True)

def compare(t):
    a=[]
    for i in range(6):
        q=load(hist/f'A{i:02d}','scores')
        a.append(q[q.batch.isin(['T','J','L','N'])].assign(panel=np.where(q[q.batch.isin(['T','J','L','N'])].batch=='T','S','T')))
    for i in range(4):
        q=load(hist.parent/'controls/paired','scores'+str(i))
        a.append(q[(q.rule=='center')&(q.domain=='native')].assign(panel='F'))
    cols=['panel','uid','batch','db','spectrum','holdout','method']
    original=pd.concat(a).set_index(cols)[score_cols]
    cur=t[t.batch.isin(['J','L','N','T'])&t.method.isin(['MC','MI','MU','M','M_W','M_raw','raw','Wjoint'])].set_index(cols)[score_cols]
    assert original.index.is_unique and cur.index.is_unique
    d=cur-original.loc[cur.index];assert d.notna().all().all()
    q=d.abs().groupby(level=['panel','method']).max().reset_index()
    q['records']=d.groupby(level=['panel','method']).size().to_numpy()
    q['f1_flips']=(abs(d.f1)>1e-10).groupby(level=['panel','method']).sum().to_numpy()
    assert q.loc[q.method.isin(['raw','Wjoint']),'f1_flips'].sum()==0
    return q

def run(name):
    assert name in ('hcdev','hchold')
    start=time.time();dst=result/name
    s=verify(old)
    assert s['nfe']==66816 and audit()==get(old/'sources.json')
    lock=None
    if name=='hchold':
        d0=result/'hcdev';prior=verify(d0)
        assert prior['inputs']==sha(old/'OK.json')
        lock=sha(d0/'lock.json')
        sel=get(d0/'lock.json')['top']
        assert sel in arms
    else:sel=None
    panel=sources()
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as e:
        units=list(e.map(evidence,[(name,n,pack,sel) for n,pack in enumerate(panel)]))
    seen=[el for w in units for el in w['groups']]
    catalog=pd.read_csv(old/'manifest.csv')
    assert len(set(seen))==len(seen) and set(seen)==set(catalog.loc[(catalog.batch=='H')==(sel is not None),'group'])
    scores=union(dst,'scores')
    assert (scores.batch.eq('H')==(sel is not None)).all()
    assert len(scores)==(396 if sel else 6786),len(scores)
    assert not scores.duplicated(['group','method','holdout']).any()
    trans=union(dst,'transitions');nom=union(dst,'nominations')
    assert trans['add'].sum()==len(nom[(nom.method=='MI')&(nom.common==0)])
    assert trans['drop'].sum()==len(nom[(nom.method=='MC')&(nom.common==0)])
    assert ((trans['add']-trans['drop'])==trans.net).all()
    zero=union(dst,'nulls')
    assert len(zero)==(6 if sel else 66)*3*2*2
    null=dict(tables=len(zero),p=int((zero.dP!=0).sum()),joint=int(zero.joint_flip.sum()),assignment=int(zero.pair_flip.sum()),
               order=int(zero.order_flip.sum()),f1=int((zero.df1!=0).sum()))
    gate=choose(scores,['H'] if sel else list('JLN'))
    if not sel:
        c=compare(scores)
        csvfile(dst,'replay_error',c)
        save(dst/'lock.json',gate)
    else:
        assert gate['top']==sel and sha(d0/'lock.json')==lock
        gate['branch']='A' if gate['passed'] and get(d0/'lock.json')['passed'] else 'B'
        save(dst/'recheck.json',gate)
    print('checked',null,len(scores),gate,flush=True)
    finish(dst,['chains.py','scoring.py'],nfe=0,inputs=sha(old/'OK.json'),lock=lock,selection=sel,workers=units,
           seconds=time.time()-start,zero=null,total=len(scores),groups=len(seen))
if __name__=='__main__':run(sys.argv[1])

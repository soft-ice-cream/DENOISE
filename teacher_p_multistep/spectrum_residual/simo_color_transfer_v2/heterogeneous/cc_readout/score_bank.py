"""Evaluate the fixed old and fresh noise panels from immutable artifacts, with no teacher calls."""
import shutil, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from readout_cc import *

ind=TEMP/'ccpack/index'
pred=TEMP/'ccpack/pred'
bank_id='51797231704'

def attach(tag,x,F,bins,shots,manifest,book):
    key=tag['group']
    fn=pred/(key+'.npz')
    row=manifest.loc[key]
    assert row.sha256==sha(fn) and digest(F)==row.force and digest(x)==row.source
    assert len(shots)==row.n
    with np.load(fn,allow_pickle=False) as f:
        assert list(f.files)==BANKS
        out={k:f[k] for k in BANKS}
    for i,((y,K),m) in enumerate(shots):
        ref=book.loc[key,m['drive'],m['hit']]
        for k in ('seed','index','base','CSD','noise','observation'):assert m[k]==ref[k],(key,k)
        for k in BANKS:assert ref[k]==digest(out[k][i]),(k,key)
    out['raw']=np.stack([tx(y,bins) for (y,K),m in shots])
    return {k:q.reshape(len(x),-1,x.shape[-2],len(bins)) for k,q in out.items()}

def data(d,n):
    return pd.read_csv(d/n,keep_default_na=False,na_values=[''],low_memory=False)
def task(z):
    part,id,arr=z
    start=time.time();dst=TEMP/'crresults'/part
    rows=defaultdict(list);mat=defaultdict(list)
    m=data(ind,'banks.csv').set_index('group')
    b=data(ind,'inputs.csv.gz').set_index(['group','drive','hit'])
    for pn,uid,site,x,F,u in arr:
        bins=grid(pn);freq=bins*(.25 if pn=='F' else 4.)
        X=tx(x,bins);J=tx(F,bins)
        ref,R=u if u is not None else (None,None)
        for batch,db in SCHEDULE:
            for sp in SP:
                tag,shots=bundle(pn,uid,site,x,batch,db,sp)
                tag['part']=part;tag['piece']=id
                bank=attach(tag,x,F,bins,shots,m,b)
                measure(tag,bank,X,J,ref,R,freq,p.folds[:1] if pn=='S' else p.folds,rows,mat)
        print('graded',part,id,uid,len(rows['scores']),round(time.time()-start),flush=True)
    for field,l in rows.items():csvfile(dst,field+str(id)+'.gz',l)
    M={k:np.asarray(v,dtype=np.complex128) for k,v in mat.items()}
    assert all(a.shape==(len(rows['references']),12) and np.isfinite(a).all() for a in M.values())
    np.savez_compressed(dst/f'matrices{id}.npz',**M)
    return dict(seconds=time.time()-start,leaves={k:len(v) for k,v in rows.items()})
def concat(d,k):return pd.concat([data(d,f'{k}{idx}.csv.gz') for idx in range(4)],ignore_index=True)
def check_old(part,scores):
    if part not in ('T','F'):return {}
    q=concat(PRE/'hcdev','scores')
    use=['panel','uid','db','spectrum','holdout','method']
    cols=['R','P','J','paired','f1','freq_f1','forecast','direct_frf','modal_frf','fixed_repeat_abs']
    z=q[q.panel.eq(part)&q.batch.eq('J')&q.spectrum.isin(SP)&q.method.isin(ARMS)].set_index(use)[cols]
    v=scores[scores.batch.eq('O')&scores.db.eq(5)].rename(columns={'fixed_abs':'fixed_repeat_abs'}).set_index(use).loc[z.index,cols]
    assert z.index.is_unique and v.index.is_unique and len(z)==9*SIZES[part]*9,(len(z),part)
    err=(z-v).abs()
    assert err.notna().all().all() and err.to_numpy().max()<1.e-9,err.max()
    return dict(rows=len(v),delta=err.max().to_dict())

def run(part):
    assert part in PARTS
    start=time.time()
    tag=validate(ind,part)
    assert tag['nfe']==GROUP_NFE[part] and histories()==tag['inputs']
    h,run,name=(ind/'source.txt').read_text().split()
    assert h=='553484bf65980b93560da4819711d0b5660d0546' and run==bank_id and name==part and len(list(pred.glob('*.npz')))==tag['count']
    assert sha(BASE/'compute_banks.py')==tag['code']['compute_banks.py']
    dst=TEMP/'crresults'/part;dst.mkdir(parents=True)
    for f in ind.iterdir():
        if f.is_file():shutil.copyfile(f,dst/('bank_'+f.name))
    (dst/'source.txt').write_text(os.environ['GITHUB_SHA']+' '+os.environ['GITHUB_RUN_ID']+' '+part+'\n')
    a=cases(part)
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:
        workers=list(pool.map(task,[(part,i,a[i::4]) for i in range(4)]))
    s=concat(dst,'scores')
    keys=['group','holdout']
    assert len(s)==12*len(ARMS)*SIZES[part]*(3 if part in ('T','F') else 1)
    assert not s.duplicated(keys+['method']).any()
    assert s.groupby(keys).size().eq(len(ARMS)).all()
    assert s.groupby(keys+['nominate']).pole_digest.nunique().eq(1).all()
    assert np.isfinite(s[['forecast','modal_frf','f1']]).all().all()
    ct=check_old(part,s)
    r=concat(dst,'references')
    assert r.groupby(keys).size().sum()==s[s.method.eq('CC')].R.sum()
    assert not r.duplicated(keys+['mode']).any()
    dump(dst,'score_'+part,dict(code=versions(['readout_cc.py','score_bank.py','compute_banks.py']),nfe=0,part=part,
            scores=len(s),references=len(r),prior=ct,bank=sha(ind/'OK.json'),workers=workers,seconds=time.time()-start))
    print('readout validated',part,len(s),ct,round(time.time()-start,2))
if __name__=='__main__':run(sys.argv[1])

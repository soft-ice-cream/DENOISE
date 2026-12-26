"""Run the predeclared conditioned head (if needed), then quiet-only perturbations.
The teacher is shared by every arm. Never load training labels or adjust model weights here."""
from mg_panel import *
from mg_gate import blend
from mg_local import combination
import torch
from mg_tables import SIZES

def plan(spectrum):
    return [(d,k,'Added') for d in ([5] if spectrum=='W' else [0,5,30])
            for k in ['L4','Hot','Cool','Tilt','L1','Half','Quarter']]

def require_tune():return read(OUT/'mgstats/gates.json')['needs_head_trial']
def new_heads(heads,tune,stress):
    r=dict(heads)
    if tune:
        from mg_head import Calibrated
        for i in '01':
            a=heads['A'+i]
            v=torch.load(OUT/'mgtrain'/('Tune'+i)/'weights_0512.pt',weights_only=True,map_location='cpu')
            assert v['teacher']==q.ps.teacher and v['step']==512 and v['seed']==q.SEEDS[int(i)]
            assert v['source']==sha(q.PT/'mftrain'/('A'+i)/'weights_0512.pt')
            for n,state in [('Tune',v['state'])]+([] if stress else [('Norm',a.state_dict())]):
                z=Calibrated()
                z.load_state_dict(state,strict=True)
                z.eval().requires_grad_(False)
                assert q.tr.weight_hash(z)==(v['model_hash'] if n=='Tune' else q.tr.weight_hash(a))
                r[n+i]=z
    return r
def soften(net,z,d,views,active,raw,beta,s):
    # Use the same projected teacher states as the A heads. Guard already computed.
    for name in ('Tune','Norm'):
        for i in '01':
            k=name+i
            if k in s:s[k]=blend(raw,combination(raw,s[k],s['MC'],active),beta)
    return 0

def paired_check(dest,part,uid,stress,tune):
    last=('U' if stress and tune else '')+part
    def tab(name,k):return csv(name/(k+'_'+str(uid)+'.csv.gz'))
    a=tab(OUT/last,'calls').set_index(KEY)
    b=tab(dest,'calls')
    assert a.index.is_unique and not b.duplicated(KEY).any()
    if stress:
        assert len(b)==140
        assert b.groupby(['db','spectrum','batch']).size().eq(7).all()
        for k,t in b.groupby(['db','spectrum','batch']):
            assert t.Y.nunique()==1 and t.K_used.nunique()==7
            db,w,batch=k
            assert a.loc[('Added',db,w,batch,'L4' if db!=30 else 'L16'),'Y']==t.iloc[0].Y
        keys=['spectrum','batch','drive','hit','cal']
        cl=tab(dest,'calibration')
        l4=cl[cl.cal=='L4']
        p=['spectrum','batch','drive','hit']
        assert cl.groupby(p).quiet16.nunique().eq(1).all()
        assert l4.active.sum()*2==cl[cl.cal.isin(['Hot','Cool'])].active.sum()
        sig=tab(OUT/last,'calibration').set_index(keys)
        src=cl[cl.cal.isin(['L4','L16','K'])].set_index(keys)
        assert src.index.is_unique and sig.index.is_unique
        assert (sig.loc[src.index,['seed','estimate','quiet16']]==src[['seed','estimate','quiet16']]).all().all()
        b=b[(b.cal=='L4')&(b.db!=30)]
    b=b.set_index(KEY)
    assert len(b)>0 and a.index.intersection(b.index).size==len(b)
    names=['A0','A1','MC','Wjoint','Guard0','Guard1']+(['Tune0','Tune1'] if stress and tune else [])
    diff={k:int((a.loc[b.index,k]!=b[k]).sum()) for k in ['Y','K_used']+names}
    assert diff['Y']==0 and diff['K_used']==0
    ids=KEY+['gate','method','holdout']
    m=tab(dest,'scores')
    if stress:m=m[(m.cal=='L4')&(m.db!=30)]
    m=m[m.method.isin(names+['raw'])].set_index(ids)
    n=tab(OUT/last,'scores').set_index(ids)
    assert m.index.is_unique and n.index.is_unique and m.index.intersection(n.index).size==len(m)
    ks=['J','P','R','paired','f1','frf','forecast','modal_frf','wave_nmse']
    gap=(n.loc[m.index,ks]-m[ks]).abs()
    assert np.isfinite(gap).all().all() and gap.R.max()==0
    return dict(same_source=len(b),mismatch=diff,checked=len(gap),changes=int((gap[['J','P','paired']].max(axis=1)>0).sum()),
                maxgap=gap.max().to_dict())

def work(args):
    data,dest,part,stress,tune=args
    net,heads=q.models()
    q.modelcheck(net,heads)
    pool=new_heads(heads,tune,stress)
    hashes={k:q.tr.weight_hash(v) for k,v in pool.items()}
    out=[]
    for sample in data:
        r=process(sample,net,pool,dest,(part,'stress' if stress else 'tune'),extra=soften if tune else None,paired=plan if stress else None)
        r['samejob']=paired_check(dest,part,r['uid'],stress,tune)
        out.append(r)
    q.modelcheck(net,heads)
    assert hashes=={k:q.tr.weight_hash(v) for k,v in pool.items()}
    return out

def run_ext(name):
    dest=OUT/name
    prefix,part=name[0],name[1:]
    stress=prefix=='S'
    assert prefix in ['U','S'] and part in q.PARTS
    checkprev();q.verify()
    verify_stage('mgcontrol');verify_stage(part)
    tune=verify_stage('mgstats')['needs_head_trial']
    assert tune==require_tune()
    scripts=RULES+['mg_control.py','mg_panel.py','mg_tables.py','mg_extension.py']
    prev={'mgstats':sha(OUT/'mgstats/OK.json'),part:sha(OUT/part/'OK.json')}
    if tune:
        assert verify_stage('mgtrain')['updates']==1024
        prev['mgtrain']=sha(OUT/'mgtrain/OK.json')
        scripts+=['mg_head.py','TUNE_PROTOCOL.md']
        if stress:
            for st in ('U'+part,'mgustats'):
                verify_stage(st)
                prev[st]=sha(OUT/st/'OK.json')
    if stress:scripts+=['DRIFT_PROTOCOL.md']
    assert stress or tune
    data=preparation(part)
    assert len(data)==dict(Q=8,T=3,F=4)[part[0]]
    chunks=[(data[i::4],dest,part,stress,tune) for i in range(min(4,len(data)))]
    with ProcessPoolExecutor(len(chunks),mp_context=mp.get_context('spawn')) as workers:
        r=sum(workers.map(work,chunks),[])
    assert len({(v['panel'],v['uid']) for v in r})==len(r)
    dump(dest/'ledger.json',r)
    seal(dest,scripts,controls=sha(OUT/'mgcontrol/OK.json'),dependencies=prev,updates=0,nfe=sum(v['nfe'] for v in r),
         n=len(r),teacher=q.ps.teacher,scores=sum(v['rows']['scores'] for v in r),trained_head=tune)
if __name__=='__main__':run_ext(sys.argv[1])

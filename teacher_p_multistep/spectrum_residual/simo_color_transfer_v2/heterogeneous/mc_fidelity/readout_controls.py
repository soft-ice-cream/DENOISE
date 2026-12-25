"""No inference. Recheck old inputs and raw pLSCF on one fixed case per panel.
Identical raw matrices are placed in every slot exclusively to verify LSFD source invariance.
These negative controls are not estimation results for any neural model.
"""
from mfbench import *
def main():
    d=ROOT/sys.argv[1];cpu()
    from functools import lru_cache
    # T and SL need the very same physical hammer archive in this single runner.
    ps.ippt=lru_cache(maxsize=6)(ps.ippt)
    controls={}
    for part in ['T','F','SL']:
        book=defaultdict(list);mem={}
        prior=historical_inputs(part)
        pn,uid,site,x,F,modal,ck=case(ps.cases(part)[0],part)
        c=ps.grid(pn)
        reg=concat(PARENT/part,'scores')
        for b in 'OV':
            tag,shots=ps.bundle(pn,uid,site,x,b,5,'X');tag.update(cluster=ck['group'])
            for (y,K),r in shots:
                ref=prior.loc[tag['group'],r['drive'],r['hit']]
                assert ref.observation==ps.digest(y) and ref.CSD==ps.digest(K)
                assert ref.Wjoint==ps.digest(tx(mn.joint(y,K),c))
            y=np.stack([u[0] for u,r in shots]).reshape(len(x),-1,x.shape[-2],2048)
            metrics(tag,{m:y for m in DIRECT},x,F,c,modal,book,mem)
        assert not mem
        h=pd.DataFrame(book['scores'])
        keys=['group','method','holdout'];cols=['R','P','paired','J','f1','forecast','modal_frf']
        raw=h[h.method.eq('raw')].set_index(keys)[cols]
        delta=(raw-reg.set_index(keys).loc[raw.index,cols]).abs()
        assert delta.notna().all().all() and delta.max().max()<1e-8
        assert h.groupby(['group','holdout'])[cols+['frf','cpx1','fixed_error']].nunique().eq(1).all().all()
        z=pd.DataFrame(book['geometry'])
        controls[part]=dict(uid=uid,site=site,rows=len(raw),max_delta=delta.max().to_dict(),
           archive=OLD[part],max_closure=(z.E-z.C-z.S).abs().max(),input_dims=x.shape,updates=0,neural_calls=0)
        print(part,controls[part],flush=True)
    dump(d/'raw_only.json',controls)
    seal(d,BASE_FILES+['mftrain.py','mfbench.py','mfscore.py','readout_controls.py'],updates=0,teacher_forwards=0)
if __name__=='__main__':main()

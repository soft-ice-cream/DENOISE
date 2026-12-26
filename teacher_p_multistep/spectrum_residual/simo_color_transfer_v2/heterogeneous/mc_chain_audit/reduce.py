"""Rebuild the statistical tables from sealed blocks without inference or parameter selection."""
from verify_chain import *
from aggregate import *
from support import gather,cards
from frontier import classify,breakdown

def audit(args):
    path,old,smoke=args
    c,ln,g,info=inspect(path,old,smoke)
    from coverage import coverage
    return c,ln,coverage(path,g),info,[] if smoke else classify(path,c,ln)

def main():
    cfg=identity()
    S.mkdir()
    blocks={};seconds=0.;nfe=0;objects=set()
    counts=[];hashes=[];gates=[];loc=[];lines=[];flags=[];old_metrics=[];common=[]
    from concurrent.futures import ProcessPoolExecutor
    pool=ProcessPoolExecutor(max_workers=3)
    pending={}
    order=['archive','smoke']+PARTS[12:]+PARTS[:12]
    for part in order:
        d=OUT/part
        m=check(d)
        blocks[part]=dict(sha256=sha(d/'OK.json'),commit=m['commit'],run=m['run'],nfe=m['nfe'])
        assert set(m['files'])=={f.relative_to(d).as_posix() for f in d.rglob('*') if f.is_file() and f.name!='OK.json'}
        if part=='archive':continue
        smoke=part=='smoke'
        if not smoke:
            nfe+=m['nfe'];seconds+=sum(v['seconds'] for v in m['ledger'])
        for v in m['ledger']:
            path=d/str(v['uid'])
            old=OLD/'artifacts'/('Q00' if smoke else part)/path.name
            pending[path]=pool.submit(audit,(path,old,smoke))
    for part in order[1:]:
        smoke=part=='smoke'
        for v in read(OUT/part/'OK.json')['ledger']:
            path=OUT/part/str(v['uid'])
            old=OLD/'artifacts'/('Q00' if smoke else part)/path.name
            print(part,path.name,flush=True)
            try:c,ln,g,info,front=pending.pop(path).result()
            except Exception as exc:
                pool.shutdown(wait=False,cancel_futures=True)
                raise RuntimeError(str(path)+' '+str(exc)+' '+str(exc.__cause__)[-700:]) from exc
            assert len(c)==v['calls']
            if smoke:continue
            z=(part[0],path.name)
            assert z not in objects
            objects.add(z)
            counts.append(c);hashes.append(info);gates.append(g)
            lines.append(ln);flags.extend(front)
            if part[0]=='T':loc.append(gather(path,old,c,ln))
            prior=load(old,'scores')
            prior=prior.loc[(prior.reference==('truth' if part[0]=='Q' else 'held'))&prior.case.isin(c.case)].copy()
            prior['panel']=part[0];prior['uid']=path.name;prior['site']=c.site.iat[0]
            prior['model']=prior.method.str.replace(r'[01]','',regex=True)
            old_metrics.append(prior)
            from movements import compare
            common.extend(compare(c,ln,path))
    pool.shutdown()
    c=pd.concat(counts,ignore_index=True)
    t=c[(c.arm=='dose')&c.method.str.startswith('Tune')&(c.alpha==.01)]
    assert [len(t),int((t['add']!=t.remove).sum()),int((t['add']-t.remove).sum())]==[1152,141,53]
    summary=dict(objects=len(objects),rows=nfe,phase_tables=int(c.arm.isin(['common','iid']).sum()),field_bridges=int((c.arm=='bridge').sum()))
    assert summary==cfg['expected'],summary
    differences=pd.DataFrame([d for v in hashes for d in v.pop('details')])
    emit('drift',pd.DataFrame(hashes))
    if len(differences):
        emit('order_drift',differences)
        assert set(differences.panel)=={'Q'}
        bad=c.loc[(c.panel=='Q')&c.uid.astype(str).isin(differences.uid),'cluster'].unique()
        t=c[(c.panel=='Q')&~c.cluster.isin(bad)].copy()
        t['changed']=t['add']!=t.remove
        t['model']=family(t.method)
        emit('sensitivity',pooled(t,['arm','model','alpha'],['changed','swap','J','extra','seeds','merged','ambiguous','unmatched','held','weak']))
    print('Validated',summary,flush=True)
    summary.update(diagrams=len(c),object_seconds=seconds,orders=sum(v['orders'] for v in hashes),
          bytes=sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file()))
    summary['comparisons']=history(PARTS)
    metrics=pd.concat(old_metrics,ignore_index=True)
    fields=['f1','J','P','weak_joint','near_both','df','dz','shape','f_bias','z_bias','err_energy','wave_nmse','frf','modal_frf','direct','forecast']
    emit('readout',pooled(metrics,['panel','gate','model'],fields))
    emit('readout_site',pooled(metrics,['panel','site','uid','gate','model'],fields))
    balance(c);exposure(pd.concat(gates))
    summary['cards']=cards(pd.concat(loc,ignore_index=True))
    breakdown(lines,flags)
    from reference_paths import attach
    attach(PARTS,lines)
    z=pd.DataFrame(common)
    save(S,'transitions',z)
    emit('transitions',pooled(z,['panel','arm','pair','alpha'],['common','multi','df','dz','new','gone','changed_ref','changed_hit','unpaired_now','rejected_now']))
    from display_cards import render
    render()
    import digest
    digest.run()
    print(summary,flush=True)
    f=BASE/'MANIFEST.json'
    manifest=dict(blocks=blocks,updates=0,head_seeds=cfg['head_seeds'],step=cfg['head_step'],
        protocol=sha(BASE/'PROTOCOL.md'),inputs=sha(BASE/'INPUTS.json'),summary=summary,
        tables={p.name:sha(p) for p in S.iterdir()},commit=os.environ['GITHUB_SHA'],run=os.environ['GITHUB_RUN_ID'])
    dump(f,manifest)
if __name__=='__main__':main()

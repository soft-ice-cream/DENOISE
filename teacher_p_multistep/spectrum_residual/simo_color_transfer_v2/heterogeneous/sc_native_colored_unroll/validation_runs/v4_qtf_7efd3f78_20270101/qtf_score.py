"""Q native paired decomposition, T trajectory ledger, F per-reference pairing."""
from qtf_access import *
from qtf_net import b,models,probe,ck
from diag25k_bias import _errors
import diag25k_misses as misses
import pandas as pd
import gzip
from collections import defaultdict
from contextlib import nullcontext


def ref_rows(panel,i,uid):
    d=SRC/'sc_joint_ema/artifacts'/part(panel,i)/str(uid)
    fields=('case','holdout','method','ref','j','hz','mac','hit','weak','near')
    rows=pd.read_csv(d/'reference.csv.gz',usecols=list(fields))
    methods=['Ws','ST0','ST1'] if panel=='F' else ['SA0','SA1']
    r=rows[rows.method.isin(methods)]
    keys=['case','holdout','method']
    need(not r.duplicated(keys+['ref']).any() and r.hit.eq(r.mac.ge(.8)).all(),'reference fields',i)
    scores=pd.read_csv(J/'artifacts'/part(panel,i)/str(uid)/'scores.csv.gz')
    scores=scores.loc[scores.method.isin(methods)&scores.gate.eq(3)].set_index(keys)
    out={}
    for key,q in r.groupby(keys):
        s=scores.loc[key]
        need(len(q)==s.R and q.hit.sum()==s.J,'reference truth',key)
        out[key]=q.sort_values('ref').reset_index(drop=True)
    return out


def ledger_references(tag,holdout,ref,old):
    result=[]
    f=tag['panel']=='F'
    for method in (['Ws','ST0','ST1'] if f else ['SA0','SA1']):
        rows=old[tag['case'],holdout,method]
        need(np.array_equal(rows.ref,np.arange(len(ref))) and
             np.allclose(rows.hz,[r['f'] for r in ref],rtol=0,atol=1e-8),'mode ID',tag,method)
        for n,r in enumerate(rows.itertuples()):
            if method in ('Ws','SA0'):
                result.append({})
            if not f:
                need(int(r.weak)==ref[n]['weak'] and int(r.near)==ref[n]['near'],'weak/near ID')
            result[n][method]='hit' if r.hit else 'unpaired' if pd.isna(r.j) else 'rejected'
    return result


def trace_book(modes,track,ref,ix,hits):
    runs,tags,leaders=track
    selected=[]
    if len(ref):
        freq=np.array([r['f'] for r in ref])
    else:
        freq=np.array([],float)
    inv={j:i for i,j in ix.items()}
    def hz(v):
        return float(v.imag/(2*np.pi))
    for j,m in enumerate(modes):
        chain=m['chain']
        seq=runs[chain]
        hz0=float(m['f'])
        close=set(np.flatnonzero(abs(freq-hz0)<=8).tolist())
        potential=set()
        for v,_ in seq:
            potential.update(np.flatnonzero(abs(freq-hz(v))<=8).tolist())
        other=any(k!=j and abs(z['f']-hz0)<=8 for k,z in enumerate(modes))
        selected.append(dict(f=hz0,z=float(m['z']),order=int(m['order']),length=int(m['orders']),
                     chain=chain,unmatched=int(j not in inv),hit=int(inv.get(j) in hits),ref=inv.get(j),
                     competitor=int(bool(close)),alt_available=int(bool(potential-set(ix))),
                     within_two_merge_radii=int(other),peak_high=int(m['order']>=48),
                     min_hz=min(hz(v) for v,_ in seq),max_hz=max(hz(v) for v,_ in seq)))
    all_orders=[o for v in runs for _,o in v]
    lens=Counter(tags.values())
    diag=dict(candidates=len(all_orders),high48=sum(t>=48 for t in all_orders),chains=len(runs),
              short=lens['short'],dedup_merged=lens['merged'],accepted3=lens['kept'],
              accepted_exact3=sum(tags[k]=='kept' and len(runs[k])==3 for k in tags),
              accepted4=sum(tags[k]=='kept' and len(runs[k])>=4 for k in tags))
    need(diag['short']+diag['dedup_merged']+diag['accepted3']==len(runs),'chain accounting')
    return selected,diag


def t_close(traces):
    """A disjoint U partition, plus nonexclusive evidence. Never change the selected pole."""
    for key,rec in traces.items():
        m,w,batch,h,g=key
        z=rec['predictions']
        def links(method=m,rep=batch,hold=h):
            other=traces[method,w,rep,hold,g]['predictions']
            return b.pair(z,other,8.),other
        repeat,_=links(rep='V' if batch=='O' else 'O')
        across=set()
        for r in range(3):
            if r!=h:
                across.update(links(hold=r)[0])
        ws,wref=links(method='Wsingle')
        rev={v:k for k,v in ws.items()}
        need(len(rev)==len(ws),'one-to-one Wsingle alignment')
        for j,r in enumerate(z):
            r.update(rotation=int(j in across),replicate=int(j in repeat),
                     ws_pair=int(j in ws),ws_rank_swap=int(j in ws and
                         r['order']!=wref[ws[j]]['order']),
                     ws_new_u=int(r['unmatched'] and (j not in ws or not wref[ws[j]]['unmatched'])))
            if not r['unmatched']:
                bucket='assigned'
            elif r['competitor']:
                bucket='competition'
            elif r['alt_available']:
                bucket='representative_boundary'
            elif r['length']==3:
                bucket='short3'
            elif not r['rotation'] and not r['replicate']:
                bucket='unsupported_long'
            else:
                bucket='supported_long'
            r['category']=bucket
        cnt=Counter(v['category'] for v in z)
        lost=sum(int(v['unmatched'] and (j not in rev or not z[rev[j]]['unmatched'])) for j,v in enumerate(wref))
        gained=sum(v['ws_new_u'] for v in z)
        u=[v for v in z if v['unmatched']]
        need(gained-lost==len(u)-sum(r['unmatched'] for r in wref) and
             len(u)==rec['unmatched'] and len(z)==rec['P'],'U movement',key)
        rec.update(new_U=gained,lost_U=lost,new_pred=len(z)-len(ws),lost_pred=len(wref)-len(ws),
                   U_exact3=sum(r['length']==3 for r in u),U_high=sum(v['peak_high'] for v in u),
                   U_near_duplicate=sum(v['within_two_merge_radii'] for v in u),
                   U_rotate=sum(v['rotation'] for v in u),U_replicate=sum(v['replicate'] for v in u),
                   U_neither=sum(not (v['rotation'] or v['replicate']) for v in u),
                   U_leader_change=sum(v['ws_rank_swap'] for v in u),
                   leader_change=sum(v['ws_rank_swap'] for v in z),
                   **{'U_'+k:cnt[k] for k in ('competition','representative_boundary','short3',
                                            'unsupported_long','supported_long')})
    return list(traces.values())


def fit_once(v,freq,pn,gates):
    peaks,record=b.trace(v,freq,pn=='F')
    fits={}
    for g in gates:
        sel=peaks if g==3 else [m for m in peaks if m['orders']>=4]
        fit,_,resolved=b.estimate_modes(sel,freq,v)
        need(np.isfinite(fit).all() and len(sel)==len(resolved),'LSFD')
        fits[g]=fit,resolved
    return record,fits


def scenario(idx):
    tic=time.monotonic()
    panel,i=TASKS[idx]
    record=item(panel,i)
    pn,uid,site,x,force,modal,ckey=record
    sim=pn=='Q'
    b0=models()
    before=b0.cost.copy()
    fn={'T':b0.t,'Q':b0.q,'F':b0.f}[panel]
    allowed={'Q':B4+['raw'],'T':TARMS,'F':FARMS}[pn]
    audit=Counter()
    entries,signals,refs,series,exposures=[],[],[],{},[]
    ps=b.ps
    bins=ps.grid(panel)
    freq=bins*(.25 if pn=='F' else 4.)
    tol=.5 if pn=='F' else 8.
    shape=(x[:,:2] if sim else x).shape
    X,F=ps.tx(x,bins),ps.tx(force,bins)
    old=ref_rows(pn,i,uid) if pn!='T' else None
    cache={}
    with (nullcontext() if sim else np.load(catalog(panel,i),allow_pickle=False)) as archive:
        for tag,y,k,noise in observations(panel,i,record):
            name=tag['case']
            outputs,gamma,gain=fn(y,k)
            need(set(outputs)==set(allowed) and (gamma>=0).all() and (gamma<=1).all()
                 and all(np.isfinite(v).all() for v in outputs.values()),'network outputs',idx,name)
            audit['rows']+=len(y)
            audit['conditions']+=1
            audit['logical_waveforms']+=len(outputs)*len(y)
            exposures.append(dict(**tag,raw=ps.digest(x),force=ps.digest(force),Y=ps.digest(y.reshape(noise.shape)),
                         S=ps.digest(k.reshape(*noise.shape[:-1],1025)),gamma=gamma.tolist(),
                         psd_mean=float(k[:,bins].mean()),row_count=len(y),model_count=len(outputs)))
            sp={m:ps.tx(v.reshape(shape),bins) for m,v in outputs.items()}
            for a,j,h in (ps.p.folds[:1] if sim else ps.p.folds):
                need(len({a,j,h})==3,'holdout')
                gates=(3,) if pn=='F' or tag['db']>=20 else (3,4)
                truth=ps.p.weighted(X,F,[a,j])
                if sim:
                    ref=modal[0]
                    peak=np.min(abs(freq[:,None]-np.array([r['f'] for r in ref])),axis=1)<=8
                    den=b.energy(ps.tx(noise.reshape(shape),bins)[:,[a,j]])
                    need(den>0,'paired energy')
                else:
                    prefix=f'{name}_{h}_held'
                    ref=[dict(f=fr,z=z,shape=vec) for (fr,z),vec in
                         zip(archive[prefix+'_p'],archive[prefix+'_v'],strict=True)]
                need(len(ref)>0,'empty historical reference',tag,h)
                phys=dict(**tag,holdout=h)
                weak={l for l,r in enumerate(ref) if r.get('weak')}
                near={l for l,r in enumerate(ref) if r.get('near')}
                labels=ledger_references(tag,h,ref,old) if pn!='T' and tag['db']==5 else None
                by_ref=[dict(**phys,ref=l,hz=float(r['f']),zeta=float(r['z']),weak=int(l in weak),
                         near=int(l in near),**lab) for l,(r,lab) in
                         enumerate(zip(ref,labels or [],strict=False))]
                for method,ex in sp.items():
                    Ahat=ps.p.weighted(ex,F,[a,j])
                    audit['H1']+=1
                    # Identical H1 reuse, including gamma=0/1, is wholly inside this one parent.
                    hh=sha_array(Ahat)
                    key=(hh,h,gates)
                    if key not in cache:
                        trace,fits=fit_once(Ahat,freq,pn,gates)
                        cache[key]=(trace,fits)
                        audit['pLSCF']+=1
                        audit['LSFD']+=len(gates)
                        if pn=='T':
                            from chains import fields
                            signals.append(dict(**phys,method=method,H1=hh,trace=list(fields(trace))))
                    else:
                        trace,fits=cache[key]
                        audit['reuse_plscf']+=1
                        audit['reuse_lsfd']+=len(gates)
                    if sim:
                        err=_errors(Ahat,truth,peak)
                        direct=b.err(Ahat,truth)
                        energy=b.energy(ex[:,[a,j]]-X[:,[a,j]])/den
                        need(abs(direct**2-err['peak_direct_sq']-err['bg_direct_sq'])<1e-10,
                             'direct decomposition',tag)
                    for gate_id,(fit,resolved) in fits.items():
                        graded=b.grade(ref,resolved,tol)
                        z,ix,mm,yes=graded
                        u=z['unmatched']
                        need(len(set(ix.values()))==len(ix) and len(yes)==z['J'] and
                             len(resolved)-len(ix)==u,'assignment')
                        r=dict(**phys,method=method,gate=gate_id,f1=100*z['f1'],matched=z['J'],
                           unmatched=u,weak=len(weak),weak_hit=len(weak&yes),rejected=z['rejected'],
                           P=len(resolved),R=len(ref),loh_err=b.err(fit*F[:,h,None,:],X[:,h]))
                        if sim:
                            r.update(direct=direct,modal_frf=b.err(fit,truth),energy=energy,**err,
                                     near_both=int(near<=yes) if near else None,
                                     gamma_mean=float(gamma.mean()),gamma_zero=float((gamma==0).mean()),
                                     psd_mean=exposures[-1]['psd_mean'])
                        entries.append(r)
                        if pn=='T':
                            pred,stats=trace_book(resolved,trace,ref,ix,yes)
                            series[method,tag['spectrum'],tag['batch'],h,gate_id]=dict(
                                 **r,**stats,predictions=pred,H1=hh)
                        if gate_id==3 and labels is not None:
                            if pn=='F':
                                info=misses.extract(b,tag,h,ref,resolved,yes,[ck.S0,ck.S1][int(method[-1])],
                                     gain.reshape(*shape[:-1],1025),graded)
                                need(len(info)==len(ref),'F provenance')
                            for l,d in enumerate(by_ref):
                                status='hit' if l in yes else 'rejected' if l in ix else 'unpaired'
                                d[method]=status
                                if pn=='F':
                                    v=info[l]
                                    need(status==v['status'] and v['ref']==l,'F status',tag,l)
                                    d.update(gap_hz=v['gap_hz'],bw_bins=2*d['hz']*d['zeta']/.25,gain0=v['gain0'])
                                    d[method+'_mac']=mm.get(l)
                refs.extend(by_ref)
    need(audit['rows']==(624 if sim else 216) and audit['conditions']==(26 if sim else 6),
         'input ledger',pn,i,audit)
    per=(26*9,32*9) if sim else (72,144) if pn=='T' else (36,36)
    need(audit['pLSCF']+audit['reuse_plscf']==audit['H1']==per[0] and
         audit['LSFD']+audit['reuse_lsfd']==len(entries)==per[1],'effective budget',idx,audit)
    need(len(allowed)*audit['rows']==audit['logical_waveforms'],'row ledger')
    costs=b0.cost-before
    need(costs['input_rows']==audit['rows'],'inference accounting')
    out=dict(panel=panel,idx=i,uid=uid,site=site,scores=entries,refs=refs,exposures=exposures,
             movements=t_close(series) if pn=='T' else [],trajectories=signals)
    path=CACHE/'native'/f'{panel}{i:03}.json.gz'
    write(path,gzip.compress(encoded(out),compresslevel=3,mtime=0))
    return commit_shard('native',idx,[path],panel=pn,counts=dict(audit),network=dict(costs),
                        seconds=time.monotonic()-tic)


def admit():
    need(not (A/'snapshot.json').exists(),'one-time registration')
    t=time.monotonic()
    z=pin()
    save(A/'provenance.json',z)
    resources=verify_inputs()
    save(A/'resources.json',resources)
    script=['qtf_net.py','qtf_access.py','qtf_score.py','resources.json','provenance.json']
    used=[HOME/'phasekit.py',V/'channel.py',V/'results/qtf_status.json',V/'results/qtf_diag_fx.json',
          H/'structure_files.py',H/'truss.py',H/'crosshammer/frame_pairs.py',H/'crosshammer/cross_validation.py',
          H/'mc_quiet/qe_data.py',H/'mc_pole_support/sources.py',M/'MANIFEST.json',H/'headchoice/chains.py',
          J/'single.py',J/'bench.py',B/'diag25k_misses.py',B/'diag25k_bias.py',B/'eval_full25k.py',
          B/'full25k.py',B/'eb_calib/eb_core.py',B/'eb_calib/EB_CALIB_SEAL.json',ck.SNAPSHOTS[ck.SHORT],
          B/'research_review_20261231/results/b2_margins.csv']
    save(A/'snapshot.json',dict(**SCOPE,stage='V3a/V3c/V4',code={k:sha(A/k) for k in script},
       dependencies={rel(q):sha(q) for q in used},weights={k:ck.identity(k) for k in (ck.S0,ck.S1,ck.SHORT)},
       primary='B11.s0',endpoint='outZ',row_width=1,Q=B4+['raw'],T=TARMS,F=FARMS,
       main_spectra=MAIN,guard=['20 L16','30 L4','30 L16','30 Hot','Probe'],repetitions='OV',
       F_comparators='archived Ws ST0 and ST1',R='EB archive only',bootstrap=[298021,4000],
       signed_gate=3,diagnostic_gate=4,unit_counts=UNITS,preparation_seconds=time.monotonic()-t,
       logical_H1=23472,logical_LSFD=29088,physical_calls='one trace per distinct (unit,holdout,gates,H1), no reference recalc',
       T_categories=['competition','representative_boundary','short3','unsupported_long','supported_long'],
       high_order_min=48,frequency_support_hz=8,prior_scores='52968759314 width 1 and joint archive',
       native_link='original public file + site + parent/seed + call + holdout, frozen coordinates, SHA per platform',
       platform='Compare paired native reconstructions as diagnostic rows, never substitute for sealed gates.'))
    print('anchored',resources['run'],resources['seconds'])


def pre():
    lock()
    start=time.monotonic()
    serial=probe()
    with mp.get_context('spawn').Pool(1) as pool:
        other=pool.apply(probe)
    need(serial==other and serial['threads']==1,'serial/parallel byte probe')
    t=time.monotonic()
    p=lookup('native',0) or scenario(0)
    need(lookup('native',0)==p,'pilot restart')
    save(A/'flightcheck.json',dict(**SCOPE,passed=True,serial_parallel_bytes=True,
        serial=serial,pilot=p,pilot_seconds=time.monotonic()-t,elapsed=time.monotonic()-start,
        pilot_counted_and_resumed=True,resources=sha(A/'resources.json'),snapshot=sha(A/'snapshot.json')))
    print('preflight ok',p)


def run():
    s=lock()
    fl=read(A/'flightcheck.json')
    need(fl['passed'] and fl['snapshot']==sha(A/'snapshot.json') and lookup('native',0)==fl['pilot'],
         'prior gates')
    ids=[0,96,102]+[k for k in range(len(TASKS)) if k not in (0,96,102)]
    allrows=run_shards('native',scenario,ids,8)
    c,cost=Counter(),Counter()
    for r in allrows:
        c.update(r['counts'])
        cost.update(r['network'])
    need(c['H1']==s['logical_H1']==c['pLSCF']+c['reuse_plscf'] and
         c['LSFD']+c['reuse_lsfd']==s['logical_LSFD'] and len(allrows)==118,'whole panel',c)
    info=dict(**SCOPE,physical=dict(c),network=dict(cost),prior_scored_pLSCF_charged_again=0,
       phase='V4',slices=len(allrows),unit_rollup=UNITS,passed=True,shards=allrows,
       proof_runs=2,proof_cost_each=fl['serial']['preflight_net'])
    save(A/'budget_actual.json',info)
    print('budget',c,cost)


if __name__=='__main__':
    cmd=sys.argv[1]
    gate('V4.'+cmd,{'admit':admit,'pre':pre,'run':run}[cmd])

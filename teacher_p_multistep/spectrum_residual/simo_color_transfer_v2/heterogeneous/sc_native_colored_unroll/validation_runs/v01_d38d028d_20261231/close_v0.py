"""Issue the V1 unlock only after the ETH and genuine Actions receipts both verify."""
import platform
import subprocess
import sys
from pathlib import Path
from vcommon import (RUN, ROOT, RES, PLAN, ETH, PIN, BOUNDARY, gate, require_pass, require,
                     save, read, rows, sha, table, digest, git, work)
from d431 import SEEDS, ARMS, FIT, IA, IS, IT, IH, fingerprint, INPUTS
from qtf_receipt import verify
from integrity import verify_sources

PREV='67e1a44b2aafb40cbddc395c06417470cf9ff745'


REVIEW = 'ee0360bd123cf2dcdc4e75b6073c4f76d65e2205'
DIAG = 'bb0b9b6ff90454a44b84202f5e2c73d0e2ffaa4bb27fd893f2090ca2022ef3b5'
OLD = RUN/'evidence'/'bc45da56'


def approved_reduction():
    """Bind reviewed zip bytes, not a new runner identity. No shard worker is invoked."""
    import zipfile
    from vcommon import write, EB
    import qtf_v0 as q
    from qtf_receipt import REPORTS
    path=RES/'qtf_diag_fx.json'
    require(sha(path)==DIAG and git('cat-file','blob',REVIEW+':'+path.relative_to(ROOT).as_posix())==path.read_bytes(),
            'approved diagnostic identity')
    diag=read(path)
    prov=diag['provenance']
    previous=read(OLD/'HOLD.json')
    require(sha(OLD/'HOLD.json')==prov['source_integrity']['HOLD_sha256'] and
            sha(OLD/'results/qtf_status.json')==previous['original_receipt_sha256'] and
            previous['run']==prov['replay_run']=='52968759314' and previous['failed_gate']=='V0c/QTF.reduce',
            'V0c prior evidence')
    seal=read(EB/'EB_CALIB_SEAL.json')
    require(seal['run']==prov['archive_run'] and seal['source']==prov['archive_source'] and
            sha(EB/'EB_CALIB_SEAL.json')==prov['source_integrity']['eb_seal_sha256'], 'archive provenance')
    q.modules()
    import pandas as pd
    fp,vr=q.fp,q.vr
    base=work()/('fx_'+prov['replay_run'])
    dest=work()/'approved_qtf'
    dest.mkdir(exist_ok=True)
    old=base/prov['archive_run']
    new=base/prov['replay_run']
    files=prov['artifacts']
    expected={f'{stem}-{s}' for stem in ['ebcalib-live','v0c-base','v0c-width'] for s in fp.SHARDS}|{'v0c-align'}
    require(set(files)==expected and len(files)==43, '43 historical archives')
    names=set()
    for name,meta in sorted(files.items()):
        folder=old if name.startswith('ebcalib-') else new
        z=folder/(name+'.zip')
        require(sha(z)==meta['sha256'],name)
        with zipfile.ZipFile(z) as src:
            for entry in src.infolist():
                key=entry.filename
                require(Path(key).name==key and key not in names and entry.file_size<3000000,key)
                names.add(key)
                data=src.read(entry)
                require((folder/key).read_bytes()==data,('extracted archive identity',key))
                if folder==new:
                    write(dest/key,data)
    baseline=vr.baseline(dest)
    require(baseline==read(dest/'alignment.json')['errors_pp']==diag['tables']['baseline']['error_pp'],
            'baseline replay from original folds')
    for s in fp.SHARDS:
        f=dest/f'base-{s}.csv.gz'
        meta=read(dest/f'base-{s}.json')
        require(sha(f)==meta['sha256']==read(dest/'alignment.json')['folds'][f.name] and
                meta['source']==prov['replay_source'] and meta['run']==prov['replay_run'],f.name)
    x,g,_,hashes=vr.collect(old,seal['run'],seal['source'])
    require(len(hashes)==28 and all(seal['artifacts'][k]==v for k,v in hashes.items()),'old EB folds')
    origin=dict(run=prov['replay_run'],source=prov['replay_source'])
    q.reduce(dest,verified_origin=origin)
    record=verify(dest)
    def concat(ext):
        return pd.concat([vr.csv(dest/f'width-{s}-{ext}.csv.gz') for s in fp.SHARDS],ignore_index=True)
    x=x[x.spectrum.isin(fp.PRIMARY)].reset_index(drop=True)
    g=g[g.spectrum.isin(fp.PRIMARY)].reset_index(drop=True)
    scores=concat('scores')
    live=scores[scores.method.isin(vr.LIVE+['raw'])].reset_index(drop=True)
    compare_cols=fp.OBS+['holdout','gate','method','Y','S','raw','force','f1','matched','unmatched','weak','weak_hit']
    require(len(x)==len(live)==26976 and x[compare_cols].equals(live[compare_cols]),'input or discrete mismatch')
    require(len(g)==129312 and g.equals(concat('gammas')),'ordered gamma mismatch')
    d=record['cross_cpu_max_abs']
    for key in ['main','guard','gamma']:
        fields=diag['tables'][key]['fields']
        check=d['5dB' if key=='main' else key]
        for metric,value in check.items():
            if isinstance(value,dict):
                for m,observed in value.items():
                    expected=diag['tables']['guard']['per_metric'][m]['max_and_over_by_field'][metric][0]
                    require(observed==expected,(m,metric,expected,observed))
            else:
                require(value==fields[metric]['max_abs'],(key,metric,value))
    pair_count=sum(int(r['ref_count']) for r in rows(dest/'qtf_width.csv'))
    require(pair_count==98328 and record['width_guard_flips']==d['guard']['pass']==0,'guard and identities')
    d.update(gamma_rows=0.0,baseline_f1_pp=max(baseline.values()))
    record.update(qtf_diag_fx_sha256=DIAG,review_commit=REVIEW,prior_hold_sha256=sha(OLD/'HOLD.json'),
        prior_receipt_sha256=sha(OLD/'results/qtf_status.json'),reducer_sha256=sha(RUN/'qtf_v0.py'),
        original_reducer_sha256=prov['source_integrity']['observer_sha256'],
        closure='Offline reduction of signed historical inputs after user-approved cross-CPU comparison. Original Actions reduce failed.',
        artifacts_verified=len(files),inner_files_verified=len(names),input_archive_run=seal['run'],
        new_shards=0,model_calls_during_reduction=0,ordered_gamma_rows=len(g),shared_rows=len(x),
        guard_rows=240,guard_flips=0,width_reference_opportunities=pair_count,
        approved_scope='QTF replay only. No change to ETH scientific criteria or original records.',
        original_limit=1e-8,original_over_limit=dict(main=diag['summary']['main_exceedances'],
            guard_rows=diag['summary']['guard_exceeded_rows'],guard_values=diag['summary']['guard_exceeded_values']))
    save(dest/'qtf_status.json',record)
    verify(dest)
    for n in (*REPORTS,'qtf_status.json'):
        write(RES/n,(dest/n).read_bytes())
    return verify(RES)


def exact_change():
    old=git('cat-file','blob',PREV+':'+(RUN/'checks.py').relative_to(ROOT).as_posix())
    new=old.replace(b'same_bytes(x[:1], altered[k])',b'same_bytes(x[:1], altered[k][:1])')
    require(new!=old and new==(RUN/'checks.py').read_bytes() and
            [n for n,(x,y) in enumerate(zip(old.splitlines(),new.splitlines(),strict=True),1) if x!=y]==[219],
            'Only the approved neighbor comparison may change')
    for n in ('vcommon.py','geometry.py','integrity.py','channel.py','flight.py','d431.py','run_manifest.json'):
        rel=(RUN/n).relative_to(ROOT).as_posix()
        require(git('cat-file','blob',PREV+':'+rel)==(RUN/n).read_bytes(),n)
    old_hold=RUN/'evidence/67e1a44b/HOLD.json'
    require(sha(old_hold)=='d14d2cfa1cd9bdd6625872827f92b1da716a642b87ea9ea1b60636767d91528e',
            'old hold identity')
    return dict(before=digest(old),after=sha(RUN/'checks.py'),line=219,previous_hold=sha(old_hold))


def main():
    manifest=require_pass(RUN/'run_manifest.json')
    env=require_pass(RUN/'flightcheck.json')
    c=require_pass(RES/'channel.json')
    require(env['channels']==c and tuple(c['adapter']['arms'])==ARMS and
            env['cache']['rejections']['no_nonraw_k2']==13,'V0b completeness')
    eth=require_pass(RES/'eth_v0c.json')
    require(eth['eth_published_rows']==310 and eth['interval_endpoint_vectors']==1152 and
            max(eth['max_mean_error'],eth['max_interval_error'])<1e-8 and
            eth['identity_audit']['mismatches']==0 and eth['totals']['pLSCF']==23468,'ETH replay')
    require(sha(work()/eth['archive']['index'])==eth['archive']['sha256'],'replay external ledger')
    replay=require_pass(RES/'noise_replay.json')
    require(len(replay['checks'])==32 and replay['stream']==SEEDS[1],'noise identity')
    q=approved_reduction()
    trigger=q['source']
    git('merge-base','--is-ancestor',trigger,'HEAD')
    old_code=git('cat-file','blob',trigger+':'+(RUN/'qtf_v0.py').relative_to(ROOT).as_posix())
    require(digest(old_code)==q['original_reducer_sha256'] and sha(RUN/'qtf_v0.py')==q['reducer_sha256'],
            'reviewed code identity')
    for name in ('qtf_receipt.py','flightcheck.json','results/eth_v0c.json'):
        rel=(RUN/name).relative_to(ROOT).as_posix()
        require(git('cat-file','blob',trigger+':'+rel)==(RUN/name).read_bytes(),'QTF source '+name)
    proof,_,_=verify_sources()
    require(all(proof[k]==manifest[k] for k in ('matched_weights','repository_checks',
            'unique_inputs','seals_sha256')),'source seals')
    fixture=exact_change()
    alignment=rows(RES/'eth_alignment.csv')
    for rec in rows(RES/'qtf_alignment.csv'):
        alignment.append(dict(panel=rec['panel'],scope='5dB_L4_gate3',key=rec['spectrum']+'|'+rec['method'],
            values=1,worst_metric='f1_pp',expected=rec['f1_ledger_pct'],observed=rec['f1_replay_pct'],
            max_abs=rec['abs_diff_pp'],failures=0))
    require(all(int(z['failures'])==0 for z in alignment),'alignment mismatch')
    table(RES/'alignment.csv',alignment)
    import numpy as np
    draws=np.random.default_rng(298021).integers(0,16,(4000,16),dtype=np.int64)
    cfg=read(PLAN/'protocol.json')['planned']
    require(cfg['v1']['pLSCF']['total']==31360 and len(FIT)==140,'budget')
    try:
        from threadpoolctl import threadpool_info
        blas=[{k:b.get(k) for k in ('internal_api','version','architecture','num_threads')} for b in threadpool_info()]
    except ImportError:
        blas={'numpy':np.__version__,'omp':manifest['threads']}
    snap=dict(**BOUNDARY,plan=PIN,resumed_from=REVIEW,method_order=ARMS,endpoint='outZ',
        implementation=dict(platform=platform.platform(),cpu=manifest['hardware'],software=manifest['python_environment'],
                            blas=blas,threads=manifest['threads']),
        approved_change=fixture,source_hashes={p.name:sha(p) for p in sorted(RUN.glob('*.py'))},
        weights=manifest['matched_weights'],protocol=manifest['protocol_sha256'],
        primary=cfg['contrasts']['screening_primary'],arms=cfg['v1']['decision'],
        reference_gate=cfg['v1']['reference_gate'],budget=cfg['v1']['pLSCF'],
        noise_streams=dict(zip(INPUTS,SEEDS)),roles=manifest['split_sha256'],
        edge_hash=fingerprint(IA,IS,IT,IH),approved_noninferiority_limits=False,
        fit_order=[[m,[x+1 for x in h]] for m,h in FIT],
        stats=cfg['stats'],indices_sha256=digest(draws.astype('<i8').tobytes()),
        stop_states=['technical_hold','scientific_not_passed','insufficient_evidence','completed'],
        stop_after='V1',V2_authorized=False)
    save(RUN/'snapshot.json',snap)
    record=dict(**BOUNDARY,plan=PIN,passed=True,stage='V0',approved_change=fixture,
        roles=env['roles']['overlap'],source_version=PREV,QTF_source=trigger,QTF_run=q['run'],
        qtf_diag_fx_sha256=DIAG,cross_cpu_max_abs=q['cross_cpu_max_abs'],
        continuous_limits_strict=q['continuous_limits_strict'],exact_fields=q['exact_fields'],
        verified_artifacts=q['artifacts_verified'],new_QTF_shards=q['new_shards'],
        guard_flips=q['guard_flips'],released_HOLD=sha(OLD/'HOLD.json'),
        eth_legacy_pLSCF=eth['totals']['pLSCF'],eth_legacy_LSFD=eth['totals']['LSFD'],
        QTF_replay_pLSCF=q['calls']['plscf']+q['baseline_counts']['plscf'],
        qtf_abs_max_pp=max(q['baseline_errors_pp'].values()),QTF_flips=q['width_guard_flips'],
        alignment=sha(RES/'alignment.csv'),snapshot=sha(RUN/'snapshot.json'),
        receipts={p.name:sha(p) for p in (RUN/'flightcheck.json',RES/'eth_v0c.json',
             RES/'qtf_status.json',RES/'noise_replay.json',RES/'channel.json')})
    save(RUN/'V0.json',record)
    print('V0 PASS',record['qtf_abs_max_pp'],record['QTF_flips'],record['snapshot'])


if __name__=='__main__':
    gate('V0.close',main)

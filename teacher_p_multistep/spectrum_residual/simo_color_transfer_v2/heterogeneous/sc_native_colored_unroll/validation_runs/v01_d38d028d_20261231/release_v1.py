"""Seal the one approved run after all results and the review report exist."""
from vcommon import (RUN, RES, PLAN, PIN, ROOT, BOUNDARY, gate, require_pass, require, rows,
                     save, read, sha, git, work)
from close_v0 import exact_change, PREV
from integrity import verify_sources
from references import check_snapshot
import verify_delivery as verify


def main():
    live=check_snapshot()
    run=require_pass(RUN/'run_manifest.json')
    proof,_,_=verify_sources()
    require(proof['matched_weights']==run['matched_weights'] and
            proof['seals_sha256']==run['seals_sha256'],'input chain')
    final=require_pass(RUN/'decision.json')
    inputs=require_pass(RES/'fits.json')
    ref=require_pass(RES/'gate_V1_0.json')
    reg=require_pass(RES/'fixed.json')
    rec=require_pass(RES/'recovery.json')
    legacy=require_pass(RES/'eth_v0c.json')
    audit=require_pass(RES/'atomic_audit.json')
    qtf=require_pass(RES/'qtf_status.json')
    require((RUN/'REPORT.md').is_file() and 'primary.csv' in (RUN/'REPORT.md').read_text('utf8')
            and len(rows(RUN/'primary.csv'))==4,'missing final report or matrix')
    files=sorted(p for p in RUN.rglob('*') if p.is_file() and p!=RUN/'SEAL.json'
                 and '__pycache__' not in p.parts)
    hashes={p.relative_to(RUN).as_posix():sha(p) for p in files}
    require(len(hashes)==len(files),'ambiguity')
    wf=['.github/workflows/'+k for k in ('v01-d38d028d.yml','v01-summary-d38d028d.yml')]
    parts={d:sha(work()/d/'manifest.json') for d in ('references','fixed','free','recovery')}
    for n,h in (('references',ref['manifest']),('fixed',reg['manifest']),
                ('free',read(RES/'free.json')['manifest']),('recovery',rec['external']['manifest'])):
        require(parts[n]==h,('manifest',n))
    frozen=read(RUN/'snapshot.json')
    doc=dict(**BOUNDARY,stage='V1_complete_pending_human_review',plan=PIN,previous_HOLD=PREV,
        approved_change=exact_change(),sha256=hashes,workflow_sha256={k:sha(ROOT/k) for k in wf},
        input_seals=proof['seals_sha256'],weights=proof['matched_weights'],environment=frozen['implementation'],
        V0b_extra_plscf=read(RUN/'flightcheck.json')['debug_plscf'],V0c_ETH_counts=legacy['totals'],
        V0c_QTF_baseline=qtf['baseline_counts'],V0c_QTF_width=qtf['calls'],V0c_run=qtf['run'],
        qtf_diag_fx_sha256=qtf['qtf_diag_fx_sha256'],cross_cpu_max_abs=qtf['cross_cpu_max_abs'],
        continuous_limits_strict=qtf['continuous_limits_strict'],exact_fields=qtf['exact_fields'],
        V0c_closure=dict(approved_after=qtf['review_commit'],artifacts=qtf['artifacts_verified'],
            original_HOLD=qtf['prior_hold_sha256'],prior_receipt=qtf['prior_receipt_sha256'],
            new_shards=qtf['new_shards'],gamma_rows=qtf['ordered_gamma_rows'],guard_flips=qtf['guard_flips'],
            width_reference_opportunities=qtf['width_reference_opportunities']),
        QTF_gate3_deviations_pp=qtf['baseline_errors_pp'],QTF_flips=qtf['width_guard_flips'],
        V1=dict(pLSCF=ref['pLSCF']+inputs['pLSCF'],ref_short=2240,ref_long=2240,
            K1=inputs['counts']['K1'],K2_Raw_only=inputs['counts']['K2'],
            free_LSFD_total=ref['LSFD']+inputs['LSFD'],fixed_LSFD=reg['calls'],
            fixed_LSFD_total=reg['LSFD'],inference=inputs['network'],cache_hits=inputs['resumed_shards'],
            retries=inputs['retries'],paired_identity_spot_checks=audit['pairing_checks']),
        V1_external_manifests=parts,fit_index_hashes='results/fits.json',
        historical_index=legacy['archive']['sha256'],reduction=read(RES/'aggregate.json')['source'],
        external_records='V01_CACHE external, retained for review; see ARCHIVE.md. No waveforms in Git.',
        endpoint='outZ',candidate='B11.s0',model_updates=0,scope='ETH health Phase 1, 16 layouts',
        decision=final['scientific_status'],next_stage_authorized=False,
        verification='SHA-256 and independent grouped decision reconstruction. No cloud ETH waveforms.')
    save(RUN/'SEAL.json',doc)
    verify.seal()
    verify.budget()
    verify.recompute()
    print('V1 seal',sha(RUN/'SEAL.json'),'files',len(files))


if __name__=='__main__':
    gate('V1.verify',main)

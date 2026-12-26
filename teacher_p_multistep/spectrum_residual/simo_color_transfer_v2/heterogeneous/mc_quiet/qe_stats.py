"""One-shot summary. Requires the complete published panel, never a partial result."""
from qe_tables import *
import qe_curve,qe_gates,qe_triage,qe_plots,qe_guard

def field_check(hashes):
    # A separate early physical summary was archived before all simulation blocks were available.
    # Reproduction from scratch need not stage that subset first.
    folder=ART/'qefield'
    if not folder.is_dir():return dict(staged=False)
    source=read(folder/'OK.json')
    for name,v in source['inputs'].items():assert hashes[name]==v
    for key,h in source['files'].items():assert sha(folder/key)==h
    for key,h in source['code'].items():assert sha(BASE/key)==h
    recon=[]
    for n in ['truss_split','truss_counts','replica_summary','root_profile','assignment_changes','replica_counts']:
        a=csv(folder/(n+'.csv'))
        b=csv(OUT/(n+'.csv'))
        pd.testing.assert_frame_equal(a,b,rtol=1e-10,atol=1e-12)
        recon.append(n)
    a=csv(folder/'field_snapshot.csv').rename(columns={'energy_ratio':'rel_energy'}).set_index(COMMON).sort_index()
    b=csv(OUT/'headline.csv')
    b=b[b.panel!='Q'].set_index(COMMON).sort_index()
    pd.testing.assert_frame_equal(a,b[a.columns],rtol=1e-10,atol=1e-12)
    return dict(staged=True,units=len(source['inputs']),aggregates=len(a),columns=len(a.columns),
                reproduced=recon,hash=sha(folder/'OK.json'))
def main():
    hashes=validate_inputs()
    print('Validated source identities and all ledgers')
    spectrum_diagnostics()
    print('CSD checks complete')
    u,m=core()
    print('Grouped panel',len(u),len(m))
    tighten=chain(u)
    print('Chain audit',tighten)
    checks=qe_gates.calculate(u)
    print('Gate audit',checks)
    qe_curve.sensitivity(m)
    qe_curve.leakage(m)
    qe_curve.real_units(u)
    qe_curve.paired_stress(u)
    qe_curve.paired_calibration(u)
    qe_guard.drop_check()
    qe_guard.sensitivity()
    sh=qe_triage.split_truss()
    qe_triage.audit_roots(sh)
    save('field_replication.json',field_check(hashes))
    losses=qe_triage.breaks()
    print('Original short losses',losses)
    checks.update(chain=tighten,adopt4=bool(all(tighten.values())),breaks=losses,
        phase2_numeric=bool(checks['harm_pass'] and checks['blind_pass']),third_specimen_opened=False,
        intervention='check_implementation_before_512' if checks['training']['trigger'] else 'no_augmentation')
    save('gates.json',checks)
    qe_plots.main()
    scripts=['qe_tables','qe_curve','qe_gates','qe_triage','qe_plots','qe_guard','qe_stats']
    save('OK.json',dict(part='qestats',updates=0,head=os.environ['GITHUB_SHA'],inputs=hashes,
        files={p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name not in ['console.log','OK.json']},
        code={n+'.py':sha(BASE/(n+'.py')) for n in scripts}))
if __name__=='__main__':main()

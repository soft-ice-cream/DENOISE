"""Paired reduction over sealed event rows. This stage performs no fits or inference."""
from boundary import (RUN, CACHE, APPROVAL, PIN, SCOPE, LIMITS, checkpoint, match, verify_files,
                      read, save, snapshot, require, gate)


def main():
    import reduce_v3b
    require(not (RUN/'reduction.json').exists(),'summary already published')
    scores=checkpoint('scores.json')
    ident=checkpoint('run_manifest.json')
    signals=checkpoint('signals.json')
    fits=checkpoint('fits.json')
    calls=dict(pLSCF=fits['pLSCF']+scores['pLSCF']+signals['pLSCF'],
               regular_LSFD=fits['regular_LSFD']+scores['regular_LSFD']+signals['LSFD'],
               fixed_LSFD=scores['fixed_LSFD'])
    require(calls==LIMITS,('fit ledger',calls))
    match(CACHE/'inputs/events.csv',ident['inputs']['files']['events.csv'])
    match(CACHE/'scores/manifest.json',scores['manifest'])
    match(CACHE/'signals/manifest.json',signals['external_manifest'])
    for rec in read(CACHE/'scores/manifest.json'):
        verify_files(CACHE/'scores',rec['files'])
    verify_files(CACHE,read(CACHE/'signals/manifest.json'))
    verify_files(RUN,signals['files'])
    summary=reduce_v3b.run()
    print('Rows',summary['rows'],flush=True)
    print('Joint family',summary['simultaneous'],flush=True)
    save(RUN/'reduction.json',dict(**SCOPE,plan=PIN,approval=APPROVAL,passed=True,counts=calls,
               sources=snapshot(['summarize.py','scores.json','signals.json','fits.json',
                                 'reduce_v3b.py','stats_v3b.py']),**summary))


if __name__=='__main__':
    gate('V3b.reduce',main)

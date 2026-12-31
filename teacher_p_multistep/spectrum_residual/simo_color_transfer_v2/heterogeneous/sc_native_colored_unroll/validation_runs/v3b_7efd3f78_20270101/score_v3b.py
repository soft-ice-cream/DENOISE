"""Score eligible K=1 clips once under fixed short reference roles, no pLSCF."""
from boundary import (PIN, SCOPE, APPROVAL, CACHE, OLD, RUN, LIMITS, sha, checkpoint, snapshot,
                      pool, match, verify_files, save, read, gate, require)
import sys


def worker(i):
    import score_events
    key=f'T{i:02}'
    info=read(RUN/'run_manifest.json')
    for name,approved in info['old_inputs'][str(i)].items():
        verify_files(OLD/name,approved)
    rec=read(CACHE/'fits/manifest.json')[i-1]
    require(i==rec['test'] and not (CACHE/'scores'/(key+'.json')).exists(),('duplicate score',i))
    verify_files(CACHE/'fits',rec['files'])
    return score_events.run(i)


def main(n):
    require(1<=n<=12 and not (CACHE/'scores').exists(),'fresh scoring only')
    lock=checkpoint('fits.json')
    match(CACHE/'fits/manifest.json',lock['manifest'])
    (CACHE/'scores').mkdir()
    result=pool(worker,n,'V3b.R4_short')
    for rec in result:
        verify_files(CACHE/'scores',rec['files'])
    sums={k:sum(t[k] for t in result) for k in
          ('pLSCF','fixed_LSFD','free_events','fixed_pairs','transitions','metric_checks')}
    require(sums['pLSCF']==0 and sums['fixed_LSFD']==LIMITS['fixed_LSFD']
            and sums['free_events']==sums['metric_checks']==6848 and
            sums['fixed_pairs']==3008 and sums['transitions']==68480,'scoring ledger')
    save(CACHE/'scores/manifest.json',result)
    save(RUN/'scores.json',dict(**SCOPE,approval=APPROVAL,plan=PIN,passed=True,**sums,
              regular_LSFD=0,roles_per_event=105,gates=[3,4],new_fixed_by_variant={
                  'half':17920,'double':17920,'A':7840,'B':8960},
              sources=snapshot(['fits.json','score_v3b.py',*lock['sources']]),
              manifest=sha(CACHE/'scores/manifest.json')))
    print('Scores locked',sums,flush=True)


if __name__=='__main__':
    gate('V3b.R4_short',lambda:main(int(sys.argv[1]) if len(sys.argv)>1 else 6))

"""Write a one-time, scoped Actions receipt or verify its committed bytes offline."""
import json
import os
from pathlib import Path
import sys

from vcommon import (BOUNDARY, RES, ROOT, PIN, read, require, rows, save, sha, write, work)

REPORTS = ['qtf_alignment.csv','qtf_width.csv','qtf_flips.csv']
STATUS = RES/'qtf_status.json'


def verify(folder):
    rec = read(folder/STATUS.name)
    require(rec['plan'] == PIN and rec['passed'] and rec['gate'] == 'V0c/QTF', 'Q/T/F HOLD')
    require(all(rec[k] == v for k, v in BOUNDARY.items()), 'scope mismatch')
    require(rec['sha256'] == {n:sha(folder/n) for n in REPORTS}, 'V0c checksums')
    require(len(rec['source']) == 40 and rec['run'].isdigit(), 'source')
    baseline, width, guard = (rows(folder/n) for n in REPORTS)
    target = {(p,s,m) for p in 'QTF' for s in ('W','Mx','X') for m in ('Wsingle','SC-MC')}
    actual = [(r['panel'],r['spectrum'],r['method']) for r in baseline]
    require(len(actual) == 18 and set(actual) == target, 'baseline 18')
    for key,r in zip(actual,baseline,strict=True):
        value = abs(float(r['f1_replay_pct']) - float(r['f1_ledger_pct']))
        require(r['gate'] == '3' and value == float(r['abs_diff_pp'])
                == rec['baseline_errors_pp']['/'.join(key)] < .05, key)
    require(len(guard) == 120 and len(width) == 76 and
            sum(int(r['flip']) for r in guard) == rec['width_guard_flips'], 'mode table')
    for r in guard:
        require(r['gate'] == '3' and r['panel'] == 'Q' and r['spectrum'] in ('Mx','X')
                and int(r['flip']) == int(r['pass_width1'] != r['pass_width8']), 'guard identity')
    require(rec['bootstrap'] == [298021,4000] and rec['calls']['plscf'] == 19272
            and rec['baseline_counts']['plscf'] == 1944 and
            rec['calls']['row_network_waveforms'] == 129312, 'replay counts')
    print('V0c QTF PASS', rec['run'], rec['source'], 'max_pp', max(rec['baseline_errors_pp'].values()),
          'guard flips',rec['width_guard_flips'], 'of',len(guard))
    return rec


def emit():
    require(os.getenv('GITHUB_ACTIONS') == 'true' and sys.platform == 'linux' and
            os.getenv('GITHUB_REF') == 'refs/heads/main' and os.getenv('GITHUB_EVENT_NAME') == 'push'
            and os.getenv('GITHUB_REPOSITORY') == 'soft-ice-cream/DENOISE', 'Actions receipt only')
    require(not STATUS.exists() and not any((RES/n).exists() for n in REPORTS), 'no overwrites')
    dest = work()
    run, source = os.environ['GITHUB_RUN_ID'], os.environ['GITHUB_SHA']
    jobs = {k:v['result'] for k,v in json.loads(os.environ['JOB_OUTCOMES']).items()}
    errors = [read(p) for p in sorted(dest.glob('failure-*.json'))]
    try:
        require(set(jobs) == {'base','align','width','reduce'} and set(jobs.values()) == {'success'}
                and not errors, jobs)
        rec = verify(dest)
        require(rec['run'] == run and rec['source'] == source, 'proof from a different run')
        for n in REPORTS:
            write(RES/n, (dest/n).read_bytes())
        write(STATUS, (dest/STATUS.name).read_bytes())
        return
    except Exception as exc:
        status = dest/'failed_steps.json'
        try:
            steps = read(status) if status.is_file() else []
        except (ValueError, OSError):
            steps = []
        save(STATUS, dict(**BOUNDARY, plan=PIN, source=source, run=run, gate='V0c/QTF',
             passed=False, jobs=jobs, failures=errors, failed_steps=steps,
             error=str(exc).replace(str(ROOT),'<repo>').replace(str(dest),'<work>')[:1000]))
        print('V0c QTF HOLD',jobs,steps)


if __name__ == '__main__':
    if sys.argv[1:] == ['emit']:
        emit()
    else:
        require(sys.argv[1:] in ([], ['verify']), 'usage: qtf_receipt.py [verify]')
        verify(RES)

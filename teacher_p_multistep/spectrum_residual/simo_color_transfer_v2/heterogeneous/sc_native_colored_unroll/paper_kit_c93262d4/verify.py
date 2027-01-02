"""Verify the paper packet. --replay uses only the locked summary tables."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
PIN = 'c93262d4043c42194875ba091adba1be5f1e5c1b'
BASE = 'teacher_p_multistep/spectrum_residual/simo_color_transfer_v2/heterogeneous/sc_native_colored_unroll'
RUN = BASE + '/validation_runs/v5c_closeout_20270101'
MASTER = 'cfd9385057f00d7cfa9f04abe7d737521f2be2ff675f53a003ea1c1e60014657'


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def check(root):
    doc = json.loads((root/'MANIFEST.json').read_bytes())
    require(doc['source_commit'] == PIN, 'Unexpected source commit')
    members = doc['files']
    n = 0
    for name, rec in members.items():
        path = (root/name).resolve()
        require(path.is_relative_to(root) and path.is_file(), 'Missing: ' + name)
        require(path.stat().st_size == rec['bytes'] and
                hashlib.sha256(path.read_bytes()).hexdigest() == rec['sha256'], 'Mismatch: ' + name)
        if 'replay_as' in rec:
            n += 1
    require(n == 301, 'Unexpected proof membership')
    print('SHA-256 OK:', len(members), 'files,', n, 'sealed review inputs', flush=True)
    return doc


def replay(root, doc, scratch):
    import numpy
    require(numpy.__version__ == '2.2.6', 'Use numpy==2.2.6 in a separate environment')
    require(__debug__, 'Do not use -O')
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1',
               NUMEXPR_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1')
    with tempfile.TemporaryDirectory(prefix='d', dir=scratch) as td:
        dst = Path(td).resolve()
        if os.name == 'nt':
            require(len(str(dst)) <= 101, r'Use a short existing writable folder, e.g. --scratch C:\Temp')
        for name, rec in doc['files'].items():
            if 'replay_as' not in rec:
                continue
            path = (dst/rec['replay_as']).resolve()
            require(path.is_relative_to(dst) and not path.exists(), 'Invalid proof target')
            path.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(root/name, path)
        require(hashlib.sha256((dst/RUN/'MASTER_SEAL.json').read_bytes()).hexdigest() == MASTER,
                'Unexpected master fingerprint')
        subprocess.run([sys.executable, '-B', str(dst/RUN/'master_audit.py')],
                       cwd=dst, env=env, check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', action='store_true', help='Reconstruct statistical checks from the 301 archived files')
    parser.add_argument('--scratch', type=Path, help='Existing short temporary directory for Windows')
    args = parser.parse_args()
    manifest = check(ROOT)
    if args.replay:
        replay(ROOT, manifest, args.scratch)

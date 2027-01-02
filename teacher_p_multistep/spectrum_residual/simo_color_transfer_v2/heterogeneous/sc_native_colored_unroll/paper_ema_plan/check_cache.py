"""Optional inventory of sealed derived artifacts, using hashes only.
Does not load arrays, open raw records, import research modules or run any scoring.
"""
import argparse
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / 'validation_runs'
V1 = 'v01_d38d028d_20261231'
V2 = 'v2b_7efd3f78_20270101'


def need(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as src:
        for block in iter(lambda: src.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def check(home):
    home = home.resolve(strict=True)
    seen = {}
    counts = {}
    size = 0

    def record(folder, name, expected=None):
        nonlocal size
        p = (folder / name).resolve(strict=True)
        need(p.is_file() and p.is_relative_to(home) and p.parent == folder and
             p.suffix in ('.json', '.npz'), name)
        key = p.relative_to(home).as_posix()
        need(key not in seen, key)
        actual = digest(p)
        need(not expected or expected == actual, f'digest mismatch {key}')
        seen[key] = actual
        size += p.stat().st_size
        return p

    folder = home / V1 / 'references'
    refhash = read(BASE/V1/'SEAL.json')['V1_external_manifests']['references']
    refs = read(record(folder, 'manifest.json', refhash))
    keys = {f'T{i:02}_R4_{w}' for i in range(1,33) for w in ('short','long')}
    need(len(refs)==len(keys)==64 and {s['key'] for s in refs} == keys, 'reference keys')
    for s in refs:
        key = s['key']
        need(read(record(folder, key+'.index.json')) == s, key)
        need(set(s['files'])=={key+'.json'}, key)
        record(folder, key+'.json', s['files'][key+'.json'])
    counts['reference_blocks'] = len(refs)

    folder = home / V1 / 'fits'
    v = read(BASE/V1/'results/fits.json')
    for i in range(1,33):
        for code in ('native', 'fresh1','fresh2','fresh3','fresh4'):
            key = f'T{i:02}_{code}'
            s = read(record(folder,key+'.index.json',v['manifest'][key]))
            need(s['key']==key and s['version']==v['version'], key)
            need(set(s['files'])=={key+ext for ext in ('.json','.npz','.rows.npz')},key)
            for name, sha in s['files'].items():
                record(folder,name,sha)
    counts.update(native_blocks=32,H5_blocks=128)
    folder = home / V2 / 'fits'
    shards = read(BASE/V2/'fits.json')['shards']
    keys = {f'T{i:02}_{w}_{r}' for i in range(1,33)
            for w in ('W5','H10') for r in (1,2,3,4)}
    need(len(shards)==len(keys)==256,'V2 count')
    for s in shards:
        z = s['input']
        key = f"T{z['test']:02}_{z['condition']}_{z['realization']}"
        need(key in keys, key)
        keys.remove(key)
        need(read(record(folder, f"{int(s['id'])}.receipt.json"))==s, key)
        need(set(s['files'])=={'fits/'+key+ext for ext in ('.json','.npz')}, key)
        for name, sha in s['files'].items():
            record(folder,Path(name).name,sha)
    counts.update(W5_blocks=128,H10_blocks=128)
    need(not keys and len(seen)==1537,'incomplete archive')
    sig=hashlib.sha256(json.dumps(seen,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return dict(scope='reference and fit caches only, V1 (excluding history) and V2b',
                verified=True,blocks=counts,files=len(seen),total_bytes=size,
                files_hash=sig,raw_checked=False,weights_checked=False,model_calls=0,
                pLSCF=0,LSFD=0,training=0,third_specimen_accessed=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache_parent',type=Path)
    result = check(parser.parse_args().cache_parent)
    print(json.dumps(result,indent=2,sort_keys=True))

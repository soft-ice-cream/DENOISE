"""V0a. Only hash files enumerated in the approved releases, never discover specimens."""
import platform
import sys
from importlib.metadata import version
from vcommon import (B, BOUNDARY, EB, ETH, PIN, PLAN, RES, REVIEW, ROOT, RUN, Path, digest,
                     gate, git, os, raw, read, require, rows, save, sha, work)


def confirm(path, expected):
    actual = sha(path)
    require(actual == expected, ('SHA256', path.name, actual, expected))


def verify_sources():
    require(git('rev-parse', PIN).decode().strip() == PIN, PIN)
    checks, sparse, expected_hashes = {}, [], {}
    for directory, filename in ((PLAN,'SHA256SUMS.txt'),(REVIEW,'REVIEW_SHA256.txt')):
        listed = (directory/filename).read_text('utf8').splitlines()
        for entry in listed:
            value, rel = entry.split('  ',1)
            confirm(directory/rel, value)
        checks[filename] = len(listed)
    seals = [B/'FULL25K_SEAL.json', EB/'EB_CALIB_SEAL.json', ETH/'ETH_MULTI_SENSOR_SEAL.json',
             PLAN/'SHA256SUMS.txt', REVIEW/'REVIEW_SHA256.txt', ROOT/'teacher_p/manifest.json']
    stamps = {}
    for p in seals:
        rel = p.relative_to(ROOT).as_posix()
        stamps[rel] = digest(git('cat-file','blob',PIN+':'+rel))
        confirm(p, stamps[rel])
    f, e, a = map(read, seals[:3])
    for rec in (f,e,a):
        require(rec['strict_single_channel'] and not rec['third_specimen_accessed'], 'seal boundary')
    require(a['stage']=='B_complete' and a['window']=='exp20' and a['training']==e['training']==0,
            'ETH or EB lock')
    manifest = read(ETH/'results/data_manifest.json')
    require(manifest['frozen_sha256']==a['frozen_sha256'], 'ETH input provenance')
    specs = read(ROOT/'teacher_p/manifest.json')['files']
    teacher = {}
    for role in ('C_ema','physical_input_checkpoint','physical_synthesis_checkpoint','template_file'):
        s = specs[role]
        teacher['teacher_p/weights/'+Path(s['file']).name] = s['sha256']
    for label, paths, prefix in (
            ('full25k', f['sha256'], ROOT),('eb_calib', e['sha256'], ROOT),
            ('eth', a['sha256'], ETH), ('eth_frozen', a['frozen_sha256'], ROOT),
            ('eth_dependencies', a['dependencies_sha256'], ROOT), ('teacher',teacher,ROOT)):
        for path, expected in paths.items():
            key = (prefix/path).relative_to(ROOT).as_posix()
            require(expected_hashes.get(key,expected)==expected, ('conflict',key))
            if key not in expected_hashes:
                if not (ROOT/key).is_file():
                    sparse.append(key)
                actual = digest(raw(key))
                require(actual==expected, ('SHA256',key,actual,expected))
                expected_hashes[key]=expected
        checks[label]=len(paths)
    weights = {k:v for k,v in expected_hashes.items() if k.endswith('.pt') or k in teacher}
    for i in (0,1):
        name = (B/'results'/'full25k'/f'B2-TimeOnly-s{i}-step25000-ema.pt').relative_to(ROOT).as_posix()
        require(weights[name]==a['frozen_sha256'][name]==e['sha256'][name]==f['sha256'][name],name)
    return dict(seals_sha256=stamps, repository_checks=checks, unique_inputs=len(expected_hashes),
                matched_weights=weights, sparse_git_objects=sparse), a, manifest


def main():
    cache=work()
    require(sys.version_info >= (3,10), 'Python 3.10+')
    data=Path(os.environ['ETH_DATA_DIR']).resolve()
    require(not data.is_relative_to(ROOT) and not any((p/'.git').exists()
            for p in (data,*data.parents)), 'raw files outside git')
    require(not (RUN/'run_manifest.json').exists(), 'V0a already recorded')
    proof,a,m=verify_sources()
    version_info = dict(python=platform.python_version(),device='cpu',
                        **{k:version(k) for k in ['numpy','pandas','scipy','torch']})
    require(version_info==a['software'],('environment',version_info,a['software']))
    require(len(m['downloads'])==2 and len(m['impacts'])==32, 'authorized materials')
    require({k:v['sha256'] for k,v in m['downloads'].items()}==a['external_sha256'], 'downloads')
    for k,v in m['downloads'].items():
        require(Path(k).name==k and (data/k).stat().st_size==v['bytes'], k)
        confirm(data/k,v['sha256'])
    for i,g in enumerate(m['impacts'],1):
        names={f'LabStructure_DynamicTestData/Phase1of2_Impacts/Test-{i}'+s
               for s in ('.mat','_Impacts.txt')}
        require(g['test']==i and set(g['files'])==names, ('Phase 1 file list',i))
        for k,v in g['files'].items():
            require(v==a['external_files_sha256'][k],k)
            confirm(data/'extracted'/k,v)
    import design
    rechecked = design.design()
    for key,value in rechecked.items():
        require((PLAN/'design'/key).read_bytes()==value, ('plan',key))
    audit=read(PLAN/'design/audit.json')
    require(audit['role_intersections']==0 and audit['nested_balance'] and
            audit['gate_V1_0']['all_folds']==8960, 'split roles')
    splits=[r for r in rows(PLAN/'design/eth_splits.csv') if r['design']=='D431']
    for r in splits:
        parts=[{int(k) for k in r[c].split()} for c in ('ref_hits','candidate_pool','held_hits')]
        require([len(x) for x in parts]==[4,3,1] and set.union(*parts)==set(range(1,9)), r)
    require(len(splits)==280, 'D431')
    summary=dict(**BOUNDARY,plan=PIN,passed=True,run=RUN.name,model_calls=0,**proof,
        python_environment=version_info,threads={k:os.environ[k] for k in
            ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS')},
        hardware=platform.processor(),platform=platform.platform(),cache_outside_git=True,
        external_download_hashes=2,external_phase1_hashes=64,eligible_tests=32,main_events=256,
        layouts=16,roles_per_test=len(splits),role_intersections=0,
        protocol_sha256=sha(PLAN/'protocol.json'),split_sha256=sha(PLAN/'design/eth_splits.csv'),
        ledger_sha256=sha(ETH/'results/hit_segmentation.csv'),outputs_start_empty=not (cache/'replay').exists(),
        primary=read(PLAN/'protocol.json')['planned']['contrasts']['screening_primary'],
        engineering_tolerances_approved=False,seed_replay=20261230)
    save(RUN/'run_manifest.json',summary)
    print('V0a PASS',proof['repository_checks'],version_info, 'external 2 + 64, roles 32 x 280')


if __name__=='__main__':
    gate('V0a',main)

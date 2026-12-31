"""Final local audit of short-only scoring shards and one-time seal."""
from boundary import (RUN, ROOT, PLAN, PREV, V1, DESIGN, PIN, APPROVAL, ETH, CACHE, SCOPE,
                      LIMITS, BOTH, read, rows, save, sha, match, require, gate, checkpoint,
                      verify_files, snapshot)
from itertools import combinations
import numpy as np
import verify_delivery as verify


def atomic():
    """Check the existing score arrays directly. No response or solver access."""
    manifest=read(RUN/'external_index.json')
    for name in ('fits','scores'):
        for shard in manifest[name]:
            verify_files(CACHE/name,shard['files'])
    verify_files(CACHE,manifest['signals'])
    verify_files(CACHE/'inputs',read(RUN/'run_manifest.json')['inputs']['files'])
    events=range(8)
    sets=list(combinations(events,4))
    ref={j:[a for a,q in enumerate(sets) if j not in q] for j in events}
    held={j:[[k for k in events if k!=j and k not in sets[a]] for a in ref[j]] for j in events}
    peak=0.
    observed=0
    physical=0
    for i in range(1,33):
        label=f'T{i:02}'
        results=read(CACHE/'scores'/(label+'.json'))
        free={(r['variant'],r['method'],r['event'],r['gate']):r for r in results['free']}
        fixed={(r['variant'],r['method'],r['event'],r['base']):r for r in results['fixed']}
        roster=read(CACHE/'fits'/(label+'.json'))
        keys=[(r['variant'],r['method'],r['event']) for r in roster]
        h=[k[2]-1 for k in keys]
        with np.load(CACHE/'scores'/(label+'.npz'),allow_pickle=False) as z:
            require(np.array_equal(z['fit_event'],h) and np.array_equal(z['ref_ids'],[ref[j] for j in h])
                    and np.array_equal(z['held_ids'],[held[j] for j in h]),('atomic roles',i))
            for g in (3,4):
                tag=f'g{g}_'
                pos=z[tag+'root_pos']
                mac=z[tag+'root_mac']
                hits=(pos>=0)&(mac>=.8)
                n=(pos!=-2).sum(axis=-1)
                pred=np.array([len(x['modes'][str(g)]) for x in roster])[:,None]
                J=hits.sum(axis=-1)
                U=pred-(pos>=0).sum(axis=-1)
                f1=200*J/(n+pred)
                require(np.array_equal(hits,z[tag+'root_hit']) and np.array_equal(J,z[tag+'J'])
                        and np.array_equal(U,z[tag+'U']) and np.array_equal(n,z[tag+'n_ref'])
                        and np.array_equal(f1,z[tag+'f1']),('atomic counts',i,g))
                val=z[tag+'loh']
                require(val.shape==(107,35,3) and np.isfinite(val).all(),('free holds',i,g))
                for j,k in enumerate(keys):
                    row=free[(*k,g)]
                    for col,array in [('J',J),('U',U),('f1',f1),('loh',val)]:
                        peak=max(peak,abs(float(array[j].mean())-row[col]))
                observed+=val.size
            ids=[j for j,k in enumerate(keys) if k[1] in BOTH]
            require(np.array_equal(z['fixed_row_index'],ids),('fixed rows',i))
            val=z['fixed_loh']
            require(val.shape==(47,35,3) and np.isfinite(val).all(),('fixed holds',i))
            for j,idx in enumerate(ids):
                for base in ('S','Raw'):
                    peak=max(peak,abs(float(val[j].mean())-fixed[(*keys[idx],base)]['loh_x']))
            physical+=val.size
    require(peak<1e-10 and observed==6848*105 and physical==52640*3,
            ('archive diagnostic',peak,observed,physical))
    return dict(tests=32,free_roles=observed,fixed_roles=physical,maximum_summary_delta=peak,
                checked='35 disjoint references x 3 holds, MAC, J, U, F1, free LOH and fixed LOH')


def main():
    require(not (RUN/'SEAL.json').exists(),'immutable release')
    checks={n:checkpoint(n+'.json') for n in
            ('run_manifest','snapshot','flightcheck','fits','scores','signals','reduction','audit')}
    source=checks['run_manifest']['identity']
    proof=source['verification']
    frozen=[V1/'SEAL.json',PLAN/'protocol.json',PLAN/'design'/'eth_splits.csv',
            PLAN/'design'/'eth_layouts.csv',ETH/'results'/'hit_segmentation.csv',
            *(DESIGN/k for k in source['design'])]
    workflow=ROOT/verify.WF
    files=sorted(RUN.iterdir())
    require(all(p.is_file() and not p.is_symlink() and p.stat().st_size<2_000_000
                and p.suffix in ('.md','.py','.json','.csv') for p in files),'light files only')
    require((RUN/'REPORT.md').is_file() and (RUN/'ARCHIVE.md').is_file(),'report')
    for p in files:
        if p.suffix=='.py':
            compile(p.read_bytes(),p.name,'exec')
    stats=atomic()
    print('PASS atomic short-reference audit',stats,flush=True)
    save(RUN/'SEAL.json',dict(**SCOPE,approval=APPROVAL,plan=PIN,previous=PREV,run=RUN.name,
        V1_rerun=False, V1_seal=source['v1_seal'], counts=LIMITS,
        actual_fixed_by_variant=checks['scores']['new_fixed_by_variant'],
        actual_pLSCF_by_variant=checks['fits']['by_variant'],
        atomic_audit=stats,network=checks['fits']['network'],preflight_calls=checks['flightcheck']['tech_counts'],
        primary=dict(gate=3,method='B11.s0',n_events=224,n_roles=23520,
                     seed=298021,draws=4000,clusters=16,simultaneous=checks['reduction']['simultaneous']),
        decision=read(RUN/'decision.json')['decision'],stop='WAIT_FOR_USER_REVIEW',
        environment={k:source[k] for k in ('platform','cpu','threads','software')},
        input_seals=proof['seals_sha256'],weights=proof['matched_weights'],
        frozen_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in frozen},
        workflow_sha256={verify.WF:sha(workflow)},
        external_index=sha(RUN/'external_index.json'),external_inputs=sha(RUN/'run_manifest.json'),
        external_shards=checks['audit']['outside_files'],
        csv_rows={p.name:len(rows(p)) for p in files if p.suffix=='.csv'},
        verification='Ubuntu summary only. Raw ETH and per-pole traces stay off tree.',
        sha256=snapshot([p.name for p in files])))
    verify.verify()
    print('SEAL.json',sha(RUN/'SEAL.json'))


if __name__=='__main__':
    gate('V3b.local_seal',main)

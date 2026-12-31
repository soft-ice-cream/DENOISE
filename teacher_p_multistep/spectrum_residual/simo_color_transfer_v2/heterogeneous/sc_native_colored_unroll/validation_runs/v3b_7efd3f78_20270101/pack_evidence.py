"""Make small audit tables from already scored V3b records. No estimator imports."""
from boundary import (RUN, CACHE, APPROVAL, PIN, SCOPE, gate, checkpoint, verify_files,
                      match, table, rows, read, save, require, snapshot)


def main():
    names = ('extra_pairs.csv', 'fixed_events.csv', 'mode_events.csv', 'external_index.json')
    require(not any((RUN / x).exists() for x in names), 'delivery audit already packed')
    reduction = checkpoint('reduction.json')
    verify_files(RUN, reduction['sha256'])
    inputs = checkpoint('run_manifest.json')['inputs']['files']
    verify_files(CACHE/'inputs', inputs)
    packets = {}
    for name, result, key in [('fits','fits','manifest'), ('scores','scores','manifest'),
                              ('signals','signals','external_manifest')]:
        receipt = checkpoint(result+'.json')
        p = CACHE/name/'manifest.json'
        match(p, receipt[key])
        packets[name] = read(p)
        if name == 'signals':
            verify_files(CACHE, packets[name])
            verify_files(RUN, receipt['files'])
        else:
            require([s['test'] for s in packets[name]] == list(range(1,33)), name)
            for shard in packets[name]:
                verify_files(CACHE/name, shard['files'])
    extra, fixed, modes = [], [], []
    for i in range(1,33):
        partial = read(CACHE/'scores'/f'T{i:02}.json')
        for r in partial['free']:
            d = {k:r[k] for k in ('test', 'event', 'variant', 'method', 'gate', 'n_roles')}
            for p in ('', 's_', 'raw_'):
                for k in ('J','U','rejected','phase','amp'):
                    d[p+k] = r[p+k]
            extra.append(d)
        fixed.extend(partial['fixed'])
        tracks = {(r['variant'],int(r['event']),format(float(r['center_hz']),'.2f')):r
                  for r in rows(CACHE/'fits'/f'T{i:02}.tracks.csv')
                  if r['method']=='B11.s0' and r['variant'] in ('A','B') and int(r['event'])>=2}
        # Record the co-occurrence by Test and event. A trace cannot be mapped
        # one-to-one to a missing root across the 35 rotating references.
        for r in partial['transitions']:
            if (r['method']=='B11.s0' and r['variant'] in ('A','B') and r['event']>=2
                    and r['center']!='all' and r['base']=='S' and r['gate']==3):
                tr = tracks.pop((r['variant'],r['event'],r['center']))
                d = {k:r[k] for k in ('test','event','variant','method','gate','base','center')}
                d.update({k:v for k,v in tr.items() if k not in d and k!='center_hz'})
                d.update(r)
                modes.append(d)
        require(not tracks, ('center inventory',i))
    require((len(extra),len(fixed),len(modes))==(6848,3008,1792), 'audit support')
    for name, data in zip(names[:3], (extra, fixed, modes)):
        data.sort(key=lambda r:tuple(r.get(k,'') for k in
                                    ('variant','method','gate','base','center','test','event')))
        table(RUN/name, data)
    save(RUN/names[3], packets)
    save(RUN/'audit.json',dict(**SCOPE,approval=APPROVAL,plan=PIN,passed=True,
         sources=snapshot(['pack_evidence.py', 'reduction.json', 'run_manifest.json']),
         files=snapshot(names), rows=dict(zip(names[:3],map(len,(extra,fixed,modes)))),
         raw_data_published=False, per_pole_data_published=False,
         outside_files={'inputs':len(inputs),'fits':sum(len(x['files']) for x in packets['fits']),
                        'scores':sum(len(x['files']) for x in packets['scores']),
                        'signals':len(packets['signals'])}))
    print('Checked the off-tree manifests and exported',len(extra),len(fixed),len(modes))


if __name__ == '__main__':
    gate('V3b.delivery_tables',main)

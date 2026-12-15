"""Final offline reconciliation, including a post-hoc candidate-window audit."""
from core import *
from collections import defaultdict,Counter
def rows(file):
    with (out/file).open(encoding='utf-8') as f:yield from csv.DictReader(f)
pool=defaultdict(list)
for r in rows('POLES.csv'):
    if r['arm'] in ('P4','C') and r['spec'] in ('D-PSD','L-PSD') and r['db']=='10':
        pool[r['pid'],r['spec'],r['rep'],r['arm']].append(r)
flips=[]
for v in rows('PAIRED_HITS.csv'):
    if v['hit'] not in ['10','01']:continue
    a='C' if v['hit']=='10' else 'P4'
    c=[r for r in pool[v['pid'],v['spec'],v['rep'],a] if abs(float(r['fd'])-float(v['fd']))<=1]
    flips.append(dict(**v,missed_by=a,reason='competing' if any(r['kept']=='True' for r in c) else 'below_cut' if c else 'no_candidate',best=max([float(r['score']) for r in c],default=None)))
table(out/'FLIPS.csv',flips)
assert read(out/'NFE.json')['actual']<=249408
hashes=read(out/'CACHE_SHA.json')
ids=set()
ma=0
for path in sorted((out/'waves').glob('*.npz')):
    assert sha(path)==hashes[path.name]
    data=dict(np.load(path));q=read(path.with_suffix('.json'))
    for i,raw in enumerate(data['meta']):
        m=json.loads(raw)
        k=(m['pid'],m['spec'],m['rep'],m['db'])
        assert k not in ids
        ids.add(k)
        assert np.array_equal((data['clean'][i]+data['noise'][i]).astype('f4'),data['raw'][i])
        for j,a in enumerate(data['arms']):
            row=q[i*len(data['arms'])+j]
            assert row['arm']==a and all(row[k]==m[k] for k in ['pid','spec','rep','db'])
            assert abs(row['f1']-2*row['hits']/(row['n_eligible']+row['reported']))<1e-12
            diff=data[a][i].astype(float)-data['clean'][i]
            err=abs(row['mse']-diff@diff/N)
            ma=max(ma,err)
            assert err<1e-11
        if m['C_route']!='four' or m['spec']=='W':assert np.array_equal(data['C'][i],data['P4'][i])
assert len(ids)==3648
s={r['arm']:r for r in rows('PRIMARY.csv')}
b=read(out/'BOOTSTRAP.json')
assert abs(float(s['C']['f1'])-float(s['P4']['f1'])-b['P4']['f1']['delta'])<1e-10
assert len(flips)==74 and sum(v['reason']=='below_cut' and v['missed_by']=='C' for v in flips)==31
assert len(list((out/'FIGURES').glob('*.png')))==93
assert len(read(out/'P4_S_DIAGNOSTICS.json'))==16
assert len(read(out/'parents.json'))==80
assert all(r['pid'].startswith('dev-') for r in rows('OBSERVATIONS_INDEX.csv'))
files={f.name:sha(f) for f in here.glob('*.py')}
source=read(out/'SOURCE_MANIFEST.json')
for k,v in source['files'].items():
    if Path(k).name=='pilot.py' and Path(k).parent==here:
        assert v==files['pilot_teacher.py']
check=dict(status='verified',records=len(ids),max_mse_diff=ma,source=files,protocol=read(out/'protocol.json')['protocol_sha'],nfe=read(out/'NFE.json'),independent_confirmation=False,training=0)
save(out/'VERIFY.json',check);print(check)

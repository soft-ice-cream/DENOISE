"""Collect exact blocks only. No selection by downstream score, no replacement of archived estimates."""
from pathlib import Path
import json,hashlib,gzip,os,shutil,sys,re
import pandas as pd
import numpy as np
here=Path(__file__).resolve().parent
target=here/'artifacts'
staging=Path(os.environ['STAGE']).resolve()
prior=here.parent/'timing'/'artifacts'
out=target/sys.argv[1]
out.mkdir()
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def save(f,x):f.write_text(json.dumps(x,indent=1,allow_nan=False,sort_keys=True)+'\n')
def read(f):return json.loads(f.read_text())
def entry(origin):
    h,run,c=(origin/'source.txt').read_text().strip().split()
    assert h==c and run==origin.parent.name
    return dict(job=origin.name,id=run,source=h)
def verified(f):
    v=read(f/'OK.json')
    for k,s in v['files'].items():assert sha(f/k)==s
    return v
archive=verified(prior/'clockrepeat')
controls=verified(target/'rescheck')
for name,digest in controls['code'].items():assert sha(here/name)==digest
ledger=[];signatures=[];found={}
def keep(key,src,who,note):
    b=key[0]
    assert key in archive['inputs']
    files=sorted(src.glob(b+'_*.csv.gz'))
    assert len(files)==5
    # Ignore gzip timestamp; a duplicate must have identical decoded bytes.
    info={p.name:hashlib.sha256(gzip.decompress(p.read_bytes())).hexdigest() for p in files}
    if key in found:
        assert found[key][2]['content']==info
        return
    found[key]=(src,files,dict(**who,variant=note,content=info))
# download-artifact also supports flat extraction for a single artifact.
for run in sorted(staging.iterdir()):
    if (run/'source.txt').exists():
        a0=read(run/'OK.json')
        c0=a0['checks'][0]['tests']
        incoming=next(path for path in sorted(run.iterdir()) if path.is_dir() and (path/'OK.json').exists())
        seq=next(iter(read(incoming/'OK.json')['inputs']))[-2:]
        shard='J'+''.join(v['block'] for v in c0)+seq
        queue=run/('simoc2-resselect-'+shard)
        queue.mkdir()
        for z in list(run.iterdir()):
            if z!=queue:shutil.move(z,queue/z.name)
for base in sorted(staging.glob('*/*')):
    if not base.is_dir():continue
    who=entry(base)
    lab=base.name.split('-')[-1]
    if lab.startswith('chip'):
        v=read(base/'OK.json')
        signatures.append(dict(**who,**v))
        ledger.append(dict(**who,nfe=v['nfe'],used=0,stage='numerical'))
    elif lab.startswith('F'):
        # The initial job used the entry point before the subset runner was added.
        # Hash of the blob at 58a1459, checked against that run's F00 manifest.
        assert who['source']=='58a145906f4b733dbd96e919df1690c690d4cd4c'
        log=(base/'console.log').read_text()
        passed=re.findall(r'passed (F\d\d) ([TKQ]) (\d+) (\S+) (\d+)',log)
        if (base/'OK.json').exists():
            v=verified(base)
            assert v['nfe']==43776 and len(passed)==3 and v['updates']==0
            assert v['source']['run_fixed.py']=='0ca2e2dba78c03fa057591ebf2d7aa9a23ce2757cb0ffda570074d148aba4ab2'
            for name,s in v['source'].items():
                if name!='run_fixed.py':assert s==sha(here/name)
        for j,(k,b,n,dev,m) in enumerate(passed):
            assert k==lab and b=='TKQ'[j] and int(n)==(j+1)*352 and float(dev)<1.e-8
            keep(b+lab[-2:],base,who,'initial')
        fail='AssertionError:' in log
        if fail:assert "'MU'" in log and "'cell': 0" in log and "'0', '0', '0', 'W'" in log
        assert (len(passed)==3) != fail
        ledger.append(dict(**who,nfe=len(passed)*14592+int(fail)*1536,used=len(passed)*14592,stage='initial',
                           passed=[k[1] for k in passed],stopped_on_digest=fail,log_sha=sha(base/'console.log')))
    else:
        assert lab.startswith('J')
        x=read(base/'OK.json')
        assert x['script']==sha(here/'match_shard.py')
        cost=sum(v['nfe'] for v in x['checks'])
        used=0
        signatures.append(dict(**who,**x))
        for mode,digest in x['results'].items():
            part=base/mode
            assert sha(part/'OK.json')==digest
            doc=verified(part)
            assert doc['updates']==0 and doc['check']==sha(target/'rescheck'/'OK.json')
            for name,s in doc['source'].items():assert sha(here/name)==s,name
            assert doc['repetition']==sha(prior/'clockrepeat'/'OK.json')
            for block,ref in doc['inputs'].items():
                assert ref==archive['inputs'][block]
                assert any(test['block']==block[0] and test['match'] for v in x['checks'] if v['mode']==mode for test in v['tests'])
                keep(block,part,who,mode)
            assert doc['nfe']==len(doc['inputs'])*14592
            used+=doc['nfe']
        ledger.append(dict(**who,nfe=used+cost,used=used,stage='matched',passed=x['blocks']))
assert set(found)==set(archive['inputs']),sorted(set(archive['inputs'])-set(found))
save(out/'numerics.json',signatures)
save(out/'budget.json',dict(runs=ledger,total_nfe=sum(k['nfe'] for k in ledger),updates=0,nfe_selected=14592*len(found)))
print('Selected only pre-matched blocks',sorted(found),flush=True)
row_count=0
for i in range(6):
    group=target/f'F{i:02d}';group.mkdir()
    prov={};dig={};maxdev=0.;count=0
    for n in 'TKQ':
        k=f'{n}{i:02d}';a=prior/k
        v=verified(a)
        assert sha(a/'OK.json')==archive['inputs'][k]
        for path,w in v['source'].items():assert sha(here.parents[4]/path)==w
        src,files,info=found[k]
        for f in files:shutil.copyfile(f,group/f.name)
        hist=pd.read_csv(a/'scores.csv',float_precision='round_trip')
        hist=hist[hist.method.isin(['MU','M','Wjoint','raw'])&(((hist.dataset=='sim')&(hist.anchor=='physical'))|
                                                           ((hist.dataset=='field')&(hist.anchor=='held')))]
        raw=pd.read_csv(group/(n+'_replayed.csv.gz'),float_precision='round_trip')
        z=raw.merge(hist,on=['id','dataset','case','holdout','db','spectrum','method'],validate='1:1')
        assert len(z)==352 and (z.digest_x==z.digest_y).all()
        for col in ('R','P','paired','J','f1','soft','freq_f1','df','dz','shape'):
            assert np.allclose(z[col+'_x'],z[col+'_y'],atol=1e-10,rtol=0,equal_nan=True)
        met=pd.read_csv(group/(n+'_metrics.csv.gz'))
        assert len(met)==3072 and (met.batch==n).all() and (met['case']==v['case']).all()
        maxdev=max(maxdev,float(met.dev.max()))
        count+=int(met.P.sum());row_count+=len(met)
        prov[k]=info;dig[k]=archive['inputs'][k]
    save(group/'OK.json',dict(inputs=dig,origin=prov,verified=1056,updates=0,records=9216,nfe=43776,checks=14592,
        teacher=v['teacher'],bs=v['bs'],case=v['case'],modes=count,max_mac_closure=maxdev,
        repetition=sha(prior/'clockrepeat/OK.json'),check=sha(target/'rescheck/OK.json'),
        files={f.name:sha(f) for f in group.iterdir() if f.is_file()}))
    print('All four estimators',v['case'],count,'residues',flush=True)
assert row_count==55296
save(out/'OK.json',dict(parts={f'F{i:02d}':sha(target/f'F{i:02d}'/'OK.json') for i in range(6)},
   files={f.name:sha(f) for f in out.iterdir() if f.is_file()},updates=0))

"""Release manifest for the frozen benchmark; no activation of train or denoise."""
from store_wh import *
import ast,re,subprocess,hashlib
from collections import defaultdict
def git(*a):return subprocess.check_output(['git','-C',str(repo),*a]).decode().strip()
def verify_all(part):
    out=D/part
    source='e72b87384be7e217d372b6a336294ac4f38073fe'
    prefix=str(here.relative_to(repo))
    assert git('rev-parse','HEAD')==os.environ['GITHUB_SHA']
    names=sorted(f.name for f in D.iterdir() if f.is_dir() and f!=out)
    assert set(names)==set(['whprep','whunit','whcollect','whstat','whreview','whcross','whplots','whmask','whfixed']+
                            [c+f'{i:02d}' for c,n in [('A',6),('S',6),('B',4),('R',4)] for i in range(n)])
    registry={};runs=defaultdict(list)
    for name in names:
        d=D/name;v=verify(d)
        commit,run,head=(d/'source.txt').read_text().split()
        assert commit==head
        runs[run].append(name)
        registry[name]=dict(manifest=sha(d/'OK.json'),files=len(v['files']),bytes=sum((d/f).stat().st_size for f in v['files']),
                at=commit,run=run,nfe=v.get('nfe',0),scores=v.get('scores',0))
    for f,h in get(D/'whprep/sources.json')['files'].items():assert sha(repo/f)==h
    for f,h in get(D/'whprep/sources.json')['archives'].items():assert checkpast(f)==h
    for f,h in get(D/'whcollect/OK.json')['shards'].items():assert registry[f]['manifest']==h
    report=get(D/'whreview/checks.json')
    assert report['archive_sha']==registry['whcollect']['manifest']
    assert report['stat_sha']==registry['whstat']['manifest']
    assert report['sample_equivalents']==registry['whcollect']['nfe']==1018368
    assert report['nrows']==63420 and get(D/'whmask/OK.json')['max_difference']<1e-9
    assert get(D/'whplots/OK.json')['sources']==registry['whstat']['manifest']
    assert sum(v['nfe'] for k,v in registry.items() if len(k)==3)==1128960
    assert not any(v['nfe'] for k,v in registry.items() if len(k)>3 and k not in ['whcollect','whunit','whfixed'])
    for name,code in get(D/'whfixed/OK.json')['shards'].items():assert registry[name]['manifest']==code
    assert registry['whfixed']['nfe']==110592
    assert (D/'whfixed/common_frame.png').stat().st_size>10000
    scripts={f.name:sha(f) for f in sorted(here.glob('*.py'))}
    for f in scripts:ast.parse((here/f).read_text())
    for n in ['head','frame','readout','tail','triad','gate']:assert (D/'whplots'/(n+'.png')).read_bytes()[:8]==b'\x89PNG\r\n\x1a\n'
    save(out/'registry.json',dict(baseline=source,records=registry,runs=dict(runs),scripts=scripts,sha=git('rev-parse','HEAD')))
    finish(out,nfe=0,archives=len(names),verified_files=sum(v['files'] for v in registry.values()))
    print('Published result check',len(names),sum(v['files'] for v in registry.values()),'files;',len(scripts),'scripts. No parameter changes.')
if __name__=='__main__':verify_all(sys.argv[1])

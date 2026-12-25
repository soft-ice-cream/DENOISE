"""Import only the declared matrix artifacts. The command and outputs are linked by SHA."""
from store_wh import *
import shutil
import pandas as pd
def merge(part,run,source):
    base=Path(os.environ['RUNNER_TEMP'])/'prepared'
    report=[]
    assert len(list(base.iterdir()))==16
    for prefix,k in [('A',6),('B',4),('S',6)]:
        for i in range(k):
            name=f'{prefix}{i:02d}'
            d=base/f'simoc2-whbatch-{name}'
            o=verify(d)
            assert (d/'source.txt').read_text().split()==[source,run,source]
            assert o['history']==sha(D/'whprep/OK.json')
            assert max(o['errors'].values())<2e-6
            if prefix!='B':assert o['case']==['M1','M3','M4','M2-M5','M3-M4','M3-M5'][i]
            else:assert o['cases']==4
            assert o['inputs']=={'A':2336,'B':576,'S':3200}[prefix]
            assert o['nfe']==o['inputs']*(96 if prefix=='B' else 24)
            assert all(len(pd.read_csv(d/f'{key}.csv.gz'))==o[key] for key in ['inputs','scores','modes'] if o[key]>0)
            sizes={f.name:f.stat().st_size for f in d.iterdir()}
            assert max(sizes.values())<50000000
            assert not (D/name).exists()
            shutil.copytree(d,D/name)
            report.append(dict(name=name,archive=sha(d/'OK.json'),bytes=sum(sizes.values()),
                largest=max(sizes.values()),**{k:o[k] for k in ('inputs','scores','modes','nfe','extra_head_views','seconds')}))
            print('verified',report[-1])
    table(D/part/'shards.csv',report)
    finish(D/part,run=run,commit=source,shards={r['name']:r['archive'] for r in report},
           nfe=sum(r['nfe'] for r in report),extra=sum(r['extra_head_views'] for r in report))
if __name__=='__main__':merge(*sys.argv[1:])

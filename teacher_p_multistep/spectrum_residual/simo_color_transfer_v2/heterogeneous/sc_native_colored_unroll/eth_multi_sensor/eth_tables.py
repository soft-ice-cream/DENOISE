"""Group-balanced tables and paired, Test-level bootstrap on stored metrics."""
from collections import Counter
from pathlib import Path
import os,sys
import numpy as np
import pandas as pd
import eth_ref_check as ref

CACHE=Path(os.environ['ETH_WORK'])
ST='SC-Tune'
P='B2-TimeOnly+Protect'
EB='B2-TimeOnly+EB+Protect'
MAIN=['Raw','Wsingle',ST,P,EB]
KEY=['test','offset','db','spectrum','gate','K']
CELL=KEY[2:]+['method']
PANELS={'all32':list(range(1,33)),'exact28':[i for i in range(1,33) if i not in ref.EXTRA]}


def collect(stage):
    totals=Counter()
    data=[];tele=[];noise=[]
    for i in PANELS['all32']:
        g=ref.read(CACHE/f'{stage}_{i}.json')
        for k,v in g['code'].items():assert ref.sha(ref.OUT/k)==v
        assert all(r['test']==i for r in g['rows'])
        assert len(g['rows'])==(16*(1+(i in ref.EXTRA)) if stage=='native' else 36*(6+(i in ref.EXTRA)))
        totals.update(g['counts'])
        data.extend(g['rows']);tele.extend(g['tele']);noise.extend(g['noise'])
    d=pd.DataFrame(data)
    assert not d.duplicated(KEY+['method']).any()
    add=[]
    for m in [ST,P,EB]:
        rows=d[d.method.isin([m+'-s0',m+'-s1'])].groupby(KEY)
        assert rows.size().eq(2).all()
        avg=rows.mean(numeric_only=True).where(rows.count().drop(columns='method')==2)
        add.append(avg.reset_index().assign(method=m))
    return pd.concat([d]+add,ignore_index=True),pd.DataFrame(tele),totals,noise


def summarize(d):
    out=[]
    for panel,ids in PANELS.items():
        full=d[(d.offset==0)&d.test.isin(ids)]
        for key,a in full.groupby(CELL):
            a=a.sort_values('test')
            assert list(a.test)==ids
            vals=a.drop(columns=KEY+['method'])
            row=dict(panel=panel,n=len(a),**dict(zip(CELL,key)),**vals.mean().to_dict())
            row.update({k+'_n':int(vals[k].count()) for k in ('df','dz','mac','std_zeta_pp')})
            out.append(row)
    return pd.DataFrame(out)


def native():
    data,t,c,_=collect('native')
    assert len(t)==1536 and c['input_rows']==1728
    result=summarize(data)
    assert len(result)==44
    result.to_csv(ref.RES/'eth_native.csv',index=False,lineterminator='\n')
    stats={}
    for panel,ids in PANELS.items():
        x=t[t.test.isin(ids)]
        stats[panel]={}
        for name,a in dict(all=x,drive=x[x.drive],cross=x[~x.drive],low=x[x.snr<=10],
                mid=x[(x.snr>10)&(x.snr<=20)],high=x[x.snr>20],first=x[x.event==1],
                later=x[x.event>1],hot=x[x.quiet>x['tail']],cool=x[x.quiet<=x['tail']]).items():
            r=dict(n=len(a))
            if len(a):
                r.update(dict(zip(['p05','p50','p95'],np.quantile(a.gamma,[.05,.5,.95]))),
                    frac_zero=(a.gamma==0).mean(),frac_one=(a.gamma==1).mean(),
                    quiet_rms_median=a.quiet.median(),tail_rms_median=a['tail'].median(),
                    quiet_over_tail_db_median=np.median(20*np.log10(a.quiet/a['tail'])))
            stats[panel][name]=r
    ref.save(ref.RES/'eth_native_gamma.json',dict(counts=c,groups=stats,records=t.to_dict('records')))
    print(c,stats['all32']['all'],flush=True)


if __name__=='__main__' and sys.argv[1]=='native':native()

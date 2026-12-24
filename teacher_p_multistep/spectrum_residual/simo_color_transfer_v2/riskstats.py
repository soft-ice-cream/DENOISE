"""Assemble the paired development risk check, including unfavorable cases."""
from aggregate import *
from itertools import product
from collections import Counter

def choices(src):
    q=[]
    for name in ('band','full'):
        for col in ('W','DL','D','L'):
            for db in ('both','0','5'):
                u=[r for r in src if r.get('design','band')==name and r['spectrum'] in col and (db=='both' or r['rep']==db)]
                if not u:continue
                def x(k):return np.array([float(r[k]) for r in u])
                a,b,t=x('estimated'),x('actual'),x('alpha')
                q.append(dict(design=name,spectrum=col,db=db,n=len(b),estimate=a.mean(),actual=b.mean(),absolute_gap=np.mean(abs(a-b)),
                     sign_match=x('sign_equal').mean(),alpha=t.mean(),alpha_median=np.median(t),zero=(t==0).mean(),one=(t==1).mean(),
                     adaptive=x('adaptive').mean(),win_frac=(x('adaptive')<0).mean(),half_gap=x('half_gap').mean(),
                     oracle_min=np.minimum(b,0).mean(),mae_div=x('div_se').mean(),
                     **{k:x(k).mean() for k in u[0] if k.startswith('loss_')}))
    return q
def collect(tag):
    d=data/tag;ledger={};nfe=0
    m,p,arms,co,hit,v=get_records('V',8)
    metrics=[];allch=[];diffs=[];rep=[]
    for i in range(8):
        h=data/f'A{i:02d}';b=verify(h)
        ledger[h.name]=sha(h/'OK.json')
        assert b['parent']==m['sources'][f'V{i:02d}'] and b['teacher']==m['teacher']
        nfe+=b['nfe']
        allch.extend(rows(h/'choices.csv'))
        diffs.extend(rows(h/'differences.csv'));rep.extend(rows(h/'replay.csv'))
        for t in rows(h/'records.csv'):
            k=t['id'],t['rep'],t['spectrum']
            assert (t['method'] not in co[k]) == (t['method'] in ('S','H'))
            co[k][t['method']]=t
    assert len(allch)==len(co)==192*6
    for label,cat in [('pooled','DL'),('W','W'),('D','D'),('L','L')]:
        r=[u for u in co.values() if u['spectrum'] in cat]
        a,p=compare.paired(label,r,['raw','U','BS','WB','Wiener','S','H'],'BS',274151,B=5000)
        metrics+=a
    tab(d/'differences.csv',diffs);tab(d/'replay.csv',rep)
    tab(d/'statistics.csv',metrics);tab(d/'focus.csv',shortview(metrics))
    tab(d/'diagnostics.csv',choices(allch))
    tab(d/'panel.csv',allch)
    res=rows(data/'A00'/'resolution.csv')
    err=np.abs([float(r['delta']) for r in res])
    gap=np.abs([float(r['alpha1'])-float(r['alpha0']) for r in res])
    write_ok(d,source=ledger,nfe=nfe,updates=0,analysis=sha(Path(__file__)),absolute_step_sensitivity=dict(
        n=len(err),mean=err.mean(),maximum=err.max(),alpha_mean=gap.mean(),alpha_max=gap.max()))
if __name__=='__main__':collect(sys.argv[1])

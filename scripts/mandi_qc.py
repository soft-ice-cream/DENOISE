import numpy as np,csv
from pathlib import Path
p=Path('outputs/mandi')
def read(f):
    with (p/f).open() as fp:return list(csv.DictReader(fp))
meta={r['source']:r for r in read('inventory.csv')}
hits=read('impacts.csv')
channels=read('channels.csv')
def db(t):return float(t['ratio_db'])
def stable(t):
    return abs(20*np.log10(float(t['pre1_g'])/float(t['pre2_g'])))<=3
def verified(t):
    return meta[t['file']]['peaks']=='3'
def dump(name,rows):
    with (p/name).open('w') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
summary=[];groups=[];small=[]
for window in [.25,1,4]:
    for test in ['all','three','three_stable']:
        cc=[t for t in channels if float(t['length'])==window and (test=='all' or verified(t)) and (test!='three_stable' or stable(t))]
        v=np.array(list(map(db,cc)))
        row=dict(window=window,subset=test,channels=len(v),n20=sum(v<=20),n30=sum(v<=30),min=v.min(),median=np.median(v),max=v.max())
        summary.append(row)
        print(window,test,len(v),sum(v<=20),sum(v<=30),np.round(np.percentile(v,[0,50,100]),3))
    hc=[t for t in channels if float(t['length'])==window and verified(t)]
    rs=[]
    for h in hits:
        if float(h['length'])!=window or not verified(h):continue
        z=[t for t in hc if t['file']==h['file'] and t['hit']==h['hit']]
        assert len(z)==12
        rs.append(dict(**h,stable=sum(stable(t) for t in z),stable_low=sum(stable(t) and db(t)<=20 for t in z)))
    groups+=rs
    best=min(rs,key=lambda r:float(r['median_db']))
    print('strike minimum',best['file'],best['hit'],best['median_db'],best['stable'])
    low=sorted((v for v in hc if db(v)<=20),key=db)
    for t in low:
        print(t['file'].split('/')[-1][:17],t['hit'],t['channel'],round(db(t),2),round(float(t['el_db']),2),round(float(t['pre1_g']),5),round(float(t['pre2_g']),5),stable(t))
        small.append(dict(**t,stable=stable(t)))
dump('quality.csv',summary);dump('three_hit.csv',groups);dump('low_channels.csv',small)

"""Descriptive upper coverage and net attrition. No fitted parameters, threshold change or new predictions."""
from shared import *
import mechanical as mech
import reader as rd
from collections import defaultdict
d=out/'coverage'
old=out/'modal';ok=verify(old)
hold={r['parent'] for r in rows(old/'split.csv') if r['group']=='hold'}
ref={(r['id'],r['spectrum']+r['rep'],r['wave'],r['rule']):r for r in rows(old/'scores.csv') if r['core']=='H' and r['phase']=='hold'}
ff=root.parent/'frequency_fusion_confirmation_v1/artifacts'
md=read(ff/'summary/OK.json')
assert sha(ff/'summary/OK.json')=='2d162a07df2a51ecb60c7b4a3c138b0fb6d387f47fe5bc82c284a98ebdbc5425'
P={}
for part,h in md['hashes'].items():
    if len(part)!=3 or part[0]!='P':continue
    assert sha(ff/part/'OK.json')==h[0] and sha(ff/part/'parents.json')==read(ff/part/'OK.json')['files']['parents.json']
    for p in read(ff/part/'parents.json'):
        if p['id'] in hold:P[p['id']]=p
assert len(P)==256
mask=rd.setup(*mech.acquisition()[7:9])['mask']
pool=defaultdict(list);allrows=[]
for grp in range(1,5):
    for j in range(2):
        part=f'BH{grp}{j}';p=out/part
        assert sha(p/'OK.json')==ok['source'][part]
        verify(p)
        with gzip.open(p/'chains.jsonl.gz','rt') as f:
            for line in f:
                z=json.loads(line);k,n=z['key']
                if k not in hold:continue
                for wave,arms in z['arms'].items():
                    for rule in ['R00','W','S','J','H']:
                        q=arms['J' if rule=='H' else rule]
                        r=ref[k,n,wave,rule]
                        u,_,_,_=rd.score_modes(P[k],q,mask,'full',-np.inf)
                        row=dict(parent=k,noise=n,wave=wave,rule=rule,tier=grp,f1=float(r['f1']),extras=int(r['extras']))
                        for name in ['hits','strong_hit','weak_hit','near_pairs_both','reported']:
                            row[name+'_pool']=u[name];row[name]=int(r[name])
                        assert row['hits_pool']>=row['hits']
                        pool[wave,rule].append(row);allrows.append(row)
assert len(allrows)==10240
tab(d/'records.csv',allrows)
M=matrix(64,271915);result=[];keys=list(allrows[0])[5:]
def vec(g,k):return np.array([a[k] for a in g]).reshape(256,4).mean(1)
for group in pool.values():
    group.sort(key=lambda u:(u['tier'],u['parent'],u['noise']))
    assert all(len({s['tier'] for s in group[i:i+256]})==1 for i in range(0,1024,256))
    assert all({s['noise'] for s in group[i:i+4]}=={'D0','D1','L0','L1'} for i in range(0,1024,4))
for (wave,rule),data in pool.items():
    orig=pool[wave,'R00']
    assert len(data)==1024 and all(a['parent']==b['parent'] and a['noise']==b['noise'] for a,b in zip(data,orig))
    assert all(len({s['parent'] for s in data[i:i+4]})==1 for i in range(0,len(data),4))
    r=dict(wave=wave,rule=rule)
    for k in keys:
        r[k]=sum(x[k] for x in data)/(len(data) if k=='f1' else 1)
        add(r,'diff_per_record_'+k,interval(vec(data,k)-vec(orig,k),M))
    r['net_unreported_matches']=r['hits_pool']-r['hits']
    result.append(r)
tab(d/'summary.csv',result)
save(d/'brief.json',[{k:v for k,v in t.items() if k.startswith('diff_per_record_f1') or not k.startswith('diff_per_record')} for t in result])
done(d,script=sha(Path(__file__)),source=sha(old/'OK.json'),seed=271915,nfe=0,updates=0)
print('part complete',len(allrows))

"""Post-run numerical sensitivity only. No model calls. Do not overwrite the predeclared analysis."""
from pathlib import Path
import numpy as np, csv, json
from ippt_plscf import pair,poles,residues,mac
p=Path('outputs/eth_frame/pilot/simo')
out=p/'sensitivity'
out.mkdir(exist_ok=True)
z=np.load(p/'frf.npz')
orig=list(csv.DictReader((p/'modal.csv').open()))
def write(n,rows):
    with (out/(n+'.csv')).open('w') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def stable(H,f):
    runs=[];prev=[];idx=[]
    for n in range(8,41,2):
        pp=poles(H,f,n)
        now=[dict(f=v.imag/(2*np.pi),z=-v.real/abs(v)) for v in pp]
        links=pair(now,prev,.25,True)
        keys=[]
        for j,d in enumerate(now):
            if j in links:key=idx[links[j]]
            else:key=len(runs);runs.append([])
            runs[key].append((pp[j],n));keys.append(key)
        prev,idx=now,keys
    return runs

def select(H,f,runs,tie):
    cand=[]
    for run in sorted(runs,key=lambda a:-len(a)):
        if len(run)<3:continue
        ff=np.median([v.imag for v,n in run])
        v,n=min(run,key=lambda a:abs(a[0].imag-ff))
        if tie!='published':
            arr=sorted(run,key=lambda t:(t[0].imag,t[1]))
            v,n=arr[(len(arr)-1)//2 if tie=='lower' else len(arr)//2]
        if all(abs(v.imag-q[0].imag)>.5*np.pi for q in cand):cand.append((v,len(run),n))
    modes=residues(H,f,np.array([q[0] for q in cand]))
    return sorted([dict(m,orders=length,order=n) for m,(_,length,n) in zip(modes,cand)],key=lambda x:x['f'])

M=[];changes=[];traces=[];deltas=[]
for duration in (4,32):
    for test in (26,9,15):
        key=f'T{test}_R{duration}_40_'
        f=z[key+'frequency']
        arms=['H1','raw4','roundtrip','P1','P4','PC']+(['long32'] if duration==32 else [])
        H={m:z[key+m][:,:,None] for m in arms}
        runs={m:stable(v,f) for m,v in H.items()}
        for m in ['raw4','roundtrip']:
            for j,run in enumerate(runs[m]):
                if len(run)<3:continue
                for v,n in run:
                    traces.append(dict(seconds=duration,test=test,arm=m,chain=j,length=len(run),order=n,hz=v.imag/(2*np.pi),zeta=-v.real/abs(v)))
        for tie in ['published','lower','upper']:
            mm={m:select(h,f,runs[m],tie) for m,h in H.items()}
            R=mm['H1']
            for m in arms[1:]:
                a=pair(R,mm[m],.50)
                ok=sum(int(mac(R[j]['shape'],mm[m][k]['shape'])>=.80) for j,k in a.items())
                M.append(dict(seconds=duration,test=test,tie=tie,arm=m,nref=len(R),ntest=len(mm[m]),matched=len(a),joint=ok))
                if tie=='published':
                    prev=next(r for r in orig if int(r['test'])==test and r['arm']==m and int(r['reference_s'])==duration and int(r['upper_hz'])==40 and float(r['tol'])==.5)
                    assert int(prev['consistent'])==ok and int(prev['hit'])==len(a)
            u=mm['raw4'];v=mm['roundtrip']
            link=pair(u,v,.5)
            mx=max([abs(u[i]['f']-v[j]['f']) for i,j in link.items()],default=0.)
            deltas.append(dict(seconds=duration,test=test,tie=tie,frf_rel=np.linalg.norm(H['raw4']-H['roundtrip'])/np.linalg.norm(H['raw4']),n_raw=len(u),n_roundtrip=len(v),nmatch=len(link),max_df_hz=mx))
            for i,j in link.items():
                changes.append(dict(seconds=duration,test=test,tie=tie,f1=u[i]['f'],f2=v[j]['f'],n1=u[i]['order'],n2=v[j]['order'],L1=u[i]['orders'],L2=v[j]['orders'],mac=mac(u[i]['shape'],v[j]['shape'])))
write('counts',M);write('orders',changes);write('chains',traces);write('roundtrip',deltas)
print('Verified original counts and two deterministic tie conventions')

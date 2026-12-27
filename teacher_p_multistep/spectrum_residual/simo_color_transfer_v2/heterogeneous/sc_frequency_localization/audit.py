"""Read-only frequency and distance localization for Probe30 repeat roots."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

SC=Path('../sc_joint_ema'); OLD=Path('../mc_pole_support'); OUT=Path('results')
SPEC=['Mx','X','R']; METHODS=['Ws','ST0','ST1']; TOL=8.
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def csv(d,n):return pd.read_csv(d/(n+'.csv.gz'),low_memory=False)
def save(n,x,gz=False):
    x.to_csv(OUT/(n+'.csv'+('.gz' if gz else '')),index=False,float_format='%.15g',
             compression={'method':'gzip','mtime':0} if gz else None)
def pair(a,b):
    d=np.abs(np.subtract.outer(a,b));i,j=linear_sum_assignment(np.where(d<=TOL,d,1e6))
    return {int(x):int(y) for x,y in zip(i,j) if d[x,y]<=TOL}
def distbin(x):
    if not np.isfinite(x):return 'missing'
    return '[0,8]' if x<=8 else '(8,32]' if x<=32 else '(32,128]' if x<=128 else '>128'
def band(x):
    if x<0:return 'underflow'
    if x>4096:return 'overflow'
    if x==4096:return '[3968,4096]'
    i=int(x//128);return f'[{128*i},{128*(i+1)})'
def nearest(x,y):return float(np.min(np.abs(np.asarray(y)-x))) if len(y) else np.nan
def verify_inputs():
    cfg=read(SC/'INPUTS.json');m=read(SC/'MANIFEST.json');old=read(OLD/'MANIFEST.json');ident={}
    assert cfg['bootstrap']==[298021,4000] and cfg['head_seeds']==[294101,294102]
    for p,h in [(SC/'MANIFEST.json',None),(SC/'INPUTS.json',m['code']['INPUTS.json']),
                (OLD/'MANIFEST.json',None),(Path('../sc_probe_repeatability/SEAL.json'),None)]:
        ident[str(p)]=sha(p)
        if h:assert ident[str(p)]==h
    for i in range(12):
        part=f'Q{i:02d}'
        for root,expected in [(SC,m['blocks'][part]['sha256']),(OLD,old['blocks'][part])]:
            d=root/'artifacts'/part;p=d/'OK.json';assert sha(p)==expected
            files=read(p)['files']
            for uid in range((80700+i)*8,(80701+i)*8):
                names=['calls.csv.gz','scores.csv.gz','poles.csv.gz','vectors.npz'] if root==SC else ['complex.npz']
                for n in names:
                    q=d/str(uid)/n;assert sha(q)==files[f'{uid}/{n}'];ident[str(q)]=files[f'{uid}/{n}']
    OUT.mkdir(exist_ok=True);(OUT/'inputs.json').write_text(json.dumps(ident,sort_keys=True,indent=2)+'\n')
def endpoint(d,calls,scores,bank,truth,batch,method,holdout):
    c=calls[(calls.batch==batch)&(calls.spectrum.isin(SPEC))].iloc[0]
    s=scores[(scores.method==method)&(scores.batch==batch)&(scores.gate==3)&(scores.archive==0)].iloc[0]
    key=f'{int(c.case)}_{int(holdout)}_';f=bank[key+method+'_p'][:,0]
    raw=bank[key+'raw_p'][:,0];true=truth[key+'truth_p'][:,0]
    old=pair(raw,f);ref=pair(true,f);new=set(range(len(f)))-set(old.values());free=set(range(len(f)))-set(ref.values())
    extra=new&free
    assert len(f)==s.P and len(extra)==s.extra and len(free)==s.unmatched, (c.batch,method,len(f),s.P,len(extra),s.extra,len(free),s.unmatched)
    return dict(case=int(c.case),freq=f,raw=raw,true=true,extra=extra,free=free)
def one(uid,spectrum,holdout,calls,scores):
    part=f'Q{uid//8-80700:02d}';d=SC/'artifacts'/part/str(uid);old=OLD/'artifacts'/part/str(uid)
    calls=calls[(calls.uid==uid)&(calls.kind=='Probe')&(calls.db==30)&(calls.cal=='L16')&(calls.spectrum==spectrum)]
    scores=scores[(scores.uid==uid)&(scores.kind=='Probe')&(scores.db==30)&(scores.cal=='L16')&(scores.spectrum==spectrum)&(scores.gate==3)&(scores.archive==0)]
    assert set(calls.batch)=={'O','V'} and all((scores.method==m).sum()==2 for m in METHODS)
    with np.load(d/'vectors.npz') as z,np.load(old/'complex.npz') as truth:
        e={(b,m):endpoint(d,calls,scores,z,truth,b,m,holdout) for b in 'OV' for m in METHODS}
    rows=[];cands=[];maps={}
    for m in METHODS:
        maps[m]=pair(e['O',m]['freq'],e['V',m]['freq'])
    for m in ['ST0','ST1']:
        wo=pair(e['O',m]['freq'],e['O','Ws']['freq']);wv=pair(e['V',m]['freq'],e['V','Ws']['freq'])
        for i,j in maps[m].items():
            if i not in e['O',m]['extra'] or j not in e['V',m]['extra']:continue
            ex=int(i not in wo.values() and j not in wv.values());a=e['O',m];b=e['V',m]
            r=dict(uid=uid,spectrum=spectrum,holdout=holdout,cluster=uid//8,model=m,iO=i,jV=j,
                   fO=a['freq'][i],fV=b['freq'][j],fmid=(a['freq'][i]+b['freq'][j])/2,
                   drift=abs(a['freq'][i]-b['freq'][j]),exclusive=ex,group='ST_exclusive' if ex else 'ST_common')
            r.update(band=band(r['fmid']),truth_dist=nearest(r['fmid'],a['true']),raw_dist=nearest(r['fmid'],a['raw']),
                     ws_all_dist=nearest(r['fmid'],np.r_[e['O','Ws']['freq'],e['V','Ws']['freq']]))
            for side,q,k in [('O',a,i),('V',b,j)]:
                r[side+'_truth_dist']=nearest(q['freq'][k],q['true']);r[side+'_raw_dist']=nearest(q['freq'][k],q['raw'])
            r.update(truth_bin=distbin(r['truth_dist']),raw_bin=distbin(r['raw_dist']),
                     ws_near_bin=distbin(r['ws_all_dist']),drift_bin='[0,2)' if r['drift']<2 else '[2,4)' if r['drift']<4 else '[4,8]')
            rows.append(r)
    a=e['O','Ws'];b=e['V','Ws']
    for i,j in maps['Ws'].items():
        if i not in a['extra'] or j not in b['extra']:continue
        r=dict(uid=uid,spectrum=spectrum,holdout=holdout,cluster=uid//8,model='Ws',iO=i,jV=j,
               fO=a['freq'][i],fV=b['freq'][j],fmid=(a['freq'][i]+b['freq'][j])/2,
               drift=abs(a['freq'][i]-b['freq'][j]),exclusive=1,group='Ws_repeat')
        r['truth_dist']=nearest(r['fmid'],a['true']);r['raw_dist']=nearest(r['fmid'],a['raw'])
        r.update(band=band(r['fmid']),ws_all_dist=np.nan,truth_bin=distbin(r['truth_dist']),raw_bin=distbin(r['raw_dist']),
                 ws_near_bin='self',drift_bin='[0,2)' if r['drift']<2 else '[2,4)' if r['drift']<4 else '[4,8]')
        rows.append(r)
    for side in 'OV':
        for method in METHODS:
            ep=e[side,method]
            for k in sorted(ep['extra']):
                cands.append(dict(uid=uid,spectrum=spectrum,holdout=holdout,cluster=uid//8,model=method,side=side,index=k,freq=float(ep['freq'][k]),truth_dist=nearest(ep['freq'][k],ep['true']),raw_dist=nearest(ep['freq'][k],ep['raw'])))
    return rows,cands
def main():
    verify_inputs();rows=[];cands=[]
    for uid in range(645600,645696):
        part=f'Q{uid//8-80700:02d}';d=SC/'artifacts'/part/str(uid);c=csv(d,'calls');s=csv(d,'scores')
        for w in SPEC:
            ss=s[(s.kind=='Probe')&(s.spectrum==w)&(s.db==30)&(s.cal=='L16')]
            a,b=one(uid,w,int(ss.holdout.iloc[0]),c,s);rows+=a;cands+=b
    x=pd.DataFrame(rows);assert len(x[x.group=='ST_exclusive'])==376 and len(x[x.group=='Ws_repeat'])==206
    save('roots',x,True);save('root_index',x);save('candidates',pd.DataFrame(cands),True)
    print('::notice::'+str(x.groupby('group').size().to_dict()),flush=True)
if __name__=='__main__':main()
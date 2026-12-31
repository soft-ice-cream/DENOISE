"""Native-only SIMO reference lock. No inference or training imports."""
import sys, os, json, csv, hashlib
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.signal import welch

OUT=Path(__file__).resolve().parent
RES=OUT/'results'
BASE=OUT.parent
H=BASE.parent
ROOT=OUT.parents[5]
DATA=Path(os.environ['ETH_DATA_DIR']).resolve()
sys.path.insert(0,str(ROOT/'scripts'))
from ippt_plscf import poles, pair, mac

N=2048
FS=100.
DF=FS/N
WINDOWS={'rect':0., **{f'exp{db}':np.log(10**(db/20))/(N/FS) for db in (10,15,20,30)}}
EXTRA=(4,29,30,31)
CENTERS=np.array([1.70,2.58,4.17,6.30])
ORDERS=list(range(8,41,2))
CALLS=Counter()


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def save(p,obj):
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,
                            default=lambda v:v.item())+'\n',encoding='utf8',newline='\n')


def check():
    assert __debug__
    seal=read(OUT/'ETH_MULTI_SENSOR_SEAL.json')
    manifest=read(RES/'data_manifest.json')
    for k,v in seal['sha256'].items():
        assert sha(OUT/k)==v,k
    assert manifest['frozen_sha256']==seal['frozen_sha256']
    for k,v in manifest['frozen_sha256'].items():assert sha(ROOT/k)==v,k
    for k,v in manifest['downloads'].items():assert sha(DATA/k)==v['sha256'],k
    assert len(manifest['impacts'])==32
    for g in manifest['impacts']:
        for k,v in g['files'].items():assert sha(DATA/'extracted'/k)==v,k


def group(i):
    assert i in range(1,33)
    with (RES/'hit_segmentation.csv').open(encoding='utf8') as f:
        rows=[r for r in csv.DictReader(f) if int(r['test'])==i]
    assert [int(r['event']) for r in rows]==list(range(1,9+(i in EXTRA)))
    mat=loadmat(DATA/f'extracted/LabStructure_DynamicTestData/Phase1of2_Impacts/Test-{i}.mat')
    assert mat['Sample_rate'].item()==FS
    x=np.stack([mat['Data1_'+k][:,0] for k in [*'ABCDEF','HAMMER']])
    quiet=int(rows[0]['quiet_samples'])
    q=x[:,:quiet].copy()
    assert 415<=quiet<=1090
    x-=q.mean(1,keepdims=True)
    hits=[];tails=[];gaps=[]
    for j,r in enumerate(rows):
        start=max(0,int(r['t0'])-4)
        end=int(rows[j+1]['t0']) if j+1<len(rows) else x.shape[1]
        assert start+8192<=end<=x.shape[1] and end-start-N>6000
        gaps.append(end-start-N)
        hits.append(x[:,start:start+8192])
        stop=int(r['peak'])-20
        tails.append(np.std(x[:6,stop-400:stop],axis=1))
    return np.stack(hits),q[:6],np.array(tails),min(gaps)


def ambient(q):
    f,s=welch(q,FS,window='hann',nperseg=256,noverlap=128,detrend='constant',
              scaling='density',return_onesided=True)
    s*=50
    s[:,[0,-1]]*=2
    return np.exp([np.interp(np.linspace(0,50,1025),f,np.log(v.clip(1e-30))) for v in s])


def fft(x,alpha):
    w=np.exp(-alpha*np.arange(x.shape[-1])/FS)
    f=np.fft.rfftfreq(len(w),1/FS)
    sel=(f>=.8)&(f<=20.)
    return f[sel],np.fft.rfft(x*w,norm='ortho')[...,sel]


def h1(y,f):
    p=(abs(f)**2).sum(0)
    assert p.max()>0
    return (y*f[:,None].conj()).sum(0)/(p+1e-30*p.max())


def lsfd(h,f,v):
    # Real coefficients for conjugate pairs and two residuals as in cross_validation.solve.
    CALLS['LSFD']+=1
    s=2j*np.pi*f[:,None]
    a=1/(s-v);b=1/(s-v.conj())
    X=np.c_[a+b,1j*(a-b),np.ones(len(f)),(s/abs(s).max())**2]
    A=np.r_[X.real,X.imag]
    d=np.linalg.norm(A,axis=0)
    co,_,rank,_=np.linalg.lstsq(A/d,np.r_[h.T.real,h.T.imag],rcond=1e-10)
    assert rank==len(d)
    co/=d[:,None]
    m=len(v)
    r=co[:m]+1j*co[m:2*m]
    return (X@co).T,r/np.linalg.norm(r,axis=1,keepdims=True)


def identify(h,f,alpha,gates=(3,4),trace=None):
    CALLS['pLSCF']+=1
    tracks=[];old=[];keys=[]
    for order in ORDERS:
        if trace is not None:
            row=dict(order=order,candidates=[],reason='not_in_poles')
            trace.append(row)
        z=poles(h.T[:,:,None],f,order)
        now=[dict(f=v.imag/(2*np.pi),z=-v.real/abs(v)) for v in z]
        matches=pair(now,old,DF,True)
        ids=[]
        for j,v in enumerate(z):
            if j in matches:k=keys[matches[j]]
            else:k=len(tracks);tracks.append([])
            tracks[k].append(v);ids.append(k)
            if trace is not None and 1.55<=now[j]['f']<=1.85:
                row['reason']=None
                row['candidates'].append(dict(hz=now[j]['f'],real=v.real,
                    debiased_real=v.real+alpha,continued=j in matches,
                    track_id=k,position=len(tracks[k])))
        old,keys=now,ids
    kept=[];decisions={}
    for k,tr in sorted(enumerate(tracks),key=lambda item:len(item[1]),reverse=True):
        if len(tr)<3:break
        mid=np.median(np.imag(tr))
        v=min(tr,key=lambda x:abs(x.imag-mid))
        reason=None
        if v.real+alpha>=0:reason='debiased_nonpositive'
        elif any(abs(v.imag-u.imag)<=2*np.pi*DF for u,_ in kept):reason='dedup_merged'
        if trace is not None:decisions[k]=(tr.index(v)+1,v.real+alpha,reason)
        if reason:continue
        kept.append((v,len(tr)))
    if trace is not None:
        # Filtering acts on the track representative, never on each individual member.
        for row in trace:
            for c in row['candidates']:
                k=c['track_id']
                pos,real,reason=decisions.get(k,(None,None,'track_len<3'))
                c.update(track_len=len(tracks[k]),representative=c['position']==pos,
                         representative_debiased_real=real,reason=reason)
    answers={}
    for gate in gates:
        roots=[(v,l) for v,l in kept if l>=gate]
        fit,shapes=lsfd(h,f,np.array([v for v,l in roots]))
        modes=[]
        for (v,l),shape in zip(roots,shapes):
            u=v+alpha
            modes.append(dict(f=abs(u)/(2*np.pi),z=-u.real/abs(u),shape=shape,orders=l))
        answers[gate]=(sorted(modes,key=lambda r:r['f']),fit)
    return answers


def native(x,n,alpha,trace=None):
    f,t=fft(x[...,:n],alpha)
    return identify(h1(t[:,:6],t[:,6]),f,alpha,(3,),trace)[3][0]


def serial(modes):
    return [dict(m,shape=np.stack((m['shape'].real,m['shape'].imag),1).tolist()) for m in modes]


def compare(ref,pred):
    links=pair(ref,pred,2*DF)
    return [dict(i=int(j),k=int(k),hz=ref[j]['f'],mac=mac(ref[j]['shape'],pred[k]['shape']),
                 df_pct=100*abs(pred[k]['f']/ref[j]['f']-1),
                 dz_pct=100*abs(pred[k]['z']/ref[j]['z']-1)) for j,k in links.items()]


def reference(x,trace=None):
    long=native(x,8192,0.)
    result=dict(long=serial(long))
    for label,alpha in WINDOWS.items():
        modes=native(x,N,alpha,None if trace is None else trace.setdefault(label,[]))
        aligned=compare(long,modes)
        valid=[r for r in aligned if r['mac']>=.8]
        result[label]=dict(modes=serial(modes),aligned=aligned,matched=len(valid),
            df=float(np.median([r['df_pct'] for r in valid])) if valid else None,
            dz=float(np.median([r['dz_pct'] for r in valid])) if valid else None,
            stable4=sum(modes[r['k']]['orders']>=4 for r in valid))
    return result


def lock():
    CALLS.clear()
    check()
    tables={};power=[];gaps=[];trace={}
    for i in range(1,33):
        x,_,_,gap=group(i)
        power.extend(abs(np.fft.rfft(x[:8,6,:N],norm='ortho'))**2)
        gaps.append(gap)
        tables[str(i)]=reference(x[:8],trace if i==26 else None)
    ps=np.mean(power,axis=0)
    roll={}
    for db in (10,20):
        crossings=np.flatnonzero((np.arange(len(ps))>ps.argmax())&(ps<ps.max()*10**(-db/10)))
        roll[str(db)]=float(crossings[0]*DF) if len(crossings) else None
    score={}
    missing={}
    for label in WINDOWS:
        ds=[g[label] for g in tables.values()]
        stable=sum(t['stable4'] for t in ds)/sum(len(g['long']) for g in tables.values())
        df,dz=[float(np.median([t[k] for t in ds])) for k in ('df','dz')]
        # Equal unit cost for a 1% frequency error, 100% damping error or 100% loss of stable coverage.
        score[label]=dict(df_pct=df,dz_pct=dz,stable4_rate=stable,
                          cost=df+dz/100+1-stable)
        missing[label]=[[i,target] for i,g in tables.items() for target in CENTERS
                        if not any(abs(v['f']-target)<=2*DF for v in g[label]['modes'])]
        score[label]['coverage']=128-len(missing[label])
    eligible=[k for k in WINDOWS if k!='rect' and not missing[k]
              and score[k]['cost']<score['rect']['cost']]
    choice=min(eligible,key=lambda k:score[k]['cost'],default=None)
    if choice is not None:
        for g in tables.values():g['reference']=g[choice]['modes']
    audit=dict(training=0,model_calls=0,force_hits=len(power),force_power=ps.tolist(),
               rolloff_hz=roll,peak_hz=ps.argmax()*DF,min_margin=min(gaps),band=[.8,20.],
               orders=ORDERS,order_link_hz=DF,pair_hz=2*DF,shape_layout='six [real,imag] pairs',
               windows=WINDOWS,choice=choice,alpha=WINDOWS.get(choice),score=score,groups=tables,
               test26_mode1_trace=trace,eligible=eligible,gate_2_1b='PASS' if eligible else 'HOLD',
               third_specimen_sealed=True,third_specimen_accessed=False,
               missing=missing,calls=dict(CALLS),ref_code_sha256=sha(Path(__file__)))
    save(RES/'ref_modal_audit.json',audit)
    print(score,choice,missing,roll,min(gaps),CALLS)
    if not eligible:raise RuntimeError('Gate 2.1b HOLD: no eligible exponential window')


if __name__=='__main__':
    lock()

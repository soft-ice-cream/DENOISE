"""Shared integrity and paired-estimation functions. All ratios are dimensionless."""
import os,sys,hashlib,json
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from numpy.linalg import norm
root=Path(__file__).resolve().parent
art=root/'artifacts/piswap'
arc=root.parent/'cc_readout/artifacts'
out=root/'artifacts/pistats'
deltas={}
sources=['CC','Wjoint','raw','clean']
keys=['group','mode']
variants=['base','freq','decay','both','full']
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def save(x,k):
    (out/f'{k}.json').write_text(json.dumps(x,indent=2,allow_nan=False,default=lambda v:v.item())+'\n')
def tab(k):
    return pd.read_csv(k,keep_default_na=False,na_values=[''],low_memory=False)
def put(k,t):
    z=pd.DataFrame(t)
    assert len(z)>0 and not np.isinf(z.select_dtypes(include=np.number)).any().any(),k
    z.to_csv(out/(k+'.csv'),index=False,float_format='%.11g')
    return z
def close(k,u,v,eps=2e-8):
    a,b=np.broadcast_arrays(np.asarray(u,float),np.asarray(v,float))
    assert np.array_equal(np.isnan(a),np.isnan(b))
    d=0 if not a.size or np.isnan(a).all() else float(np.nanmax(abs(a-b)/np.maximum(1.,abs(b))))
    deltas[k]=max(d,deltas.get(k,0.))
    assert d<=eps,(k,d,eps)
def read_tables(h,k):
    return pd.concat([tab(h/f'{k}{n}.csv.gz') for n in range(4)],ignore_index=True)
def split(f):
    return [('all',f),('weak',f.loc[f.weak==1]),('other',f.loc[f.weak==0]),('near',f.loc[f.near==1])]
def stats(a):
    return np.mean(a),np.median(a),np.quantile(a,.1),np.quantile(a,.9)
def bdraw():
    return np.random.default_rng(297421).multinomial(6,[1/6]*6,size=5000)
draw=bdraw()
def paired(frame):
    """Rows here are already means per parent. Preserve correlations across spectra and arms."""
    q=frame.groupby(frame.index//8)
    x=q.sum().reindex(range(6),fill_value=0).to_numpy()
    n=q.count().reindex(range(6),fill_value=0).to_numpy()
    numer=draw@x;denom=draw@n
    vals=np.divide(numer,denom,out=np.full_like(numer,np.nan,dtype=float),where=denom>0)
    leave=x.sum(0)-x;left=n.sum(0)-n
    out0=np.divide(leave,left,out=np.full_like(leave,np.nan,dtype=float),where=left>0)
    lo,hi=np.nanquantile(vals,[.025,.975],axis=0)
    return pd.DataFrame(dict(mean=frame.mean(),low=lo,high=hi,positive=frame.gt(0).sum(),negative=frame.lt(0).sum(),
         parents=frame.count(),clusters=(n>0).sum(0),valid=(denom>0).sum(0),lom=np.nanmin(out0,axis=0),him=np.nanmax(out0,axis=0)))

def check_archive():
    proof=read(arc/'crsummary/OK.json')
    audit=read(arc/'crlines/OK.json')
    assert audit['prior']==sha(arc/'crsummary/OK.json')=='617cd7ec42c80b60774c0b3c624ba526e691eb942875f6e86f0077bd2530ae8c'
    assert proof['status']=='STOP' and proof['inference']==0 and proof['updates']==0
    before={}
    for panel,label in [('T','T'),('F','F'),('SL','SL'),('SR','SR'),('crsummary',''),('crlines','')]:
        base=(arc/'crscores'/panel if label else arc/panel)
        s=read(base/'OK.json')
        if label:assert sha(base/'OK.json')==proof['scores'][panel]
        for k,h in s['files'].items():assert sha(base/k)==h,(panel,k)
        before[panel]=sha(base/'OK.json')
    return before

def load():
    before=check_archive()
    taps=[];t=[];ctrl=[];meta={}
    for part in ['SL','SR']:
        h=art/part
        p=read(h/'OK.json')
        assert p['plan']=='41c87c780f07401514512352b3027d639bbf004f' and p['score']==before[part] and p['nfe']==p['updates']==0
        for k,u in p['code'].items():assert sha(root/k)==u
        for k,u in p['files'].items():assert sha(h/k)==u
        meta[part]=dict(file=sha(h/'OK.json'),designs=p['fit_designs'],matches=p['matched'],counts=p['rows'])
        t.append(read_tables(h,'tracks'));ctrl.append(read_tables(h,'controls'))
        for i in range(4):
            a=tab(h/f'swaps{i}.csv.gz')
            a['part']=part;a['piece']=i
            with np.load(h/f'vectors{i}.npz',allow_pickle=False) as vec, np.load(arc/'crscores'/part/f'matrices{i}.npz',allow_pickle=False) as old:
                rv=tab(arc/'crscores'/part/f'references{i}.csv.gz')
                ids=rv.set_index(keys).loc[a.set_index(keys).index,'vector_idx'].to_numpy()
                ref=old['ref'][ids].reshape(-1,3,4)
                v=vec['fit'];own=vec['isolated'];nb=vec['neighbor']
                idx=a.matrix_row.to_numpy()
                assert v.shape==(len(a)//4,6,3,4) and nb.shape==v[:,:4].shape
                assert np.array_equal(idx,np.repeat(np.arange(len(v)),4))
                r=v[idx,a.readout.map({n:i for i,n in enumerate(sources)}).to_numpy()]
                s1=lambda x:np.linalg.svd(x,compute_uv=False)[:,0]
                close('fit',s1(r)/s1(ref),a.res)
                q=(a.alpha.to_numpy()+2j*np.pi*(a.fd-a.fhat).to_numpy())[:,None,None]
                w=(a.alpha.to_numpy()+2j*np.pi*(a.fd+a.fhat).to_numpy())[:,None,None]
                d0=2*np.pi*a.fd*a.zeta/np.sqrt(1-a.zeta**2)
                true=ref/d0.to_numpy()[:,None,None]+ref.conj()/(d0+4j*np.pi*a.fd).to_numpy()[:,None,None]
                est=r/q+r.conj()/w
                close('pair',s1(est)/s1(true),a.pair)
                close('complex',norm(est-true,axis=(1,2))/norm(true,axis=(1,2)),a.cpx)
                close('self',norm(own[idx]-ref,axis=(1,2))/norm(ref,axis=(1,2)),a.self_norm)
                close('projection',a.filter(regex='_proj$').sum(axis=1),a.projection-1)
                for cell in ['freq','both','full']:
                    g=a[a.cell==cell];close('freq',g.fhat,g.fd)
                for cell in ['decay','both','full']:
                    g=a[a.cell==cell];close('decay',g.width,1)
                for cell in ['base','decay']:
                    g=a[a.cell==cell];close('holdfreq',g.fhat,g.f0)
                for cell in ['base','freq']:
                    g=a[a.cell==cell];close('holddecay',g.alpha,g.alpha0)
            taps.append(a)
    t=pd.concat(t,ignore_index=True);c=pd.concat(ctrl,ignore_index=True);a=pd.concat(taps,ignore_index=True)
    assert len(t)==4608*7 and len(c)==384*3
    assert not t.duplicated(keys+['method']).any() and not c.duplicated(['uid','mode','method']).any()
    assert a.groupby(keys+['readout']).size().eq(5).all() and not a.duplicated(keys+['cell','readout']).any()
    assert len(a)==20*t[t.method.eq('CC')].paired.sum()
    old=tab(arc/'crlines/matched_weak.csv')
    new=a[(a.cell=='base')&(a.weak==1)&(a.readout!='clean')].copy()
    new['method']=new.readout.map(dict(CC='CC',Wjoint='CC_W',raw='CC_raw'))
    cols=keys+['method'];prior=old.set_index(cols).loc[new.set_index(cols).index]
    for k,v in [('res','res_ratio'),('pair','pair_at_ref'),('width','width_ratio'),('mac','free_mac'),('cpx','pair_complex')]:
        close('old_'+k,new[k],prior[v])
    ill=a[(a.ill==1)|(a.rankloss>0)]
    a.groupby(['db','batch','cell']).agg(rows=('group','size'),defects=('rankloss','sum'),ill=('ill','sum'),
        max_cond=('cond','max'),min_s=('smin','min'),min_gap=('min_spacing','min')).to_csv(out/'rank.csv',float_format='%.12g')
    if len(ill):put('ill_rows',ill)
    save(dict(scores=before,swap=meta,rank_loss=int((a.rankloss>0).sum()),ill_rows=len(ill),
          max_condition=a.cond.max(),observations=len(t)//7,checks=deltas),'integrity')
    return a,t,c

"""Independent checks of paired table, all archived residues and two-draw arithmetic."""
from pathlib import Path
import json,hashlib,os
import numpy as np
import pandas as pd
from numpy.linalg import norm

root=Path(__file__).resolve().parent
source=root/'artifacts/crscores'
out=root/'artifacts/crsummary'
parts=['T','F','SL','SR']
arms=['CC','CC_W','CC_raw','Wjoint','W_CC','MC','MC_W','M_W']
sources=dict(CC='CC',CC_W='Wjoint',CC_raw='raw',Wjoint='Wjoint',W_CC='CC',MC='MC',MC_W='Wjoint',M_W='Wjoint')
sites={'T':6,'F':16,'S':48}
idx=['group','holdout']
rowkey=idx+['mode']
by=['panel','db','batch']
spl=by+['spectrum']
diffs={}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def tab(x):return pd.read_csv(x,low_memory=False)
def table(x,name):
    z=x if isinstance(x,pd.DataFrame) else pd.DataFrame(x)
    assert len(z)>0
    z.to_csv(out/(name+'.csv'),index=False,float_format='%.12g')
    return z
def native(x):
    if isinstance(x,(int,float,str,type(None))):return x
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,np.ndarray):return x.tolist()
    raise TypeError(type(x).__name__)
def write(name,x):
    (out/(name+'.json')).write_text(json.dumps(x,default=native,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
def check(name,a,b,lim=2.e-8):
    u,v=np.broadcast_arrays(np.asarray(a,dtype=float),np.asarray(b,dtype=float))
    assert np.array_equal(np.isnan(u),np.isnan(v)),(name,u.shape,v.shape)
    m=np.isfinite(u)
    assert (m|np.isnan(u)).all()
    e=float(np.max(abs(u[m]-v[m])/np.maximum(1.,abs(v[m])),initial=0.))
    assert e<=lim,(name,e)
    diffs[name]=max(diffs.get(name,0),e)
def singular(m):
    vec,s,_=np.linalg.svd(m,full_matrices=False)
    return vec[:,:,0],s[:,0]
def audit_arrays(h,i,r,m):
    order=r.set_index(rowkey).index
    assert order.is_unique and np.array_equal(np.arange(len(r)),r.vector_idx)
    a=3 if h.name!='F' else 12
    with np.load(h/f'matrices{i}.npz',allow_pickle=False) as pack:
        bank={k:pack[k] for k in pack.files}
    assert len(bank)==14 and all(x.shape==(len(r),12) for x in bank.values())
    ref=bank['ref']
    f0,s0=singular(ref.reshape(-1,a,12//a))
    assert min(s0)>0
    for method in arms:
        z=m[m.method==method].set_index(rowkey).loc[order]
        check('s1',s0,z.ref_amp)
        for kind,key in [('free',method),('fixed',sources[method])]:
            y=bank[kind+'_'+key]
            shape,v=singular(y.reshape(-1,a,12//a))
            ok=z.matched.to_numpy()==1 if kind=='free' else np.ones(len(z),bool)
            assert not y[~ok].any()
            mac=abs(np.sum(f0.conj()*shape,axis=1))**2
            amp=v/s0-1
            signed=(y*ref.conj()).real.sum(1)/norm(ref,axis=1)**2
            rel=norm(y-ref,axis=1)/norm(ref,axis=1)
            check(kind+'_mac',mac[ok],z[kind+'_mac'].to_numpy()[ok])
            check(kind+'_bias',amp[ok],z[kind+'_bias'].to_numpy()[ok])
            check(kind+'_projection',signed[ok],z[kind+'_projection'].to_numpy()[ok])
            check(kind+'_matrix',rel[ok],z[kind+'_matrix'].to_numpy()[ok])
            if kind=='free':
                check('charge_miss',abs(amp),z.missed1)
                check('joint',ok&(mac>=.80),z.joint,0)
                check('same_item',r[method+'_joint'],z.joint,0)
                check('same_pick',r[method+'_j'],z.j,0)
    # Per-reference matrix decomposition, not an estimate of population bias.
    c=['panel','uid','site','db','spectrum','holdout','mode']
    old,new=[r[r.batch==v].set_index(c).sort_index() for v in ['O','V']]
    j,k=old.vector_idx.to_numpy(),new.vector_idx.to_numpy()
    assert old.index.equals(new.index) and np.array_equal(ref[j],ref[k])
    den=norm(ref[j],axis=1)**2
    add=[]
    for key,y in bank.items():
        if key=='ref':continue
        x,u=y[j],y[k]
        b=norm((x+u)*.5-ref[j],axis=1)**2/den
        d=norm((x-u)*.5,axis=1)**2/den
        e=(norm(x-ref[j],axis=1)**2+norm(u-ref[j],axis=1)**2)/2/den
        check('decomposition',b+d,e,5.e-13)
        add.append(old[['weak','near']].reset_index().assign(arm=key,midpoint2=b,spread2=d,error2=e))
    return pd.concat(add,ignore_index=True)
def fetch():
    saved={};D={k:[] for k in ['inputs','scores','references','modes','pairs','variance']}
    sigs=set();srcrun=set()
    for pt in parts:
        h=source/pt
        s=read(h/'OK.json');b=read(h/'bank_OK.json')
        assert s['bank']==sha(h/'bank_OK.json') and s['stage']=='score_'+pt and b['stage']==pt
        for t,prefix in [(s,''),(b,'bank_')]:
            assert t['preregistered']=='e54afc0bf7888161342f29191f5d118be7d7563a' and t['updates']==0
            sigs.add((t['teacher'],t['heads']))
            for f,id0 in t['files'].items():assert sha(h/(prefix+f))==id0
            for f,id0 in t['code'].items():assert sha(root/f)==id0
            head,run,p=(h/(prefix+'source.txt')).read_text().split()
            assert p==pt
            if prefix:assert run=='51797231704' and head=='553484bf65980b93560da4819711d0b5660d0546'
            else:srcrun.add((head,run))
        saved[pt]=dict(score=sha(h/'OK.json'),bank=s['bank'],nfe=b['nfe'],old=s['prior'],reuse=b['reuse'],
                    rows=s['scores'],references=s['references'],bank_seconds=b['seconds'],score_seconds=s['seconds'])
        D['inputs'].append(tab(h/'bank_inputs.csv.gz'))
        for i in range(4):
            chunk={key:tab(h/f'{key}{i}.csv.gz') for key in ('modes','references','scores','pairs')}
            D['variance'].append(audit_arrays(h,i,chunk['references'],chunk['modes']))
            for key,q in chunk.items():D[key].append(q)
    assert len(sigs)==len(srcrun)==1
    data={k:pd.concat(v,ignore_index=True) for k,v in D.items()}
    y,s,m,r,l=[data[k] for k in ['inputs','scores','modes','references','pairs']]
    assert len(y)==y.observation.nunique()==6048 and y.nfe.sum()==167616 and y.reused.sum()==360
    assert len(l)==1368 and len(s)==len(l)*13 and len(m)==len(r)*8
    assert len(r)==s[s.method=='CC'].R.sum() and not r.duplicated(rowkey).any()
    assert not l.duplicated(idx).any() and not s.duplicated(idx+['method']).any()
    assert s.groupby(idx).size().eq(13).all() and s.groupby(idx+['nominate']).pole_digest.nunique().eq(1).all()
    assert y.noise.nunique()==2016 and y.groupby(['panel','uid','db','spectrum','drive','hit']).CSD.nunique().eq(1).all()
    assert y.groupby('noise').batch.nunique().max()==1 and y.groupby('noise').size().eq(3).all()
    # Nine methods, three spectra, three held-out hammer rotations per setup.
    for pt in ['T','F']:
        reproduced=s[(s.panel==pt)&(s.batch=='O')&(s.db==5)&s.method.isin(
             ['CC','MC','MI','MU','Wjoint','M','M_W','M_raw','raw'])]
        assert len(reproduced)==sites[pt]*3*3*9==saved[pt]['old']['rows']
        assert (reproduced.groupby('spectrum').size()==sites[pt]*3*9).all()
    assert sum(q['old'].get('rows',0) for q in saved.values())==1782
    check('f1',2*s.J/(s.P+s.R),s.f1)
    check('frequency',2*s.paired/(s.P+s.R),s.freq_f1)
    for name,base in [('CC_W','CC'),('CC_raw','CC'),('W_CC','Wjoint'),('MC_W','MC'),('M_W','M')]:
        for col in ['R','P','paired','df','dz','freq_f1']:
            check('paired_'+col,s[s.method==name][col],s[s.method==base][col],0)
        check('fixed_identity',s[s.method==name].fixed_abs,s[s.method==sources[name]].fixed_abs,0)
    check('f1_turnover',l.df1,2*(l.won-l.lost)/(l.P+l.R))
    check('CC_match',r.CC_j,r.CC_W_j,0)
    k=idx+['method']
    q=m.groupby(k).agg(R=('fd','size'),paired=('matched','sum'),J=('joint','sum'),all_free_missed1=('missed1','mean'))
    g=m[m.panel.ne('S')|m.weak.eq(1)].groupby(k).agg(fixed_abs=('fixed_abs','mean'),free_abs=('free_abs','mean'),free_missed1=('missed1','mean'))
    u=q.join(g);check('rollup',u,s.set_index(k).loc[u.index,u.columns])
    a=r[r.panel=='S']
    assert a.groupby(['batch','db','spectrum']).weak.sum().eq(14).all()
    assert a.groupby(['batch','db','spectrum']).near.sum().eq(48).all()
    assert a[a.weak==1].uid.nunique()==12
    diag=dict(sources=saved,networks=next(iter(sigs)),score_source=next(iter(srcrun)),errors=diffs,
              inputs=len(y),nfe=int(y.nfe.sum()),reuse=int(y.reused.sum()),updates=0,
              total_tables=len(l),scores=len(s),reference_rows=len(r),mode_rows=len(m),innovations=int(y.noise.nunique()))
    write('verification',diag)
    print('verified',diag,flush=True)
    return data

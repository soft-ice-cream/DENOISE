"""Link frozen weak joint flips to fixed-pole projections and audit catalog surplus.
All joins are within a structure and use the stored frequency tolerances. No new signal or inference.
"""
from pathlib import Path
from collections import defaultdict
import hashlib,json,os
import pandas as pd
import numpy as np
A=Path(__file__).resolve().parent
T=A/'artifacts'
OUT=T/'mfmatch'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(n,t):
    assert len(t) and not np.isinf(t.select_dtypes(include='number').to_numpy()).any()
    t.to_csv(OUT/(n+'.csv'),index=False,float_format='%.12g')
def pair(x,y,tol):
    # One-dimensional maximum-cardinality matching under a fixed interval constraint.
    # Sorted two-pointer pairing is exact by exchanging the two leftmost feasible partners.
    x=sorted(x);y=sorted(y);i=j=matches=0
    while i<len(x) and j<len(y):
        if x[i]<y[j]-tol:i+=1
        elif y[j]<x[i]-tol:j+=1
        else:i+=1;j+=1;matches+=1
    return matches
def main():
    prior=T/'mfexplain'
    hashes=json.loads((prior/'OK.json').read_text())
    assert sha(T/'mfstats/OK.json')==hashes['stats']
    for k,v in hashes['files'].items():assert sha(prior/k)==v
    h=json.loads((T/'mfstats/OK.json').read_text())['inputs']
    ids=['Q'+str(i) for i in range(6)]+['T','F']
    shots=['panel','uid','spectrum','holdout','method','batch']
    cols=['panel','uid','spectrum','holdout','mode']
    methods=['A0','A1','B0','B1','Wjoint','CC','raw','MC']
    units=[];geom=[];sources=[]
    for part in ids:
        d=T/part
        assert sha(d/'OK.json')==h[part]
        ha=json.loads((d/'OK.json').read_text())['files']
        for k in range(4):
            def read(name):
                f=d/f'{name}{k}.csv.gz'
                assert sha(f)==ha[f.name]
                r=pd.read_csv(f,low_memory=False)
                if name=='systems':return r
                return r[(r.db==5)&r.spectrum.ne('W')&r.method.isin(methods)]
            if part.startswith('Q'):
                f=read('geometry')
                geom.append(f[f.weak.eq(1)&f.target.eq('reference')])
            else:
                sources.append(read('systems')[['panel','uid','site']])
            modes=read('modes')
            poles=read('poles')
            if not len(modes):continue
            pp=poles.groupby(shots,sort=False).indices
            ss=read('scores').set_index(shots)
            for key,ms in modes.groupby(shots,sort=False):
                pn,i,sp,fold,m,b=key
                tol=.5 if pn=='F' else 8.
                pole=poles.iloc[pp.get(key,[])]
                score=ss.loc[key]
                assert len(pole)==int(score.P) and len(ms)==int(score.R)
                assert set(ms.j.dropna()).issubset(set(pole.candidate))
                spare=pole[~pole.candidate.isin(ms.j.dropna())]
                assert len(spare)==int(score.unmatched) and len(spare)+int(score.rejected)==int(score['false'])
                freq=spare.fd.to_numpy()
                near=np.min(abs(freq[:,None]-ms.fd.to_numpy()[None,:]),axis=1)<=tol
                units.append(dict(zip(shots,key),P=len(pole),R=len(ms),J=score.J,unmatched=len(spare),rejected=score.rejected,
                                  near=sum(near),away=sum(~near),freq=freq,distant=freq[~near]))
    t=pd.DataFrame(units)
    ix=shots[:-1]
    O,V=[t[t.batch==b].set_index(ix).sort_index() for b in 'OV']
    assert O.index.equals(V.index) and O.index.is_unique
    result=(O[['P','R','J','unmatched','rejected','near','away']]+V[['P','R','J','unmatched','rejected','near','away']])/2
    for c,n in [('freq','unmatched'),('distant','away')]:
        result[c+'_both']=[pair(x,y,.5 if k[0]=='F' else 8.) for k,x,y in zip(O.index,O[c],V[c],strict=True)]
        result[c+'_one']=result[n]-result[c+'_both']
        assert (result[c+'_one']>=0).all()
    result=result.reset_index()
    assert len(result)==(96+22*3)*3*len(methods)
    u=pd.concat(sources).drop_duplicates()
    assert len(u)==22
    save('catalog',result.merge(u,how='left',on=['panel','uid'],validate='many_to_one'))
    tmp=result.copy()
    tmp['method']=tmp.method.str.replace(r'[01]$','',regex=True)
    tmp=tmp.drop(columns=['uid','holdout'])
    both=tmp.copy();both['spectrum']='Color'
    summ=pd.concat([tmp,both]).groupby(['panel','spectrum','method']).mean(numeric_only=True).reset_index()
    save('catalog_summary',summ)
    save('field_names',u)
    y=pd.read_csv(prior/'weak_transitions.csv')
    g=pd.concat(geom)
    for arm in ('A','B'):
        sel=g[g.method.str.startswith(arm)].copy()
        sel['seed']=sel.method.str[-1].astype(int)
        base=cols+['seed']
        sel=sel[base+['proj_o','proj_v','E','Sperp','Cpar']]
        sel=sel.rename(columns={k:arm+'_'+k for k in sel if k not in base})
        y=y.merge(sel,on=base,how='left',validate='many_to_one')
        y[arm+'_proj']=np.where(y.batch.eq('O'),y[arm+'_proj_o'],y[arm+'_proj_v'])
        y[arm+'_abs']=(y[arm+'_proj']-1).abs()
        assert y[arm+'_proj'].notna().all()
    assert len(y)==420 and y.loss.sum()==82
    y['closer']=y.B_abs.lt(y.A_abs).astype(int)
    y['higher']=y.B_proj.gt(y.A_proj).astype(int)
    y['flip']=np.select([y.loss,y.win,y.A.eq(1)],['loss','win','both'],default='neither')
    subset=y[y.loss&y.B_status.eq('short')].copy();subset['flip']='loss_short'
    assert len(subset)==69
    save('weak_joined',y)
    tmp=pd.concat([y,subset]);al=tmp.copy();al['spectrum']='Color'
    tmp=pd.concat([tmp,al]);al=tmp[tmp.flip.ne('loss_short')].copy();al['flip']='all'
    by=pd.concat([tmp,al]).groupby(['spectrum','flip'])
    summ=by[['A_proj','B_proj','A_abs','B_abs','A_E','B_E','A_Sperp','B_Sperp','A_Cpar','B_Cpar']].mean()
    summ[['closer','higher']]=by[['closer','higher']].sum();summ['rows']=by.size();summ['parents']=by.uid.nunique()
    save('weak_summary',summ.reset_index())
    print(summ.loc['Color'].to_string())
    meta=dict(head=os.environ['GITHUB_SHA'],updates=0,teacher_forwards=0,source=sha(prior/'OK.json'),
              code={'mfmatch.py':sha(A/'mfmatch.py')},files={p.name:sha(p) for p in OUT.iterdir() if p.name not in ('OK.json','console.log')})
    (OUT/'OK.json').write_text(json.dumps(meta,indent=2)+'\n')
if __name__=='__main__':main()

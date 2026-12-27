"""Probe30 only. Read fingerprints and stored candidates, no signal reconstruction."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

SC = Path('../sc_joint_ema')
OLD = Path('../mc_pole_support')
PRIOR = Path('../sc_reference_audit')
D = Path('results')
MODELS = ('Ws','ST0','ST1')
SPECTRA = ('Mx','X','R')
TOL = 8.
def read(p):
    return json.loads(p.read_text())

def csv(d,name):
    return pd.read_csv(d/(name+'.csv.gz'),low_memory=False)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(k,x,compress=False):
    pd.DataFrame(x).to_csv(D/(k+'.csv'+('.gz' if compress else '')),index=False,
        float_format='%.17g',compression=dict(method='gzip',mtime=0) if compress else None)

def inputs():
    identity={}
    def check(p,h=None):
        value=sha(p)
        assert h is None or value==h,p
        identity[str(p)]=value
    for p in (SC/'MANIFEST.json',OLD/'MANIFEST.json',PRIOR/'SEAL.json'):
        check(p)
    sc=read(SC/'MANIFEST.json')
    old=read(OLD/'MANIFEST.json')
    check(SC/'INPUTS.json',sc['code']['INPUTS.json'])
    cfg=read(SC/'INPUTS.json')
    assert (cfg['bootstrap'],cfg['head_seeds'],cfg['step'])==([298021,4000],[294101,294102],512)
    for k in ['results/flows.csv.gz','results/folds.csv.gz']:
        check(PRIOR/k,read(PRIOR/'SEAL.json')['files'][k])
    for i in range(12):
        part=f'Q{i:02d}'
        for folder,h in [(SC,sc['blocks'][part]['sha256']),(OLD,old['blocks'][part])]:
            d=folder/'artifacts'/part
            check(d/'OK.json',h)
            files=read(d/'OK.json')['files']
            for uid in range((80700+i)*8,(80701+i)*8):
                for name in (['calls.csv.gz','scores.csv.gz','poles.csv.gz','reference.csv.gz',
                               'vectors.npz'] if folder==SC else ['complex.npz']):
                    k=f'{uid}/{name}'
                    check(d/k,files[k])
    (D/'inputs.json').write_text(json.dumps(identity,sort_keys=True,indent=2)+'\n')

def pair(a,b):
    cost=np.abs(np.subtract.outer(a,b))
    return {int(i):int(j) for i,j in zip(*linear_sum_assignment(np.where(cost<=TOL,cost,1e6)))
            if cost[i,j]<=TOL}

def inverse(mapping):
    return {v:k for k,v in mapping.items()}

def fingerprint(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

def by_key(data,key):
    assert not data.duplicated(key).any()
    return {getattr(r,key):r for r in data.itertuples(index=False)}

def edges(A,B,tag,label,rows,links):
    # Match all roots, including those with raw or truth partners.
    a,b=A.freq,B.freq
    fw=pair(a,b)
    rev=inverse(pair(b,a))
    def shared(p):
        return {i:j for i,j in p.items() if i in A.extra and j in B.extra}
    f,r=shared(fw),shared(rev)
    near=np.abs(np.subtract.outer(a,b))<=TOL
    rows.append(dict(tag,label=label,left=A.key,right=B.key,leftTotal=len(a),rightTotal=len(b),
        leftExtra=len(A.extra),rightExtra=len(B.extra),common=len(f),reverseCommon=len(r),
        leftMultiple=sum(near.sum(1)>1),rightMultiple=sum(near.sum(0)>1),
        changed=int(fw!=rev),changedExtra=int(f!=r),lostLinks=len(fw.items()-rev.items()),
        empty='both' if not A.extra and not B.extra else 'left' if not A.extra else 'right' if not B.extra else 'none'))
    for i,j in fw.items():
        links.append(dict(tag,label=label,left=A.key,right=B.key,i=i,j=j,hzL=a[i],hzR=b[j],
                     extraL=int(i in A.extra),extraR=int(j in B.extra),shared=int(i in f),
                     competing=int(near[i,:].sum()>1 or near[:,j].sum()>1),reverseSame=int(rev.get(i)==j)))
    return f,r

def one_batch(c,h,scores,poles,refs,bank,truth):
    key=f'{c.case}_{h}_'
    tp,tv=truth[key+'truth_p'],truth[key+'truth_v']
    raw=bank[key+'raw_p'][:,0]
    ident=dict(case=int(c.case),Y=c.Y,raw=c.raw,S=c.S,truthP=fingerprint(tp),truthV=fingerprint(tv),
               refCount=len(tp))
    ends={}
    for m in ('raw',*MODELS):
        t=(c.case,h,m)
        score=scores[t]
        assert (score.uid,score.spectrum,score.batch,score.R)==(c.uid,c.spectrum,c.batch,len(tp))
        p=poles.get(t,[])
        r=refs[t].sort_values('ref')
        param=bank[key+m+'_p']
        freq=param[:,0]
        assert len(p)==len(freq)==score.P
        assert list(r.ref)==list(range(len(tp))) and np.allclose(r.hz,tp[:,0],rtol=0,atol=1e-8)
        rel=pair(tp[:,0],freq)
        old=pair(raw,freq)
        assert rel=={i:int(j) for i,j in zip(r.ref,r.j) if pd.notna(j)}
        assert rel=={int(x.ref):x.j for x in p if pd.notna(x.ref)}
        new=set(range(len(p)))-set(old.values())
        free=set(range(len(p)))-set(rel.values())
        extra=free&new
        assert {x.j for x in p if x.new}==new
        assert [x.j for x in p]==list(range(len(p)))
        assert np.allclose([x.hz for x in p],freq,rtol=0,atol=1e-8)
        assert (score.add,score.extra,score.unmatched,score.paired)==(len(new),len(extra),len(free),len(rel))
        assert score.J==score.R==r.hit.sum()==sum(x.hit for x in p)
        ident[m+'Params']=fingerprint(param)
        ident[m+'H']=score.Hhash
        ident[m+'Out']=getattr(c,m)
        ident[m+'Extra']=len(extra)
        ident[m+'Free']=len(free)
        ident[m+'Meta']=hashlib.sha256(repr([(x.j,x.order,x.chain,x.length,x.ref,x.hit) for x in p]).encode()).hexdigest()
        rf=hashlib.sha256(r[['ref','hz','weak','near']].to_csv(index=False).encode()).hexdigest()
        if m=='raw':ident['reference']=rf
        assert ident['reference']==rf
        ends[m]=SimpleNamespace(key=m+c.batch,freq=freq,extra=extra)
    return ident,ends

def combine(tag,ids):
    reasons=[]
    a,b=ids['O'],ids['V']
    for k in ['Y','raw','rawParams','rawMeta','rawH','reference','truthP','truthV','refCount']:
        if pd.isna(a[k]) or pd.isna(b[k]) or a[k]!=b[k]:reasons.append(k)
    if any(x['raw']!=x['Y'] for x in ids.values()):reasons.append('observation')
    state='missing' if any(pd.isna(x['S']) for x in ids.values()) else 'equal' if a['S']==b['S'] else 'changed'
    if state=='missing':reasons.append('S')
    for m in MODELS:
        for suffix in ['Out','Params','Meta','H']:
            k=m+suffix
            if pd.isna(a[k]) or pd.isna(b[k]) or (state=='equal' and a[k]!=b[k]):reasons.append(k)
    return dict(tag,calibration=state,valid=int(not reasons),reason='|'.join(reasons),
                caseO=a['case'],caseV=b['case'],truths=a['refCount'])

def analyze(tag,ends,out):
    def match(a,b,name):
        return edges(a,b,tag,name,out['pairs'],out['links'])
    within={m:match(ends['O'][m],ends['V'][m],m+'-OV') for m in MODELS}
    for st in MODELS[1:]:
        across={b:match(ends[b]['Ws'],ends[b][st],st+'-Ws-'+b) for b in 'OV'}
        for i,j in within[st][0].items():
            left=i in across['O'][0].values()
            right=j in across['V'][0].values()
            out['repeat'].append(dict(tag,model=st,jO=i,jV=j,hzO=ends['O'][st].freq[i],
                hzV=ends['V'][st].freq[j],wsO=int(left),wsV=int(right),exclusive=int(not left and not right)))
        for b,other in [('O','V'),('V','O')]:
            for m,alt in [(st,'Ws'),('Ws',st)]:
                A,B,C=ends[b][m],ends[other][m],ends[b][alt]
                tr=dict(tag,model=m,batch=b,compare=alt)
                z=dict(tr,D=len(A.extra),toBatch=len(B.extra),toMethod=len(C.extra),
                       available=int(bool(B.extra and C.extra)),n00=0,n10=0,n01=0,n11=0,revR=0,revC=0)
                ab,abr=[x if b=='O' else inverse(x) for x in within[m]]
                ac,acr=[x if m=='Ws' else inverse(x) for x in across[b]]
                for i in sorted(A.extra):
                    cell='n'+str(int(i in ab))+str(int(i in ac))
                    z[cell]+=1
                    z['revR']+=int(i in abr)
                    z['revC']+=int(i in acr)
                    out['roots'].append(dict(tr,j=i,hz=A.freq[i],cell=cell,batchJ=ab.get(i),methodJ=ac.get(i),
                        batchHz=B.freq[ab[i]] if i in ab else None,methodHz=C.freq[ac[i]] if i in ac else None,
                        batchJreverse=abr.get(i),methodJreverse=acr.get(i)))
                assert z['D']==sum(z[k] for k in ['n00','n01','n10','n11'])
                out['counts'].append(z)

def process(uid,out):
    cluster=uid//8
    block=f'Q{cluster-80700:02d}'
    d=SC/'artifacts'/block/str(uid)
    def subset(name):
        a=csv(d,name)
        return a[(a.kind=='Probe')&(a.panel=='Q')&(a.db==30)&(a.cal=='L16')&(a.uid==uid)]
    c=subset('calls')
    s=subset('scores')
    s=s[(s.archive==0)&(s.gate==3)&s.method.isin(('raw',*MODELS))]
    assert len(s)==24 and len(c)==6 and c.case.is_unique
    idx=['case','holdout','method']
    assert not s.duplicated(idx).any()
    scores={(x.case,x.holdout,x.method):x for x in s.itertuples()}
    def groups(name,extra):
        a=csv(d,name)
        assert not a.duplicated(idx+[extra]).any()
        return a.groupby(idx)
    poles={k:list(a.sort_values('j').itertuples()) for k,a in groups('poles','j')}
    refs=dict(iter(groups('reference','ref')))
    h,=s.holdout.unique()
    with np.load(d/'vectors.npz') as bank,np.load(OLD/'artifacts'/block/str(uid)/'complex.npz') as truth:
        for w in SPECTRA:
            rows=by_key(c[c.spectrum==w],'batch')
            assert set(rows)=={'O','V'}
            tag=dict(uid=uid,cluster=cluster,spectrum=w,holdout=h)
            ids,ends={},{}
            for b,row in rows.items():
                assert row.cluster==cluster
                ids[b],ends[b]=one_batch(row,h,scores,poles,refs,bank,truth)
                out['calls'].append(dict(tag,batch=b,**ids[b]))
            pair_tag=combine(tag,ids)
            out['identity'].append(pair_tag)
            analyze(pair_tag,ends,out)

def main():
    D.mkdir()
    inputs()
    out={k:[] for k in ['calls','identity','pairs','links','repeat','roots','counts']}
    for uid in range(645600,645696):
        process(uid,out)
    for name,x in out.items():save(name,x,name in ['calls','links','roots','counts'])
    g=pd.DataFrame(out['identity'])
    save('exceptions',g[g.valid==0])
    save('support',g.groupby(['spectrum','cluster','calibration']).agg(groups=('uid','size'),
         eligible=('valid','sum')).reset_index())
    x=pd.DataFrame(out['pairs'])
    assert len(g)==288 and len(x)==2016
    ov=x[x.label.str.endswith('-OV')]
    same=x[~x.label.str.endswith('-OV')]
    assert len(ov)==864 and len(same)==1152
    assert (same.leftExtra.sum(),same.rightExtra.sum(),same.common.sum())==(1168,1194,90)
    assert same.groupby('spectrum').common.sum().to_dict()=={'Mx':15,'X':40,'R':35}
    save('pair_summary',x.groupby(['spectrum','label','valid','empty']).agg(
        groups=('uid','size'),left=('leftExtra','sum'),right=('rightExtra','sum'),
        shared=('common','sum'),changed=('changed','sum'),changedExtra=('changedExtra','sum'),
        multipleL=('leftMultiple','sum'),multipleR=('rightMultiple','sum')).reset_index())
    print('::notice::OV checks',g.groupby(['valid','calibration']).size().to_dict(),len(same),len(ov),
          int(x.changedExtra.sum()),len(out['repeat']),flush=True)

if __name__=='__main__':main()

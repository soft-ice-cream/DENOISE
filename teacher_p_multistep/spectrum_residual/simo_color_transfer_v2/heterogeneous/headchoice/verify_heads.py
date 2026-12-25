"""Independent table identities and counts. No call to teacher, adapters, evaluation or source downloads."""
from sealed import *
from scoring import union
from collections import Counter

def certify():
    destination=result/'hcseal'
    paths=['hcinputs','hcdev','hchold','hcstat','hcplots']
    checks={};codes={};records={}
    for label in paths:
        path=result/label
        obj=verify(path)
        assert sorted(obj['files'])==sorted(x.name for x in path.iterdir() if x.name not in ['OK.json','console.log'])
        k,w,a=(path/'source.txt').read_text().strip().split()
        assert k==a
        records[label]=dict(nfe=obj['nfe'],input=k,run=w,files=len(obj['files']),bytes=sum((path/f).stat().st_size for f in obj['files']),ok=sha(path/'OK.json'))
        checks[label]=obj
        codes.update(obj['code'])
    assert sum(u['nfe'] for u in records.values())==66816
    assert checks['hcdev']['inputs']==checks['hchold']['inputs']==records['hcinputs']['ok']
    assert checks['hcplots']['stats']==records['hcstat']['ok']
    for k,h in checks['hcstat']['inputs'].items():assert records[k]['ok']==h
    assert audit()==get(result/'hcinputs/sources.json')
    old=result/'hcinputs'
    x=load(old,'inputs')
    assert not x.duplicated(['group','drive','hit']).any() and x.nfe.sum()==66816
    actual=x.groupby('matched_arm').size().to_dict()
    assert actual==dict(replay=1320,scale=192,new=120)
    w=x[x.spectrum=='W']
    assert all((w[a]==w[b]).all() for a,b in [('CC','MC'),('IC','MI'),('M','MU')])
    assert (w[w.matched_arm=='scale'].observation==w[w.matched_arm=='scale'].base).all()
    assert not set(x[x.batch=='H'].noise)&set(x[x.batch!='H'].noise)
    assert x[x.batch=='H'].noise.nunique()==120
    by=['panel','uid','drive','hit','db']
    for a in ['N0','N5','H']:
        u=x[x.batch==a].set_index(by)
        v=x[(x.batch=='J')&(x.spectrum=='W')].set_index(by).loc[u.index]
        assert (u.base==v.base).all() and (u.CSD==v.CSD).all()
    replay=x[x.matched_arm=='replay']
    y=replay.groupby('panel')[[m+'_byte_equal' for m in ('MC','MI','MU','M')]].sum().join(replay.groupby('panel').size().rename('n'))
    csvfile(destination,'model_identity',y.reset_index())
    manifest=pd.read_csv(old/'manifest.csv')
    assert manifest['bytes'].sum()==checks['hcinputs']['cache_bytes']
    parts=[]
    for label in paths[1:3]:
        dd=result/label
        scores=union(dd,'scores')
        refs=union(dd,'reference')
        trans=union(dd,'transitions')
        keys=['group','holdout']
        assert (scores.batch.eq('H')==(label=='hchold')).all()
        ss=scores.set_index(keys+['method'])
        assert ss.index.is_unique and not scores.deficiency.any()
        assert abs(2*ss.J/(ss.R+ss.P)-ss.f1).max()<2e-11
        assert abs(ss['J']+ss['rejected']+ss['unmatched']-ss['P']).max()==0
        assert not trans.duplicated(keys).any()
        assert set(scores.group)==set(manifest[manifest.batch.eq('H')==(label=='hchold')].group)
        u=refs.groupby(keys)
        for m in ['MI','MC']:
            k=ss.xs(m,level='method')
            assert (k.R==u.size().loc[k.index]).all()
            assert (k.P==trans.set_index(keys).loc[k.index,m.lower()]).all()
            assert (k.J==u[m+'_joint'].sum().loc[k.index]).all()
        for _,t in scores.groupby(keys):
            assert t.R.nunique()==1
        z=scores[scores.batch.isin(['J','L','N','H'])&(scores.spectrum=='W')&(scores.db==5)].copy()
        assert all(z.groupby(['panel','method','uid']).size()==(9 if label=='hcdev' else 3))
        m=z.groupby(['panel','method']).f1.mean().unstack('method')
        ax=['S','D','A25','A50','A75'] if label=='hcdev' else [prior]
        marg={method:min(m.at['T',method]-m.at['T','raw'],m.at['F',method]-m.at['F','raw'],
              m.at['F',method]-m.at['F','MC']-2/3*max(0.,m.at['F','MI']-m.at['F','MC'])) for method in ax}
        g=get(dd/('lock.json' if label=='hcdev' else 'recheck.json'))
        prior=g['top']
        assert prior==max(marg,key=marg.get)
        assert g['passed']==(marg[prior]>=0) and all(abs(item['minimum']-marg[item['method']])<1e-10 for item in g['alternatives'])
        parts.append(dict(stage=label,rows=len(scores),tables=len(trans),winner=prior,passing=g['passed'],margin=marg[prior]))
    assert checks['hchold']['lock']==sha(result/'hcdev/lock.json')
    assert checks['hcstat']['branch']==('A' if all(q['passing'] for q in parts) else 'B')
    f0=union(result/'hcdev','scores')
    colored=f0[f0['spectrum'].isin(['Mx','X','R'])].groupby(['panel','method']).f1.mean().unstack()
    assert (colored.CC>=colored.raw).all()==checks['hcstat']['gate']
    change={'inputs':actual,'stages':records,'decisions':parts,'branch':checks['hcstat']['branch'],
        'cc_pass':checks['hcstat']['gate'],'T0_updated':False,'weights_sha256':teacher,'correction_sha256':heads,'programs':codes}
    save(destination/'verified.json',change)
    print('Independent checks passed',change)
    finish(destination,['verify_heads.py'],nfe=0,stages=records)
if __name__=='__main__':certify()

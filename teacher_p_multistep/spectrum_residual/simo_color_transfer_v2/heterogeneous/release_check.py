"""Release ledger and small cross-panel table. No model, new signal, model fitting or selection."""
from check_series import H,S,digest,load,rows,write,save,check,pick
from pathlib import Path
import sys,math
import numpy as np
root=H.parents[4]

def table(d):
    prev=rows(H/'summarycheck/scores.csv')
    ft=[];deltas=[]
    for key,file,n in [('Y','mixstats/focus.csv',768),('K','combine/focus.csv',512),
        ('V','splitstats/focus.csv',384),('Z','zstats/focus.csv',16),('I','imetrics/focus.csv',72),
        ('J','combine/field_small.csv',72),('L','splitstats/field_small.csv',72)]:
        sim=key in 'YKV';field='test' if key=='Z' else 'case'
        source=rows(H/file);arms=sorted(set(t['method'] for t in source))
        for spec,db in [('W','both'),('Mx','both'),('X','both'),('R','both'),('color','both'),('color','0'),('color','5')]:
            scores={}
            for m in arms:
                if sim:
                    g='pooled' if spec=='color' and db=='both' else (spec+db if db!='both' else spec)
                    t=pick(source,method=m,group=g)
                    score=float(t['shape_f1']);reps=int(t['events']);a=float(t['extras'])
                else:
                    t=pick(source,ref='other',spectrum=spec,db=db,method=m,**{field:'all'})
                    reported=int(t['reports' if key=='Z' else 'reported'])
                    score=2*int(t['joint'])/(int(t['refs'])+reported);a=float(t['extra'])
                    reps=int(t['events' if key=='Z' else 'n'])
                    assert abs(score-float(t['joint_f1']))<1e-12
                    assert abs(a-(reported-int(t['hits' if key=='Z' else 'match']))/reps)<1e-12
                assert reps==n*(2 if db=='both' else 1)*(3 if spec=='color' else 1)
                row=dict(panel=key,mechanics='simulation' if sim else ('ETH' if key=='Z' else 'IPPT'),
                    trial=('parent' if sim else 'impact'),units=n,records=reps,
                    reference='true modes' if sim else 'other impacts',group=spec,db=db,method=m,
                    joint_f1=score,frequency_f1=float(t['f1']),extra=a,rel_frf=float(t['frf']),
                    output_snr_sim=t.get('snr',''),wave_gain_measured=t.get('wave_gain',''),
                    weak_recall=t.get('weak',''),weak_joint=t.get('weak_joint',''),strong_recall=t.get('strong',''),
                    close_both=t.get('pairs',''),from_csv=file)
                assert all(math.isfinite(v) for v in row.values() if isinstance(v,float))
                if spec in ['color','W'] and db=='both' and key in 'YKZIJ' and m in ['M','MU','raw','Wjoint','eM']:
                    old=pick(prev,panel=key,spectrum=spec,method=m)
                    assert abs(score-float(old['joint']))<1.e-12
                    assert abs(a-float(old['extra']))<1.e-12
                ft.append(row);scores[m]=score
            delta=lambda m,b:scores[m]-scores[b] if m in scores else ''
            if spec=='W':assert scores['MU']==scores['M']
            deltas.append(dict(panel=key,group=spec,db=db,raw=scores['raw'],MU=scores['MU'],M=scores['M'],
                Wjoint=scores['Wjoint'],M_minus_raw=delta('M','raw'),M_minus_MU=delta('M','MU'),
                M_minus_Wjoint=delta('M','Wjoint'),Mix_minus_M=delta('Mix','M'),
                Auto_minus_M=delta('Auto','M'),eM_minus_M=delta('eM','M')))
    assert len(deltas)==49
    write(d/'scores.csv',ft);write(d/'comparisons.csv',deltas)
    return len(ft)

def count(d):
    # Inspect every prior immutable OK file, including all sidecar digests.
    bill=check(d)
    assert bill['completed_samples']==load(H/'summarycheck/audit.json')['completed_samples']
    h=lambda f:load(H/f/'OK.json')
    aux=h('auxcheck');sl=h('splitstats')
    assert aux['source']==digest(H/'splitstats/OK.json')
    assert aux['code']==digest(H.parent/'auxiliary_fixed.py') and aux['design']==digest(H.parent/'AUXILIARY.md')
    assert aux['reps']==16 and len(rows(H/'auxcheck/seeds.csv'))==960
    assert sl['script']==digest(H.parent/'split_summary.py') and sl['review']==digest(H.parent/'split_review.py')
    assert sl['protocol']==digest(H.parent/'SPLIT.md')
    seed={}
    for k,chk in sl['sources'].items():
        assert digest(H/k/'OK.json')==chk
        x=h(k)
        assert x['teacher']==aux['teacher']==h('directions')['teacher'] and x['bs']==aux['bs']==h('directions')['bs']
        for filename,expected in x['source'].items():assert digest(root/filename)==expected
        seed[k]=x['nfe']
    assert len(seed)==18
    assert sl['sim_calls']==sum(v for k,v in seed.items() if k.startswith('V'))
    assert sl['ippt_calls']==sum(v for k,v in seed.items() if k.startswith('L'))
    for k,chk in h('precision')['input_hashes'].items():assert digest(H/k/'OK.json')==chk
    for k,chk in h('precision')['code'].items():assert digest(H.parent/k)==chk
    assert h('precision')['nfe']==sl['nfe']==0
    bs=root/'teacher_p_multistep/spectrum_residual/train_v2/artifacts/fit/weights_0512.pt'
    assert digest(bs)==aux['bs']
    files=[dict(role='BS',file=bs.relative_to(root).as_posix(),sha256=aux['bs'])]
    for k,v in load(root/'teacher_p/manifest.json')['files'].items():
        path=root/'teacher_p'/v['file']
        assert digest(path)==v['sha256']
        files.append(dict(role=k,file=path.relative_to(root).as_posix(),sha256=v['sha256']))
    write(d/'components.csv',files)
    panel=[]
    for tag,src,n in [('S_dev',S/'devsummary',192),('S_test',S/'simstats',512),('Q',S/'gbstats',768),
            ('Y',H/'mixstats',768),('K',H/'combine',512),('V',H/'splitstats',384)]:
        info=load(src/'parents.json')
        assert len(info)==n
        for u in info:
            panel.append(dict(panel=tag,**{q:u[q] for q in ('id','geometry','clean','first_hash')}))
    assert len(panel)==3136
    for k in ('id','geometry','clean','first_hash'):
        assert len(set(a[k] for a in panel))==len(panel)
    write(d/'population.csv',panel)
    summary=dict(parent_count=len(panel),distinct={k:len(set(a[k] for a in panel)) for k in ('id','geometry','clean','first_hash')},
         counts_through_K_J=bill['completed_samples'],V_L=sum(seed.values()),repeat=aux['nfe'],
         total=bill['completed_samples']+sum(seed.values())+aux['nfe'],updates=0,
         excluded='aborted jobs',checked_prior_manifests=bill['manifests'],
         files_with_digests=bill['entries'],table_rows=table(d))
    from release_gallery import display
    summary['gallery']=display(d)
    summary['gallery_script']=digest(H.parent/'release_gallery.py')
    save(d/'audit.json',summary)
    print(summary)
    save(d/'OK.json',dict(nfe=0,updates=0,script=digest(Path(__file__)),source=digest(H.parent/'check_series.py'),
           files={p.name:digest(p) for p in d.iterdir() if p.is_file() and p.name not in ['console.log','OK.json']}))
if __name__=='__main__':count(H/sys.argv[1])

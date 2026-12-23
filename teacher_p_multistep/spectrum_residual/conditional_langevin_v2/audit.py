"""Read only saved outputs. Replicas enter separately. No refitting or selection of a teacher."""
import sys
from frozen import *
def row(task):
    p,z,d=task
    info=m.rd.setup(*(k*p['impulse'] for k in m.mech.acquisition()[7:9]))
    mask=info['mask'];f=m.freq
    raw={};metrics={};ret=[];poles={};reps={};alt={}
    for k,w in z.items():
        det=k in ['P1','Langevin']
        raw[k],metrics[k],g,po,alt[k]=identify(p,w,info,det)
        poles[k]=[t for t in raw[k] if t['state']!='below']
        reps[k]=[t['fd'] for t in poles[k]]
        if det:reps[k+'_R11']=[t['fd'] for t in po]
    fd=np.array(p['fd_hz'])
    thresholds=np.quantile(d[mask],.9)
    px={k:m.rd.conform(z[k].astype(float),info) for k in ('clean','P1','Langevin','raw')}
    for k,other in [('Langevin','P1'),('P1','Langevin')]:
        pairs={r:match(reps[k],freqs) for r,freqs in reps.items()}
        for j,t in enumerate(poles[k]):
            fq=t['fd'];dist=float(np.min(abs(fd[g]-fq)))
            center=np.abs(f-fq)<=3
            ww=center&mask
            e={k2:float(np.linalg.norm((px[k2]-px['clean'])[ww])) for k2 in ('P1','Langevin','raw')}
            match_other=poles[other][pairs[other][j]] if j in pairs[other] else {}
            hasnear=any(abs(fq-fd[i])<=1 for i in set(range(len(fd)))-set(g))
            state=match_other.get('state','none')
            category='hit'
            if t['state']=='extra':
                if dist<=1:category='competition'
                elif state in ('weak','strong') and abs(fq-fd[match_other['target']])>1:category='match_exit'
                elif hasnear or not np.all(mask[np.abs(f-fq)<=1]):category='edge'
                elif dist<=3:category='near_1_3'
                else:category='far'
            ch=np.array([int(j in pairs['chain'+str(q)]) for q in range(4)])
            alt_match=int(j in pairs[k+'_R11'])
            near=[a for a in raw[other] if abs(a['fd']-fq)<=1]
            ret.append(dict(method=k,**t,distance=dist,group=category,other_state=state,other_target=match_other.get('target',-1),
                other_fd=match_other.get('fd',''),other_unfired=int(any(a['state']=='below' for a in near)),
                on_gridline=int(min(abs(fq-np.array([50,100,150])))<=1),top_decile=int(d[int(fq*4+.5)]>=thresholds),
                high=int(fq>=160),psd=d[int(fq*4+.5)],clean=int(j in pairs['clean']),obs=int(j in pairs['raw']),
                R11_report=alt_match,chains=ch.sum(),from_y=ch[::2].sum(),from_p1=ch[1::2].sum(),
                frf_err_P1=e['P1'],frf_err_L=e['Langevin'],frf_err_obs=e['raw']))
    summary=[]
    for k in raw:
        a=metrics[k]
        summary.append(dict(method=k,**a,f1=2*a['hits']/(len(g)+a['reported']),
             matched='|'.join(str(i) for i in sorted(t['target'] for t in poles[k] if t['target']>=0)),
             r11_extras=alt[k].get('extras',''),r11_hits=alt[k].get('hits','')))
    bytarget=[]
    for i in g:
        r=dict(index=i,fd=fd[i],weak=int(p['isolated_h_peak'][i]<=max(p['isolated_h_peak'])*.2))
        for k in raw:
            hit=next((v for v in poles[k] if v['target']==i),{})
            r[k]=int(bool(hit));r[k+'_fd']=hit.get('fd','')
        bytarget.append(r)
    return summary,ret,bytarget,[dict(method=k,**r) for k in raw for r in raw[k] if k in ['P1','Langevin']]
def run(tag):
    ps,a,z,c,x,old,src=inputs(tag)
    dst=out/tag
    jobs=[]
    for i,p in enumerate(ps):
        w=dict(clean=x[i],raw=a['raw'][i],P1=a['P1'][i],Langevin=z['Langevin'][i])
        for j in range(4):w['chain'+str(j)]=c['means'][j,i]
        jobs.append((p,w,a['d']))
    rows=[[],[],[],[]];delta=[]
    with ProcessPoolExecutor(max_workers=2) as workers:
        for i,ans in enumerate(workers.map(row,jobs)):
            p=ps[i];meta=dict(id=p['id'],st=p['stratum'],noise=tag[:-1],rep=tag[-1])
            for arr,block in zip(rows,ans):
                arr.extend(dict(**meta,**v) for v in block)
            for r in ans[0]:
                if r['method'].startswith('chain'):continue
                hr=old[p['id'],r['method'],'R00']
                for f in ['extras','hits','weak_hit','near_pairs_both','f1']:
                    if abs(float(hr[f])-r[f])>1e-10:delta.append(dict(**meta,method=r['method'],field=f,before=hr[f],after=r[f]))
                assert r['hits']+r['extras']==r['reported']
            if i%16==15:print(tag,i+1,len(delta),flush=True)
    for f,v in zip(['records','reports','targets','chains'],rows):m.table(dst/(f+'.csv'),v)
    m.table(dst/'replay_delta.csv',delta)
    m.done(dst,files_in=src,source=m.sha(root/'audit.py'),differences=len(delta),NFE=0,records=len(rows[0]))
if __name__=='__main__':run(sys.argv[1])

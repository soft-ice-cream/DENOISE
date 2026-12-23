"""Paired summaries on the fixed 16 geometry blocks. All data remain grouped."""
import csv,json,hashlib
from pathlib import Path
from collections import defaultdict,Counter
import matplotlib.pyplot as plt
import numpy as np
here=Path(__file__).resolve().parent
out=here/'artifacts'
dst=out/'summary'
def read(p):return json.loads(p.read_text())
def save(p,d):p.write_text(json.dumps(d,indent=1,allow_nan=False,default=lambda x:x.tolist()))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def table(name,rows):
    with (dst/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
def filt(y,d):return np.fft.irfft(np.fft.rfft(y)*d)
def sq(y):return np.mean(y**2,axis=-1)
def verify():
    h={};allrows=defaultdict(list);calls=Counter();largest=defaultdict(float);ref=None
    for rep in range(4):
        for n in 'DL':
            part=n+str(rep);p=out/part;meta=read(p/'OK.json');h[part]=sha(p/'OK.json')
            for f,a in meta['files'].items():assert sha(p/f)==a
            for f,a in meta['files_used'].items():assert sha(here.parent/f)==a
            assert meta['rep']==rep and meta['spectrum']==n and meta['updates']==0
            proof={k:meta[k] for k in ['teacher','heads','protocol','head_seeds','frozen','files_used']}
            if ref is None:ref=proof
            assert proof==ref
            calls.update(meta['calls'])
            for k,v in dict(original_null=meta['old_null_error'],packed=meta['packed'],null=meta['null_error'],superposition=meta['superposition'],tilt=max(meta['tilt'].values()),dense=max(max(d.values()) for d in meta['tests'])).items():
                largest[k]=max(largest[k],v)
            truth=read(p/'truth.json');w=np.load(p/'waves.npz')
            assert len(truth)==32 and w['x'].shape==(32,2048)
            if n=='D':x=w['x'];ids=truth;eps=filt(w['raw']-x,1/np.sqrt(w['k']))
            else:
                # Separate discrete identity, FP64 superposition and recovered noise.
                for row,tgt in zip(truth,ids,strict=True):
                    assert row.keys()==tgt.keys()
                    for key in row:
                        if key in ('fd_hz','alpha'):
                            a=np.asarray(row[key]);b=np.asarray(tgt[key])
                            gap=float(abs(a-b).max())
                            print('pole check',rep,row['id'],key,gap,flush=True)
                            assert gap<1e-9
                            if key=='fd_hz':
                                assert np.array_equal(np.diff(a)<=4.,np.diff(b)<=4.)
                                assert np.array_equal(np.rint(a*4),np.rint(b*4))
                            largest['paired_'+key]=max(largest['paired_'+key],gap)
                        elif key=='isolated_h_peak':
                            a=np.asarray(row[key]);b=np.asarray(tgt[key])
                            assert np.allclose(a,b,rtol=1e-11,atol=1e-12)
                            assert np.array_equal(a<=.2*a.max(),b<=.2*b.max())
                            largest['paired_isolated_peak']=max(largest['paired_isolated_peak'],float(abs(a-b).max()))
                        else:assert row[key]==tgt[key],(rep,key,row[key],tgt[key])
                err=float(abs(x-w['x']).max())
                ne=float(abs(filt(w['raw']-w['x'],1/np.sqrt(w['k']))-eps).max())
                print('paired clean and white discrepancies',rep,err,ne,flush=True)
                assert err<1e-11 and ne<1e-9
                largest['paired_clean']=max(largest['paired_clean'],err)
                largest['paired_noise']=max(largest['paired_noise'],ne)
            for name in ['metrics','terms','bias','white']:
                with (p/(name+'.csv')).open() as f:raw=list(csv.DictReader(f))
                for r in raw:
                    i=int(r['i']);t=truth[i];assert t['stratum']==i//8+1
                    rec=dict(n=n,rep=rep,i=i,block=i//2,tier=i//8+1)
                    for k,v in r.items():
                        if k=='i' or v=='':continue
                        rec[k]=v if k in ('arm','method','axis','rule') else float(v)
                    allrows[name].append(rec)
                if name=='metrics':
                    for arm in {r['arm'] for r in raw}:
                        data=[r for r in raw if r['arm']==arm]
                        assert [int(v['i']) for v in data]==list(range(32))
                        d=w[arm]-w['oracle']
                        checks=dict(distance=sq(d),mse=sq(w[arm]-x),score=sq(filt(d,1/w['k'])))
                        for key,v in checks.items():
                            e=np.max(abs(v-[float(row[key]) for row in data]))
                            assert e<1e-10
                            largest['recalc']=max(largest['recalc'],e)
    assert len(allrows['bias'])==256*4*2*8
    assert len(allrows['metrics'])==256*22 and len(allrows['white'])==256
    # Recheck physical IDs, truth-conditional eligibility and identical dose inputs.
    for n in 'DL':
        a=[read(out/(n+str(i))/'OK.json') for i in range(4)]
        assert all(r['sd']==a[0]['sd'] and r['alpha']==a[0]['alpha'] for r in a)
    return allrows,dict(source=h,proof=ref,calls=dict(calls),checks=dict(largest))
rng=np.random.default_rng(271803)
boot=np.hstack([rng.multinomial(4,[.25]*4,10000) for _ in range(4)]).astype(float)
def interval(x,y=None,root=False):
    assert x.shape==(16,)
    if y is None:y=np.ones(16)
    if y.sum()==0:return [None,None,None]
    m=x.sum()/y.sum()
    u=boot@x;v=boot@y;z=u[v>0]/v[v>0]
    if root:m=np.sqrt(m);z=np.sqrt(z)
    return [float(m),*np.quantile(z,[.025,.975]).tolist()]
def write(r,k,a):
    for label,val in zip(['','_lo','_hi'],a):r[k+label]=val
def collapse(rows,keys):
    i=np.array([r['block'] for r in rows]);n=np.bincount(i,minlength=16)
    assert np.all(n==n[0]) and n[0]>0
    return {k:np.bincount(i,weights=[r[k] for r in rows],minlength=16)/n for k in keys}
def group(rows,key):
    a=defaultdict(list)
    for r in rows:a[key(r)].append(r)
    return a
def summarize(rows):
    main=[];diff=[];curve=[];bias=[];pieces=[];bytemplate=[];cells=[]
    selected=['raw','P1','AS','BS','LMMSE','GG','oracle','OO','OP','PO','PP','CC','iidO','iidP','iidC','P25','P50','P75']
    comparisons=[('OO','iidO'),('PP','OO'),('PP','iidP'),('iidP','iidO'),('OP','OO'),('PO','OO'),('CC','PP'),('CC','iidC'),('CC','P1'),('PP','P1'),('GG','LMMSE'),
        ('OO','LMMSE'),('PP','LMMSE'),('CC','LMMSE'),('PP','BS'),('CC','BS'),('AS','BS'),('BS','P1'),('P25','LMMSE'),('P50','LMMSE'),('P75','LMMSE')]
    for n in ['DL','D','L']:
        pick=lambda name:[r for r in rows[name] if r['n'] in n]
        arms=group(pick('metrics'),lambda r:r['arm'])
        for k in ['AS','BS']:arms[k]=sum((arms[k+str(i)] for i in range(3)),[])
        allstats={}
        for name,rs in arms.items():
            col=collapse(rs,[k for k in rs[0] if k not in ('n','rep','i','arm','block','tier')])
            row=dict(n=n,arm=name)
            for k in ['distance','mse','frf','f1','extras','cal','low','body','top']:
                write(row,k,interval(col[k]))
            for k,v in {'s_rel':('score','score0'),'q_rel':('q','q0'),'strong':('strong_hit','strong_eligible'),'weak':('weak_hit','weak_eligible'),'near':('near_pairs_both','near_pairs')}.items():
                write(row,k,interval(col[v[0]],col[v[1]],k.endswith('rel')))
            main.append(row);allstats[name]=col
            bytemplate.extend(dict(n=n,arm=name,block=j,tier=j//4+1,**{k:v[j] for k,v in col.items()}) for j in range(16))
        for a,b in comparisons:
            row=dict(n=n,a=a,b=b)
            for k in ['distance','mse','frf','f1','extras']:
                delta=allstats[a][k]-allstats[b][k]
                write(row,k,interval(delta))
                row[k+'_negative_blocks']=int(sum(delta<0))
            diff.append(row)
        white=pick('white')
        for arm in ['OO','P25','P50','P75','PP','CC','GG']:
            d=collapse(white,[arm,'den','ambiguous'])
            row=dict(n=n,arm=arm,mean_maxprob=d['ambiguous'].mean())
            write(row,'q_rms',interval(d[arm],root=True))
            write(row,'s_rel',interval(d[arm],d['den'],True))
            curve.append(row)
        for tag,rs in group(pick('terms'),lambda r:r['method']).items():
            u=collapse(rs,[k for k in rs[0] if k not in ('n','i','rep','block','tier','method')])
            r=dict(n=n,arm=tag)
            for k,v in u.items():write(r,k,interval(v))
            pieces.append(r)
        for (axis,a,rule),rs in group(pick('bias'),lambda r:(r['axis'],r['a'],r['rule'])).items():
            d=collapse(rs,['distance','score','noise','shift','solver','cross','fixed','relative_change','mseraw'])
            r=dict(n=n,axis=axis,a=a,rule=rule)
            for k in ['distance','shift','solver','cross','fixed','relative_change','mseraw']:write(r,k,interval(d[k]))
            write(r,'s_rel',interval(d['score'],d['noise'],True))
            write(r,'factor',interval(d['shift'],d['fixed'],True))
            for name in ['P1','PP','CC','AS','BS','LMMSE']:
                write(r,'vs_'+name,interval(d['distance']-allstats[name]['distance']))
            bias.append(r)
    for name,data in [('metrics',main),('pairs',diff),('white',curve),('bias',bias),('terms',pieces),('templates',bytemplate)]:
        table(name,data)
    return main,diff,curve,bias,pieces
def tilt_breakdown(rows):
    # Secondary analytic check. Fixed archived observations and axes. No reads of clean amplitudes.
    from white_score_calibration_v1 import common as c
    from scipy.special import logsumexp
    _,basis,_=c.template_bank()
    ref={(r['n'],r['rep'],r['axis'],r['sign'],r['a'],r['i']):r for r in rows['bias'] if r['rule']=='exact'}
    result=[];gap=0.
    for n in 'DL':
        for rep in range(4):
            folder=out/(n+str(rep))
            with np.load(folder/'waves.npz') as ar:
                y,k,post,truth=[ar[key] for key in ['raw','k','post','oracle']]
            parts=c.Oracle(basis,k).parts
            t=k.min()
            with np.load(folder/'white.npz') as ar:
                for axis in ['axis','null','low','high']:
                    b=np.sqrt(2048/t)*ar[axis]
                    r=filt(b,k-t)
                    m0=np.array([(y@u.T)@v for u,v,_ in parts]).transpose(1,0,2)
                    change=np.array([(r@u.T)@v for u,v,_ in parts])
                    logits=np.stack([.5*np.sum((y@u.T)**2,1)-d for u,v,d in parts],1)
                    deriv=np.stack([(y@u.T)@(r@u.T) for u,v,d in parts],1)
                    quad=np.array([.5*np.sum((r@u.T)**2) for u,_,_ in parts])
                    assert abs(post-np.exp(logits-logsumexp(logits,axis=1,keepdims=True))).max()<1e-8
                    for a in [.01,.03,.05,.10,.20,.40]:
                        for sign in [-1,1]:
                            z=a*sign
                            q=logits+z*deriv+z*z*quad
                            w=np.exp(q-logsumexp(q,axis=1,keepdims=True))
                            within=z*(t*b+.5*(w+post)@change)
                            between=np.einsum('ij,ijk->ik',w-post,m0+.5*z*change[None])
                            d=sq(within+between);target=np.array([ref[n,rep,axis,sign,a,i]['distance'] for i in range(32)])
                            gap=max(gap,float(abs(d-target).max()))
                            v=dict(total=d,within=sq(within),between=sq(between),cross=2*np.mean(within*between,1),
                                 tv=.5*abs(w-post).sum(1),switch=(w.argmax(1)!=post.argmax(1)).astype(float))
                            for i in range(32):
                                result.append(dict(n=n,rep=rep,axis=axis,i=i,block=i//2,sign=sign,a=a,**{u:o[i] for u,o in v.items()}))
    assert gap<1e-8,gap
    table('tilt_decomposition',result)
    agg=[]
    for n in ('DL','D','L'):
        for (axis,a),rs in group([r for r in result if r['n'] in n],lambda u:(u['axis'],u['a'])).items():
            rec=dict(n=n,axis=axis,a=a)
            z=collapse(rs,['total','within','between','cross','tv','switch'])
            for name,col in z.items():write(rec,name,interval(col))
            agg.append(rec)
    table('tilt_summary',agg)
    return gap,[{k:r[k] for k in ('axis','a','total','within','between','cross','tv','switch')} for r in agg if r['n']=='DL']

def figures(main,diff,curve,bias,pieces):
    fig,axes=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
    palette=['#176582','#b14a2a','#1b7d60','#795993']
    pts=['OO','P25','P50','P75','PP']
    for j,n in enumerate(['D','L']):
        u={r['arm']:r for r in main if r['n']==n};a=axes[0]
        v={r['arm']:r for r in curve if r['n']==n}
        x=[100*v[k]['s_rel'] for k in pts];y=[1.e6*u[k]['distance'] for k in pts]
        a.plot(x,y,marker='o',color=palette[j],label=n+' conversion')
        a.axhline(1.e6*u['LMMSE']['distance'],color=palette[j],ls=':',label=n+' LMMSE')
        a.scatter([v['CC']['s_rel']*100],[u['CC']['distance']*1.e6],marker='s',s=60,color=palette[j],label=n+' CC')
    a.set(xlabel='White Score relative RMSE (%)',ylabel='Distance to exact mean (MSE x 1e6)',title='Oracle to frozen P1 interpolation')
    a.legend(ncols=2,fontsize=8)
    a=axes[1]
    for j,axis in enumerate(['axis','low','high','null']):
        z=[r for r in bias if r['axis']==axis and r['n']=='DL' and r['rule']=='exact']
        a.plot([r['a'] for r in z],[r['factor'] for r in z],marker='o',color=palette[j],label=axis)
    a.set(xscale='log',yscale='log',xlabel='White scaled Score bias RMS per coordinate',ylabel='RMSE / fixed-law readout error',title='Exact transport, paired positive and negative shifts')
    a.legend();fig.savefig(dst/'sensitivity.png',dpi=165);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,5),layout='constrained')
    seq=['oracle','iidO','OO','P25','P50','P75','PP','CC','AS','BS','LMMSE','GG','P1']
    for ax,k,title,factor in zip(axes,['s_rel','mse','f1'],['Coloured Score relative RMSE (%)','Waveform MSE x 1e6','Modal F1 (%)'],[100,1.e6,100]):
        u={r['arm']:r for r in main if r['n']=='DL'}
        for i,name in enumerate(seq):
            v=u[name]
            ax.plot([v[k+'_lo']*factor,v[k+'_hi']*factor],[i,i],lw=1.6,color=palette[0])
            ax.scatter(v[k]*factor,i,color=palette[1],s=20)
        ax.set_yticks(range(len(seq)),seq);ax.invert_yaxis()
        ax.set_title(title,fontsize=11);ax.grid(axis='x',alpha=.2)
    fig.savefig(dst/'methods.png',dpi=165);plt.close(fig)
def main():
    rows,meta=verify()
    a,b,c,d,e=summarize(rows)
    figures(a,b,c,d,e)
    meta['checks']['tilt_decomposition'],extra=tilt_breakdown(rows)
    save(dst/'tables.json',dict(tilt=extra,
        method=[{k:r[k] for k in ('n','arm','distance','distance_lo','distance_hi','mse','frf','s_rel','q_rel','f1','strong','weak','near','extras','body','cal')} for r in a],
        diff=[{k:r[k] for k in ('n','a','b','distance','distance_lo','distance_hi','f1','f1_lo','f1_hi','mse','mse_lo','mse_hi','distance_negative_blocks')} for r in b if r['n']=='DL'],
        white=c,
        bias=[{k:r[k] for k in ('n','a','rule','axis','distance','distance_lo','distance_hi','factor','factor_lo','factor_hi','s_rel','solver','cross')} for r in d],
        terms=[r for r in e if r['n']=='DL']))
    save(dst/'OK.json',dict(**meta,code=sha(Path(__file__)),seed=271803,draws=10000,observations=256,training=0,
        files={f.name:sha(f) for f in dst.iterdir() if f.suffix in ('.png','.csv','.json')}))
    print('All source hashes and paired checks passed',meta['calls'],meta['checks'])
if __name__=='__main__':main()

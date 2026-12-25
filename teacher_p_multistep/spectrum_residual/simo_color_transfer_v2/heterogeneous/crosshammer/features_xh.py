"""Input-only summaries. All FFT offsets are indices on the actual 2048-point network grid."""
from pathlib import Path
import os,hashlib,json,sys,csv,gzip
import numpy as np
where=Path(__file__).resolve().parent
repo=where.parents[4]
D=where/'artifacts'
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def get(path):return json.loads(path.read_text())
def save(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,sort_keys=True,indent=1,default=lambda x:x.tolist())+'\n')
def table(path,rs):
    assert rs,path
    fields=list(dict.fromkeys(k for r in rs for k in r))
    with (gzip.open(path,'wt',compresslevel=6,newline='') if path.suffix=='.gz' else open(path,'w',newline='')) as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n')
        w.writeheader()
        for r in rs:
            w.writerow({k:('%.12g'%v if isinstance(v,(np.floating,float)) else v) for k,v in r.items()})
def finish(out,**kw):
    scripts=[*where.glob('*.py'),*where.glob('*PROTOCOL*.md')]
    code={p.name:sha(p) for p in sorted(scripts)}
    save(out/'OK.json',dict(updates=0,code=code,files={f.name:sha(f) for f in sorted(out.iterdir()) if f.suffix not in ['.log'] and f.name!='OK.json'},**kw))
def profile(x,y,s):
    # x is the reference before additional noise. y is the actual input to TeacherP.
    x=np.atleast_2d(x).astype(float);y=np.atleast_2d(y).astype(float)
    assert len(x)==len(y) and y.shape[-1]==2048
    s=np.broadcast_to(s,(len(x),))
    e=np.square(x);total=e.sum(1);assert np.min(total)>0
    a=np.abs(y);q=np.quantile(a,[.50,.95,.99,.999],axis=1)
    S=2*abs(np.fft.rfft(x,norm='ortho'))**2
    S[:,[0,-1]]*=.5
    assert np.allclose(S.sum(1),total)
    rec=dict(sd=s,rms=np.sqrt(total/2048),peak=np.max(abs(x),axis=1),peak_index=np.argmax(abs(x),axis=1),
        tail10=e[:,-205:].sum(1)/total,tail25=e[:,-512:].sum(1)/total,
        first32=e[:,:32].sum(1)/total,first128=e[:,:128].sum(1)/total,
        crest=abs(x).max(1)/np.sqrt(total/2048),inband=S[:,40:301].sum(1)/total,
        template=S[:,40:881].sum(1)/total,low=S[:,:40].sum(1)/total,
        high=S[:,881:].sum(1)/total,centroid=S@np.arange(1025)/total,
        xrms03=.03*np.sqrt(total/2048)/s,xmax03=.03*abs(x).max(1)/s,
        input_rms=np.sqrt(np.mean(y*y,axis=1)),input_max=a.max(1),input_max03=.03*a.max(1)/s,
        input_q50=q[0],input_q95=q[1],input_q99=q[2],input_q999=q[3],
        spike=a.max(1)/q[2],peak_vs_body=a.max(1)/np.sqrt(e[:,128:].mean(1)),
        max_vs_signal=a.max(1)/np.sqrt(total/2048),sig_db=20*np.log10(np.sqrt(total/2048)/s))
    assert np.all(np.isfinite(np.array(list(rec.values()))))
    return [{k:v[i] for k,v in rec.items()} for i in range(len(x))]

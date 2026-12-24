"""Official IPPT modified structures. No raw records are saved to the git tree."""
from pathlib import Path
import hashlib,os,re,subprocess,json,sys,csv
import numpy as np
from scipy.signal import resample
from ippt_audit import load as original
from ippt_plscf import pair,mac,stable
ROOT=Path(__file__).resolve().parent
CASES=['M1','M3','M4','M2-M5','M3-M4','M3-M5']
temp=Path(os.environ.get('RUNNER_TEMP','/tmp'))
def digest(data):
    return hashlib.sha256(data).hexdigest()
def savecsv(p,rows):
    with p.open('w',newline='') as fp:
        out=csv.DictWriter(fp,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)
def bundle(case,expected=None):
    assert case in CASES
    d=temp/('ippt-'+case)
    d.mkdir(exist_ok=False)
    a=d/'data.7z';b=d/'trial'
    url='https://info.ippt.gov.pl/~ljank/benchmark/modified_'+case+'.7z'
    subprocess.run(['curl','-fsSL','--retry','2','--max-time','150','--proto','=https','--max-filesize','16000000',url,'-o',str(a)],check=True)
    full=digest(a.read_bytes())
    if expected:assert expected==full
    subprocess.run(['7z','x','-y',str(a),'-o'+str(b)],capture_output=True,check=True)
    files=sorted(p for p in b.rglob('*') if p.suffix.lower()=='.txt')
    print(case,url,full,len(files),[p.name for p in files[:3]],flush=True)
    groups={};meta=[]
    for t in files:
        assert not t.is_symlink() and b.resolve() in t.resolve().parents
        m=re.search(r'(E[1-4]Z)_(S[1-3]Z)_Test_([123])\.txt$',t.name,re.I)
        if not m:continue
        point,node,rep=m.groups()
        key=(point.upper(),int(rep),node.upper())
        assert key not in groups
        f,x=original(t)
        h=digest(f.tobytes());k=digest(x.tobytes())
        v=resample(f-f[:192].mean(),2048);z=resample(x-x[:192].mean(),2048)
        band=slice(40,301)
        def h1(u,y):return (np.fft.rfft(y)[band]/np.fft.rfft(u)[band])
        orig=h1(f,x)
        delta=np.linalg.norm(orig-h1(v,z))/np.linalg.norm(orig)
        assert delta<1.e-9
        groups[key]=(h,v,z)
        meta.append(dict(case=case,name=t.name,source=full,file=digest(t.read_bytes()),force=h,acc=k,frf_change=delta))
    assert len(groups)==36,(case,len(groups))
    rec=[];sim=[];freqs=np.arange(40,301)
    for point in ('E1Z','E2Z','E3Z','E4Z'):
        yy=[];ff=[];labels=[]
        for j in (1,2,3):
            g=[groups[point,j,n] for n in ('S1Z','S2Z','S3Z')]
            assert len(set(w[0] for w in g))==1,('nonsynchronous',case,point,j,[w[0] for w in g])
            yy.append(np.stack([w[2] for w in g]));ff.append(g[0][1]);labels.append(g[0][0])
        assert len(set(labels))==3
        y=np.array(yy);f=np.array(ff)
        F=np.fft.rfft(f)[:,freqs]
        bins=freqs[np.min(abs(F)/abs(F).max(axis=1,keepdims=True),axis=0)>=.1]
        assert len(bins)>=130
        F=np.fft.rfft(f)[:,bins]
        Y=np.fft.rfft(y)[:,:,bins]
        for j in range(3):
            other=np.arange(3)!=j
            hrs=(Y[other]*F[other,None,:].conj()).sum(axis=0)/(abs(F[other])**2).sum(axis=0)
            hss=Y[j]/F[j]
            mo,ms=[stable(h.T[:,:,None],bins*4) for h in (hrs,hss)]
            match=pair(mo,ms,8);n_joint=sum(mac(mo[k]['shape'],ms[m]['shape'])>=.80 for k,m in match.items())
            info=dict(case=case,point=point,rep=j+1,impact=case+'_'+point+'_'+str(j+1),force=labels[j],Y=digest(y[j].tobytes()),
                nchan=len(y[j]),bins=len(bins),first=bins[0]*4,last=bins[-1]*4,refs=len(mo),reported=len(ms),paired=len(match),joint=n_joint,
                frf=np.linalg.norm(hrs-hss)/np.linalg.norm(hrs),peak=np.argmax(abs(f[j])))
            sim.append(info)
            rec.append((info,y[j],F[j],bins,(hrs,mo),(hss,ms)))
    assert len(set(b['force'] for b in sim))==12
    return rec,meta,dict(case=case,url=url,sha256=full,files=len(meta))
def inspect(tag):
    out=ROOT/'artifacts'/tag
    rec=[];files=[];sets=[]
    for c in CASES:
        r,g,s=bundle(c);rec.extend(q[0] for q in r);files+=g;sets.append(s)
    assert len(set(j['force'] for j in rec))==len(rec)==72
    assert len(set(j['acc'] for j in files))==len(files)==216
    savecsv(out/'archive.csv',sets);savecsv(out/'unperturbed.csv',rec);savecsv(out/'files.csv',files)
    print('acquired',len(rec),len(files),sum(j['joint'] for j in rec))
    out.joinpath('OK.json').write_text(json.dumps(dict(nfe=0,updates=0,source=digest(Path(__file__).read_bytes()),
         files={f.name:digest(f.read_bytes()) for f in out.glob('*.csv')}),indent=1))
if __name__=='__main__':inspect(sys.argv[1])

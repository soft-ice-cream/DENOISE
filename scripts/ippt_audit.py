import subprocess,hashlib,os,json,collections,re,csv
import numpy as np
from pathlib import Path
from scipy.signal import find_peaks
root=Path("outputs/ippt/audit")
def sha(b):return hashlib.sha256(b).hexdigest()
def archive():
    p=Path(os.environ['RUNNER_TEMP'])
    loc=p/'raw.7z'
    url='https://info.ippt.gov.pl/~ljank/benchmark/unmodified.7z'
    subprocess.run(['curl','--fail','--location','--retry','2','--max-time','210','-sS',url,'-o',str(loc)],check=True)
    digest=sha(loc.read_bytes())
    print(url,digest,loc.stat().st_size)
    assert loc.stat().st_size==142865032
    subprocess.run(['7z','x','-y',str(loc),'-o'+str(p/'unpacked')],check=True)
    return sorted(t for t in (p/'unpacked').rglob('*') if t.suffix.lower()=='.txt'),digest
def load(t):
    tm,f,x,a=np.loadtxt(t).T
    assert len(f)==16384 and np.max(abs(tm-np.arange(len(tm))/65536))<1e-7 and np.isfinite([a,f]).all()
    return f,a
if __name__=='__main__':
    ts,digest=archive()
    print(len(ts),ts[:3],ts[-2:])
    rows=[]
    for t in ts:
        f,a=load(t)
        peak=abs(f).max()
        k=find_peaks(abs(f),height=.2*peak,distance=64)[0]
        A=abs(np.fft.rfft(a));F=abs(np.fft.rfft(f))
        q=find_peaks(A,distance=6)[0]
        rows.append([t.name,sha(t.read_bytes()),sha(f.tobytes()),sha(a.tobytes()),abs(f).argmax(),peak,len(k),a.std(),a[-3200:].std(),F[40:881].min()/F[40:881].max(),';'.join(map(str,4*q[np.argsort(-A[q])[:8]]))])
    with (root/'paths.csv').open('w') as fp:csv.writer(fp).writerows([['file','sha','force','acc','idx','force_peak','nspikes','rms','tail','min_F','peaks']]+rows)
    print('counts',len(set(r[3] for r in rows)),collections.Counter(collections.Counter(r[2] for r in rows).values()))
    print('inputs',collections.Counter(r[0].split('_')[0] for r in rows).most_common(30))
    print('outputs',collections.Counter(r[0].split('_')[1] for r in rows if '_' in r[0]).most_common(30))
    print('idx peak count rms tail min',[np.percentile(c,[0,10,50,90,100]).tolist() for c in list(zip(*rows))[4:10]])
    print('peak bins',collections.Counter(i for r in rows for i in r[-1].split(';')).most_common(30))
    for h in list(dict.fromkeys(r[2] for r in rows))[:5]:print([r[0] for r in rows if r[2]==h][:24])
    (root/'digest.txt').write_text(digest)

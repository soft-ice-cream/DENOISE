"""Calibrations for matched and mismatched quiet data. Only q enters the spectrum test."""
from qe_core import mn,regularized,draw_quiet,estimate,quiet_key,ps,sha,np,norm
from qe_data import pretrigger
from mg_white import permutation
from pathlib import Path
import os,io,zipfile,hashlib
from openpyxl import load_workbook
from scipy.signal import resample

def native(uid,x):
    name,a=pretrigger()[uid]
    with zipfile.ZipFile(Path(os.environ['RUNNER_TEMP'])/'mandi-xh.zip') as arc:
        buf=arc.read(next(n for n in arc.namelist() if n.endswith('/'+name)))
    assert hashlib.sha256(buf).hexdigest()==a['sha']
    book=load_workbook(io.BytesIO(buf),read_only=True,data_only=True)
    cells=book['Data1'].values;cols=next(cells);units=next(cells)
    Y=np.array(list(cells),dtype=float);book.close()
    acc=[cols.index('A'+str(i)) for i in range(1,13)]
    assert all(units[i]=='g' for i in acc)
    j=int(np.rint(500*float(a['times'].split('|')[0])))
    assert j>=1125
    y=Y[:,acc].T*9.80665
    ss=y[:,j-1125:j-125]
    m=ss.mean(1,keepdims=True)
    u=resample(y[:,j-20:j+1980]-m,2048,axis=-1)
    assert norm(x[0,0]-u)<1e-10*norm(u)
    v=resample(ss-m,1024,axis=-1)
    q=np.pad(v,((0,0),(0,1024)))*np.sqrt(2.)
    E=estimate(q[None],(1,))['L1']
    mn.cov_check(E)
    info=dict(uid=uid,source=a['sha'],first=j,start=j-1125,end_exclusive=j-125,
        pretrigger=ps.digest(ss),sec=2.,csd=ps.digest(E),cond=np.max(np.linalg.cond(E)),
        pre_rms=np.sqrt(np.mean(v**2)),active_rms=np.sqrt(np.mean(x**2)),
        pre_split=norm(v[:,:512])/norm(v[:,512:]))
    return [(y,E) for y in x[0]],info,permutation((ss-m)[None])


def fitshort(q):
    # first unpadded native-length fraction, no duplicated data, no artificial averaging
    n=q.shape[-1]
    z=np.pad(q,((0,0),(0,0),(0,2048-n)))*np.sqrt(2048/n)
    return estimate(z,(1,))['L1'],permutation(q)
def tilt(u):
    # 6 dB end-to-end power tilt, normalized per sensor to preserve observed quiet RMS.
    X=mn.fft(u)
    v=mn.inv(X*10.**(np.linspace(-3,3,1025)/20))
    return v*np.sqrt((u**2).mean((0,2),keepdims=True)/(v**2).mean((0,2),keepdims=True))
def front(K,key,stress=False):
    # K is held only by the quiet generator and known-spectrum control.
    q=draw_quiet(K,key,16)
    v=estimate(q,(1,4,16))
    k={'K':K,'L4':v['L4'],'L16':v['L16']}
    dec={'K':dict(active=True,stat=None,evaluated=0,p_lower=None,p_upper=None,width=2048,windows=0)}
    for n in [4,16]:dec['L'+str(n)]=permutation(q[:n])
    if stress:
        k['L1']=v['L1'];dec['L1']=permutation(q[:1])
        for name,w in [('Half',1024),('Quarter',512)]:k[name],dec[name]=fitshort(q[:1,:,:w])
        for name,db in [('Hot',3.),('Cool',-3.)]:
            k[name]=k['L4']*10.**(db/10)
            dec[name]=dec['L4']
        u=tilt(q[:4])
        k['Tilt']=estimate(u,(4,))['L4'];dec['Tilt']=permutation(u)
    return k,dec,ps.digest(q)
def build_cal(pn,uid,batch,exposures,labels,stress=False):
    cals=[];rows=[]
    for (_,K),l in zip(exposures,labels,strict=True):
        a,h=l['drive'],l['hit']
        key=quiet_key(pn,uid,a,h,batch)
        k,dec,stamp=front(K,key,stress)
        cals.append((k,dec))
        for cal,j in k.items():
            rows.append(dict(cal=cal,drive=a,hit=h,quiet16=stamp,seed='-'.join(map(str,key)),truth=ps.digest(K),
                              estimate=ps.digest(j),**dec[cal]))
    return {n:([v[n] for v,s in cals],np.array([s[n]['active'] for v,s in cals])) for n in cals[0][0]},rows

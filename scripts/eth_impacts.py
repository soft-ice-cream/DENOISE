# Locate impact members by the central directory, verify all read payloads with ZipFile CRC.
import urllib.request as req
import io,os,zipfile,json,hashlib,csv,re
from pathlib import Path
import scipy.io as sio
import numpy as np
import h5py
dest=Path('outputs/eth_frame')
dest.mkdir(exist_ok=True,parents=True)
tmp=Path(os.environ['RUNNER_TEMP'])/'eth-data'
tmp.mkdir(exist_ok=True)
p=tmp/'LabStructure_DynamicTestData.zip'
def span(start,end):
    url='https://zenodo.org/api/records/15516419/files/LabStructure_DynamicTestData.zip/content'
    with req.urlopen(req.Request(url,headers={'Range':f'bytes={start}-{end-1}'}),timeout=135) as r:
        print(r.status,r.headers.get('Content-Range'),flush=True)
        assert r.status==206 and r.headers.get('Content-Range')==f'bytes {start}-{end-1}/497238336'
        body=r.read()
        assert len(body)==end-start
        return body
if p.exists() and hashlib.md5(p.read_bytes()).hexdigest()=='1058d5c7cb370d0b9139ece36929ca0b':
    arc=zipfile.ZipFile(p)
    origin='verified full ZIP'
else:
    base=497238336-65536
    tail=span(base,497238336)
    q=tmp/'partial.zip'
    with q.open('wb') as h:
        h.seek(base);h.write(tail)
    z=zipfile.ZipFile(q)
    entries=z.infolist()
    end=max(entries[i+1].header_offset for i,k in enumerate(entries) if 'Phase1of2_Impacts/' in k.filename and not k.is_dir())
    z.close()
    print('Impact members span',end,flush=True)
    assert end<100000000
    with q.open('r+b') as h:h.write(span(0,end))
    arc=zipfile.ZipFile(q)
    origin='range read with individual CRCs'
def write(n,rows):
    with (dest/(n+'.csv')).open('w') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
from scipy.signal import find_peaks
def db(x):return 20*np.log10(np.maximum(1e-25,x))
def s(x):return x.std(axis=-1)
def median(x):return float(np.median(x))
files=[];rows=[];events=[];meta=[];seen=[]
for i in range(1,33):
    pref='LabStructure_DynamicTestData/Phase1of2_Impacts/Test-'+str(i)
    b=arc.read(pref+'.mat')
    txt=arc.read(pref+'_Impacts.txt')
    info=txt.decode('utf-8',errors='replace')
    d=sio.loadmat(io.BytesIO(b),simplify_cells=True)
    fs=d['Sample_rate']
    X=np.array([d['Data1_'+ch] for ch in 'ABCDEF'])
    f=d['Data1_HAMMER'].copy()
    assert fs==100 and X.shape==(6,len(f)) and np.isfinite(X).all() and np.isfinite(f).all()
    F=abs(f-np.median(f))
    pk=find_peaks(F,height=max(.1*F.max(),20*median(F)),distance=500)[0]
    det2=find_peaks(F,height=max(.05*F.max(),12*median(F)),distance=500)[0]
    direct=next((l.split(':',1)[1].strip() for l in info.splitlines() if 'Input Direction:' in l),'?')
    nodes=[next((l.split('Node ')[1].split(',')[0] for l in info.splitlines() if l.startswith('Data1_'+ch+':') and 'Node ' in l),'?') for ch in 'ACE']
    info0=dict(test=i,direction=direct,station=nodes[0],rover1=nodes[1],rover2=nodes[2])
    files.append(dict(**info0,n=len(f),rate=fs,count=d['Data1_Ave_Count'],force_max=F.max(),force_mad=median(F),npeak=len(pk),npeak_lo=len(det2),positions='|'.join(map(str,pk)),sha256=hashlib.sha256(b).hexdigest(),txt_sha256=hashlib.sha256(txt).hexdigest()))
    if i in (1,10,32):
        print(info)
        print('force peaks',F[pk],pk,np.diff(pk),flush=True)
    if len(pk)!=d['Data1_Ave_Count']:continue
    for h,j in enumerate(pk):
        end=pk[h+1]-25 if h+1<len(pk) else len(f)
        start=pk[h-1] if h else 0
        if j+400>end or j-start<65:continue
        valid=j-start>=1225
        P=X[:,j-65:j-15]
        S=s(X[:,j:j+400])
        X2=X[:,j-225:j-25] if valid else P
        X8=X[:,j-825:j-25] if valid else P
        rs=db(S/s(P))
        r2=db(S/s(X2));r8=db(S/s(X8))
        stable=abs(db(s(X8[:,:400])/s(X8[:,400:])))<=3
        q=F[max(0,j-50):j+51]
        alt=find_peaks(q,height=.2*F[j],distance=5)[0]
        pulse=f[j-10:j+21]-np.median(f)
        v=abs(np.fft.rfft(pulse,n=400))[8:161]
        local=dict(**info0,hit=h+1,sample=int(j))
        events.append(dict(**local,force_peak=F[j],secondary_count=max(0,len(alt)-1),force_floor_to_peak=v.min()/v.max(),short_med=median(rs),pre2_med=median(r2) if valid else '',pre8_med=median(r8) if valid else '',stable_ch=int(stable.sum()) if valid else ''))
        for a in range(6):
            rows.append(dict(**local,channel='ABCDEF'[a],signal_sd=S[a],pre_short_sd=s(P)[a],db_short=rs[a],pre2_sd=s(X2)[a] if valid else '',db_pre2=r2[a] if valid else '',db_pre8=r8[a] if valid else '',stable8=int(stable[a]) if valid else '',lag1=np.corrcoef(X8[a,1:],X8[a,:-1])[0,1] if valid else ''))
write('impact_files',files)
if events:write('impact_events',events)
if rows:write('impact_channels',rows)
summary=dict(source=origin,files=len(files),directions=sorted({t['direction'] for t in files}),nodes=sorted({t[k] for t in files for k in ('station','rover1','rover2')}),n_events=len(events),nch=len(rows),run=os.environ['GITHUB_RUN_ID'],commit=os.environ['GITHUB_SHA'])
for level,group,keys in [('channel',rows,['db_short','db_pre2','db_pre8','lag1']),('strike',events,['short_med','pre2_med','pre8_med','force_floor_to_peak'])]:
    for k in keys:
        sel=[r[k] for r in group if r[k]!='']
        if not sel:continue
        x=np.array(sel)
        summary[k]=dict(n=len(x),p0_5_50_95_100=np.percentile(x,[0,5,50,95,100]).tolist(),le20=int(sum(x<=20)) if k not in ('lag1','force_floor_to_peak') else None)
eligible=[r for r in events if r['pre8_med']!='' and r['stable_ch']==6 and r['secondary_count']==0]
summary['candidate_count']=len(eligible)
summary['candidates']=sorted(eligible,key=lambda r:r['pre8_med'])[:5]
print(summary)
(dest/'screen.json').write_text(json.dumps(summary,indent=2,default=float))

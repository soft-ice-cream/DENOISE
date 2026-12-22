"""Screen public IIT Mandi hammer records. No model, no training, no publication of source waveforms."""
from pathlib import Path
import os, zipfile, requests, hashlib, json, io, csv
from openpyxl import load_workbook
import numpy as np
dest=Path('outputs/mandi')
dest.mkdir(exist_ok=True,parents=True)
tmp=Path(os.environ["RUNNER_TEMP"])/'mandi.zip'
url="https://data.mendeley.com/public-api/zip/bxmd7c78zf/download/4"
with requests.get(url,stream=True,timeout=90) as r:
    print('Public archive',r.status_code, r.headers.get('Content-Type'),r.headers.get('Content-Length'),flush=True)
    r.raise_for_status()
    with tmp.open('wb') as h:
        for b in r.iter_content(1024*1024):
            h.write(b)
            if h.tell()>2_000_000_000: raise ValueError('archive > 2GB')
print('size',tmp.stat().st_size)
archive=zipfile.ZipFile(tmp)
items=[s for s in archive.namelist() if s.lower().endswith(('.xlsx','.m','.xls')) and not '__MACOSX' in s]

from scipy.signal import find_peaks
import re
def table(file,rows):
    with (dest/file).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def data(t):
    b=archive.read(t)
    h=hashlib.sha256(b).hexdigest()
    sheet=load_workbook(io.BytesIO(b),read_only=True,data_only=True)['Data1']
    r=sheet.values
    names=next(r);units=next(r)
    y=np.array(list(r),dtype=float)
    assert np.max(abs(np.diff(y[:,0])-.002))<.0001
    return names,units,y,h
el=next(t for t in items if t.lower().endswith('test_cov2.xlsx'))
nm,units,noise,eh=data(el)
assert units[1]=='g'
sd=noise[2499:25000,1].std(ddof=1)
print('electric',len(noise)/500,sd,sd**2)
src=sorted(t for t in items if 'experimental data/' in t.lower() and 'position' in t.lower() and t.lower().endswith('.xlsx') and not '~$' in t)
print('all experimental files',len(src))
inventory=[];tracks=[];hits=[]
for t in src:
    n='/'.join(t.split('/')[-2:])
    try:
        names,units,Y,h=data(t)
        ai=[names.index('A'+str(j)) for j in range(1,13)]
        assert all(units[q]=='g' for q in ai)
        k=names.index('F');assert units[k]=='N'
        U=Y[:,ai]
        F=abs(Y[:,k]-np.median(Y[:,k]))
        assert np.all(np.isfinite(F))
        peaks=find_peaks(F,height=max(1,.10*max(F),20*np.median(F)),distance=500)[0]
        valid=len(peaks)>0 and peaks[0]>=1125
        info=dict(source=n,sha=h,duration=len(Y)/500,peaks=len(peaks),times='|'.join(str(q/500) for q in peaks),force_max=max(F),has_background=bool(valid))
        inventory.append(info)
        print(n,info['duration'],info['times'],round(max(F),1),valid,flush=True)
        if not valid:continue
        start=peaks[0]-125
        P=U[start-1000:start]
        B=P.std(0)
        rms1=P[:500].std(0);rms2=P[500:].std(0)
        for hit,j in enumerate(peaks):
            for w in (125,500,2000):
                if j+w>(peaks[hit+1]-125 if hit+1<len(peaks) else len(Y)):continue
                seg=U[j:j+w]
                val=seg.std(0)
                ok=(val>0)&(B>0)&np.isfinite(val+B)
                if ok.sum()==0:continue
                a=20*np.log10(val[ok]/B[ok])
                b=20*np.log10(val[ok]/sd)
                fr=dict(file=n,hit=hit+1,t=j/500,force=F[j],length=w/500,n=int(ok.sum()),min_db=min(a),median_db=np.median(a),max_db=max(a),median_el=np.median(b),le20=int(sum(a<=20)),le10=int(sum(a<=10)))
                hits.append(fr)
                for i,channel in enumerate(np.where(ok)[0]):
                    tracks.append(dict(file=n,hit=hit+1,t=j/500,length=w/500,channel=channel+1,baseline_start=(start-1000)/500,pre_g=B[channel],pre1_g=rms1[channel],pre2_g=rms2[channel],total_g=val[channel],ratio_db=a[i],el_db=b[i]))
    except Exception as exc:
        print(n,'ERROR',repr(exc))
table('inventory.csv',inventory)
(dest/'electronics.json').write_text(json.dumps(dict(filename=el,sha=eh,duration=len(noise)/500,sd_g=sd,source=url)))
if hits:
    table('impacts.csv',hits)
    table('channels.csv',tracks)
    print('background g',np.percentile([x['pre_g'] for x in tracks],[0,25,50,75,100]))
    for w in (.25,1,4):
        s=[x for x in hits if x['length']==w]
        if not s:continue
        v=np.array([x['ratio_db'] for x in tracks if x['length']==w])
        print(w,'hits',len(s),'channels',len(v),'pre quantiles',np.percentile(v,[0,10,25,50,75,90,100]),'under10/20/30',sum(v<=10),sum(v<=20),sum(v<=30),'electrical median',np.median([x['el_db'] for x in tracks if x['length']==w]))
        for state in sorted(set(t['file'].split('/')[0] for t in tracks)):
            part=[t for t in tracks if t['length']==w and t['file'].split('/')[0]==state]
            if not part:continue
            v0=np.array([t['ratio_db'] for t in part])
            print(state,len(part),np.round(np.percentile(v0,[0,50,100]),3),int(sum(v0<=20)),int(sum(v0<=30)))
        print('by strike',np.percentile([x['median_db'] for x in s],[0,25,50,75,100]))
        for u in sorted(s,key=lambda t:t['median_db'])[:3]:print(u['file'],u['hit'],round(u['median_db'],2),u['le20'])

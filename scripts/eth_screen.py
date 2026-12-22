"""Read-only feasibility audit for Zenodo 15516419 v1. Do not train or denoise."""
import csv, os, subprocess, zipfile, json, hashlib, io
from pathlib import Path
import h5py
import numpy as np
import scipy.io as sio
from pypdf import PdfReader

tmp=Path(os.environ['RUNNER_TEMP'])/'eth-data'
tmp.mkdir(exist_ok=True)
dest=Path('outputs/eth_frame')
dest.mkdir(exist_ok=True,parents=True)
def fetch(name,md5):
    p=tmp/name
    for url in ['https://zenodo.org/records/15516419/files/'+name+'?download=1','https://zenodo.org/api/records/15516419/files/'+name+'/content']:
        if not p.exists() or hashlib.md5(p.read_bytes()).hexdigest()!=md5:
            print(url,flush=True)
            r=subprocess.run(['curl','-fLsS','--max-time','245','--retry','1','--retry-max-time','60',url,'-o',str(p)])
            if r.returncode:continue
        if hashlib.md5(p.read_bytes()).hexdigest()==md5:
            print(name,p.stat().st_size,'verified',md5,flush=True)
            return p
    raise RuntimeError('Cannot verify '+name)
guide=fetch('LabStructure_DynamicTestsOverview_DatasetGuide.pdf.pdf','9bc38813d874774fe9223fc1b1fca7b9')
for i,page in enumerate(PdfReader(guide).pages,1):
    print('GUIDE',i,' '.join(page.extract_text().split()),flush=True)
z=fetch('LabStructure_DynamicTestData.zip','1058d5c7cb370d0b9139ece36929ca0b')
arc=zipfile.ZipFile(z)
def table(n,items):
    if items:
        with (dest/n).open('w') as fp:
            w=csv.DictWriter(fp,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
def inspect(x,k,depth=0):
    if depth>3:return type(x).__name__
    if isinstance(x,dict):return {n:inspect(v,n,depth+1) for n,v in list(x.items())[:30]}
    if isinstance(x,(list,tuple)):return [inspect(z,k,depth+1) for z in x[:10]]
    if not isinstance(x,np.ndarray):return str(x)[:140]
    if x.dtype.kind in 'USO':
        return [str(x.shape)]+[inspect(v,k,depth+1) for v in x.ravel()[:14]]
    info=dict(shape=x.shape,dtype=str(x.dtype))
    if x.size<=25:info['values']=x.tolist()
    elif x.ndim<=2 and min(x.shape)<=24:
        v=x.reshape(1,-1) if x.ndim==1 else x if x.shape[0]<x.shape[1] else x.T
        info.update(finite=bool(np.isfinite(v).all()),min=v.min(1).tolist(),max=v.max(1).tolist(),std=v.std(1).tolist())
    return info
files=[];mats={}
for t in sorted(arc.namelist()):
    if t.endswith('/') or '__MACOSX' in t:continue
    b=arc.read(t)
    row=dict(file=t,size=len(b),sha256=hashlib.sha256(b).hexdigest(),mat_fields='')
    if t.lower().endswith('.txt'):
        print('META',t,b.decode('utf-8',errors='replace')[:3000].replace(chr(10),' / '))
    if t.lower().endswith('.mat'):
        try:
            f=io.BytesIO(b)
            if b'MATLAB 7.3' in b[:128]:
                obj={}
                with h5py.File(f,'r') as db:
                    def visit(n,v):
                        if isinstance(v,h5py.Dataset) and not n.startswith('#'):obj[n]=[v.shape,str(v.dtype)]
                    db.visititems(visit)
            else:
                obj={k:inspect(v,k) for k,v in sio.loadmat(f,simplify_cells=True).items() if not k.startswith('_')}
            row['mat_fields']='|'.join(obj)
            mats[t]=obj
        except Exception as err:
            row['mat_fields']='ERROR '+repr(err)
    files.append(row)
    print(t,row['mat_fields'][:120])
table('inventory.csv',files)
(dest/'schema.json').write_text(json.dumps(mats,ensure_ascii=False,default=str))
(dest/'audit.json').write_text(json.dumps(dict(source='https://doi.org/10.5281/zenodo.15516419',run=os.environ.get('GITHUB_RUN_ID'),commit=os.environ.get('GITHUB_SHA'),files=len(files),mat_ok=len(mats),failures=[r['file'] for r in files if r['mat_fields'].startswith('ERROR')],md5={x.name:hashlib.md5(x.read_bytes()).hexdigest() for x in (z,guide)}),indent=2))

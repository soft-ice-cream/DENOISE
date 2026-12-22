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
print(len(items),flush=True)
print('\n'.join(items[:35]), flush=True)
for k in ['test_cov','und_position1','und_','position']:
    t=next((s for s in items if k in s.lower() and s.lower().endswith('.xlsx')),None)
    if not t:continue
    book=load_workbook(io.BytesIO(archive.read(t)),read_only=True,data_only=True)
    print(t,book.sheetnames)
    for sheet in list(book)[:2]:
        print(sheet.title,sheet.max_row,sheet.max_column)
        for row in sheet.iter_rows(max_row=5,max_col=21,values_only=True):
            print(str([round(x,7) if isinstance(x,float) else x for x in row])[:320])
    book.close()
    if k=='und_position1':break
for t in [s for s in items if 'noise' in s.lower() and s.lower().endswith('.m')][:1]:print(archive.read(t).decode('utf8','replace')[:500])

"""Inputs and source identities. Never recreate a held-out catalogue from a local fit."""
import sys
from pathlib import Path
sys.path.insert(1,str(Path(__file__).resolve().parent.parent/'v5a_7efd3f78_20270101'))
from phasekit import *

import re
import zipfile
import shutil
from functools import lru_cache
import numpy as np

SRC=CACHE.parent/'data_QTF_20270101'
RUN=V1C/'approved_qtf'
FX=V1C/'fx_52968759314'
M=H/'mc_pole_support'
J=H/'sc_joint_ema'
STATUS=V/'results/qtf_status.json'
META=SRC/'artifacts/modified'
INVENT=ROOT/'outputs/mandi/inventory.csv'
PILOT=INVENT.parent/'pilot'
TAGS=('M1','M3','M4','M2-M5','M3-M4','M3-M5')
TASKS=[('Q',i) for i in range(96)]+[('T',i) for i in range(6)]+[('F',i) for i in range(16)]
RONLY='R'
MAIN=('W','Mx','X')
B4=['B'+bits+'.s'+seed for bits in ('00','01','10','11') for seed in '01']
BOTH=['B11.s0','B11.s1']
TARMS=['Raw','Wsingle','B11.s0','3k-EBP.s0']
FARMS=BOTH.copy()
W1={'B2-TimeOnly+EB+Protect-s0':'B11.s0','B2-TimeOnly+EB+Protect-s1':'B11.s1',
    'Protect-row-s0':'B01.s0','Protect-row-s1':'B01.s1','raw':'raw'}
UNITS={'Q':96,'T':6,'F':16}


def part(panel,i):
    return 'Q%02d'%(i//8) if panel=='Q' else panel+str(i//(3 if panel=='T' else 4))


def catalog(panel,i):
    need(panel in ('T','F'),'physical catalogue')
    root=M.parent if panel=='T' else FX if i in (6,10) else SRC
    return root/'mc_pole_support/artifacts'/part(panel,i)/str(i)/'complex.npz'


def ippt_rows(code):
    return [r for r in rows(META/'files.csv') if r['case']==code]


def mandi_rows():
    return sorted([r for r in rows(INVENT) if re.search(r'position[1345]_',r['source'])],
                  key=lambda r:r['source'])


def require_git(path,pointer=None):
    pointer=pointer or path
    g=git('rev-parse',V3+':'+rel(pointer))
    x=path.read_bytes()
    need(hashlib.sha1(('blob '+str(len(x))+'\0').encode()+x).hexdigest()==g,'Git source',pointer.name)
    return g


def verify_inputs():
    t0=time.perf_counter()
    state=read(STATUS)
    need(state['passed'] and str(state['run'])=='52968759314' and state['artifacts_verified']==43 and
         state['guard_flips']==state['width_guard_flips']==0,'V0c')
    need(len(state['baseline_errors_pp'])==18 and max(state['baseline_errors_pp'].values())<.05,'alignment')
    files=dict(state['baseline_hashes'])
    for z in state['shards'].values():
        files.update(z['files'])
    need(len(files)==42,'Run payload')
    check(RUN,files)
    src_log={}
    for i in ('OK.json','archive.csv','files.csv'):
        require_git(META/i,H/'artifacts/modified'/i)
    ok=read(META/'OK.json')
    need(ok['source']==sha(H/'structure_files.py'),'T source')
    check(META,{k:ok['files'][k] for k in ('files.csv','archive.csv')})
    need(len(rows(META/'files.csv'))==216,'truss channel count')
    for row in rows(META/'archive.csv'):
        code=row['case']
        need(code in TAGS and len(ippt_rows(code))==36,'IPPT',code)
        p=SRC/(code+'.7z')
        need(sha(p)==row['sha256'],'IPPT SHA256',code)
        src_log[p.name]=row['sha256']
    need(len(src_log)==6,'IPPT sites')
    for p in (PILOT/'measurements.npz',PILOT/'source.json',INVENT):
        require_git(p)
        src_log[p.name]=sha(p)
    need(read(PILOT/'source.json')['sha']==sha(PILOT/'measurements.npz'),'pilot')
    f=SRC/'mandi-xh.zip'
    src_log[f.name]=sha(f)
    with zipfile.ZipFile(f) as arc:
        needed=mandi_rows()
        need(len(needed)==16,'frame records')
        for row in needed:
            k=row['source']
            member,=[n for n in arc.namelist() if n.endswith('/'+k)]
            need(digest(arc.read(member))==row['sha'],'XLSX',k)
            src_log[k]=row['sha']
    blocks=read(M/'MANIFEST.json')['blocks']
    for panel in ('F','T'):
        for i in range(UNITS[panel]):
            tag=part(panel,i)
            ok=(M.parent if panel=='T' else SRC)/'mc_pole_support/artifacts'/tag/'OK.json'
            need(sha(ok)==blocks[tag],'holdout manifest',tag)
            key=f'{i}/complex.npz'
            h=read(ok)['files'][key]
            need(sha(catalog(panel,i))==h,'held modes',tag,i)
            src_log[tag+'/'+key]=h
    need(len(read(M/'sources.json')['parents'])==96,'Q roster')
    src_log['Q_roster']=sha(M/'sources.json')
    # These are call identities only. Verify each compressed catalogue against the
    # pinned commit without requiring a checkout of unrelated trial directories.
    catalogues=[M/'artifacts'/part(p,i)/str(645600+i if p=='Q' else i)/'calls.csv.gz' for p,i in TASKS]
    tree=git('ls-tree',V3,'--',*[rel(v) for v in catalogues])
    objects={line.split('\t')[1]:line.split()[2] for line in tree.splitlines()}
    need(len(objects)==len(catalogues)==118,'call filenames')
    for p in catalogues:
        data=p.read_bytes()
        need(hashlib.sha1(('blob '+str(len(data))+'\0').encode()+data).hexdigest()==objects[rel(p)],
             'call catalogue',rel(p))
        src_log[p.relative_to(M).as_posix()]=digest(data)
    manifest=SRC/'sc_joint_ema/MANIFEST.json'
    require_git(manifest,J/'MANIFEST.json')
    src_log['J_manifest']=sha(manifest)
    joints=read(manifest)['blocks']
    n=0
    for key,w in joints.items():
        need(re.fullmatch(r'[QS]\d\d|T[01]|F[0-3]',key),'permitted joint block')
        p=SRC/'sc_joint_ema/artifacts'/key/'OK.json'
        need(sha(p)==w['sha256'],'joint block',key)
        src_log['J/'+key+'/OK.json']=w['sha256']
        for member,h in read(p)['files'].items():
            if member.split('/')[-1] not in ('calls.csv.gz','scores.csv.gz','reference.csv.gz'):
                continue
            if member.endswith('reference.csv.gz'):
                if key[0] not in 'QF':
                    continue
                folder=p.parent
            else:
                folder=J/'artifacts'/key
            check(folder,{member:h})
            n+=1
    need(n==540,'joint files',n)
    archive=read(B/'eb_calib/EB_CALIB_SEAL.json')
    prior=read(V/'results/qtf_diag_fx.json')['provenance']['artifacts']
    for shard in state['shards']:
        name='ebcalib-live-'+shard
        p=FX/'52772652208'/(name+'.zip')
        need(sha(p)==prior[name]['sha256'],'R appendix',shard)
        entry='live-'+shard+'-scores.csv.gz'
        with zipfile.ZipFile(p) as arc:
            need(digest(arc.read(entry))==archive['artifacts'][entry],'R score',shard)
        src_log[name]=sha(p)
    return dict(verified=True,verified_joint_members=n,seconds=time.perf_counter()-t0,run=state['run'],run_sha256=files,
                matched_baseline_pp=state['baseline_errors_pp'],public_sha256=src_log,
                local_status=sha(STATUS),old_width_guard_flips=state['width_guard_flips'])


def truss(i):
    """Exactly the time domain input of structure_files.bundle and known_system.load_forces.
    The historical stability audit inside bundle is deliberately not repeated.
    """
    from scipy.signal import resample
    from ippt_audit import load
    code=TAGS[i]
    archive=SRC/(code+'.7z')
    binary=shutil.which('7z') or r'C:\Program Files\7-Zip\7z.exe'
    dest=CACHE/'ippt'/code
    if not (dest/'complete.json').is_file():
        dest.mkdir(parents=True,exist_ok=True)
        subprocess.run([binary,'x','-y',str(archive),'-o'+str(dest),'*.txt','-r'],
                       check=True,capture_output=True)
        save(dest/'complete.json',dict(source=sha(archive)))
    need(read(dest/'complete.json')['source']==sha(archive),'truss extraction')
    positions={}
    for p in dest.rglob('*'):
        if p.suffix.lower()=='.txt':
            need(p.resolve().is_relative_to(dest) and p.name not in positions,'truss path')
            positions[p.name]=p
    native=np.empty((4,3,3,2048))
    forces=np.empty((4,3,16384))
    seen=set()
    for r in ippt_rows(code):
        path=positions[r['name']]
        need(sha(path)==r['file'],'truss bytes',r['name'])
        j,k,h=map(lambda x:int(x)-1,re.search(r'E([1-4])Z_S([1-3])Z_Test_([123])\.txt$',path.name,re.I).groups())
        f,a=load(path)
        need(sha_array(f)==r['force'] and sha_array(a)==r['acc'] and (j,k,h) not in seen,
             'truss physical identity',r['name'])
        seen.add((j,k,h))
        if k==0:
            forces[j,h]=f-f[:192].mean()
        native[j,h,k]=resample(a-a[:192].mean(),2048)
    need(len(seen)==36,'truss coverage')
    return code,native,resample(forces,2048,axis=-1)


def mandi(i):
    """Same published transducer units, pretrigger and force gates as frame_pairs.read_source.
    Use the preverified ZIP without any network I/O and no in-place changes to the frozen loader.
    """
    from scipy.signal import resample
    from openpyxl import load_workbook
    row=mandi_rows()[i]
    key=row['source']
    state='U' if key.startswith('Undamaged') else 'D'+key.split('/')[0][-1]
    site=state+'_p'+re.search(r'position(\d+)_',key)[1]
    roster=read(PILOT/'source.json')['ids']
    if key in roster:
        j=3*roster.index(key)
        with np.load(PILOT/'measurements.npz',allow_pickle=False) as v:
            return site,v['raw'][j:j+3][None],v['force'][j:j+3][None]
    with zipfile.ZipFile(SRC/'mandi-xh.zip') as arc:
        data=arc.read(next(n for n in arc.namelist() if n.endswith('/'+key)))
    need(digest(data)==row['sha'],'F source',i)
    book=load_workbook(io.BytesIO(data),read_only=True,data_only=True)
    cells=book['Data1'].values
    cols,units=next(cells),next(cells)
    Y=np.array(list(cells),dtype=float)
    book.close()
    acc=[cols.index('A'+str(j)) for j in range(1,13)]
    fi=cols.index('F')
    need(np.max(abs(np.diff(Y[:,0])-1/500))<.0001 and all(units[j]=='g' for j in acc)
         and units[fi]=='N','frame units')
    y=Y[:,acc].T*9.80665
    force=Y[:,fi]
    js=np.rint(500*np.array(row['times'].split('|'),float)).astype(int)
    need(len(js)==3 and min(np.diff(js))>7*500,'frame impact roles')
    A0,B0=[],[]
    for n in js:
        pre=slice(n-1125,n-125)
        seg=slice(n-20,n+1980)
        u=y[:,seg]-y[:,pre].mean(1,keepdims=True)
        v=force[seg]-np.median(force[pre])
        v[:5]=0
        v[46:]=0
        need(u.shape==(12,2000) and np.argmax(abs(v))==20,'frame onset')
        A0.append(resample(u,2048,axis=-1))
        B0.append(resample(v,2048))
    return site,np.array(A0)[None],np.array(B0)[None]


@lru_cache(maxsize=1)
def item(panel,i):
    from qtf_net import b
    if panel=='Q':
        t=b.parent(80700+i//8,i%8)
        hist=read(M/'sources.json')['parents'][i]
        need(t[1]==645600+i==hist['uid'] and t[6]['group']==80700+i//8 and
             t[6]['cell']==i%8,'Q parent')
        return t
    site,x,force=truss(i) if panel=='T' else mandi(i)
    return panel,i,site,x,force,None,dict(group=i)


def physical_shots(ps,pn,uid,x,batch,w):
    """Use sealed.tickets' J and paired_sources' V seed/index keys on the verified public samples.
    No request to the downloader in truss.take/frame_pairs.read_source, no extra reference solves.
    """
    jobs,logs=[],[]
    bins=ps.grid(pn)
    idx=(37100 if pn=='F' else 19100)+uid
    seed=(281431 if pn=='F' else 281331) if batch=='O' else ps.SEEDS[pn]
    for a in range(len(x)):
        for h in range(3):
            u=x[a,h]
            if pn=='F':
                (v,k),r=ps.fr.expose(u,bins,idx,h,5,w,seed)
            else:
                (v,k),_,r=ps.p.ip.perturb(u,bins,idx,3*a+h,w,5,seed)
            jobs.append((v,k))
            logs.append(dict(drive=a,hit=h,seed=seed,index=idx,noise=r['innovation']))
    return jobs,logs


def observations(panel,i,record):
    '''Frozen eval_full25k.observations equations with native Windows reconstruction.
    Archived CI scores and native decompositions keep their own platform-specific fingerprints.
    '''
    from qtf_net import b
    ps=b.ps
    pn,uid,site,x,force,modal,ck=record
    keycols=['spectrum','batch','db','cal','kind']
    block=part(panel,i)
    calls=b.load(M/'artifacts'/block/str(uid),'calls').set_index(keycols,verify_integrity=True)
    original=[b.load(J/'artifacts'/block/str(uid),'calls')]
    if panel=='Q':
        original.append(b.load(J/'artifacts'/('S'+block[1:])/str(uid),'calls'))
    import pandas as pd
    joint=pd.concat(original).set_index(keycols,verify_integrity=True)
    base=x[:,:2] if pn=='Q' else x
    raw=base.reshape(-1,x.shape[-2],2048)
    for w in MAIN:
        for batch in 'OV':
            jobs,log=(b.shots(pn,uid,site,x,batch,5,w) if panel=='Q' else physical_shots(ps,pn,uid,x,batch,w))
            y=np.stack([a for a,_ in jobs])
            sc=b.quiet(pn,uid,batch,jobs,log)
            sc['Hot']=sc['L4']*10.**.3
            for db,cal,kind in b.conditions(w):
                if not ((db==5 and cal=='L4') or (pn=='Q' and w in ('Mx','X') and db>=20)):
                    continue
                case=(w,batch,db,cal,kind)
                r,j=calls.loc[case],joint.loc[case]
                need(r['case']==j['case'] and r.Y==j.Y,'immutable call keys',panel,uid,case)
                scale=10**((5-db)/20)
                noise=(y-raw)*scale
                obs=y if db==5 else raw if kind=='Probe' else raw+noise
                k=sc[cal]*scale*scale
                need(k.shape==(*obs.shape[:-1],1025) and np.isfinite(obs).all() and
                     np.isfinite(k).all() and k.min()>0,'native exposure',panel,i,case)
                tag=dict(panel=pn,uid=uid,cluster=ck['group'],site=site,spectrum=w,batch=batch,
                         case=int(r['case']),db=db,cal=cal,kind=kind)
                yield tag,obs.reshape(-1,2048),k.reshape(-1,1025),noise

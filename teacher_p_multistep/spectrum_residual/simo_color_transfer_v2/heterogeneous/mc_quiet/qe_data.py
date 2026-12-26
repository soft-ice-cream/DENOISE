"""Load the same sealed records. Independent quiet timeseries, no record-specific normalizing by the algorithm."""
from qe_core import *
import zipfile, io, re
from openpyxl import load_workbook
from scipy.signal import resample

def pretrigger():
    fr=ps.fr
    items=[]
    for a in fr.p.rows(fr.repo/'outputs/mandi/inventory.csv'):
        if int(re.search(r'position(\d+)_',a['source'])[1]) in (1,3,4,5):
            items.append((a['source'],a))
    assert len(items)==16
    return sorted(items)

def frame_background(uid,x):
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
    return [(y,E) for y in x[0]],info

def preparation(part):
    pn=part[0];i=int(part[1:])
    if pn=='Q':
        return [old.case((80600+i,k),'Q0') for k in range(8)]
    n=3 if pn=='T' else 4
    return [old.case(r,pn) for r in ps.cases(pn) if r[1]//n==i]

def historical(pn,uid):
    return PT/('Q'+str((uid//8-80600)//2) if pn=='Q' else pn)

def shots(pn,uid,site,x,b,db,w):
    if pn=='Q':return old.expose(x,uid,b,db,w)
    if w!='W':
        _,pairs=ps.bundle(pn,uid,site,x,b,db,w)
        return [p for p,_ in pairs],[l for _,l in pairs]
    pairs=[];records=[]
    # W was not in the previous field panel. Pair its innovations with Mx.
    _,color=ps.bundle(pn,uid,site,x,b,db,'Mx')
    for _,t in color:
        a,h,g,s=t['drive'],t['hit'],t['index'],t['seed']
        u=x[a,h];bins=ps.grid(pn)
        if pn=='F':(y,K),l=ps.fr.expose(u,bins,g,h,db,'W',s)
        else:(y,K),_,l=ps.p.ip.perturb(u,bins,g,3*a+h,'W',db,s)
        assert l['innovation']==t['noise']
        pairs.append((y,K))
        records.append(dict(drive=a,hit=h,base=ps.digest(u),observation=ps.digest(y),seed=s,index=g,
            CSD=ps.digest(K),noise=l['innovation'],actual_db=10*np.log10(power(u,bins)/power(y-u,bins))))
    return pairs,records

def calibration(pn,uid,b,jobs,log,book,w):
    bins=ps.grid(pn)
    out={'K':[],'Inf':[],**{'L'+str(k):[] for k in SIZES}}
    for (_,K),row in zip(jobs,log,strict=True):
        a,h=row['drive'],row['hit']
        key=quiet_key(pn,uid,a,h,b)
        quiet=draw_quiet(K,key,max(SIZES))
        info=dict(panel=pn,uid=uid,batch=b,spectrum=w,drive=a,hit=h,seed='-'.join(map(str,key)),db=5,
            quiet=ps.digest(quiet),truth=ps.digest(K))
        out['K'].append(K)
        for name,E in dict(Inf=regularized(K),**estimate(quiet)).items():
            out[name].append(E)
            book['csd'].append(dict(info,cal=name,estimate=ps.digest(E),**quality(K,E,bins)))
    return out

def replay_input(r,jobs,rows,ref):
    genuine=r['panel']=='Q' or r['spectrum']!='W'
    for (y,K),row in zip(jobs,rows,strict=True):
        assert ps.digest(y)==row['observation'] and ps.digest(K)==row['CSD']
        if genuine:
            ix=(ps.old.key(r['panel'],r['uid'],r['batch'],r['db'],r['spectrum']),row['drive'],row['hit'])
            prev=ref.loc[ix]
            for c in ('base','noise','CSD','observation'):assert prev[c]==row[c],(c,ix)
        yield dict(r,drive=row['drive'],hit=row['hit'],source=int(genuine),actual_db=row['actual_db'],
            **{k:row[k] for k in ('base','noise','CSD','observation')})

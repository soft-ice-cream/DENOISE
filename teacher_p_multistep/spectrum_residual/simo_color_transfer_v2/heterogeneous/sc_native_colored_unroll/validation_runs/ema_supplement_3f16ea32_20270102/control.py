"""Isolated EMA supplement, no changes to archived programs or files."""
import os,sys,hashlib,json,traceback,time,platform,subprocess
from pathlib import Path
for k in ('OMP','OPENBLAS','MKL','NUMEXPR'):
    os.environ[k+'_NUM_THREADS']='1'
R=Path(__file__).resolve().parent
B=R.parents[1]
ROOT=B.parents[4]
V=R.parent/'v01_d38d028d_20261231'
T=R.parent/'v2b_7efd3f78_20270101'
S=R.parent/'v5a_7efd3f78_20270101'
C=Path(os.environ['PHASE_CACHE']).resolve()
D=Path(os.environ['ETH_DATA_DIR']).resolve()
HOME=C.parent
PLAN=B/'paper_ema_plan'
PIN='3f16ea32e236be0863f5db5216e1605b4f2390ec'
scope=dict(training=0,model_updates=0,third_specimen_sealed=True,third_specimen_accessed=False,strict_single_channel=True)
sys.path[1:1]=list(map(str,[T,V,S,R.parent/'v5c_closeout_20270101',PLAN]))
os.environ['MPLCONFIGDIR']=str(C/'mpl')
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_bytes())
def save(p,x):
    p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(json.dumps(x,allow_nan=False,indent=2,ensure_ascii=False,default=lambda a:a.tolist())+'\n',encoding='utf8',newline='\n')
def need(ok,*msg):
    if not ok: raise ValueError(msg)
def gate(name,job):
    need(__debug__ and not (R/'HOLD.json').exists(),'halted')
    tic=time.monotonic()
    try:
        data=job()
        save(R/name/'flightcheck.json',dict(**scope,stage=name,passed=True,elapsed=time.monotonic()-tic,results=data))
        print(name,'PASS',flush=True)
    except Exception as e:
        save(R/'HOLD.json',dict(**scope,stage=name,reason=str(e),trace=traceback.format_exc().replace(str(ROOT),'ROOT').replace(str(C),'CACHE'),elapsed=time.monotonic()-tic,environment=[platform.python_version(),platform.machine()],completed=[x.parent.name for x in R.glob('*/flightcheck.json')]))
        raise
def passed(name):
    need(read(R/name/'flightcheck.json')['passed'],name)
def audit():
    import importlib.metadata as meta
    import design,check_cache,master_audit as m,integrity as i
    for p in C,D:
        need(not p.is_relative_to(ROOT) and not any((s/'.git').exists() for s in (p,*p.parents)),p.name)
    plan=design.run(repo=True)
    x=read(m.A/'MASTER_SEAL.json')
    need(x['nodes']==m.node_records() and x['ledger']==m.accounting(),'master')
    counts={}
    for folder in set(m.NODES.values()):
        files=read(folder/'SEAL.json')['sha256']
        for f,h in files.items():
            need((folder/f).resolve().is_relative_to(folder) and sha(folder/f)==h,folder.name,f)
        counts[folder.name]=len(files)
    seal,a,manifest=i.verify_sources()
    for k,v in manifest['downloads'].items():
        need(Path(k).name==k and (D/k).stat().st_size==v['bytes'],k)
        i.confirm(D/k,v['sha256'])
    need(len(manifest['impacts'])==32,'32 tests')
    for j,g in enumerate(manifest['impacts'],1):
        need(set(g['files'])=={f'LabStructure_DynamicTestData/Phase1of2_Impacts/Test-{j}'+s for s in ('.mat','_Impacts.txt')},j)
        for f,h in g['files'].items():
            i.confirm(D/'extracted'/f,h)
    ver=dict(python=platform.python_version(),device='cpu',**{k:meta.version(k) for k in ('numpy','scipy','pandas','torch')})
    need(ver==a['software'],ver,a['software'])
    ver.update({k:meta.version(k) for k in ('threadpoolctl','PyWavelets','matplotlib')})
    cached=check_cache.check(HOME)
    need(cached==read(PLAN/'cache_receipt.json'),'cache')
    return dict(master=sha(m.A/'MASTER_SEAL.json'),archive_members=counts,versions=ver,plan=PIN,design=plan,
                cpu=platform.processor(),hardware_threads=os.cpu_count(),cache=cached,eth_files=64,downloads=2,
                assets=seal,model_calls=0,pLSCF=0,LSFD=0)
if __name__=='__main__':gate('G0_hash',audit)

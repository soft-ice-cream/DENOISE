"""V2b / V2c. Frozen event table and unique 1-versus-2 roles."""
import sys
from pathlib import Path
sys.path.insert(1,str(Path(__file__).resolve().parent.parent/'v5a_7efd3f78_20270101'))
from phasekit import *

import numpy as np
import d431 as d
import eth_ref_check as ref
from geometry import modes,ratio
from functools import lru_cache

ARM=('Raw','Wsingle','W-EBP','SC-Tune.s0','B11.s0','B11.s1')
BASES=('Raw2','W-EBP','Wsingle','SC-Tune.s0')
HYB=('poles+Raw1','poles+Wsingle')
FIT=[(m,(i,)) for m in ARM for i in range(8)]+[('Raw',c) for c in d.PAIR]
AUG=FIT+[(m,(i,)) for m in HYB for i in range(8)]
GATES=(3,4)
V1_ANCHOR='H5'
CODES=(V1_ANCHOR,'W5','H10')
CONDITIONS={'H5':('HetColor',5),'W5':('W',5),'H10':('HetColor',10)}
# Common standard normal draws across both new conditions, independent of every V1 seed.
FRESH=(2027010101,2027010102,2027010103,2027010104)
BOOT=np.random.default_rng(298021).integers(0,16,(4000,16),dtype=np.int64)
UNITS=[(code,r,i) for i in d.TESTS for code in CODES for r in range(1,5)]
NEW=[k for k,(cond,_,__) in enumerate(UNITS) if cond!=V1_ANCHOR]
WIN=('R4_short','R4_long')
EDGES={k:8*j+d.IS for j,k in enumerate(ARM)}
EDGES.update(Raw2=48+d.IT)
EDGES.update({m:76+j*8+d.IS for j,m in enumerate(HYB)})
ALL=(*ARM,'Raw2',*HYB)
DATA=Path(os.environ['ETH_DATA_DIR'])
COUNT=dict(K1=12288,K2_Raw=7168,pLSCF=19456,regular_LSFD=38912,diagnostic_LSFD=12288,LSFD=51200)
NEED=(*ARM,'Raw2')
diag_names={0:'Raw1',1:'Wsingle'}
SUBSET=np.array([d.FID[a] for a in FIT],int)


def key(idx):
    c,r,i=UNITS[idx]
    return f'T{i:02}_{c}_{r}'


def layout(i):
    return d.LAYOUTS[i]['layout']


def role_check():
    need(len(NEW)==256 and len(set(AUG))==len(AUG)==92 and len(FIT)==76 and
         len(UNITS)==384 and len(d.D431)==280 and len(d.IA)==1680,'D431 sizes')
    need(len(set(FRESH))==4 and not (set(FRESH)&set(d.SEEDS)),'seed collision')
    for j,(a,s,t,h) in enumerate(zip(d.IA,d.IS,d.IT,d.IH,strict=True)):
        ref_ids=set(d.A4[a])
        two=set(d.PAIR[t])
        need(s in two and h not in two|ref_ids and not (two&ref_ids),'role overlap',j)
        for m in ALL:
            fit=AUG[EDGES[m][j]]
            need(fit==(('Raw',d.PAIR[t]) if m=='Raw2' else (m,(s,))),'edge map')
    return dict(pairs_per_test=1680,rotations=280,reference_sets=70,leaks=0,
                pair_sha256=sha_array(np.array([d.IA,d.IS,d.IT,d.IH])),
                bootstrap_sha256=sha_array(BOOT),layout_count=16)


def validate_sources():
    manifest=read(ETH/'results/data_manifest.json')
    need(len(manifest['impacts'])==32,'ETH panel')
    for i,g in enumerate(manifest['impacts'],1):
        names={f'LabStructure_DynamicTestData/Phase1of2_Impacts/Test-{i}'+s for s in ('.mat','_Impacts.txt')}
        need(i==g['test'] and set(g['files'])==names,'ETH input file set')
        check(DATA.resolve()/'extracted',g['files'])
    old=read(V/'SEAL.json')
    refs=V1C/'references'
    need(sha(refs/'manifest.json')==old['V1_external_manifests']['references'],'V1 references')
    a=read(refs/'manifest.json')
    need(len(a)==64,'archive reference membership')
    for z in a:
        need(read(refs/(z['key']+'.index.json'))==z,'R4 index')
        check(refs,z['files'])
    led=read(V/'results/fits.json')
    fits={}
    for i in d.TESTS:
        for r in range(1,5):
            k=f'T{i:02}_fresh{r}'
            p=V1C/'fits'/(k+'.index.json')
            need(sha(p)==led['manifest'][k],'V1 index',k)
            z=read(p)
            need(z['key']==k and z['version']==led['version'],'V1 cache version')
            check(p.parent,z['files'])
            fits[k]=sha(p)
    return dict(reference_manifest=sha(refs/'manifest.json'),verified_R4_blocks=len(a),
            fit_indices=fits,reference_pLSCF=0,v1_new_inference=0,ETH_inputs=64)


def reads(p,keys):
    with np.load(p,allow_pickle=False) as z:
        a={k:z[k] for k in keys}
    need(all(np.isfinite(r).all() for r in a.values()),'fit finiteness',p.name)
    return a


@lru_cache(maxsize=2)
def reference(i,window):
    need(window in WIN and i in d.TESTS,'reference request')
    p=V1C/'references'/f'T{i:02}_{window}.json'
    data=read(p)
    need([z['A'] for z in data]==[d.event_key(a) for a in d.A4],'R4 ordering')
    ans=[modes(z['modes']) for z in data]
    need(all(ans),'empty R4')
    return ans


def load_fit(idx):
    code,j,i=UNITS[idx]
    fields=('H','fit','held','f')
    if code=='H5':
        name=f'T{i:02}_fresh{j}'
        p=V1C/'fits'
        r=reads(p/(name+'.npz'),fields)
        r['H']=r['H'][SUBSET]
        r['fit']=r['fit'][:,SUBSET]
        blob=read(p/(name+'.json'))
        roots=[[modes(t[k]) for k in SUBSET] for t in blob]
    else:
        rec=lookup('fits',idx)
        need(rec and rec['id']==idx,'new fit')
        p=CACHE/'fits'
        r=reads(p/(key(idx)+'.npz'),fields)
        roots=[[modes(row) for row in tag] for tag in read(p/(key(idx)+'.json'))]
    need(r['H'].shape==(76,6,len(r['f'])) and r['fit'].shape==(2,*r['H'].shape) and
         r['held'].shape==(8,6,len(r['f'])) and [len(g) for g in roots]==[76,76],'fit input counts')
    return r,roots

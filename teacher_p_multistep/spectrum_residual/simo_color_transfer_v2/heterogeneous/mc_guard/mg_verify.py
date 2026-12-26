"""Rebuild every displayed F1/weak recall, energy ratio and primary decision from sealed folds.
Only the standard library is required. Run from repository root, with A pointing to this directory.
"""
from pathlib import Path
from collections import defaultdict,Counter
from statistics import fmean
import json,csv,gzip,os,hashlib,math,itertools
D=Path(os.environ['A'])
P=D.parent/'mc_quiet'
A=D/'artifacts'
BASE='7c09bcbaebb4f841a24f625efbcc463247380ec2'
HIST='f15e61483018927b7e136d4ec7e14accbdfe147a5d7560497b9063ec4b5d06ea'
PARTS=["T0","T1","F0","F1","F2","F3","Q00","Q01","Q02","Q03","Q04","Q05","Q06","Q07","Q08","Q09","Q10","Q11"]
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_text())
def table(f):
    with (gzip.open(f,'rt') if f.suffix=='.gz' else f.open()) as stream:
        yield from csv.DictReader(stream)
def number(x):return int(float(x or '0'))
def same(a,b):return abs(a-b)/(1+abs(a))
def check_gate(stage,model):
    rows=[r for r in table(stage/'screens.csv') if r['method']==model]
    d=read(stage/'gates.json')
    drift=stage.name=='mgdrift'
    assert len(rows)==(57 if drift else 33)
    yes=Counter()
    for r in rows:
        def passes(use_ci):
            def v(k,s):return float((r.get(k+'_'+s) if use_ci else '') or r[k])
            ok=v('f1_pp','lo')>=-1.
            if r['test']=='White':return ok
            ok=ok and v('held_rel','hi')<=.05
            if r['panel']=='Q':ok=ok and v('weak_pp','lo')>=-2.
            if r['test']!='Low':ok=ok and v('energy_ratio','hi')<=1.05
            return ok
        z=passes(r['test'] in ('High','Probe'))
        assert z==(r['passed']=='True') and passes(False)==(r['point_passed']=='True')
        if not z:yes[r['test']]+=1
    assert sum(yes.values())==d['failures' if drift else 'failed']
    if not drift:
        assert d['needs_head_trial']==(model=='Guard' and any(r['point_passed']=='False' for r in rows))
        prev=list(table(stage/'blind_checks.csv'))
        assert len(prev)==19 and sum(r['passed']=='False' for r in prev)==d['legacy_fail']
        assert d['proceed_instrument']==(not yes and d['legacy_fail']==0)
    return dict(cells=len(rows),failures=dict(yes))

def recompute(pre,summary,model):
    S=A/summary
    def key(row,method,sp):return tuple(row[k] for k in ('panel','kind','db','cal','gate'))+(method,sp)
    seen=set();n=0
    values=defaultdict(lambda:[0.]*8)
    for part in PARTS:
        name=pre+part
        folder=A/name
        assert read(S/'OK.json')['inputs'][name]==sha(folder/'OK.json')
        for v in read(folder/'ledger.json'):
            p=v['panel'],v['uid']
            assert p not in seen
            seen.add(p)
            assert v['inference']==(140 if pre=='S' else 86+int(p[0]=='F'))
        for f in sorted(folder.glob('scores_*.csv.gz')):
            for r in table(f):
                n+=1
                R,C,J,M=map(number,[r['R'],r['P'],r['J'],r['paired']])
                assert M==number(r['rejected'])+J and M+number(r['unmatched'])==C and R>=M
                ff=2*J/(C+R)
                assert abs(ff-float(r['f1']))<1.e-10
                m=r['method'].rstrip('01')
                spec=r['spectrum']
                for w in ([spec,'Color'] if spec in ('R','Mx','X') else [spec]):
                    z=values[key(r,m,w)]
                    z[0]+=1;z[1]+=ff;z[2]+=float(r['forecast'])
                    if r['panel']=='Q':
                        assert r['weak']!='' and r['weak_joint']!=''
                        assert 0<=number(r['weak_joint'])<=number(r['weak'])<=R
                        z[3]+=number(r['weak']);z[4]+=number(r['weak_joint'])
                    else:
                        # No weak-order ground truth exists in either measured panel.
                        assert r['panel'] in ('T','F') and not r.get('weak') and not r.get('weak_joint')
                    z[5]+=float(r['err_energy']);z[6]+=float(r['matched_energy']);z[7]+=float(r['frf'])
    assert Counter(p[0] for p in seen)==dict(T=6,F=16,Q=96)
    assert n==read(S/'OK.json')['scores']
    gaps=defaultdict(list);cells=set()
    for t in ('headline','spectra'):
        for r in table(S/(t+'.csv')):
            k=key(r,r['method'],r['spectrum'])
            assert k in values and k not in cells
            cells.add(k)
            count,f,h,w,j,e,b,z=values[k]
            assert count>0
            gaps['f1'].append(abs(f/count-float(r['f1'])))
            gaps['forecast'].append(same(h/count,float(r['forecast'])))
            gaps['frf'].append(same(z/count,float(r['frf'])))
            if r['panel']=='Q':
                assert w>0
                gaps['weak_recall'].append(abs(j/w-float(r['weak_recall'])))
            else:assert not r['weak_recall']
            if b:gaps['energy'].append(same(e/b,float(r['over_pair'])))
    assert cells==set(values)
    # Rebuild the candidate's point decisions by referencing only the fold counts.
    point_errors=[]
    for r in table(S/'screens.csv'):
        if r['method']!=model:continue
        me=values[key(r,model,r['spectrum'])]
        ref={**r,'cal':r.get('ref_cal') or r['cal']}
        old=values[key(ref,r['ref'],r['spectrum'])]
        assert me[0] and old[0] and me[6]>0 and old[2]>0
        nums={'f1_pp':100*(me[1]/me[0]-old[1]/old[0]),'energy_ratio':me[5]/me[6],
              'held_rel':(me[2]/me[0])/(old[2]/old[0])-1}
        if me[3]:nums['weak_pp']=100*(me[4]/me[3]-old[4]/old[3])
        point_errors.extend(abs(a-float(r[k])) for k,a in nums.items())
    assert max(point_errors)<1.e-7
    gaps['screen_points']=point_errors
    mx={k:max(v) for k,v in gaps.items()}
    assert max(mx.values())<1.e-8,mx
    q=check_gate(S,model)
    print(summary,n,'fold rows',len(cells),'cells',mx,q,flush=True)
    return dict(rows=n,cells=len(cells),counts={k:len(v) for k,v in gaps.items()},max_gap=mx,screen=q)
def main():
    assert sha(P/'MANIFEST.json')==HIST
    prev=read(P/'MANIFEST.json')
    assert len(prev['sha256'])==809
    for k,v in prev['sha256'].items():assert sha(P/k)==v,k
    tuned=read(A/'mgstats/gates.json')['needs_head_trial']
    jobs=[('','mgstats','Guard')]
    if tuned:jobs.append(('U','mgustats','Tune'))
    jobs.append(('S','mgdrift','Tune' if tuned else 'Guard'))
    paths=['mgdiag','mgcontrol','mgsmoke','mgread','mgcredit']+(['mgtrain'] if tuned else [])
    for pre,stats,_ in jobs:paths+=[pre+n for n in PARTS]+[stats]
    assert {f.name for f in A.iterdir()}==set(paths)
    proof={};runs={};studies={}
    for name in paths:
        root=A/name;doc=read(root/'OK.json')
        assert doc['part']==name and doc['updates']==(1024 if name=='mgtrain' else 0)
        assert doc['base']==BASE and doc['previous']==HIST
        assert {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}==set(doc['files'])|{'OK.json','console.log'}
        for k,v in doc['code'].items():assert sha(D/k)==v,k
        for k,v in doc['files'].items():assert sha(root/k)==v,k
        for k in ['dependencies','inputs']:
            for ref,v in doc.get(k,{}).items():assert sha(A/ref/'OK.json')==v,ref
        h,num,h2=(root/'source.txt').read_text().split()
        assert h==h2==doc['head'] and runs.get(num,h)==h and num==str(doc['run'])
        runs[num]=h
        proof[name]=dict(hash=sha(root/'OK.json'),run=num,nfe=doc.get('nfe',0),updates=doc['updates'])
    ck=[]
    if tuned:
        ck=read(A/'mgtrain/OK.json')['events']
        assert {(c['arm'],c['step']) for c in ck}==set(itertools.product(['Tune0','Tune1'],[256,512]))
        for c in ck:
            assert c['parameters']==5707 and c['reload_verified']
            assert c['sha256']==sha(A/'mgtrain'/c['path'])
        losses=list(table(A/'mgtrain/trace.csv'))
        assert len(losses)==1024
        for s in range(512):
            a,b=losses[2*s:2*s+2]
            assert int(a['step'])==int(b['step'])==s+1 and a['physical_sha256']==b['physical_sha256']
    for prefix,stage,model in jobs:studies[stage]=recompute(prefix,stage,model)
    # Check all additive score contributions against the independently reduced folds above.
    credit=read(A/'mgcredit/OK.json')
    attr=list(table(A/'mgcredit/attribution.csv'))
    assert len(attr)==credit['rows']
    underlying={}
    for src,stage in [('P0','mgustats'),('P1','mgdrift')]:
        for r in table(A/stage/'headline.csv'):
            k=(src,r['panel'],r['kind'],r['db'],r['spectrum'],r['cal'],r['gate'],r['method'])
            assert k not in underlying
            underlying[k]=float(r['f1'])
    errors=[]
    for r in attr:
        split=sum(float(r[k]) for k in ('freq_pp','MAC_pp','extra_pp'))
        errors.append(abs(split-float(r['total_pp'])))
        if r['group']!='all':continue
        front=(r['source'],r['panel'],r['kind'],r['db'],r['spectrum'])
        main=underlying[front+(r['cal'],r['gate'],r['method'])]
        ref=front+(('L4',r['gate'],r['method']) if r['ref']=='matched' else (r['cal'],r['gate'],r['ref']))
        errors.append(abs(split-100*(main-underlying[ref])))
    assert max(errors)<1e-8
    for k in ['RESULTS_REPORT.md','DECISION.md','README.md','P2_ELIGIBILITY.md']:
        assert (D/k).stat().st_size>300
    files=sorted(f for f in D.rglob('*') if f.is_file() and f.name!='MANIFEST.json' and '__pycache__' not in f.parts)
    wf={p.name:sha(p) for p in sorted(Path('.github/workflows').glob('audit-spectrum-simoc2-mg*.yml'))}
    result=dict(scope=D.as_posix()+'/',base=BASE,snapshot=os.environ['GITHUB_SHA'],verification=os.environ['GITHUB_RUN_ID'],
        prior=HIST,proof=proof,runs=runs,credit_rows=len(attr),credit_max_gap_pp=max(errors),updates=sum(x['updates'] for x in proof.values()),teacher_updates=0,
        checkpoints=ck,sha256={x.relative_to(D).as_posix():sha(x) for x in files},bytes=sum(x.stat().st_size for x in files),
        workflows=wf,scores=sum(x['rows'] for x in studies.values()),f1_cells=sum(x['cells'] for x in studies.values()),
        max_f1_gap=max(x['max_gap']['f1'] for x in studies.values()),studies=studies,
        signed_teacher_rows=sum(v['nfe'] for v in proof.values()))
    print('verified',len(files),result['scores'],result['f1_cells'],result['max_f1_gap'])
    f=D/'MANIFEST.json'
    if f.exists():
        prior=read(f)
        for k in result:
            if k not in ('snapshot','verification'):assert prior[k]==result[k],k
        return
    f.write_text(json.dumps(result,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
if __name__=='__main__':main()

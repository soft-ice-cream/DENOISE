"""Read-only reaggregation with the Python standard library, independent of pandas and PyTorch."""
from pathlib import Path
from collections import defaultdict, Counter
from statistics import fmean
import json,csv,gzip,os,hashlib,math,itertools
D=Path(os.environ['A'])
P=D.parent/'mc_fidelity'
A=D/'artifacts'
S=A/'qestats'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_text())
def table(f):
    with (gzip.open(f,'rt') if f.suffix=='.gz' else f.open()) as stream:
        yield from csv.DictReader(stream)
def main():
    assert sha(P/'MANIFEST.json')=='222ef229f2960e016f3516ea540242b7c72a2bf4ea23e2973744db8d52c06e92'
    for k,v in read(P/'MANIFEST.json')['sha256'].items():assert sha(P/k)==v,k
    paths=['qecontrol','qesmoke','T0','T1']+['F'+str(i) for i in range(4)]+['Q%02d'%i for i in range(12)]+['qestats']
    proof={};runs={};seen=set()
    for name in paths+['qefield']:
        root=A/name;doc=read(root/'OK.json')
        assert doc['part']==name and doc['updates']==0
        assert {p.name for p in root.iterdir()}==set(doc['files'])|{'OK.json','console.log'}
        for k,v in doc['code'].items():assert sha(D/k)==v,k
        for k,v in doc['files'].items():assert sha(root/k)==v,k
        h,num,h2=(root/'source.txt').read_text().split()
        assert h==h2==doc['head'] and runs.get(num,h)==h
        runs[num]=h
        proof[name]=dict(hash=sha(root/'OK.json'),run=num,nfe=doc.get('nfe',0),replay=doc.get('verified',0))
        if name not in ('qestats','qefield'):
            assert proof[name]['hash']==read(S/'OK.json')['inputs'][name]
        if name in paths[2:-1]:
            for v in read(root/'ledger.json'):
                i=v['panel'],v['uid']
                assert i not in seen
                seen.add(i)
    assert Counter(k[0] for k in seen)==dict(T=6,F=16,Q=96)
    assert proof['qefield']['hash']==read(S/'field_replication.json')['hash']
    assert proof['qefield']['run']=='51895283260'
    for n,v in read(A/'qefield/OK.json')['inputs'].items():assert proof[n]['hash']==v
    fp=read(A/'Q10/fingerprint.json')
    assert fp['qualified'] and fp['mismatches']==0 and fp['run']==proof['Q10']['run']
    assert len(fp['checks'])==112 and all(x['equal'] and x['legacy_max_abs']==0 and x['observed']==x['historical'] for x in fp['checks'])
    assert all(proof[k]['run']=='51891264931' for k in paths[2:-1] if k!='Q10')
    # Raw per-fold rows. The design is balanced across seeds, hammers and colors.
    def key(row,method,sp):
        return tuple(row[k] for k in ('panel','kind','db','cal','gate'))+(method,sp)
    held=defaultdict(list);f1=defaultdict(list);w=Counter();j=Counter();energy=Counter();noise=Counter()
    rows=0
    for name in paths[2:-1]:
        for f in sorted((A/name).glob('scores_*.csv.gz')):
            for r in table(f):
                rows+=1
                R,P0,J,C=[int(float(r[x])) for x in ['R','P','J','paired']]
                assert C==int(float(r['rejected']))+J and C+int(float(r['unmatched']))==P0 and R>=C
                ff=2*J/(P0+R)
                assert abs(ff-float(r['f1']))<1.e-10
                m=r['method']
                if m.startswith('B') or r['spectrum']=='W':continue
                z=key(r,m.replace('0','').replace('1',''),'Color' if r['spectrum'] in ('Mx','X','R') else r['spectrum'])
                f1[z].append(ff)
                held[z].append(float(r['forecast']))
                w[z]+=int(float(r.get('weak') or '0'));j[z]+=int(float(r.get('weak_joint') or '0'))
                energy[z]+=float(r['err_energy']);noise[z]+=float(r['noise_energy'])
    dif=[];weak=[];eg=[];hgap=[]
    cells=set()
    for r in table(S/'headline.csv'):
        z=key(r,r['method'],r['spectrum']);cells.add(z)
        dif.append(abs(fmean(f1[z])-float(r['f1'])))
        hgap.append(abs(fmean(held[z])-float(r['forecast'])))
        if w[z]:weak.append(abs(j[z]/w[z]-float(r['weak_recall'])))
        if noise[z]:eg.append(abs(energy[z]/noise[z]-float(r['rel_energy']))/(1+float(r['rel_energy'])))
    assert cells==set(f1)
    assert max(dif+weak+eg+hgap)<1e-8
    assert len(list(table(S/'high_snr_components.csv')))==90
    for r in table(S/'high_snr_components.csv'):
        assert float(r['y_floor']) <= float(r['y_ceiling'])+1.e-10
        for k in ['added','probe']:
            assert abs(float(r[k+'_A'])-float(r[k+'_MC'])-float(r[k+'_net']))<1e-7
    assert len(list(table(S/'breaks_join.csv')))==69
    assert len(list(table(S/'no_harm.csv')))==96
    assert len(list(table(S/'blind_gate.csv')))==19
    assert len(list(table(S/'frame_background.csv')))==80
    ctab=list(table(S/'chain_decomposition.csv'))
    assert len(ctab)==300
    for r in ctab:
        s=sum(float(r[c]) for c in ['denominator','removed','reassign','lsfd'])
        assert abs(float(r['f14'])-float(r['f13'])-s)<1e-9
        assert abs(float(r['J4'])-float(r['J3'])-float(r['gained'])+float(r['lost']))<1e-8
    for r in table(S/'truss_split.csv'):
        s=sum(float(r[c]) for c in ['D0_pp','dN_pp','dF_pp','freq_pp','den_pp'])
        assert abs(s-float(r['F1']))<1e-8
    for r in table(S/'assignment_changes.csv'):
        assert float(r['paired_new'])-float(r['paired_lost'])==float(r['paired'])
        assert float(r['joint_new'])-float(r['joint_lost'])==float(r['J'])
    for r in table(S/'white_leakage.csv'):
        if r['cal']=='K':assert not any(float(r[k]) for k in ('shift','f1_diff','forecast_diff','frf_diff'))
    gates=read(S/'gates.json')
    assert gates['harm_pass']==all(r['passed']=='True' for r in table(S/'no_harm.csv') if r['method']=='A')
    assert gates['blind_pass']==all(r['passed']=='True' for r in table(S/'blind_gate.csv'))
    assert gates['training']['trigger']==(gates['training']['drop_A']['lo']>0 and gates['training']['extra']['lo']>0)
    assert rows==sum(int(float(r['scores'])) for r in table(S/'ledger.csv'))
    files=sorted(f for f in D.rglob('*') if f.is_file() and f.name!='MANIFEST.json' and '__pycache__' not in f.parts)
    wf={p.name:sha(p) for p in sorted(Path('.github/workflows').glob('audit-spectrum-simoc2-qe*.yml'))}
    assert len(wf)==8
    # Assembly published existing results. It did not run inference.
    runs['51899958113']='2b8e67fcd64f9fc64f4503ea4f9c28c20feb92b6'
    result=dict(scope=D.as_posix()+'/',base='be770015d46523c06bfae5be406521e58056c302',snapshot=os.environ['GITHUB_SHA'],
        verification=os.environ['GITHUB_RUN_ID'],prior=sha(P/'MANIFEST.json'),proof=proof,runs=runs,updates=0,
        sha256={x.relative_to(D).as_posix():sha(x) for x in files},bytes=sum(x.stat().st_size for x in files),
        workflows=wf,scores=rows,f1_cells=len(dif),weak_cells=len(weak),energy_cells=len(eg),max_f1_gap=max(dif),
        max_held_gap=max(hgap),max_weak_gap=max(weak),max_scaled_energy_gap=max(eg),rechecked=sum(proof[k]['replay'] for k in paths[2:-1]),
        qualified_probe_rows=fp['nfe'],signed_teacher_rows=sum(proof[k]['nfe'] for k in paths[2:-1]))
    print('verified',len(files),rows,len(dif),max(dif),max(weak),max(eg))
    f=D/'MANIFEST.json'
    if f.exists():
        prior=read(f)
        for k in result:
            if k not in ('snapshot','verification'):assert prior[k]==result[k],k
        return
    f.write_text(json.dumps(result,sort_keys=True,indent=2,ensure_ascii=False)+'\n')
if __name__=='__main__':main()

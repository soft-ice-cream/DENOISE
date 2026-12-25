"""Independent wide audits of all saved tables, no teacher execution."""
from pathlib import Path
import hashlib,json,csv,sys
import numpy as np
from collections import defaultdict,Counter
root=Path(__file__).resolve().parent
D=root/'artifacts'
dst=D/sys.argv[1]
repo=root.parents[4]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def readcsv(p):
    with p.open() as f:return list(csv.DictReader(f))
def write(n,t):
    with (dst/(n+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for x in t for k in x)))
        w.writeheader();w.writerows(t)
def save(p,d):p.write_text(json.dumps(d,allow_nan=False,indent=1)+'\n')
def check(p):
    doc=json.loads((p/'OK.json').read_text())
    for k,v in doc['files'].items():
        assert sha(p/k)==v
        files[str((p/k).relative_to(repo))]=v
    files[str((p/'OK.json').relative_to(repo))]=sha(p/'OK.json')
    return doc
files={};src={};billed=0
prior=check(root.parent/'spatial'/'artifacts'/'vecclose')
assert prior['updates']==0
billed+=prior['sample_equivalents']
maxerr=0.;tally={};frozen={}
gap=[];merits=[]
def score(t):
    R,P,J=[int(t[q]) for q in ('R','P','J')]
    assert P+R>0
    return 2*J/(P+R)
for tag,prefix,na in [('clocksum','T',7),('clockgate','K',8)]:
    summary=check(D/tag)
    assert summary['updates']==0
    rows=[]
    for j in range(6):
        u=f'{prefix}{j:02d}';d=D/u
        p=check(d)
        assert sha(d/'OK.json')==summary['inputs'][u]
        for k,v in p['source'].items():
            assert sha(repo/k)==v
            if k in src:assert src[k]==v
            src[k]=v
        assert p['updates']==0 and p['teacher']==summary['teacher'] and p['bs']==summary['bs']
        assert p['nfe']*6==summary['nfe']
        billed+=p['nfe']
        rows+=readcsv(d/'scores.csv')
    assert len(rows)==summary['scores']
    tally[tag]=len(rows)
    panels=defaultdict(list);assoc=defaultdict(dict)
    for t in rows:
        k=t['dataset']+'-'+t['anchor']
        v=score(t)
        maxerr=max(maxerr,abs(v-float(t['f1'])))
        assert int(t['paired'])==int(t['P'])-int(t['unmatched'])
        assert int(t['J'])==int(t['paired'])-int(t['rejected'])
        for a in [t['spectrum']]+(['color'] if t['spectrum']!='W' else []):
            panels[k,a,t['method']].append(t)
            key=t['dataset'],a,t['method'],t['id'],t['spectrum'],t['db'],t['holdout']
            assert t['anchor'] not in assoc[key]
            assoc[key][t['anchor']]=t
    for r in readcsv(D/tag/'summary.csv'):
        if '/' in r['area']:continue
        key=r['panel'],r['area'],r['method'];t=panels[key]
        assert len(t)==int(r['n'])
        vv=[score(q) for q in t];delta=abs(sum(vv)/len(vv)-float(r['f1']))
        maxerr=max(maxerr,delta)
        hit=sum(int(q['J']) for q in t)
        report=sum(int(q['P']) for q in t);ref=sum(int(q['R']) for q in t)
        extra=sum(int(q['unmatched']) for q in t)
        if r['area'] in ('color','W'):
            merits.append(dict(stage=tag,panel=key[0],area=key[1],method=key[2],conditions=len(t),references=ref,
                  reports=report,correct=hit,missed=ref-hit,unmatched=extra,failed_mac=report-extra-hit,
                  precision=hit/report if report else None,recall=hit/ref if ref else None,
                  pooled_f1=2*hit/(report+ref),mean_f1=np.mean(vv)))
    b='physical' if prefix=='T' else 'same'
    hist=defaultdict(list)
    for key,v in assoc.items():
        if b not in v:continue
        t=v[b];r=v['held']
        assert t['digest']==r['digest'] and t['P']==r['P']
        hist[key[:3]].append((score(t)-score(r),int(t['J'])-int(r['J']),int(t['R'])-int(r['R'])))
    for (s,a,m),pairs in hist.items():
        e,j,k=np.array(pairs).T
        gap.append(dict(stage=tag,view=b,dataset=s,area=a,method=m,n=len(e),mean_delta=e.mean(),
                  mean_abs=np.abs(e).mean(),max_abs=np.abs(e).max(),higher=int((e>0).sum()),lower=int((e<0).sum()),
                  changes_J=int((j!=0).sum()),changes_R=int((k!=0).sum())))
    frozen[tag]=summary['shard_head']
assert billed==410112 and maxerr<1e-12
write('recall',merits);write('reference_gap',gap)
save(dst/'inputs.json',files)
for n in ('joint_total.py','aggregate.py','collect.py','DRIVE_PROTOCOL.md','PROTOCOL.md'):
    src[str((root/n).relative_to(repo))]=sha(root/n)
save(dst/'sources.json',src)
wf={str(v.relative_to(repo)):sha(v) for v in (repo/'.github/workflows').glob('audit-spectrum-simoc2-clock*.yml')}
assert len(wf)>=5
save(dst/'workflows.json',wf)
# One fixed, auditable example from each measured-force set, no selection by outcome.
import matplotlib.pyplot as plt
gallery=['# 四参考模拟频响分图','',
'数据保留六组力各自的第一个模拟结构，统一为六阶、低阻尼、分离和 0 dB 相关有色 R。K00 单独出图。采用同一条件各方法及干净目标的统一坐标。频率 160–1200 Hz，4 Hz 间隔。每张图仅含一个方法。第一种为四输入三响应整个频响矩阵的 Frobenius 范数，第二种为单条 E1→S1。两种纵坐标各画线性与对数。图上频率虚线为带内真实阻尼振荡频率，可能在单条传递列不形成明显峰。图上极点位置只作评分标记。已知模型使用实测锤击力，响应由模拟得到。实测数据未作为干净真值。','',
'整组模拟的定量结论见[报告](../../DRIVE_RESULTS.md)。这些图只用于核对原始复数输出，数据表见图上方链接。','']
summary=[];tested=0
for j in range(6):
    p=D/f'K{j:02d}'
    ss=readcsv(p/'scores.csv')
    vals={t['method']:t for t in ss if t['dataset']=='sim' and t['spectrum']=='R' and t['db']=='0' and t['cell']=='0'}
    import gzip
    with gzip.open(p/'modes.csv.gz','rt') as f:
        loc=[float(v['fd']) for v in csv.DictReader(f) if v['method']=='raw' and v['dataset']=='sim' and
              v['spectrum']=='R' and v['cell']=='0' and v['db']=='0']
    assert len(loc)==6 and len(vals)==8
    with np.load(p/'sim.npz') as data:
        freq=data['freq']
        t={'same':data['same'],**{k:data[k] for k in vals}}
        for k,r in vals.items():
            a=np.linalg.norm(t[k]-t['same'])/np.linalg.norm(t['same'])
            assert abs(a-float(r['rel']))<1.e-11
            tested+=1
        for k,h in t.items():
            for i,f in enumerate(freq):
                summary.append(dict(group=j,method=k,hz=f,all_norm=np.linalg.norm(h[...,i]),
                                    e1s1_real=h[0,0,i].real,e1s1_imag=h[0,0,i].imag,e1s1_abs=abs(h[0,0,i])))
        # Keep the gallery compact: the first physical system receives both plot types.
        if j:continue
        for typ in ['matrix','E1S1']:
            title='3 x 4 FRF matrix norm' if typ=='matrix' else 'E1 to S1 accelerance'
            ylabel='Norm  (m/s²)/N' if typ=='matrix' else 'Magnitude  (m/s²)/N'
            gallery+=['## K00 / '+title,'','[复频响数组](../K00/sim.npz) · [逐项复算表](examples.csv)','',
                      '| 输入或方法 | 线性 | 对数 | 联合 F1 % | 复 FRF 误差 |','|:---|:---|:---|---:|---:|']
            u={k:(np.linalg.norm(v,axis=(0,1)) if typ=='matrix' else abs(v[0,0])) for k,v in t.items()}
            top=max(float(max(a)) for a in u.values());lo=min(float(min(a)) for a in u.values())
            assert lo>0
            for key,y in u.items():
                tag='Clean' if key=='same' else key
                links=[]
                for kind in ('linear','log'):
                    fig,ax=plt.subplots(figsize=(8.7,3.65))
                    fig.subplots_adjust(top=.77,right=.97,left=.115,bottom=.20)
                    fig.text(.04,.90,'K00    /    '+tag,fontsize=14,fontweight='bold',color='#17324d')
                    fig.text(.04,.827,title+'    |    delayed shared noise, 0 dB    |    2 impacts per position    |    dashed lines: physical poles',fontsize=8.3)
                    for f in loc:ax.axvline(f,ls='--',color='#cb842e',lw=.75,alpha=.82)
                    ax.plot(freq,y,lw=1.35,color='#076b82')
                    if kind=='log':ax.set_yscale('log')
                    ax.set_ylim((0,1.1*top) if kind=='linear' else (lo*.75,top*1.5))
                    ax.spines[['top','right']].set_visible(False)
                    ax.set_xlim(freq[0],freq[-1]);ax.grid(axis='y',alpha=.2)
                    ax.set_xlabel('Frequency (Hz)');ax.set_ylabel(ylabel)
                    path=typ+'_'+tag.replace('+','plus')+'_'+kind+'.png'
                    fig.savefig(dst/path,dpi=140);plt.close(fig)
                    links.append('['+('线性' if kind=='linear' else '对数')+']('+path+')')
                r=vals.get(key)
                gallery.append('| '+' | '.join([tag,*links,('%.2f'%(100*score(r))) if r else '—',('%.4f'%float(r['rel'])) if r else '0'])+' |')
            gallery.append('')
gallery.extend(['## 其他结构复数数组','', ' · '.join(f'[K{i:02d}](../K{i:02d}/sim.npz)' for i in range(1,6)), '',
    'K00 出图，另五组保留计算数据。联合 F1 和误差针对四个锤位与三个响应总体。单条曲线仅供定位。'])
(dst/'GALLERY.md').write_text('\n'.join(gallery)+'\n',encoding='utf8')
write('examples',summary)
assert tested==48

ok=dict(verified_individual_frfs=tested,shas=frozen,records=len(files),maxerr=maxerr,nfe_total=billed,timing_counts=tally,
           updates=0,files={k.name:sha(k) for k in sorted(dst.glob('*')) if k.is_file() and k.suffix!='.log'})
save(dst/'OK.json',ok)
print(ok,flush=True)

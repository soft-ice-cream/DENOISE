"""Plots from sealed simultaneous physical-unit signals; no denoising or identification."""
import numpy as np
from pathlib import Path
from crio import rows,verify,write_ok,sha,sha_bytes
import matplotlib.pyplot as plt
import sys
root=Path(__file__).resolve().parent/'artifacts'
out=root/sys.argv[1];src=root/'E00'
assert verify(src)['updates']==0 and verify(root/'emaresults')['records']==12384
g=[r for r in rows(src/'metrics.csv') if int(r['n'])==1 and ((r['method'],r['spectrum'],r['db'])==('clean','-1','native') or (r['spectrum']=='R' and r['db']=='0'))]
tech=['clean','raw','MU','M','SU','S','Wjoint','Wpool']
captions=['Reference','Noisy','White, dense','Spectrum, dense','White, sparse','Spectrum, sparse','Joint Wiener','Pooled Wiener']
colors=['#183f5f','#798996','#7153a0','#007862','#9c6392','#1a819e','#bd6119','#985348']
style={'axes.spines.top':False,'axes.spines.right':False,'font.size':11}
plt.rcParams.update(style)
article=['# 异谱共源扰动下的驱动点频响','',
    '选取固定编号 0–3 的首批结构，两个敲击位置均保留，按编号展示，没有按表现筛选。带内条件期望 0 dB。每张图只画同一个驱动点的一个方法，各方法共用纵轴范围。联合 F1 用全部测点共同辨识，不能从单路峰数直接读出。矩阵频响用同窗锤力和时域信号直接相除。','',
    '[原始复力谱、时序和几何](../E00/cases.npz) · [每条记录的统计](../E00/metrics.csv) · [逐极点误差](../E00/poles.csv) · [原始谱和噪声源身份](../E00/exposure.csv)','',
    '数组键以 p{结构号}q{位置号}_ 开头。xyz 为无量纲位置，force 为含采集前段修正的力谱，bins 为受力有效频格，K 为机械复留数系数，不是扰动互谱。其余 clean、raw、MU、M、SU、S、Wjoint、Wpool 为各测点加速度，按行排列。图中的圆点是无噪参考固有频率在横轴的位置，用于定位，不保证在驱动点构成可见峰。','']
count=0;error=[];forward={}
with np.load(src/'cases.npz',allow_pickle=False) as z:
    for i in range(4):
        for j in range(2):
            p=f'p{i}q{j}_'
            meta={q['method']:q for q in g if int(q['id'])==i and int(q['drive'])==j}
            assert set(meta)==set(tech)
            r=meta['clean'];d=int(r['q'])
            bins=z[p+'bins'];f=bins/4.
            force=z[p+'force'][bins];nat=abs(z[p+'poles'])/(2*np.pi)
            freq={m:np.fft.rfft(z[p+m])[:,bins]/force for m in tech}
            for arm,h in freq.items():
                delta=np.linalg.norm(h-freq['clean'])/np.linalg.norm(freq['clean'])
                error.append(abs(float(meta[arm]['rel_frf'])-delta))
                forward[p+arm]=h[d]
            forward[p+'freq']=f
            ceiling=max(abs(x[d]).max() for x in freq.values())
            floor=10**np.floor(np.log10(ceiling)-4)
            ymax=ceiling*1.35
            kind='简支梁' if i%2==0 else '简支板'
            variant='比例阻尼' if i<2 else '非比例阻尼'
            name=('Beam' if i%2==0 else 'Plate')+('  /  proportional' if i<2 else '  /  coupled damping')
            article.extend([f'## {kind} · {variant} · 结构 {i} · 激励 {j}',
                 '',f'驱动点通道索引 {d}，共 {r["c"]} 路。幅值对数图在 {floor:g} /kg 以下线性延伸至零。','',
                 '|方法|线性幅值|对数幅值|驱动点误差|全部通道复 FRF 误差|联合命中 / 报告|联合 F1|','|:---|:---|:---|---:|---:|---:|---:|'])
            for m,lab,col in zip(tech,captions,colors):
                rec=meta[m];linear=f'{p}{m}_linear.png';log=f'{p}{m}_log.png'
                for logarithmic,path in [(False,linear),(True,log)]:
                    fig,ax=plt.subplots(figsize=(10,4.1))
                    fig.subplots_adjust(left=.105,right=.975,top=.79,bottom=.175)
                    if logarithmic:ax.set_yscale('symlog',linthresh=floor,linscale=.68)
                    ax.set(xlim=(10,220),ylim=(0,ymax if logarithmic else ceiling*1.10),
                           xlabel='Frequency (Hz)',ylabel='Driving-point accelerance (1/kg)')
                    ax.grid(axis='y',alpha=.18)
                    ax.plot(f,abs(freq[m][d]),color=col,lw=1.18)
                    ax.scatter(nat,np.full(len(nat),1.015),s=13,color='#606c76',
                               transform=ax.get_xaxis_transform(),clip_on=False)
                    fig.text(.105,.925,lab,color=col,size=16,weight='bold')
                    fig.text(.975,.925,name+'  /  '+p[:-1]+'  /  R, 0 dB',ha='right',color='#24435d')
                    side='Log, linear below %.0e'%floor if logarithmic else 'Linear amplitude'
                    fig.text(.105,.857,'Joint F1 %.1f%%     Driving-point relative error %.3f'%(
                             100*float(rec['joint_f1']),float(rec['drive_frf'])),color='#24435d')
                    fig.text(.975,.857,side,ha='right',color='#24435d')
                    fig.savefig(out/path,dpi=120);plt.close(fig);count+=1
                article.append('|%s|[线性](%s)|[对数](%s)|%.4f|%.4f|%s / %s|%.2f%%|'%(m,linear,log,
                    float(rec['drive_frf']),float(rec['rel_frf']),rec['joint'],rec['reported'],100*float(rec['joint_f1'])))
            article.append('')
assert max(error)<1.e-8 and count==128
np.savez_compressed(out/'driving_frf.npz',**forward)
article.insert(5,'[八组驱动点复频响数组](driving_frf.npz)\n')
(out/'GALLERY.md').write_text('\n'.join(article),encoding='utf8')
write_ok(out,nfe=0,updates=0,script=sha(Path(__file__)),source=sha(src/'OK.json'),figures=count,frf_check=max(error))

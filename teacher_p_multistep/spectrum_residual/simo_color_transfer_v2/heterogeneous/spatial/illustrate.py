"""Charts and checksum audit for the two completed runs. No additional inference."""
from verify_common import *
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10,
    'axes.titleweight':'bold','axes.facecolor':'#fbfcfe','figure.facecolor':'white','savefig.facecolor':'white',
    'text.color':'#16344b','axes.labelcolor':'#16344b','axes.edgecolor':'#c6d4df','xtick.color':'#2b475e','ytick.color':'#2b475e'})
blue='#245481'; teal='#007d73';gray='#687789';purple='#745ca6';orange='#c15b23';red='#ad4330';sand='#d6a946'
root=D/'vecarrays';real=D/'vectruss'
info=verify(root);obs=verify(real)
contracts={};ledger=[]
for name,ctrl in [('vecarrays',info),('vectruss',obs)]:
    assert ctrl['updates']==0 and ctrl['nfe']==0 and ctrl['stats']==sha(A/'verify_common.py')
    for k,v in ctrl['source'].items():
        assert sha(repo/k)==v,k
        contracts[k]=v
    assert ctrl['script']==sha(A/('panel_stats.py' if name=='vecarrays' else 'field_stats.py'))
    for s,h in ctrl['jobs'].items():assert sha(D/s/'OK.json')==h
    for s in [*ctrl['jobs'],name]:
        one=verify(D/s)
        for k,v in one['files'].items():ledger.append(dict(path=s+'/'+k,size=(D/s/k).stat().st_size,sha256=v))
assert info['upstream']==64512 and obs['upstream']==41472
for k,v in verify(D/'vectest')['files'].items():ledger.append(dict(path='vectest/'+k,size=(D/'vectest'/k).stat().st_size,sha256=v))
tab(out/'ledger.csv',ledger)
save(out/'source.json',contracts)
allgeom={(r['group'],r['method']):r for r in rows(root/'averages.csv')}
panel={k[1]:v for k,v in allgeom.items() if k[0]=='all'}
fld={(r['N'],r['method']):r for r in rows(real/'main.csv') if r['dataset']=='new'}
paired={n:{k[1]:v for k,v in fld.items() if k[0]==n} for n in ['1','2']}
methods=['raw','Wjoint','MU','M','Norm','Dir','Amp','Ph','Axis','Radius','Proj']
titles=['Raw H1','Joint Wiener','White MU','Spectral M','MU direction','M direction','M magnitudes','M phases','Complex projection','Projection modulus','Nonnegative ray']
tints=[gray,sand,blue,teal,orange,purple,'#598eaa','#558b55','#26668e','#677582','#677582']
fig,axs=plt.subplots(1,3,figsize=(12.8,5.8),layout='constrained')
for i,(ax,t,r) in enumerate(zip(axs,['Array   /   one hit','Truss   /   one hit per location','Truss   /   two hits per location'],[panel,paired['1'],paired['2']])):
    arms=methods if i==0 else methods+['Col']
    b=ax.barh(np.arange(len(arms)),[100*num(r[n]['joint_f1']) for n in arms],height=.69,color=(tints+[red])[:len(arms)])
    ax.set_yticks(np.arange(len(b)),(titles+['Separate columns'])[:len(b)])
    ax.set_title(t,loc='left',fontsize=11,pad=13);ax.invert_yaxis()
    ax.bar_label(b,fmt='%.1f',padding=4,fontsize=9)
    ax.set_xlim(0,99 if i==0 else max(55,1.22*max(u.get_width() for u in b)))
    ax.grid(axis='x',alpha=.13);ax.set_axisbelow(True)
    ax.set_xlabel('Joint F1 (%)')
fig.suptitle('Frequency and mode shape together    |    Added colored noise, 0 and 5 dB',fontsize=14,weight='bold')
fig.savefig(out/'overview.png',dpi=145);plt.close(fig)
fact=rows(real/'main_factors.csv')
f=[s for s in fact if s['case']=='pooled' and s['spectrum']=='color' and s['db']=='both']
assert len(f)==8
fig,axs=plt.subplots(1,2,figsize=(13.3,5.2),layout='constrained')
terms=['only_pair_pp','poles_pp','direction_pp','drive_pp','reports_pp','unresolved_pp']
leg=['New / lost matches','Pole set','Output directions','Drive weights','Report count','Unresolved']
colors=[blue,teal,orange,purple,gray,red]
for i,ax in enumerate(axs):
    rr=[next(q for q in f if q['N']==str(i+1) and q['dataset']==ds) for ds in ('replay','stream1','stream2','new')]
    x=np.arange(4);above=np.zeros(4);below=above.copy()
    for name,c in zip(terms,colors):
        z=np.array([float(r[name]) for r in rr])
        ax.bar(x,z,bottom=np.where(z>0,above,below),width=.58,color=c)
        above+=np.maximum(z,0);below+=np.minimum(z,0)
    all0=np.array([float(r['total_pp']) for r in rr])
    assert np.max(abs(all0-above-below))<1e-9
    ax.scatter(x,all0,marker='D',s=45,c='black',edgecolor='white',zorder=3)
    ax.axhline(0,lw=.8,color='#32485b');ax.set_xticks(x,['Replay','Noise A','Noise B','A/B mean'])
    ax.set_ylabel('M minus MU, joint F1 (percentage points)')
    ax.grid(axis='y',alpha=.12);ax.set_axisbelow(True)
    ax.set_title(['One hit per location','Two hits per location'][i],loc='left')
    if i==0:
        ax.legend([Patch(color=c) for c in colors]+[Line2D([],[],color='black',lw=0,marker='D')],leg+['Total'],
            ncol=2,fontsize=8,loc='upper left',bbox_to_anchor=(-.05,-.095),frameon=False)
handles=[Patch(color=c) for c in colors]
fig.suptitle('Four-reference truss    |    What changed the score?',weight='bold',fontsize=14)
fig.savefig(out/'crossed.png',dpi=140);plt.close(fig)
geom=[r for r in rows(root/'comparisons.csv') if r['key']=='joint_f1']
fig,axes=plt.subplots(1,2,figsize=(11.5,6),layout='constrained')
for ax,(a,b),color in zip(axes,[('Norm','M'),('M','MU')],[orange,teal]):
    groups=['all','Mx','R','Pink','0dB','5dB','beam','plate','classical','coupled','drive0','drive1']
    for j,g in enumerate(groups):
        z=next(r for r in geom if (r['group'],r['first'],r['second'])==(g,a,b))
        x,y,v=[100*float(z[q]) for q in ['low','high','delta']]
        ax.plot([x,y],[j,j],lw=1.8,c=color)
        ax.scatter([v],[j],s=51 if j==0 else 28,color=color)
    ax.axvline(0,color=gray,ls='--',lw=1);ax.set_yticks(range(len(groups)),['All','Sensor spectra','Shared source','Pink + lines','0 dB','5 dB','Beam','Plate','Classical','Coupled','Drive 0','Drive 1'])
    ax.invert_yaxis();ax.set_xlabel('Joint F1 difference (percentage points)')
    ax.set_title(a+' minus '+b,loc='left',color=color)
    ax.grid(alpha=.1)
fig.suptitle('Array test   /   Paired differences, 95% intervals by structure',fontsize=14,weight='bold')
fig.savefig(out/'array_pairs.png',dpi=130);plt.close(fig)
gallery=['# 观测与参考的驱动点频响分图','',
'事前固定每层首条新结构和两个激励位置，共 8 个不同结构。全部为时延共源 R、名义 0 dB，分别显示同一条信号不同处理的线性幅值和对数幅值。共享坐标范围，低于所标阈值线性延伸到零。小圆点标示真实阻尼振荡频率，并不意味着每个点都能在驱动点频响上看到峰。联合 F1 由所有测点的复 FRF 求得。','',
'[第一批全测点复数频响](../Z00/complex_examples.npz) · [第二批全测点复数频响](../Z01/complex_examples.npz) · [紧凑驱动点数组](drive_spectra.npz) · [判读方法](../../DESIGN.md)','']
checked=[];compressed={};figures=0
for t in range(2):
    d=D/f'Z{t:02d}'
    lookup={(int(r['id']),r['method']):r for r in rows(d/'results.csv') if r['db']=='0' and r['spectrum']=='R'}
    with np.load(d/'complex_examples.npz',allow_pickle=False) as z:
        for i in range(200+t*4,204+t*4):
            key='id'+str(i)+'_'
            drive=int(z[key+'drive']);f=z[key+'hz'];pt=z[key+'true_fd']
            x=z[key+'reference']
            arms=['reference','raw','Wjoint','MU','M','Norm','Dir']
            tint=['#183f5f',gray,sand,blue,teal,orange,purple]
            global_scale=max(abs(z[key+a][drive]).max() for a in arms)
            threshold=10.**np.floor(np.log10(global_scale)-4.)
            compressed[key+'hz']=f;compressed[key+'fd']=pt
            kind='Beam' if i%2==0 else 'Plate'
            flag='Classical' if i%4<2 else 'Coupled'
            gallery+=['','## '+str(i)+' · '+kind+' · '+flag,'',
                f'驱动点通道索引 {drive}。每张图的低幅线性区截止于 {threshold:g} /kg。','',
                '| 方法 | 线性图 | 对数图 | 驱动点相对误差 | 全部测点相对误差 | 联合 F1 |','|:---|:---|:---|---:|---:|---:|']
            for a,c in zip(arms,tint,strict=True):
                h=z[key+a]
                drive_err=norm(h[drive]-x[drive])/norm(x[drive])
                delta=norm(h-x)/norm(x)
                comp='—' if a=='reference' else f"{100*float(lookup[i,a]['joint_f1']):.2f}%"
                if a!='reference':
                    checked+=[abs(delta-float(lookup[i,a]['rel'])),abs(drive_err-float(lookup[i,a]['drive_frf']))]
                compressed[key+a]=h[drive]
                stem=key+a
                for log in [False,True]:
                    fig,ax=plt.subplots(figsize=(10.7,4.15))
                    fig.subplots_adjust(left=.095,right=.975,top=.79,bottom=.155)
                    if log:ax.set_yscale('symlog',linthresh=threshold,linscale=.5)
                    ax.set_xlim(f[0],f[-1]);ax.set_ylim(0,global_scale*(2.7 if log else 1.13))
                    ax.plot(f,abs(h[drive]),lw=1.15,color=c);ax.set_ylabel('Driving accelerance (1/kg)')
                    ax.scatter(pt,np.full_like(pt,.953),transform=ax.get_xaxis_transform(),color=gray,s=14,zorder=5)
                    ax.set_xlabel('Frequency (Hz)');ax.grid(alpha=.15)
                    fig.text(.095,.90,a+'   /   '+str(i),weight='bold',size=15,color=c)
                    fig.text(.975,.90,f'{kind}   ·   {flag}   ·   Drive {drive}   ·   Shared source   ·   0 dB',ha='right',size=11)
                    fig.text(.095,.835,f'Relative drive error {drive_err:.3f}   /   All channels {delta:.3f}')
                    fig.text(.975,.835,f'Log, linear below {threshold:g}' if log else 'Linear amplitude',ha='right')
                    fig.savefig(out/(stem+('_log.png' if log else '_linear.png')),dpi=118)
                    plt.close(fig);figures+=1
                gallery.append(f'| {a} | [线性]({stem}_linear.png) | [对数]({stem}_log.png) | {drive_err:.4f} | {delta:.4f} | {comp} |')
assert max(checked)<1.e-9 and figures==112 and len(checked)==96
np.savez_compressed(out/'drive_spectra.npz',**compressed)
(out/'GALLERY.md').write_text('\n'.join(gallery)+'\n',encoding='utf8')
write_ok(out,updates=0,nfe=0,work=info['upstream']+obs['upstream'],script=sha(Path(__file__)),plots=figures,
         upstream={'vectruss':sha(real/'OK.json'),'vecarrays':sha(root/'OK.json')},
         checks=len(checked),error=max(checked),files_checked=len(ledger),source_count=len(contracts))

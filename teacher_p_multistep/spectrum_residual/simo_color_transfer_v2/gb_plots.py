"""Independent reconstruction of archived plots. No new network calls or noise draws."""
from crio import *
from collections import defaultdict
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import reader as rd
A=Path(__file__).resolve().parent/'artifacts'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
    'axes.spines.left':False,'axes.spines.bottom':False,'axes.axisbelow':True,'figure.dpi':120,
    'figure.facecolor':'#ffffff','axes.facecolor':'#f6f8fb','text.color':'#172c40','axes.labelcolor':'#203c52',
    'xtick.color':'#354d65','ytick.color':'#354d65','grid.color':'#e0e6ee','axes.grid':True,'grid.linewidth':.7,
    'axes.titleweight':'bold'})
HUE=dict(clean='#132f49',observed='#132f49',other='#237865',raw='#a05742',Wiener='#a97024',
    Wjoint='#7e6396',U='#3e6996',BS='#00816c',S='#ae4266',CE4='#7750a5',TBS='#00816c',TWB='#519fb7',
    TU='#3e6996',TWU='#5b88b1',WB='#519fb7',GB='#ab4061',GU='#3f5bbd')
def record(d,gallery,table,export,key,name,xx,B,bench,f,F,records,reference='clean',other=None):
    """FRF values and sensor RMS display, same axis limits within one event."""
    store={};indices=' '.join(map(str,B))
    Hz=np.asarray(f,dtype=float); assert len(Hz)==len(F)==len(B)
    C=len(xx)
    assert C>=2
    def fr(v):return np.fft.rfft(v)[:,B]/F
    H=fr(xx);store[reference]=H
    if other is not None:
        assert other.shape==H.shape
        store['other']=other
    even=defaultdict(dict)
    for sp in 'WDL':
        for db in [0,5]:
            token=sp+str(db)
            for nm,w in bench.items():
                if not nm.startswith(token+'_'):continue
                m=nm.split('_',1)[1]
                z=fr(w)
                n=next(t for t in records if t['spectrum']==sp and int(t['rep'] if other is None else t['snr'])==db and
                      t.get('arm',t.get('method'))==m and t.get('ref','same')=='same')
                rr=np.linalg.norm(z-H)/np.linalg.norm(H)
                assert abs(float(n['frf'])-rr)<1.e-8,(key,m,rr,n['frf'])
                if other is not None:
                    n2=next(t for t in records if t['spectrum']==sp and int(t['snr'])==db and t['arm']==m and t['ref']=='other')
                    assert abs(float(n2['frf'])-np.linalg.norm(z-other)/np.linalg.norm(other))<1.e-8
                store[nm]=z;even[token][m]=rr
    export[key+'_frequency']=Hz;export[key+'_force_spectrum']=F
    export[key+'_bins']=np.asarray(B)
    def mag(h):return np.sqrt(np.mean(abs(h)**2,axis=0))
    positive=np.concatenate([mag(v) for v in store.values()]);positive=positive[positive>0]
    l=np.floor(np.log10(positive.min())*2)/2-.03
    u=np.ceil(np.log10(positive.max())*2)/2+.03
    modes=['raw','U','BS','CE4','Wiener','Wjoint','GU','GB'] if other is None else ['raw','U','TU','BS','TBS','TWB','CE4','Wiener','Wjoint','S']
    jumps=np.where(np.diff(B)>1)[0]+1
    gallery+=['','## '+name,'',f'{key} · {C} 路同步响应 · {len(B)} 条受力支持的频线。','']
    for nm,h in store.items():
        export[key+'_'+nm]=h
        st=nm.split('_')[-1]
        lab={'clean':'Simulation truth','observed':'Measured response before injection','other':'H1 of two other hits','raw':'Noisy input'}.get(st,st)
        link='frf/'+key+'_'+nm+'.png'
        table.append(dict(sample=key,entry=nm,response_count=C,frequencies=len(B),
            frf=float(np.linalg.norm(h-H)/np.linalg.norm(H)),max_rms=mag(h).max(),image=link if st in modes+[reference,'other'] else ''))
        if st not in modes+[reference,'other']:continue
        fig,ax=plt.subplots(figsize=(8.8,3.35),layout='constrained')
        if '_' in nm:
            spec=nm[0];sn=nm[1]
            note=f'{spec}   /   {sn} dB target in band   /   relative complex error {even[nm[:2]][st]:.3f}'
        else:note='Reference   /   no synthetic noise'
        ax.set_title(f'{name}     |     {lab}',loc='left',pad=23,fontsize=12)
        ax.text(.001,1.028,f'{C} sensors   /   {note}',transform=ax.transAxes,color='#4e637a',size=9)
        for ix in np.split(np.arange(len(B)),jumps):
            ax.plot(Hz[ix],mag(h)[ix],color=HUE.get(st,'#376776'),lw=1.1,marker='.' if len(ix)==1 else None)
        ax.set(xlim=(Hz[0],Hz[-1]),yscale='log',ylim=(10**l,10**u),xlabel='Frequency (Hz)',ylabel='FRF magnitude  |  sensor RMS')
        ax.grid(axis='x',visible=False)
        fig.savefig(d/link,dpi=115);plt.close(fig)
    def link(k,l):return '['+l+'](frf/'+key+'_'+k+'.png)'
    gallery.append(link(reference,'干净仿真' if reference=='clean' else '未叠加扰动的实测')+(' · '+link('other','其他两锤 H1') if other is not None else ''))
    gallery+=['','|谱与带内 SNR|'+'|'.join(modes)+'|','|'+'---|'*(len(modes)+1)]
    for token,vals in even.items():
        gallery.append('|'+token[0]+' · '+token[1]+' dB|'+'|'.join(link(token+'_'+t,'%.3f'%vals[t]) for t in modes)+'|')
def examples(d):
    (d/'frf').mkdir()
    gallery=['# 独立 768 结构面板中的多测点复频响','',
      '每行对应同一条信号的同一份扰动，点击误差数值查看单独图片，噪声、参考、各方法均为独立图片。每条记录内共用纵轴范围，纵轴为各传感器 FRF 幅值的均方根，避免相位抵消。纵轴对数刻度。图中频率间隙保留，不连接缺失频线。表内为复数 FRF 相对误差，先比较各路复数再取范数，并非屏幕上两条幅值曲线的距离。','',
      '这里是 Q00 每一类别中的首个父结构，不按算法得分选图。W 为白谱，D 和 L 为水滴和大传感器的谱模板，均为人工注入。GU 是白模型的相同极性与测点基底平均，GB 在此基础上加入原谱适配。原始时域与频域数据见 [四个结构的时域数组](../Q00/examples.npz)、[全路复频响](complex_frf.npz)和[索引](index.csv)。复频响按测点、频率排列。频率见 frequency，复力谱见 force_spectrum。']
    arrays={};idx=[]
    c=A/'Q00';p=read(c/'parents.json');rec=rows(c/'records.csv')
    with np.load(c/'examples.npz',allow_pickle=False) as z:
        clips={k:z[k] for k in z.files if '_' in k}
        for i in range(4):
            a,b=z['bounds'][i:i+2];x=z['clean'][a:b];q=p[i*12];assert sha_bytes(x.astype('<f4'))==q['clean']
            info=rd.setup(*(v*q['impulse'] for v in mech.acquisition()[7:9]))
            B=np.flatnonzero(info['mask'])
            assert np.allclose(info['spectrum'],q['impulse']*z['force'])
            record(d,gallery,idx,arrays,'sim'+str(i+1),q['id'],x,B,{k:v[a:b] for k,v in clips.items()},
                  B*.25,info['spectrum'][B],[r for r in rec if r['id']==q['id']])
    np.savez_compressed(d/'complex_frf.npz',**arrays)
    tab(d/'index.csv',idx)
    (d/'GALLERY.md').write_text('\n'.join(gallery)+'\n')
    save(d/'frf.json',{f.name:sha(f) for f in sorted((d/'frf').glob('*.png'))})
    return len(idx)

def summary(d):
    hue={**HUE,'OB':'#517722','OU':'#98a02e','GW':'#82644c','WU':'#00599a','TWU':'#00599a','alt_GB':'#7f293c'}
    def axdots(ax,studies,items,code,title,xname,ran=None,ci=False):
        q=np.arange(len(studies))[::-1]
        for k,m in enumerate(items):
            x=100*np.array([float(g[m][code]) for lab,g in studies])
            y=q+(len(items)/2-k-.5)*.13
            bars=None
            if ci:
                lo=100*np.array([float(g[m]['shape_f1_lo']) for lab,g in studies])
                hi=100*np.array([float(g[m]['shape_f1_hi']) for lab,g in studies])
                bars=[x-lo,hi-x]
            ax.errorbar(x,y,xerr=bars,fmt='o',ms=6,lw=1.3,capsize=2,label=m,color=hue[m])
        if ran is not None:ax.set_xlim(*ran)
        if ci:ax.axvline(0,ls='--',lw=1.2,color='#788391')
        ax.set_yticks(q,[a[0] for a in studies])
        ax.set_title(title,loc='left',fontsize=12)
        ax.set_xlabel(xname)
        ax.set_ylim(-.68,len(studies)-.32)
        ax.grid(axis='y',visible=False)
    fg=rows(A/'gbstats/focus.csv')
    def group(b):return {r['method']:r for r in fg if r['group']==b}
    groups=[(x,group(t)) for x,t in [('D+L','pooled'),('0 dB','DL0'),('5 dB','DL5'),('Sensor D','D'),('Sensor L','L'),
        ('2 modes','tier1'),('Separated 3-6','tier2'),('Close 3-6','tier3'),('Dense 7-10','tier4'),('White','W')]]
    fig,ax=plt.subplots(1,2,figsize=(11.4,6.1),gridspec_kw={'width_ratios':[1.15,1]},layout='constrained')
    fig.suptitle('Locked validation    /    768 simulated structures',ha='left',x=.01,weight='bold',size=15)
    axdots(ax[0],groups,['Wjoint','U','BS','GU','GB'],'shape_f1','Frequency + shape','Joint F1  (%)')
    ax[0].legend(ncols=5,loc='lower left',fontsize=9,bbox_to_anchor=(0,-.21),frameon=False)
    axdots(ax[1],groups,['OB','GU','GB'],'shape_f1_delta','Paired difference from BS','Joint F1 change  (percentage points)',ci=True)
    ax[1].legend(ncols=3,loc='lower left',fontsize=9,bbox_to_anchor=(0,-.21),frameon=False)
    fig.savefig(d/'locked.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
    xs=rows(A/'stressstats/focus.csv')
    ss=[(x,{r['method']:r for r in xs if r['group']==t}) for x,t in [('New spectra','novel_both'),
           ('New, 0 dB','novel_0'),('New, 5 dB','novel_5'),('Correlated','spatial_both'),('Corr., 0 dB','spatial_0'),('Corr., 5 dB','spatial_5')]]
    axdots(ax[0],ss,['U','GU','BS','GB','alt_GB'],'shape_f1','192 of 768 structures','Joint F1  (%)')
    ax[0].legend(ncols=5,loc='lower left',fontsize=9,bbox_to_anchor=(-.04,-.31),frameon=False)
    axdots(ax[1],ss,['U','GU','BS','GB','alt_GB'],'weak','Weak modes','Frequency recall  (%)')
    fig.suptitle('alt_GB   /   estimated PSD on new spectra, spatial whitening on correlated noise',x=.01,ha='left',weight='bold',size=13)
    fig.savefig(d/'stress.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10.6,4.6),layout='constrained')
    for ax,sp,cap in zip(axes,('W','color'),('White','Sensor spectra  /  D+L')):
        sets=[]
        for lab,tag in [('IPPT E','ippt'),('IPPT M','mhold'),('All ETH','ethstats'),('ETH 9','ethstats'),('ETH 15','ethstats'),('ETH 26','ethstats')]:
            u0={r['method']:r for r in rows(A/tag/'summary.csv') if r.get('design','band')=='band' and r['db']=='both' and r['ref']=='other'
                and r['spectrum']==sp and r.get('test','all')==('all' if not lab.startswith('ETH') else lab[4:])}
            if tag!='ethstats':u0['WU']=u0['TWU']
            sets.append((lab,u0))
        axdots(ax,sets,['raw','Wjoint','U','BS','WU'],'joint_f1',cap,'Across-impact joint F1  (%)',(0,100))
    axes[0].legend(ncols=5,loc='lower left',fontsize=9,bbox_to_anchor=(-.02,-.27),frameon=False)
    fig.suptitle('Perturbed measurements   /   WU uses force alignment on IPPT only',ha='left',x=.012,size=13,weight='bold')
    fig.savefig(d/'measurement.png',dpi=150);plt.close(fig)
if __name__=='__main__':
    d=A/sys.argv[1]
    src={t:sha(A/t/'OK.json') for t in ('Q00','gbstats','ethstats','stressstats','ippt','mhold') if verify(A/t)}
    summary(d)
    count=examples(d)
    assert count==268
    write_ok(d,nfe=0,updates=0,code=sha(Path(__file__)),sources=src,frf_arrays=count,frf_images=len(read(d/'frf.json')))

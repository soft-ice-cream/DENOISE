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
    TU='#3e6996',TWU='#5b88b1',WB='#519fb7')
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
    modes=['raw','U','BS','CE4','Wiener','Wjoint','WB','S'] if other is None else ['raw','U','TU','BS','TBS','TWB','CE4','Wiener','Wjoint','S']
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
    gallery=['# 分开的多测点频响图','',
      '每行对应同一条信号的同一份扰动，点击误差数值查看单独图片，噪声、参考、各方法均为独立图片。每条记录内共用纵轴范围，纵轴为各传感器 FRF 幅值的均方根，避免相位抵消。纵轴对数刻度。图中频率间隙保留，不连接缺失频线。表内为复数 FRF 相对误差，先比较各路复数再取范数，并非屏幕上两条幅值曲线的距离。','',
      '参考分别为仿真真值和同一锤叠加人工噪声之前的记录。实测跨锤 H1 参照另列。W 表示白噪声，D 和 L 表示水滴和大传感器的谱模板。例子来自方案事前指定位置。原时域及频域数据见 [仿真](../C00/examples.npz)、[实测](../ippt/examples.npz)、[全路复频响](complex_frf.npz)和[文件索引](index.csv)。复频响数组按测点、频率排列，频率由每个样例的 frequency 数组给出，force_spectrum 是对应选中频点的复力谱。']
    arrays={};idx=[]
    c=A/'C00';p=read(c/'parents.json');rec=rows(c/'records.csv')
    with np.load(c/'examples.npz',allow_pickle=False) as z:
        clips={k:z[k] for k in z.files if '_' in k}
        for i in range(4):
            a,b=z['bounds'][i:i+2];x=z['clean'][a:b];q=p[i*8];assert sha_bytes(x.astype('<f4'))==q['clean']
            info=rd.setup(*(v*q['impulse'] for v in mech.acquisition()[7:9]))
            B=np.flatnonzero(info['mask'])
            assert np.allclose(info['spectrum'],q['impulse']*z['force'])
            record(d,gallery,idx,arrays,'sim'+str(i+1),q['id'],x,B,{k:v[a:b] for k,v in clips.items()},
                  B*.25,info['spectrum'][B],[r for r in rec if r['id']==q['id']])
    b=A/'ippt'
    with np.load(b/'examples.npz',allow_pickle=False) as z:
        g=str(z['group'].item());B=z['bins'];F=np.fft.rfft(z['force'])[B]
        rec=[v for v in rows(b/'trials.csv') if v['design']=='band' and v['group']==g and v['rep']=='0']
        record(d,gallery,idx,arrays,'ipptE','IPPT '+g,z['X'],B,{k:z[k] for k in z.files if '_' in k},
             B*4,F,rec,'observed',z['other'].T)
    np.savez_compressed(d/'complex_frf.npz',**arrays)
    tab(d/'index.csv',idx)
    (d/'GALLERY.md').write_text('\n'.join(gallery)+'\n')
    save(d/'frf.json',{f.name:sha(f) for f in sorted((d/'frf').glob('*.png'))})
    return len(idx)

def graphs(d):
    p=rows(A/'simstats/focus.csv')
    # Paired displays use the parent bootstrap, never individual modes as draws.
    v=rows(A/'simstats/contrasts.csv')
    def get(x,key):return next(r for r in x if all(r[k]==a for k,a in key.items()))
    fig,axs=plt.subplots(1,3,figsize=(12,4.1),layout='constrained')
    labs=[('BS','U'),('CE4','U'),('S','U'),('S','BS'),('CE4','BS'),('H','BS')]
    for k,ax in enumerate(axs):
        metric=['shape_f1','weak','extras'][k]
        title=['Frequency + MAC F1','Weak frequency recall','Unmatched reports / strike'][k]
        direction=['better to right','better to right','better to left'][k]
        ax.set_title(title,loc='left',pad=12,fontsize=11.5)
        ax.axvline(0,color='#203142',lw=1)
        for i,(m,b) in enumerate(labs):
            if b=='BS':
                r=get(p,dict(method=m,group='pooled'))
                z=[float(r[metric+'_'+j]) for j in ('delta','lo','hi')]
            else:
                r=get(v,dict(method=m,base=b,metric=metric))
                z=[float(r[j]) for j in ('delta','lo','hi')]
            a,l,h=np.array(z)*(1 if k==2 else 100)
            col=HUE.get(m,'#576879')
            ax.plot([l,h],[i,i],color=col,lw=2);ax.scatter([a],[i],s=34,color=col,edgecolor='white',linewidth=.6,zorder=3)
        ax.set_ylim(len(labs)-.45,-.65)
        ax.set_yticks(range(len(labs)),[x+' vs '+y if k==0 else '' for x,y in labs])
        ax.tick_params(axis='y',length=0)
        ax.set_xlabel(('Difference' if k==2 else 'pp')+'   /   '+direction,fontsize=9);ax.grid(axis='y',visible=False)
    fig.suptitle('Simulation   /   512 independent structures, two colored spectra, 0 and 5 dB   /   paired 95% intervals',fontsize=12,weight='bold')
    fig.savefig(d/'paired.png',dpi=160);plt.close(fig)
    sites=('MANDI','IPPT - E','IPPT - M')
    arms=['raw','Wiener','Wjoint','U','BS','TU','TBS','TWU','TWB','S']
    fig,axs=plt.subplots(1,3,figsize=(12,5.0),layout='constrained')
    tbl=[]
    for g,site,ax in zip(('devlab','ippt','mhold'),sites,axs):
        allr=rows(A/g/'summary.csv')
        if g=='devlab':
            allr+= [r for r in rows(A/'risklab/summary.csv') if r['method'] in ['S','TWU']]
        for j,m in enumerate(arms):
            a,b=[get(allr,dict(design='band',spectrum=sp,db='both',ref='other',method=m)) for sp in ['W','color']]
            r=[100*float(v['joint_f1']) for v in [a,b]]
            tbl.append(dict(dataset=site,method=m,white=r[0],color=r[1]))
            ax.plot(r,[j,j],color='#8594a6',lw=1.6,zorder=1)
            for i,h in enumerate(r):
                ax.scatter([h],[j],c=['#375779','#d7653f'][i],marker=['o','D'][i],s=[40,24][i],zorder=3,
                 edgecolor='white',linewidth=.5,label=['White','Colored'][i] if j==0 else None)
        ax.set_title(site,loc='left',pad=7)
        ax.set_ylim(len(arms)-.25,-.9);ax.set_yticks(range(len(arms)),arms);ax.tick_params(axis='y',length=0)
        ax.grid(axis='y',visible=False);ax.set_xlabel('Pooled F1 (%)');ax.xaxis.set_major_locator(MaxNLocator(6))
    axs[0].legend(frameon=False,ncol=2,loc='lower center',bbox_to_anchor=(.5,-.30))
    fig.suptitle('Extra noise at 0 and 5 dB in band   /   agreement with H1 from the other two hits',fontsize=13,weight='bold')
    tab(d/'field_plot.csv',tbl)
    fig.savefig(d/'field.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4.1),layout='constrained')
    for g,t,c in [('simstats','Simulation','#00816c'),('risklab','MANDI','#7152a1'),('ippt','IPPT E','#c67028'),('mhold','IPPT M','#2d70ac')]:
        rr=rows(A/g/('decisions.csv' if g=='simstats' else 'choices.csv')) if g!='mhold' else sum([rows(A/f'M{i:02d}/choices.csv') for i in range(1,7)],[])
        rr=[x for x in rr if x['spectrum'] in ('D','L') and x.get('design','band')=='band']
        val=np.sort([float(r['alpha']) for r in rr]);axs[0].plot(val,np.arange(1,len(val)+1)/len(val),color=c,lw=2,label=t)
        y=np.array([[float(z[j]) for j in ['estimated','actual']] for z in rr])
        axs[1].scatter(*y.T,s=12,alpha=.3,color=c,linewidths=0)
    axs[0].set(title='Weight on spatial correction',xlabel='One coefficient per impact',ylabel='Empirical CDF',xlim=(-.02,1.02));axs[0].legend(frameon=False)
    axs[1].axline((0,0),slope=1,color='#252525',linestyle='--',lw=1.2)
    axs[1].set(title='Endpoint risk change',xlabel='Estimated   /   noise energy',ylabel='Observed   /   noise energy')
    fig.savefig(d/'risk.png',dpi=160);plt.close(fig)
if __name__=='__main__':
    d=A/sys.argv[1]
    for tag in ['C00','ippt','mhold','simstats','devlab','risklab']:verify(A/tag)
    count=examples(d)
    graphs(d)
    print('Verified',count,'multi-output FRF arrays, including references')
    write_ok(d,code=sha(Path(__file__)),nfe=0,updates=0,frf_arrays=count,frf_images=len(read(d/'frf.json')))

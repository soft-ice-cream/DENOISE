"""Show every preselected V00 structure under correlated colored noise. No inference."""
from check_series import H,load,rows,write,save,digest
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import LogLocator
import sys

def display(d):
    data=H/'V00'
    assert digest(data/'examples.npz')==load(data/'OK.json')['files']['examples.npz']
    ps=load(data/'parents.json')
    rec={(t['id'],int(t['rep']),t['method']):t for t in rows(data/'records.csv') if t['spectrum']=='R'}
    marks=['raw','MU','M','Wjoint','Mix','AutoU','Auto']
    palette=['#aa593c','#537895','#00806c','#8d702c','#825fa1','#4c68a4','#bd4857']
    colors={'clean':'#193650',**dict(zip(marks,palette))}
    names=dict(raw='Noisy measurement',MU='White model with sensor averaging',M='Spectral correction',Wjoint='Joint empirical Wiener',
               Mix='Equal mixture',AutoU='Adaptive white mixture',Auto='Adaptive mixture',clean='Clean simulated response')
    gallery=['# 低信噪比、多测点有色噪声 · 复频响分图','',
       '四个例子是 [V00](../V00/parents.json) 在执行主试验前就固定保留的每个机械层的第一条。未按识别表现挑选。R 组各路谱形不同，共有 55% 带时延的共同噪声。带内 0 和 5 dB。每张图单独画一个方案，纵轴为各测点幅值的均方根，图间共用同一结构的坐标范围。检测使用各路完整复 FRF，不把幅值平均曲线送去配极点。','',
       '点击图表中的**误差**打开该方法的单图。数字依次为复 FRF 相对误差和频率、振型联合 F1。误差越低越好，F1 越高越好。MU 与 M 使用相同的白模型计算量。Wjoint 为多通道经验维纳，Mix 取 M 和维纳各半。Auto 是单锤估计比例，AutoU 将 M 改为 MU 再估计。','',
       '[全部时域输入、真值、各方法输出及互谱](../V00/examples.npz) · [图中多路复数值和力谱](frequencies.npz) · [图索引与识别计数](image_index.csv) · [完整比较](../../SPLIT_RESULTS.md)']
    plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','axes.facecolor':'#f4f8fb','axes.spines.top':False,
        'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.axisbelow':True,
        'axes.grid':True,'grid.color':'#dfe8ee','grid.linewidth':.7,'text.color':'#17324b','axes.labelcolor':'#28455f',
        'xtick.color':'#465f77','ytick.color':'#465f77'})
    export={};index=[];residual=[]
    with np.load(data/'examples.npz',allow_pickle=False) as z:
        base=np.asarray(z['F']).reshape(-1)
        assert len(base)==1025
        bands=np.arange(40,881)
        assert np.all(abs(base[bands])>=.1*abs(base[0]))
        hz=bands/4.
        export['frequency']=hz
        for num,idx in enumerate([0,8,16,24]):
            p=ps[idx];pid=p['id'];label='v'+str(num+1)
            F=base[bands]*p['impulse']
            export[label+'_force']=F
            sl=slice(*z['bounds'][num:num+2])
            def Hx(x):return np.fft.rfft(x[sl],axis=-1)[:,bands]/F
            ref=Hx(z['x'])
            entries={'clean':ref}
            for db in [0,5]:
                for name in marks:
                    key='R'+str(db)+'_'+name
                    entries[key]=Hx(z[key])
            c=len(ref)
            mag=lambda x:np.sqrt(np.mean(np.abs(x)**2,axis=0))
            yy=np.hstack([mag(v) for v in entries.values()])
            low=10**(np.floor(2*np.log10(yy[yy>0].min()))/2-.07)
            high=10**(np.ceil(2*np.log10(yy.max()))/2+.08)
            def path(e):return label+'_'+e+'.png'
            title=['双模态','分离模态','近频结构','密集多模态'][num]
            gallery+=['','## '+title+' · '+pid,'',
                    f'{c} 路加速度，{p["order"]} 个仿真模态，受力支持频带 10–220 Hz。所有参考频率按仿真阻尼频率列出，实际 FRF 峰位可能受留数和其他模态影响。','',
                    '、'.join('%.3f'%v for v in p['fd_hz'])+' Hz。','',
                    '[干净响应频响]('+path('clean')+')','',
                    '|信噪比|'+'|'.join(marks)+'|','|:---|'+'---:|'*len(marks)]
            outrows={0:[],5:[]}
            for e,h in entries.items():
                export[label+'_'+e]=h
                err=np.linalg.norm(h-ref)/np.linalg.norm(ref)
                key=e.split('_')[-1]
                if e=='clean':
                    db='';t={};small='Clean reference   /   same force and structure'
                else:
                    db=int(e[1]);t=rec[pid,db,key]
                    residual.append(abs(float(t['frf'])-err))
                    assert residual[-1]<1.e-8,(e,err,t['frf'])
                    joint=float(t['shape_f1'])
                    outrows[db].append(f'[{err:.3f}]({path(e)}) · {joint:.1%}')
                    small=f'Colored + delayed common noise   /   {db} dB in band   /   complex error {err:.3f}   /   joint F1 {joint:.1%}'
                fig,ax=plt.subplots(figsize=(9.4,3.75))
                ax.plot(hz,mag(h),lw=1.3,color=colors[key])
                ax.set(xlim=(10,220),ylim=(low,high),yscale='log',xlabel='Frequency (Hz)',ylabel='FRF magnitude  /  sensor RMS')
                ax.set_xticks([10,40,70,100,130,160,190,220])
                ax.tick_params(length=0,pad=5)
                ax.yaxis.set_major_locator(LogLocator(numticks=8))
                ax.grid(axis='x',visible=False)
                fig.subplots_adjust(left=.113,right=.974,top=.759,bottom=.16)
                fig.text(.045,.892,names[key],size=15,weight='bold',color=colors[key])
                fig.text(.975,.90,f'{pid}    /    {c} sensors',ha='right',fontsize=10)
                fig.text(.045,.817,small,size=10)
                fig.savefig(d/path(e),dpi=135);plt.close(fig)
                index.append(dict(id=pid,code=label,sensors=c,order=p['order'],db=db,method=key,image=path(e),
                    array=label+'_'+e,rel_frf=err,eligible=t.get('n_eligible',''),reported=t.get('reported',''),
                    freq=t.get('hits',''),joint=t.get('mac80',''),joint_f1=t.get('shape_f1','')))
            for db in [0,5]:gallery.append('|'+str(db)+' dB|'+'|'.join(outrows[db])+'|')
    assert len(index)==60 and len(residual)==56
    gallery.extend(['','复数文件中 frequency 为 841 条频率，v1 至 v4 按上述顺序；各 v 对应的 _force 是复力谱，_clean 是干净复频响，_R0_M 是 0 dB 的 M 输出，各响应数组均按测点、频率排列。全部 56 张有噪输出图对应的相对误差均已与模型试验记录核对。'.replace('；','。')])
    (d/'GALLERY.md').write_text('\n'.join(gallery)+'\n',encoding='utf-8')
    np.savez_compressed(d/'frequencies.npz',**export)
    write(d/'image_index.csv',index)
    return dict(images=len(index),records=len(residual),max_error=max(residual))

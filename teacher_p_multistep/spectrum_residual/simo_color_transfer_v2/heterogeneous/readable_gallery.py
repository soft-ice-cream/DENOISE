"""Readable common amplitude axes for frozen FRFs, with no changes to the estimates."""
from check_series import H,save,load,digest,rows,write
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter,MaxNLocator
import sys

def run(tag):
    out=H/tag
    src=H/'releasecheck'
    manifest=load(src/'OK.json')
    for k in ('frequencies.npz','image_index.csv'):
        assert digest(src/k)==manifest['files'][k]
    table=rows(src/'image_index.csv')
    assert len(table)==60
    gallery=['# 低信噪比 · 同一锤击、不同去噪器的频响','',
             '同一结构的所有方法和信噪比使用共同纵轴。每张图只画一种结果。点开“线性”或“对数”可放大查看。对数图在标明的下限以内用线性轴连续延伸至零，避免极少数近零频格让其他峰挤在图顶。所有频格和原始复数值完整保留。','',
             '沿用预先保存的四个多测点仿真结构。R 为自谱不同、含 55% 时延共源的高斯扰动。信噪比按带内 0 和 5 dB 设置。纵轴是每条频线各测点幅值的均方根，识别和相对误差都使用每路的复频响。','',
             'MU 与 M 使用相同白模型计算量，M 使用逐方向谱修正。Wjoint 为联合经验维纳，Mix 为等权，Auto 为单锤自动融合，AutoU 保留自适应融合但移除谱修正。F1 要求频率与振型同时符合标准。','',
             '[四组复力谱与全部复频响](../releasecheck/frequencies.npz) · [时域数据](../V00/examples.npz) · [核心结果](../../SPLIT_RESULTS.md) · [不带线性底部的原始图](../releasecheck/GALLERY.md)']
    meta=[]
    titles=dict(raw='Noisy input',clean='Clean simulation',M='Sensor-specific spectral correction',MU='White model ensemble',
        Wjoint='Joint empirical Wiener',Mix='Equal mixture',Auto='Adaptive mixture',AutoU='Adaptive white mixture')
    palette=dict(raw='#b65435',clean='#173752',M='#007b69',MU='#406a97',Wjoint='#916a26',Auto='#724792')
    plt.rcParams.update({'font.size':10,'axes.grid':True,'axes.axisbelow':True,'axes.facecolor':'#f6f9fc',
       'grid.color':'#dfe7ee','axes.spines.right':False,'axes.spines.top':False,'axes.spines.bottom':False,
       'axes.spines.left':False,'xtick.color':'#35526f','ytick.color':'#35526f','text.color':'#153750','axes.labelcolor':'#183b56'})
    with np.load(src/'frequencies.npz',allow_pickle=False) as z:
        hz=z['frequency'];assert len(hz)==841
        for i,name in enumerate(['双模态','分离模态','近频结构','密集多模态'],1):
            rec=[v for v in table if v['code']=='v'+str(i)]
            assert len(rec)==15 and rec[0]['method']=='clean'
            ref=z[rec[0]['array']]
            def mag(v):return np.sqrt(np.mean(abs(z[v['array']])**2,axis=0))
            peak=max(mag(v).max() for v in rec)
            exp=int(np.floor(np.log10(peak)))-3
            toe=10.**exp;ceiling=peak*1.22
            gallery+=['','## '+name+' · '+rec[0]['id'],'',
                f"{len(ref)} 路加速度，{rec[0]['order']} 个物理模态。对数图的线性区为 0 至 10^{exp}。",'',
                '|条件|方法|线性幅值|对数幅值|复 FRF 误差|配频 / 联合 / 报告|联合 F1|',
                '|:---|:---|:---|:---|---:|---:|---:|']
            for t in rec:
                arr=t['array'];m=t['method'];yy=mag(t)
                error=np.linalg.norm(z[arr]-ref)/np.linalg.norm(ref)
                assert abs(error-float(t['rel_frf']))<1e-12 and np.isfinite(yy).all() and yy.max()<=peak
                q=t['db']+' dB' if m!='clean' else '无噪'
                jnt='—' if m=='clean' else t['freq']+' / '+t['joint']+' / '+t['reported']
                score='—' if m=='clean' else f"{float(t['joint_f1']):.1%}"
                gallery.append(f"|{q}|{m}|[线性]({arr}_linear.png)|[对数]({arr}_log.png)|{error:.4f}|{jnt}|{score}|")
                for scale in ['linear','log']:
                    fig,ax=plt.subplots(figsize=(10,3.95))
                    clr=palette.get(m,'#475d7d')
                    ax.plot(hz,yy,lw=1.12,color=clr)
                    if scale=='log':
                        ax.set_yscale('symlog',linthresh=toe,linscale=.56)
                        ax.set_yticks([0.]+[10.**k for k in range(exp,exp+5) if 10.**k<ceiling*.995])
                        aside='Log   /   linear below 1e'+str(exp)
                    else:
                        aside='Linear'
                        ax.yaxis.set_major_locator(MaxNLocator(5))
                        fmt=ScalarFormatter(useMathText=True);fmt.set_powerlimits((-3,4));ax.yaxis.set_major_formatter(fmt)
                    ax.set_ylim(0,ceiling);ax.set_xlim(10,220);ax.set_xticks([10,40,70,100,130,160,190,220])
                    ax.set_xlabel('Frequency (Hz)');ax.set_ylabel('FRF magnitude   /   sensor RMS',labelpad=9)
                    ax.grid(axis='x',visible=False);ax.tick_params(which='both',length=0,pad=6)
                    fig.subplots_adjust(left=.112,right=.967,top=.741,bottom=.16)
                    fig.text(.045,.89,titles[m],size=15,weight='bold',color=clr)
                    fig.text(.969,.9,t['id']+'    /    '+str(len(ref))+' sensors',size=10,ha='right')
                    msg='No added noise' if m=='clean' else t['db']+' dB    /    complex error %.3f    /    joint F1 '%error+score
                    fig.text(.045,.816,msg,size=10)
                    fig.text(.969,.816,aside,size=10,ha='right')
                    fig.savefig(out/(arr+'_'+scale+'.png'),dpi=128);plt.close(fig)
                meta.append(dict(code=t['code'],key=arr,toe=toe,top=ceiling,below=int((yy<toe).sum()),lines=len(hz),error=error))
    write(out/'axes.csv',meta)
    (out/'GALLERY.md').write_text('\n'.join(gallery)+'\n',encoding='utf8')
    assert len(list(out.glob('*.png')))==120
    save(out/'OK.json',dict(nfe=0,updates=0,records=len(table),script=digest(H.parent/'readable_gallery.py'),
         source=digest(src/'OK.json'),files={p.name:digest(p) for p in out.iterdir() if p.name!='console.log'}))
if __name__=='__main__':run(sys.argv[1])

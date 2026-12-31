"""Render this review's two figures from the score tables. No model imports."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'results'
METHOD = 'B2-TimeOnly+EB+Protect'
INK, SUB, GRID = '#142e43', '#475f71', '#dbe4e9'
GOOD, BAD, UNCERTAIN = '#007565', '#b54b29', '#637389'
FONTS = ['Microsoft YaHei', 'Noto Sans CJK SC', 'PingFang SC', 'Source Han Sans SC']
FONT = next((name for name in FONTS if name in font_manager.get_font_names()), None)
if FONT is None:
    raise RuntimeError('A Chinese font is required to render these plots.')
mpl.rcParams.update({'font.family': FONT, 'text.color': INK, 'font.size': 12,
                     'axes.unicode_minus': False, 'axes.labelcolor': SUB,
                     'xtick.color': SUB, 'ytick.color': SUB, 'axes.edgecolor': GRID})


def save(fig, name):
    fig.savefig(ROOT / name, dpi=150, facecolor='white', metadata={'Software': 'Matplotlib'})
    plt.close(fig)


def contrast():
    scores = pd.read_csv(DATA/'eth_paired.csv')
    s = scores[(scores.panel=='all32') & (scores.db==5) & (scores.spectrum=='HetColor')
               & (scores.method==METHOD) & (scores.baseline=='Raw')].set_index(['K','base_K'])
    fig = plt.figure(figsize=(12.6, 6.45))
    fig.text(.034,.927,'加噪后，少锤去噪能追到几锤原始平均？',fontsize=20,weight='bold')
    fig.text(.034,.87,'ETH 四层框架    /    5 dB HetColor    /    32 组配对    /    差值为去噪减同一加噪条件下的 Raw', color=SUB,fontsize=12)
    ax = fig.add_axes([.207,.205,.355,.55])
    ax.set_xlim(-5,18)
    ax.set_ylim(-.55,6.99)
    ax.set_yticks([])
    ax.set_xticks([-4,0,4,8,12,16])
    ax.tick_params(length=0,pad=7,labelsize=10)
    ax.spines[:].set_visible(False)
    ax.grid(axis='x',color=GRID,linewidth=.8)
    ax.axvline(0,color=INK,lw=1.25)
    ax.set_axisbelow(True)
    cols = [(.035,'模型 / Raw'),(.325,'ΔF1（百分点）'),(.594,'差值与 95% 区间'),(.824,'ΔU'),(.906,'Δ相位差')]
    for x,label in cols:
        fig.text(x,.796,label,color=SUB,fontsize=11,weight='bold')
    entries = [(1,1),(1,2),(1,4),(1,8),(2,2),(2,4),(2,8)]
    for i,key in enumerate(entries):
        r=s.loc[key]
        y=6.48-i-(.43 if i>=4 else 0)
        f=.205+(y+.55)/7.54*.55
        color=GOOD if r.lo_f1>0 else BAD if r.hi_f1<0 else UNCERTAIN
        ax.plot([r.lo_f1,r.hi_f1],[y,y],color=color,lw=3.2,solid_capstyle='round')
        ax.scatter([r.d_f1],[y],s=80,facecolor=color,edgecolor='white',lw=1,zorder=3)
        fig.text(.035,f,f'{key[0]} 锤  /  {key[1]} 锤',va='center',fontsize=12,weight='bold')
        fig.text(.594,f,f'{r.d_f1:+.2f}  [{r.lo_f1:+.2f}, {r.hi_f1:+.2f}]',color=color,va='center',fontsize=11.2)
        fig.text(.824,f,f'{r.d_U:+.2f}',va='center',fontsize=11.2)
        fig.text(.906,f,f'{r.d_phase_deg:+.2f}°',va='center',fontsize=11.2)
    fig.add_artist(plt.Line2D([.035,.96],[.45,.45],transform=fig.transFigure,color=GRID,lw=1))
    fig.text(.035,.088,'点和线为 F1 差值及按 Test 配对的 95% 区间。蓝绿色表示区间高于零，灰色表示跨零，橙色表示低于零。',fontsize=10.7,color=SUB)
    fig.text(.035,.04,'U 为未配对极点数。右两列越低越好。相位差取已配频振型的跨点复比，配频集合会随方法改变。',fontsize=10.7,color=SUB)
    save(fig,'hit_contrasts.png')


def tradeoff():
    data = pd.read_csv(DATA/'eth_gate3_tests.csv')
    data = data[(data.K==1)&(data.db.isin([0,5]))&data.spectrum.isin(['native','HetColor'])]
    fig,axes=plt.subplots(1,2,figsize=(12.6,6.55))
    fig.subplots_adjust(left=.085,right=.975,top=.74,bottom=.225,wspace=.125)
    fig.text(.035,.92,'多找回模态时，跨测点相位也保住了吗？',fontsize=20,weight='bold')
    fig.text(.035,.858,'每个圆点代表一组 Test 的单锤均值，菱形为 32 组均值。右下角浅色区域表示 F1 提高且相位误差减小。',fontsize=11.7,color=SUB)
    for i,(tag,title,color) in enumerate([('native','原生记录',BAD),('HetColor','原记录叠加 5 dB HetColor',GOOD)]):
        ax=axes[i]
        x=data[data.spectrum==tag]
        metrics=['f1','phase_deg']
        seeds=x[x.method.isin([METHOD+'-s0',METHOD+'-s1'])].groupby('test')[metrics].mean()
        diff=seeds-x[x.method=='Raw'].set_index('test')[metrics]
        assert len(diff)==32 and not diff.isna().any().any()
        ax.set(xlim=(-20,30),ylim=(-12,28),xticks=range(-20,31,10),yticks=range(-10,26,5))
        ax.fill_between([0,30],-12,0,color='#e3f2ec')
        ax.grid(color=GRID,lw=.6)
        ax.set_axisbelow(True)
        ax.axhline(0,lw=1.1,color=SUB)
        ax.axvline(0,lw=1.1,color=SUB)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6,labelsize=10.5)
        ax.set_title(title,loc='left',color=INK,pad=11,fontsize=13.5,weight='bold')
        ax.set_xlabel('F1 变化（百分点）',fontsize=11,labelpad=6)
        if not i:
            ax.set_ylabel('跨点相位绝对误差变化（度）',fontsize=11,labelpad=9)
        else:
            ax.tick_params(labelleft=False)
        ax.scatter(diff.f1,diff.phase_deg,c=color,s=57,alpha=.77,lw=.9,edgecolors='white',zorder=3)
        ax.scatter(diff.f1.mean(),diff.phase_deg.mean(),c=INK,marker='D',s=110,lw=1.6,edgecolors='white',zorder=4)
        ax.text(.97 if i==0 else .03,.96,f'均值  {diff.f1.mean():+.2f} pp，{diff.phase_deg.mean():+.2f}°',
                ha='right' if i==0 else 'left',va='top',transform=ax.transAxes,color=INK,
                bbox=dict(facecolor='white',edgecolor='none',pad=3),fontsize=10.6)
    fig.text(.035,.077,'两图均以相应条件下的 Raw 单锤为对照。模型取 B2-TimeOnly+EB+Protect 的两个种子评分均值。',color=SUB,fontsize=10.7)
    fig.text(.035,.032,'相位统计覆盖频率配对项，含 MAC 拒判。它能反映最终识别结果的误差，不能单独判断同一模态被网络改变了多少。',color=SUB,fontsize=10.7)
    save(fig,'phase_tradeoff.png')


if __name__=='__main__':
    contrast()
    tradeoff()

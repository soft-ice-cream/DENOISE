"""Independent accounting of the frozen reader and plots. No model inference."""
from crio import *
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

d=out/'figures'
plotopts=dict(dpi=143,bbox_inches='tight',facecolor='white')
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#364663',
                     'axes.titlecolor':'#10243d','axes.grid':False,'font.size':10})
colors={'clean':'#174622','raw':'#807589','U':'#567bbf','BS':'#008877','J':'#c06019','CE4':'#903f99'}
names={'clean':'Noise-free','raw':'Noisy','U':'White baseline U','BS':'Spectral BS','J':'Joint J (exploratory)','CE4':'Consensus CE4'}
def savefig(fig,p):
    fig.savefig(d/p,**plotopts)
    plt.close(fig)

def audit(arms):
    v=verify(out/'confirmation')
    r={};modes=defaultdict(dict);parents={}
    logs=[];errors=[]
    for i in range(16):
        a=out/f'C{i:02d}'
        assert sha(a/'OK.json')==v['inputs'][a.name]
        info=verify(a)
        assert info['white_invariant'] and info['updates']==0
        for p in read(a/'parents.json'):
            assert p['id'] not in parents
            parents[p['id']]=p
        def key(t):return t['id'],t['rep'],t['spectrum'],t['method']
        for t in rows(a/'records.csv'):
            u=key(t)
            assert u not in r and t['rule']=='R00'
            r[u]=t
        for t in rows(a/'matched.csv'):
            u=key(t)
            j=int(t['mode'])
            assert j not in modes[u] and 0<=float(t['mac'])<=1+1e-9 and float(t['df'])<=1
            modes[u][j]=float(t['mac'])
    assert len(parents)==512
    for u,t in r.items():
        n,reported,h,e,a=[int(t[k]) for k in ('n_eligible','reported','hits','extras','mac80')]
        assert h+e==reported and h==len(modes[u]) and a==sum(x>=.8 for x in modes[u].values())
        assert abs(float(t['f1'])-2*h/(n+reported))<1e-12 and abs(float(t['shape_f1'])-2*a/(n+reported))<1e-12
    base=[key for key in r if key[2]!='W' and key[3]=='U']
    assert len(base)==2048
    table=rows(out/'confirmation'/'focus.csv')
    for k in arms:
        for group in ['all','D','L','0dB','5dB','tier1','tier2','tier3','tier4']:
            cells=[u for u in base if group in ('all',u[2],u[1]+'dB','tier'+r[u]['st'])]
            tracks=[];tot=defaultdict(int)
            for u in cells:
                v=u[:3]+(k,)
                t,o=r[v],r[u]
                pk=np.array(parents[u[0]]['isolated_h_peak'])
                weak=pk<=.2*pk.max()
                assert sum(weak[j] for j in modes[v])==int(t['weak_hit'])
                def count(j,c):
                    tot[c]+=1;tot[('weak_' if weak[j] else 'strong_')+c]+=1
                for j in modes[u].keys() | modes[v].keys():
                    if j not in modes[u]:count(j,'new_good' if modes[v][j]>=.8 else 'new_bad')
                    elif j not in modes[v]:count(j,'lost_good' if modes[u][j]>=.8 else 'lost_bad')
                    elif modes[u][j]>=.8 and modes[v][j]<.8:count(j,'spatial_loss')
                    elif modes[u][j]<.8 and modes[v][j]>=.8:count(j,'spatial_gain')
                    else:count(j,'both_good' if modes[u][j]>=.8 else 'both_bad')
                tracks.append([float(t[a])-float(o[a]) for a in ['f1','shape_f1','extras','frf','nmse','mac80']])
            a,b,c,e,h,z=np.mean(tracks,axis=0)
            assert abs(z*len(cells)-(tot['new_good']-tot['lost_good']+tot['spatial_gain']-tot['spatial_loss']))<1.e-8
            for metric,val in zip(['f1','shape_f1','extras','frf','nmse'],[a,b,c,e,h]):
                s,=[f for f in table if f['method']==k and f['group']==group and f['metric']==metric]
                errors.append(abs(float(s['delta'])-val))
            logs.append(dict(method=k,group=group,events=len(cells),dF=a,dJoint=b,dSpatialPenalty=a-b,
                 dExtra=c,dFRF=e,dNMSE=h,netMAC80=round(z*len(cells)),**tot))
    assert max(errors)<1.e-10
    for a in logs:
        for b in set().union(*(set(v.keys()) for v in logs)):a.setdefault(b,0)
    tab(d/'decomposition.csv',logs)
    support=[]
    for level in ('0','5'):
        sub=[v for u,v in r.items() if u[1:]==(level,'W','U')]
        assert len(sub)==512
        support.append(dict(db=level,count=len(sub),within=sum(int(t['active']) for t in sub),
                            below=sum(np.float32(t['sigma'])<np.float32(.003) for t in sub),
                            above=sum(np.float32(t['sigma'])>np.float32(1.) for t in sub)))
    save(d/'audit.json',dict(max_disagreement=max(errors),paired_comparisons=len(errors),parents=len(parents),
          records=len(r),active=support,unique_poles=sum(map(len,modes.values())),reference='U'))
    return table

def forest(table):
    fig,axs=plt.subplots(1,2,figsize=(12.5,5.8),sharey=True)
    groups=['all','active','D','L','0dB','5dB','tier1','tier2','tier3','tier4']
    labels=['All parents','P1 in range','Water PSD','Large PSD','0 dB','5 dB','Two modes','Separated','Close modes','7-10 modes']
    for ax,metric,title in zip(axs,['shape_f1','weak'],['Joint frequency + MAC F1','Weak-mode frequency recall']):
        ax.axvline(0,color='#9baab6',lw=1)
        for j,k in enumerate(['BS','CE4','J']):
            label=names[k]
            for i,g in enumerate(groups):
                rr=[a for a in table if (a['method'],a['group'],a['metric'])==(k,g,metric)]
                if not rr:continue
                row,=rr
                if not (row['lo'] and row['hi']):continue
                x,l,h=[100*float(row[kk]) for kk in ['delta','lo','hi']]
                y=len(groups)-1-i+.22*(1-j)
                ax.plot([l,h],[y,y],color=colors[k],lw=1.75,alpha=.85)
                ax.scatter([x],[y],color=colors[k],s=22,label=label if not i else None,zorder=4)
        ax.set_yticks(np.arange(len(groups)),labels[::-1]);ax.grid(axis='x',alpha=.16)
        ax.set_title(title,loc='left',weight='bold')
        ax.set_xlabel('Change vs U / percentage points')
    fig.suptitle('Low-SNR SIMO transfer   |   512 independent structures',x=.11,ha='left',weight='bold',size=16)
    fig.legend(*axs[0].get_legend_handles_labels(),loc='upper left',bbox_to_anchor=(.1,.93),ncol=3,frameon=False)
    fig.subplots_adjust(top=.8,bottom=.14,wspace=.12)
    fig.text(.12,.013,'Whiskers show stratified paired 95% intervals. Only measured sensors enter the MAC. Descriptive comparisons.',size=9)
    savefig(fig,'paired.png')
    fig,ax=plt.subplots(figsize=(8.8,4.2))
    for j,k in enumerate(['U','CE4','BS','J']):
        ev={r['metric']:float(r['value']) for r in table if r['group']=='all' and r['method']==k}
        joint=ev['shape_f1']*100
        freq=ev['f1']*100
        y=3-j
        ax.barh(y,joint,height=.55,color=colors[k])
        ax.barh(y,freq-joint,height=.55,left=joint,color='#dce1e9')
        ax.text(joint-.25,y,f'{joint:.2f}',ha='right',va='center',color='white',weight='bold')
        ax.text(freq+.27,y,f'{freq:.2f}',va='center')
    ax.set_xlim(65,90);ax.set_xlabel('F1 / percent  (axis starts at 65)')
    ax.set_yticks(range(4),[names[k] for k in ('J','BS','CE4','U')])
    ax.set_title('Coloured noise   |   How much frequency F1 survives the MAC check?',loc='left',weight='bold')
    fig.text(.125,-.045,'The pale segment is the F1 lost to measured shape mismatch. All four coloured conditions per parent.',size=9)
    savefig(fig,'attrition.png')

def gallery():
    u=out/'C00';ps=read(u/'parents.json');meta=[];numerical={}
    cap=['# Separate FRFs from four pre-specified records','',
        'First structure in each tier of C00, sensor 0. Open each plot separately. The measured hammer spectrum and vertical limits are shared within a structure. Joint evaluation uses all channels. J is exploratory. Source arrays in [examples.npz](../C00/examples.npz). The complex plotting data are in [frf.npz](frf.npz).','',
        '|Structure|Noise|Noise-free|Noisy|White U|BS|CE4|J|','|---|---|---|---|---|---|---|---|']
    with np.load(u/'examples.npz') as arr:
        for j in range(4):
            p=ps[j*8];i=int(arr['offsets'][j])
            assert p['nodes'][0]==0 and int(p['stratum'])==j+1
            cfg=rd.setup(*(a*p['impulse'] for a in mech.acquisition()[7:9]))
            mask=cfg['mask'];freq=mech.FREQ[mask]
            wave={'clean':arr['clean'][i]}
            for n in 'DL':
                for db in [0,5]:
                    for arm in ['raw','U','BS','CE4','J']:
                        k=f'{n}_{db}_{arm}';wave[k]=arr[k][i]
            h={k:rd.conform(w.astype(float),cfg)[mask] for k,w in wave.items()}
            label='T'+str(j+1);numerical[label+'_frequency']=freq
            power=np.abs(list(h.values()))
            assert np.isfinite(power).all() and np.all(power>0)
            lo=10**np.floor(np.log10(power.min()));hi=10**np.ceil(np.log10(power.max()))
            for k,v in h.items():
                arm=k.split('_')[-1]
                numerical[label+'_'+k]=v
                fn=f'{label}_{k}.png'
                fig,ax=plt.subplots(figsize=(10,3.4))
                ax.plot(freq,np.abs(v),lw=1.05,c=colors[arm])
                ax.grid(True,alpha=.21); ax.set_xlim(10,220);ax.set_ylim(lo,hi)
                ax.set_yscale('log');ax.xaxis.set_major_locator(MultipleLocator(20))
                ax.set_ylabel('|Complex FRF| / simulation units');ax.set_xlabel('Frequency / Hz')
                noise='' if k=='clean' else '    |    '+k.split('_')[0]+'   '+k.split('_')[1]+' dB'
                ax.set_title(names[arm]+noise,loc='left',weight='bold')
                ax.set_title(str(p['id'])+'    sensor 0',loc='right',fontsize=10)
                savefig(fig,fn)
                meta.append(dict(filename=fn,parent=p['id'],tier=j+1,label=k,node=0,lo=lo,hi=hi,points=len(v)))
            for n in 'DL':
                for db in [0,5]:
                    line='|'+str(p['id'])+'|'+n+' '+str(db)+' dB|'
                    for arm in ['clean','raw','U','BS','CE4','J']:
                        tag=arm if arm=='clean' else f'{n}_{db}_{arm}'
                        line+=f'[{names[arm]}]({label}_{tag}.png)|'
                    cap.append(line)
    assert len(meta)==84
    tab(d/'examples.csv',meta);np.savez_compressed(d/'frf.npz',**numerical)
    (d/'GALLERY.md').write_text('\n'.join(cap)+'\n')
if __name__=='__main__':
    arms=['raw','P1','U','Wiener','CE4','BS','S','J0','J','CE4cal']
    table=audit(arms);forest(table);gallery()
    write_ok(d,updates=0,nfe=0,program=sha(root/'plots.py'),input_hash=sha(out/'confirmation'/'OK.json'))

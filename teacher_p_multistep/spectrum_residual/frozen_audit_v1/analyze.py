"""Stage A verification and paired uncertainty. No model code required."""
from modal import *
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
dst=out/'summary'
parents=check()
names=[p['id'] for p in parents]
assert [p['stratum'] for p in parents]==list(np.repeat(np.arange(1,5),16))
def verify(sub):
    d=out/sub;m=read(d/'OK.json')
    for n,s in m['files'].items():assert sha(d/n)==s
    return m
data=defaultdict(dict)
catalog=defaultdict(dict)
def add(panel,line):
    r=line
    k=panel,r['noise'],r.get('level','fix'),r['reader'],r['method']
    x=r['id'],int(r['rep'])
    assert x not in data[k]
    data[k][x]=r
    catalog[k[:-1]][k[-1]]=1
def start():
    assert not (dst/'OK.json').exists()
    dst.mkdir(exist_ok=True)
    cc=verify('cache')
    assert cc['R00_delta']<1e-10 and cc['nfe']==0
    for r in rows(out/'cache/replay.csv'):add('cache',r)
    bills=Counter();estim=[];fit=0
    for sub in ['HF','LF','PINK','COMB','REAL','ID']:
        for rep in range(2):
            part=sub+str(rep);m=verify(part);bills.update(m['bill']);fit+=m['fits']
            f=out/part/'calibration.csv'
            if f.exists():estim.extend(rows(f))
            for r in rows(out/part/'metrics.csv'):add('panel',r)
    assert len(data)==4*(32+4*29+2*5+3*13+9),len(data)
    assert all(len(q)==128 for q in data.values())
    print('NFE',bills,flush=True)
    save(dst/'compute.json',dict(cache=cc,bills=dict(bills),teacher_NFE=bills['P1']+bills['P4C'],nfits=fit,
        gamma=m['gamma'],pairs=len(data),bootstrap_seed=[2026122117,92]))
    est=[]
    for n,dur in sorted(set((r['noise'],r['seconds']) for r in estim)):
        a=[v for v in estim if v['noise']==n and v['seconds']==dur]
        assert len(a)==128
        est.append(dict(noise=n,seconds=dur,g_avg=np.mean([float(v['g']) for v in a]),logrmse_avg=np.mean([float(v['logrmse']) for v in a])))
    table(dst/'estimation.csv',est)
rng=np.random.default_rng([2026122117,92])
counts=np.column_stack([rng.multinomial(16,[1/16]*16,10000) for _ in range(4)])/64
def ci(x):return np.quantile(x,[.025,.975])
fields=['mse','frf','f1','hits','extras','weak_hit','strong_hit','near_pairs_both','high_hit','complete','local','high_abs','boundary_mse']+['b'+str(j) for j in range(6)]
def vector(p,n,l,r,a):
    specs=['D','L'] if n=='DL' else [n]
    q=[data[p,k,l,r,a] for k in specs]
    return np.array([[[[float(g[idx,j][f]) for f in fields] for j in (0,1)] for g in q] for idx in names]).mean((1,2))
def analyze():
    agg=[];pairs=[];strat=[];rout=[];bands=[];relinks=[];cal=[];deltas=[]
    for p,l in [('cache','fix'),('panel','fix')]:
        for r in ['R00','R01','R10','R11']:
            catalog[p,'DL',l,r]=catalog[p,'D',l,r]
    for (p,n,l,r),arms in sorted(catalog.items()):
        if p=='panel' and r in ['R01','R10']:continue
        V={a:vector(p,n,l,r,a) for a in arms}
        keys=dict(set=p,noise=n,level=l,reader=r)
        main='Spectrum' if p=='cache' else 'Spec'
        for a,v in V.items():
            rec=dict(**keys,method=a,**dict(zip(fields,v.mean(0))))
            agg.append(rec)
            if n in ['DL','HF','LF','PINK','COMB'] and l=='fix' and r in ['R00','R11']:
                for j,t in enumerate(v.reshape(4,16,len(fields))):
                    strat.append(dict(**keys,method=a,st=j+1,**dict(zip(fields,t.mean(0)))))
        if p=='panel' and r=='R00' and n!='DL':
            rec=list(data[p,n,l,r,main].values())
            sd=np.array([float(o['sigma']) for o in rec])
            sn=np.array([float(o['snr']) for o in rec])
            route=Counter(o['route'] for o in rec)
            rout.append(dict(noise=n,level=l,g=float(rec[0]['g']),floor=float(rec[0]['floor']),
                n=len(sd),low=int(sum(sd<.02)),high=int(sum(sd>.14)),smin=sd.min(),smax=sd.max(),
                snr_median=np.median(sn),snr_lo=sn.min(),snr_hi=sn.max(),**{z:route[z] for z in ['raw','P1','P4','C','cached']}))
        compare=[(main,a) for a in V if a!=main and a not in ('clean','raw','Frac8','Frac05')]
        if p=='panel' and 'Spec8' in arms:
            compare.extend([('Spec8','Frac8'),('Spec05','Frac05'),('Spec8','P1'),('Spec05','P1')])
        if p=='panel' and 'Spectrum' in arms:
            compare.extend([('Floor','Spectrum'),('Always','Spectrum')])
        for a,b in compare:
            v=V[a]-V[b]
            diff=v.mean(0)
            sims=counts@v
            for j,f in enumerate(fields):
                if f.startswith('b') and f!='boundary_mse' and p=='cache' and n=='DL' and b=='Fraction' and r=='R00':
                    lo,hi=ci(sims[:,j])
                    bands.append(dict(band=f,Spectrum=V[a][:,j].mean(),Fraction=V[b][:,j].mean(),diff=diff[j],lo=lo,hi=hi))
                if f not in fields[:10]:continue
                lo,hi=ci(sims[:,j])
                val=dict(**keys,method=a,base=b,metric=f,diff=diff[j],lo=lo,hi=hi,nup=sum(v[:,j]>1e-12),ndown=sum(v[:,j]<-1e-12))
                if f in ['mse','frf','local']:
                    val.update(pct=100*diff[j]/V[b][:,j].mean())
                    val['pct_lo'],val['pct_hi']=ci(100*sims[:,j]/(counts@V[b][:,j]))
                pairs.append(val)
                if r=='R11' and f=='f1':
                    orig=(vector(p,n,l,'R00',a)-vector(p,n,l,'R00',b))[:,j]
                    change=v[:,j]-orig
                    low,upper=ci(counts@change)
                    relinks.append(dict(**keys,method=a,base=b,r00=orig.mean(),r11=diff[j],shift=change.mean(),lo=low,hi=upper))
        if p=='panel' and 'Spec8' in arms:
            for f in ['mse','frf','f1']:
                j=fields.index(f);sgn=1 if f=='f1' else -1
                v=[sgn*(V['Spec'+ext]-V['Frac'+ext])[:,j] for ext in ['','8','05']]
                lo,hi=ci(counts@v[0])
                for z,tag in enumerate(['exact','8s','0.5s']):
                    l0,h0=ci(counts@v[z]);ld,hd=ci(counts@(v[z]-v[0]))
                    cal.append(dict(noise=n,reader=r,feature=f,est=tag,advantage=v[z].mean(),lo=l0,hi=h0,delta=v[z].mean()-v[0].mean(),
                             d_lo=ld,d_hi=hd,retained=v[z].mean()/v[0].mean() if lo>0 else ''))
        if n=='DL' and p=='cache':
            for i,idx in enumerate(names):
                deltas.append(dict(id=idx,reader=r,**{k:V[k][i,2] for k in V},diff=V[main][i,2]-V['P1'][i,2]))
    for name,rr in [('summary',agg),('pairs',pairs),('strata',strat),('routes',rout),('readout_interactions',relinks),('band_error',bands),('retention',cal),('by_parent_DL',deltas)]:
        table(dst/(name+'.csv'),rr)
    return agg,pairs
def brief():
    r=rows(dst/'summary.csv')
    keep=['set','noise','level','reader','method','mse','frf','f1','hits','extras','weak_hit','near_pairs_both','local','boundary_mse']
    table(dst/'main.csv',[{k:v[k] for k in keep} for v in r if v['reader'] in ('R00','R11') or v['noise']=='DL'])
    pair=rows(dst/'pairs.csv')
    def need(v):
        if v['metric'] not in ['f1','frf','mse']:return False
        if v['set']=='cache':return v['noise']=='DL' and v['base'] in ['P1','P4C','Fraction']
        if v['level']!='fix':return v['metric']=='f1' and v['base'] in ['Frac','P1'] and v['reader']=='R00'
        return v['noise'] not in ['D','L'] and v['base'] in ['P1','P4C','Frac','Spectrum'] and v['method']=='Spec'
    table(dst/'effects.csv',[v for v in pair if need(v)])
    l=[]
    for part in ['ID0','ID1']:
        for n,one in read(out/part/'OK.json')['rechecks'].items():
            l.append(dict(part=part,noise=n,**one))
    table(dst/'repeat.csv',l)
    key=['set','noise','level','reader','method']
    compare={tuple(r[k] for k in key):r for r in rows(dst/'main.csv')}
    for n in ['D','L','W','M','DL']:
        for method in ['P1','Spectrum','Fraction','P4C','raw']:
            for lab in ['R00','R11']:
                v=compare['cache',n,'fix',lab,method]
                u=compare['panel',n,'fix',lab,method]
                assert abs(float(v['f1'])-float(u['f1']))<1e-10
    assert abs(float(compare['cache','DL','fix','R00','Spectrum']['f1'])-.84)<.0001
    print('Finished: verified archived and cross-job readers',flush=True)
def focus():
    target='22-1-010'
    j=names.index(target)
    hist=read(out/'cache/focus.json')
    p=parents[j]
    info=rd.setup(*(k*p['impulse'] for k in mech.acquisition()[7:9]))
    ff=(freq>=195)&(freq<=205)
    case=[];traj=[];prof=[];link=[];trace=[]
    colors=dict(clean='#242b38',P1='#197089',Spectrum='#bc4831')
    for n in ['D','L']:
        for r in [0,1]:
            lab=n+str(r)
            fig,axes=plt.subplots(3,1,figsize=(9,8.7),layout='constrained',height_ratios=[1,1,1.35])
            with np.load(src/f'waves_{n}_{r}.npz') as q:
                for method in ['clean','P1','Spectrum','Fraction','P4C','raw']:
                    w=q[method][j].astype(float)
                    h=rd.conform(w,info)[ff];f=freq[ff]
                    if method=='clean':truth=h
                    obj=hist[n+'_'+str(r)+'_'+method]
                    chains=obj['chains']
                    row=dict(noise=n,rep=r,method=method,error=obj['local_error'],phase_rms_deg=np.sqrt(np.mean(np.angle(h/truth,deg=True)**2)),
                           nroot=len([v for v in obj['roots'] if 195<=v['fd']<=205]))
                    for k,fd in enumerate(p['fd_hz']):
                        kk=np.argmin(abs(f-fd))
                        row['amp'+str(k)]=abs(h[kk])/abs(truth[kk])
                        row['phase'+str(k)]=np.angle(h[kk]/truth[kk],deg=True)
                    for v in obj['roots']:
                        traj.append(dict(noise=n,rep=r,method=method,**v))
                    for edge in obj['edges']:
                        link.append(dict(noise=n,rep=r,method=method,**edge))
                    for ver in ['0','1']:
                        ps=chains[ver]
                        near=[v for v in ps if 195<=v['fd']<=205]
                        row['chains'+ver]='|'.join('%.4f@%.3f'%(v['fd'],v['score']) for v in near)
                        for v in near:
                            trace.append(dict(noise=n,rep=r,method=method,link=ver,fd=v['fd'],score=v['score'],members=v['members'],steps='|'.join(map(str,v['steps']))))
                    for ver in ['R00','R01','R10','R11']:
                        v=data['cache',n,'fix',ver,method][target,r]
                        row[ver]=v['hits']+'/'+v['reported']
                        row[ver+'_Hz']='|'.join('%.4f'%chains[ver[1]][i]['fd'] for i in chains[ver]['use'])
                    case.append(row)
                    for t,z in zip(f,h):
                        prof.append(dict(noise=n,rep=r,method=method,hz=t,re=z.real,im=z.imag,mag=abs(z),phase_deg=np.angle(z,deg=True)))
                    if method in colors:
                        color=colors[method]
                        axes[0].plot(f,abs(h),label=method,c=color)
                        axes[1].plot(f,np.unwrap(np.angle(h))*180/np.pi,c=color)
                        axs=axes[2]
                        roots=obj['roots']
                        shift={'P1':-.36,'clean':0,'Spectrum':.36}[method]
                        lookup={ident(v):v for v in roots}
                        for edge in obj['edges']:
                            if edge['a'] not in lookup or edge['b'] not in lookup:continue
                            v=lookup[edge['a']];u=lookup[edge['b']]
                            if edge['old'] or edge['new']:
                                ls='-' if edge['old'] and edge['new'] else ':' if edge['new'] else '--'
                                axs.plot([v['fd'],u['fd']],[v['order']+shift,u['order']+shift],ls,c=color,lw=1.4)
                        axs.scatter([v['fd'] for v in roots],[v['order']+shift for v in roots],s=11,c=color)
            axes[0].legend(ncol=3);axes[0].set_ylabel('FRF magnitude')
            axes[1].set_ylabel('Unwrapped phase (deg)')
            axes[2].set(ylabel='Fit order (offset for display)',xlabel='Frequency (Hz)',ylim=(0,38))
            axes[2].legend(handles=[Line2D([0],[0],ls=s,c='k',label=t) for s,t in zip(['-',':','--'],['Both links','Local only','Residue only'])],ncol=3,fontsize=8)
            for ax in axes:
                for fd in p['fd_hz']:ax.axvline(fd,c='#7d8084',alpha=.6,ls='--',lw=.9)
                ax.set_xlim(195,205);ax.grid(alpha=.14)
            fig.suptitle(f'22-1-010   |   {n}   |   replica {r}   |   dashed verticals: true damped frequencies')
            fig.savefig(dst/('focus_'+lab+'.png'),dpi=145)
            plt.close(fig)
    for k,v in [('focus',case),('roots',traj),('frf',prof),('edges',link),('chains',trace)]:table(dst/(k+'.csv'),v)

def figures(agg,pairs):
    colors={'P1':'#78838a','Spec':'#047a76','Frac':'#b56341','P4C':'#495486'}
    series=['D','L','PINK','LF','HF','COMB','REAL']
    labels=['D','L','Pink','L-LF','HF-ACC','Comb','L-real']
    fig,axes=plt.subplots(3,1,figsize=(9.6,8.8),layout='constrained')
    for ax,key,scale,title in zip(axes,['mse','frf','f1'],[1000,100,100],['Waveform MSE x 1000','Relative complex FRF error (%)','Modal F1 (%)']):
        for j,(m,c) in enumerate(colors.items()):
            y=[next(z[key] for z in agg if z['set']=='panel' and z['noise']==n and z['method']==m and z['level']=='fix' and z['reader']=='R00') for n in series]
            ax.bar(np.arange(7)+(j-1.5)*.2,np.array(y)*scale,width=.195,label=m,color=c)
        ax.set_xticks(range(7),labels);ax.set_ylabel(title);ax.grid(axis='y',alpha=.15)
    axes[0].legend(ncol=4);fig.suptitle('Fixed absolute noise | same 64 structures | R00 | log gate')
    fig.savefig(dst/'external.png',dpi=150)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.6),layout='constrained')
    for ax,key in zip(axes,['frf','f1']):
        for m,style in [('Spec','-'),('Spec8','--'),('Spec05',':')]:
            ix=series[:-1]
            zz=[next(z for z in pairs if z['set']=='panel' and z['noise']==n and z['method']==m and z['level']=='fix' and z['reader']=='R00' and z['base']=='Frac'+m[4:] and z['metric']==key) for n in ix]
            arg='pct' if key=='frf' else 'diff'
            ax.plot(range(len(ix)),[z[arg]*(1 if key=='frf' else 100) for z in zz],marker='o',ls=style,label={'Spec':'True','Spec8':'Welch 8 s','Spec05':'Shrunk 0.5 s'}[m])
        ax.axhline(0,color='k',lw=1,alpha=.6);ax.grid(alpha=.18)
        ax.set_xticks(range(6),labels[:-1],rotation=20)
        ax.set_title('FRF error change (%)' if key=='frf' else 'Modal F1 difference (pp)')
    axes[0].legend();fig.suptitle('Spectrum minus Fraction given the same gate | R00')
    fig.savefig(dst/'estimation.png',dpi=150)
    plt.close(fig)
if __name__=='__main__':
    start();agg,pairs=analyze();brief();focus();figures(agg,pairs)
    done(dst,source=sha(Path(__file__)),rows=len(agg))

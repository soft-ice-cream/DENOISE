"""Does the truss tail recur when the two force histories are accounted for?
All windows, force supports and comparisons are fixed in TAIL_PROTOCOL.md.
"""
from summaries_xh import *
import paired as p
from scipy import signal
from itertools import combinations
import re
def compare(tag,x,F,out):
    r=x.shape[-1]//2048;n=2048*r
    assert x.shape==(4,3,3,n) and F.shape==(4,3,n) and r in (1,8)
    segments={'early':(38*r,(1024+38)*r),'late25':((1536+38)*r,n),'late10':((1843+38)*r,n)}
    for i,j in combinations(range(3),2):
        for support in [2048,256]:
            left=signal.fftconvolve(x[:,i],F[:,j,None,:support*r],axes=-1)
            right=signal.fftconvolve(x[:,j],F[:,i,None,:support*r],axes=-1)
            for region,(l,h) in segments.items():
                v,w=left[...,l:h],right[...,l:h]
                a=(v*v).sum(2);b=(w*w).sum(2);c=(v*w).sum(2);d=((v-w)**2).sum(2)
                err=np.max(abs(a+b-2*c-d)/np.maximum(a+b,1.e-200))
                assert err<1.e-10
                for k in range(4):
                    for q in range(3):
                        e=a[k,q]+b[k,q]
                        out.append(dict(tag,fs=r*8192,drive=k+1,sensor=q+1,first=i+1,second=j+1,
                             force_points_8192=support,region=region,points=h-l,
                             E1=a[k,q],E2=b[k,q],cross=c[k,q],diff=d[k,q],
                             A=2*c[k,q]/e if e>0 else None))
def original(case,reg):
    h=p.ip.sf.temp/('ippt-'+case)/'trial'
    raw=np.empty((4,3,3,16384))
    used=set()
    for path in h.rglob('*'):
        m=re.search(r'E([1-4])Z_S([1-3])Z_Test_([123])\.txt$',path.name,re.I)
        if not m:continue
        a,b,c=[int(z)-1 for z in m.groups()]
        key=(a,c,b);assert key not in used
        f,x=p.ip.sf.original(path)
        assert p.ip.sf.digest(f.tobytes())==reg[3*a+c][0]['force']
        raw[key]=x-x[:192].mean();used.add(key)
    assert len(used)==36
    return raw
def main(name):
    out=D/name;rec=[];natives=[]
    for i,case in enumerate(p.ip.sf.CASES):
        reg=p.ip.take(case)
        F=p.load_forces(p.ip,case,reg)
        native=np.stack([v[1] for v in reg]).reshape(4,3,3,2048)
        f=signal.resample(F,2048,axis=-1)
        assert np.isin(np.argmax(abs(f),axis=-1),[37,38]).all()
        x=original(case,reg)
        assert np.max(abs(signal.resample(x,2048,axis=-1)-native))<1.e-10*np.max(abs(native))
        v=get(D/f'J{i:02d}'/'OK.json')
        assert v['sensor']==p.sha_bytes(native) and v['force']==p.sha_bytes(f)
        natives.append(dict(case=case,native=digest(x),hammer=digest(F),reduced=v['sensor'],f=v['force']))
        k=dict(dataset='field',case=case,uid=i)
        compare(k,native,f,rec);compare(k,x,F,rec)
        for j,b in enumerate('TKQ'):
            folder=where.parent/'timing/artifacts'/(b+f'{i:02d}')
            src=folder/'physics.csv'
            assert sha(src)==get(folder/'OK.json')['files']['physics.csv']
            lookup=pd.read_csv(src).set_index('cell')
            for cell in range(8):
                val,fr,_,checks=p.response(F,p.structure(j*100+i,cell))
                assert np.array_equal(f,fr) and lookup.loc[cell,'clean']==checks['clean']
                compare(dict(dataset='sim',case=case,uid=48*j+8*i+cell),val,f,rec)
        print('Native repeat test',case,len(rec),flush=True)
    assert len(rec)==(12+144)*36*6
    t=pd.DataFrame(rec)
    assert (t.A.abs()<=1+1.e-12).all()
    table(out/'pairs.csv.gz',rec)
    summaries=[]
    for (ds,fs,support,region),g in t.groupby(['dataset','fs','force_points_8192','region']):
        for case,q in [('all',g),*list(g.groupby('case'))]:
            agg=2*q.cross.sum()/(q.E1+q.E2).sum()
            assert abs(agg-1+q['diff'].sum()/(q.E1+q.E2).sum())<1e-11
            summaries.append(dict(dataset=ds,fs=fs,support=support,region=region,case=case,pooled=agg,
                            median=q.A.median(),p10=q.A.quantile(.10),p90=q.A.quantile(.90),
                            positive=(q.A>0).sum(),n=len(q),n_active=q.A.count()))
    csvout(out,'summary',summaries)
    fig,axs=plt.subplots(1,2,figsize=(12,4),layout='constrained',sharey=True)
    for ax,rate in zip(axs,[8192,65536]):
        sel=t[(t.dataset=='field')&(t.fs==rate)&(t.force_points_8192==2048)]
        for j,(reg,label,col) in enumerate(zip(['early','late25','late10'],['Early half','Last quarter','Final tenth'],['#20527f','#137f74','#df7936'])):
            u=sel[sel.region==reg].groupby('case').A
            slots=np.arange(6)+(j-1)*.22
            q=u.quantile([.1,.5,.9]).unstack().reindex(p.ip.sf.CASES)
            ax.errorbar(slots,q[.5],yerr=[q[.5]-q[.1],q[.9]-q[.5]],fmt='o',ms=4,capsize=3,color=col,label=label)
        ax.set(xticks=range(6),xticklabels=p.ip.sf.CASES,ylim=(-1.025,1.055))
        ax.set_title('Truss  |  '+str(rate)+' Hz',loc='left',weight='bold')
        ax.axhline(0,ls='--',color='#89969d',lw=.8);ax.grid(axis='y',alpha=.16)
    axs[0].set_ylabel('Force-adjusted agreement (median, 10th to 90th)')
    axs[1].legend(frameon=False,ncol=3,loc='lower center',fontsize=9)
    saveplot(out,'repeatability',fig)
    finish(out,records=len(t),nfe=0,measurements=natives,simulated=144)
if __name__=='__main__':main(sys.argv[1])

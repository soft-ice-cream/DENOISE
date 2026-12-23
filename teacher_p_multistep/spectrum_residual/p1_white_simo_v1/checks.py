"""Cross-check each delivered added-noise and processed trace. No model execution."""
from whiteio import *
from collections import defaultdict
import matplotlib.pyplot as plt
repo=root.parents[2]
d=dest('checks')
field=dest('field');metadata=verify(field)
b=verify(dest('beam'));sim=verify(dest('summary'))
for name,hash0 in sim['inputs'].items():assert hash0==sha(dest(name)/'OK.json')
assert metadata['nfe']==7776 and b['nfe']==30 and sim['nfe']==10240
rr=rows(field/'channels.csv');tab0=rows(field/'comparison.csv');obs=rows(field/'trials.csv')
byarm=defaultdict(list)
for r in obs:byarm[r['site'],int(r['snr']),r['ref'],r['arm'],int(r['rep'])].append(r)
for r in tab0:
    for arm,s in [('noisy','in'),('P1','out')]:
        scores=[]
        for j in range(4):
            G=byarm[r['site'],int(r['snr']),r['ref'],arm,j]
            n=sum(int(x['n'])+int(x['reported']) for x in G)
            scores.append(2*sum(int(x['joint']) for x in G)/n)
        assert abs(np.mean(scores)-float(r['joint_f1_'+s]))<1e-12
res=[]
fig,axs=plt.subplots(2,2,figsize=(10.5,6.9),sharex=True,layout='constrained')
for idx,(site,key,src) in enumerate([('IPPT','ippt/predict','lab.npz'),('MANDI','mandi/pilot','measurements.npz')]):
    p=repo/'outputs'/key/src
    assert sha(p)==metadata['archives'][key]
    x=np.load(p)['raw'].reshape(-1,2048).astype(float)
    for db in [0,5,10,15,20,30]:
        sn=[];gain=[]
        for j in range(4):
            with np.load(field/f'{site}_{j}.npz') as a:
                assert np.array_equal(a['sd0'],x.std(axis=1))
                z=np.random.default_rng([272302,idx,j]).standard_normal(x.shape)
                assert np.array_equal(z,a['z'])
                y=x+z*(a['sd0']*10**(-db/20))[:,None]
                u=a['P1_'+str(db)]
            vals=10*np.log10(((y-x)**2).sum(axis=1)/((u-x)**2).sum(axis=1))
            exp=[float(r['gain']) for r in rr if r['site']==site and int(r['snr'])==db and int(r['rep'])==j]
            assert np.max(abs(vals-exp))<1.e-9
            sn.extend(20*np.log10(x.std(axis=1)/(y-x).std(axis=1)))
            gain.extend(vals)
        res.append(dict(site=site,nominal=db,median_actual_db=np.median(sn),median_gain_db=np.median(gain),positive_fraction=np.mean(np.array(gain)>0)))
    for col,(key,label) in enumerate([('same','Same hit'),('other','Other hits')]):
        ax=axs[idx,col]
        v=[r for r in tab0 if r['site']==site and r['ref']==key]
        for a,c,mk,label2 in [('in','#44566f','o','Added white noise'),('out','#00786b','s','One-step P1')]:
            ax.plot([int(y['snr']) for y in v],[100*float(y['joint_f1_'+a]) for y in v],marker=mk,color=c,label=label2,lw=2)
        ax.set(title=site+' / '+label,ylim=(0,103),xticks=[0,5,10,15,20,30]);ax.grid(alpha=.25)
        if col==0:ax.set_ylabel('Frequency + MAC F1 (%)')
        if idx==1:ax.set_xlabel('Nominal added SNR (dB)')
axs[0,0].legend(frameon=False,loc='lower right')
fig.savefig(d/'measured.png',dpi=165)
tab(d/'waveform.csv',res)
write_ok(d,updates=0,nfe=0,trace_checks=len(rr),comparison_rows=len(tab0),code=sha(root/'checks.py'))

"""Support for the scheduled SNR mask. Replay observations and a finite-window reference only."""
from statistics_wh import *
from bench_wh import ippt,actual,tx
from readout_wh import solve,mag
from marginal_noise import views
from replay_xh import parts
import paired as p
from numpy.linalg import norm

def spec(w,V):
    return np.fft.rfft(np.vstack([t@w for t,l,d in V]),norm='ortho')
def smooth(v):
    # Independent implementation, explicit mirror on DC/Nyquist. Width 9.
    return np.lib.stride_tricks.sliding_window_view(np.pad(v,((0,0),(4,4)),mode='reflect'),9,axis=1).mean(-1)
def gate(t):
    vals=10*np.log10(np.maximum(1e-12,t))
    def q(z):z=z.clip(0,1);return z*z*(3-2*z)
    return q(1+vals/5)*q(3-vals/5)
def verify_masks(part):
    d=D/part
    records=pull('inputs')
    sims=records[records.dataset.isin(['replay','new'])]
    cal=[];levels=[];scores=[];checks=[];used=set()
    for i in range(6):
        name,F,fd,_=ippt(i)
        for j in range(4):
            for cell in range(8):
                G=p.structure(100*j+i if j<3 else 500+i,cell)
                truth,R=actual(G)
                if not any(t['weak'] for t in truth):continue
                x,f,H,_=p.response(F,G)
                assert np.array_equal(f,fd)
                w=parts(F,G,x)
                uid=48*j+8*i+cell
                rr=sims[sims.uid==uid]
                assert len(rr)==64
                source='replay' if j<3 else 'new'
                # Physical residues are for the continuous system. Compare LSFD with/without truncation.
                finite=p.weighted(tx(x,p.bins),tx(fd,p.bins),[0,1])
                for label,freq in [('zero_initial',finite),('periodic',H)]:
                    _,r,defect=solve(freq,p.hz,truth)
                    assert not defect
                    for k in w:
                        v=mag(r[k])/mag(R[k])-1
                        levels.append(dict(dataset=source,uid=uid,mode=k,reference=label,bias=v,absolute=abs(v)))
                for r in rr[rr.spectrum!='W'].itertuples():
                    v=x[r.drive,r.hit]
                    (y,K),_,rec=p.ip.perturb(v,p.bins,r.idx,3*r.drive+r.hit,r.spectrum,r.db,r.seed)
                    assert rec['Y']==r.Y and rec['K']==r.K
                    V=views(K);ps=np.vstack([m for t,l,m in V])
                    U=spec(v,V);O=np.fft.rfft(np.vstack([.03*(t@y) for t,l,m in V])/.03,norm='ortho')
                    S=abs(U)**2
                    estimate=smooth(abs(O)**2)/smooth(ps)-1
                    z=gate(estimate)
                    checks.append(abs(r.gate-z.mean()))
                    assert checks[-1]<1.e-9
                    for k,component in w.items():
                        near=np.flatnonzero(abs(p.hz-truth[k]['f'])<=8)
                        b=p.bins[near]
                        target=abs(spec(component[r.drive,r.hit],V))**2
                        core=(S/ps)[:,b];local=(smooth(S)/smooth(ps))[:,b]
                        single=(target/ps)[:,b]
                        powers=target[:,b]
                        predicted=estimate[:,b];g=z[:,b]
                        tag=dict(dataset=source,uid=uid,mode=k,db=r.db,spectrum=r.spectrum,drive=r.drive,hit=r.hit)
                        scores.append(dict(tag,covered=(powers*g).sum(),weight=powers.sum(),avg=g.mean(),
                           full=(g>=1-1e-11).mean(),zero=(g<1e-11).mean(),weak_covered=(powers*gate(single)).sum(),
                           total_covered=(powers*gate(core)).sum()))
                        for label,quantity in [('bin',core),('local9',local),('mode_only',single)]:
                            for name,ok in [('verylow',quantity<.1),('low',(quantity>=.1)&(quantity<1)),
                               ('middle',(quantity>=1)&(quantity<10)),('high',quantity>=10),
                               ('middle_noisy',(quantity>=1)&(quantity<10)&(ps[:,b]>=2))]:
                                if not ok.any():continue
                                cal.append(dict(tag,truth=label,tier=name,n=ok.sum(),protection=g[ok].sum(),
                                    active=(g[ok]>0).sum(),full=(g[ok]==1).sum(),weight=powers[ok].sum(),
                                    amount=(powers[ok]*g[ok]).sum(),typical=(gate(quantity[ok])).sum()))
                used.add(uid)
        print('replayed',name,len(used),max(checks))
    ctl=pd.DataFrame(levels);df=pd.DataFrame(cal);wt=pd.DataFrame(scores)
    csvout(d,'clean_weak',ctl)
    base=ctl.groupby(['dataset','reference','uid'])[['bias','absolute']].mean()
    csvout(d,'floor',base.groupby(['dataset','reference']).mean().reset_index())
    for f,t in [('mask_strata',df),('exposures',wt)]:
        t.to_csv(d/(f+'.csv.gz'),index=False,float_format='%.12g')
    g=expand(df).groupby(['dataset','db','spectrum','truth','tier'])[['n','protection','active','full','weight','amount','typical']].sum()
    g['avg']=g.protection/g.n;g['wavg']=g.amount/g.weight;g['full_rate']=g.full/g.n;g['ideal']=g.typical/g.n
    csvout(d,'gate_reach',g.reset_index())
    g=expand(wt).groupby(['dataset','db','spectrum','uid','mode'])[['covered','weight','weak_covered','total_covered']].sum()
    for k in ['covered','weak_covered','total_covered']:g[k]/=g.weight
    pavg=g.drop(columns='weight').groupby(['dataset','db','spectrum','uid']).mean()
    csvout(d,'per_parent',pavg.reset_index())
    h=pavg.groupby(['dataset','db','spectrum']).mean()
    csvout(d,'parent_balanced',h.reset_index())
    finish(d,nfe=0,checks=len(checks),max_difference=max(checks),uid=len(used),reference=sha(D/'whcollect/OK.json'))
if __name__=='__main__':verify_masks(sys.argv[1])

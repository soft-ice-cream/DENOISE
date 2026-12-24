"""Audit the effect of competing decisions on the fixed complex-FRF readout, no refits."""
from aggregate import *
import reader as rd
def make(d):
    z,ps,arms,pairs,matches,inputs=get_records('C',16)
    v=verify(data/'simstats')
    assert z['sources']==v['sources']
    ii={p['id']:p for p in ps}
    force=rd.setup(*mech.acquisition()[7:9])
    units=defaultdict(list)
    for (key,db,spec),g in pairs.items():
        p=ii[key];peaks=np.array(p['isolated_h_peak'])
        modes=np.flatnonzero(rd.eligible(np.asarray(p['fd_hz']),force['mask'],'full'))
        for ref,target in [('raw','U'),('U','BS'),('U','CE4'),('BS','CE4'),('BS','S'),('BS','H'),('Wiener','BS')]:
            a,b=g[ref],g[target]
            def states(m0):
                ms=matches[key,db,spec,m0]
                return np.array([(2 if float(ms[str(j)]['mac'])>=.8 else 1) if str(j) in ms else 0 for j in modes])
            x=states(ref);y=states(target)
            for t,k in zip((a,b),(x,y)):
                assert len(k)==int(t['n_eligible']) and (k!=0).sum()==int(t['hits']) and (k==2).sum()==int(t['mac80'])
                assert np.isclose(float(t['shape_f1']),2*int(t['mac80'])/(len(k)+int(t['reported'])))
            A=len(x)+int(a['reported']);B=len(x)+int(b['reported'])
            r=dict(id=key,tier=p['stratum'],group='color' if spec!='W' else 'white',spectrum=spec,db=db,ref=ref,method=target)
            r.update(delta=float(b['shape_f1'])-float(a['shape_f1']),frequency_only=float(b['f1'])-float(a['f1']),
                     extra=int(b['extras'])-int(a['extras']),wave=float(b['frf'])-float(a['frf']))
            w=peaks[modes]<=.2*max(peaks)
            r['weak_n']=int(w.sum());r['strong_n']=int((~w).sum())
            for m,i in [('weak',w),('strong',~w)]:
                for j,k in [('ref',x),('test',y)]:
                    r[m+'_'+j]=int(((k==2)&i).sum())
                for u,h in [('new',0),('mac',1)]:
                    rise=int(((x==h)&(y==2)&i).sum());fall=int(((y==h)&(x==2)&i).sum())
                    r[m+'_'+u+'_up']=rise;r[m+'_'+u+'_down']=fall
                    r[m+'_'+u]=(rise-fall)*(1/A+1/B)
            num=(int(a['mac80'])+int(b['mac80']))/(A*B)
            r['denom_match']=num*(int(a['hits'])-int(b['hits']))
            r['denom_extra']=-num*r['extra']
            r['mac_gap']=r['delta']-r['frequency_only']
            r['changed']=int(r['delta']!=0);r['joint_win']=int(r['delta']>0);r['frf_win']=int(r['wave']<0)
            r['frf_win_joint_down']=int(r['wave']<0 and r['delta']<0)
            labels=['weak_new','weak_mac','strong_new','strong_mac','denom_match','denom_extra']
            assert abs(sum(r[l] for l in labels)-r['delta'])<1.e-14
            units[ref,target,r['group']].append(r)
    summ=[];tot=[];atoms=[]
    for (a,b,sp),g in units.items():
        tot.extend(g)
        s=defaultdict(list)
        for r in g:s[r['tier'],r['id']].append(r)
        seeded=np.random.default_rng(274174)
        clans=Counter(k[0] for k in sorted(s))
        assert list(clans.values())==[128]*4
        W=np.hstack([seeded.multinomial(n,np.full(n,1./n),size=10000) for n in clans.values()]).astype(float)/len(s)
        vals={}
        for n in list(g[0])[7:]:
            z=np.array([np.mean([v[n] for v in s[i]]) for i in sorted(s)])
            vals[n]=np.r_[z.mean(),W@z]
        for c in ('weak','strong'):
            for id0 in ('ref','test'):
                k=c+'_'+id0
                vals[k+'_joint_recall']=vals[k]/vals[c+'_n']
            vals[c+'_gain']=vals[c+'_test_joint_recall']-vals[c+'_ref_joint_recall']
        for k,r in vals.items():
            l,u=np.quantile(r[1:],[.025,.975])
            summ.append(dict(source=sp,ref=a,method=b,n=len(g),metric=k,mean=r[0],low=l,high=u))
        for tier in range(5):
            h=g if tier==0 else [r for r in g if r['tier']==tier]
            o=dict(source=sp,ref=a,method=b,tier=tier,n=len(h))
            for k in ('delta','frequency_only','mac_gap','extra','wave','changed','joint_win','frf_win','frf_win_joint_down',*labels):
                o[k]=np.mean([r[k] for r in h])
            for k in g[0]:
                if k.endswith(('_up','_down','_n','_ref','_test')):o[k]=sum(r[k] for r in h)
            atoms.append(o)
    tab(d/'changes.csv',tot);tab(d/'paired.csv',summ);tab(d/'mechanism.csv',atoms)
    save(d/'controls.json',dict(voiced='all paired modal statuses',metric='shape_f1',max_residual=max(abs(sum(r[l] for l in labels)-r['delta']) for r in tot)))
    write_ok(d,code=sha(Path(__file__)),inputs=sha(data/'simstats/OK.json'),nfe=0,updates=0)
if __name__=='__main__':make(data/sys.argv[1])
